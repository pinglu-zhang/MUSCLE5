#include "cuda_consistency.h"
#include "cuda_pair_types.h"
#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include <stdexcept>

namespace gpu_pairs {
namespace {
__global__ void publish(const Link *links,const float *p,float *dense,unsigned n,unsigned edges)
{
    const unsigned k=blockIdx.x*blockDim.x+threadIdx.x;
    if (k>=edges) return;
    const Link e=links[k];
    dense[e.x*n+e.y]=dense[e.y*n+e.x]=p[k];
}
__global__ void direct(const Link *links,const Neighbor *neighbors,const unsigned *offsets,
    const float *p,float *out,const float *dense,unsigned n,unsigned edges,float invN)
{
    const unsigned k=blockIdx.x*blockDim.x+threadIdx.x;
    if (k>=edges) return;
    const Link e=links[k];
    const unsigned first=offsets[e.y],end=offsets[e.y+1];
    const float *row=dense+e.x*n;
    float sum=2.f*p[k];
    // Neighbours are sorted by bridge sequence, then by bridge residue.
    // Absent direct/same-sequence edges contribute exactly zero.
    for (unsigned i=first;i<end;++i) {
        const Neighbor v=neighbors[i];
        sum=fmaf(row[v.residue],p[v.edge],sum);
    }
    out[k]=sum*invN;
}
__global__ void publishBatched(const BatchLink *links,const float *p,float *dense,unsigned edges)
{
    const unsigned k=blockIdx.x*blockDim.x+threadIdx.x;
    if (k>=edges) return;
    const BatchLink e=links[k];
    const float val=p[k];
    dense[e.denseRowOffset+e.ly]=val;
    dense[e.denseSymOffset+e.lx]=val;
}
__global__ void directBatched(const BatchLink *links,const Neighbor *neighbors,const unsigned *offsets,
    const float *p,float *out,const float *dense,unsigned edges)
{
    const unsigned k=blockIdx.x*blockDim.x+threadIdx.x;
    if (k>=edges) return;
    const BatchLink e=links[k];
    const unsigned first=offsets[e.globalY],end=offsets[e.globalY+1];
    const float *row=dense+e.denseRowOffset;
    float sum=2.f*p[k];
    for (unsigned i=first;i<end;++i) {
        const Neighbor v=neighbors[i];
        sum=fmaf(row[v.residue],p[v.edge],sum);
    }
    out[k]=sum*e.invN;
}
}
void runDirectIteration(const Link *links,const Neighbor *neighbors,const unsigned *offsets,
    const float *prob,float *updated,float *dense,unsigned residues,unsigned edges,float invN)
{
    const unsigned blocks=(edges+127)/128;
    publish<<<blocks,128>>>(links,prob,dense,residues,edges);
    direct<<<blocks,128>>>(links,neighbors,offsets,prob,updated,dense,residues,edges,invN);
}
void runBatchedDirectIteration(const BatchLink *links,const Neighbor *neighbors,
    const unsigned *offsets,const float *prob,float *updated,float *dense,unsigned edges)
{
    if (!edges) return;
    const unsigned blocks=(edges+127)/128;
    publishBatched<<<blocks,128>>>(links,prob,dense,edges);
    directBatched<<<blocks,128>>>(links,neighbors,offsets,prob,updated,dense,edges);
}
}

namespace gpu_pairs {
namespace {
constexpr unsigned Bridges=24;
__global__ void indexChunk(Graph g,const CsrPair *pairs,const unsigned *rows,const Entry *v,
    float *p,unsigned *keys,unsigned *ids)
{
    const CsrPair a=pairs[blockIdx.x];
    for (unsigned i=threadIdx.x;i<a.nx;i+=blockDim.x) {
        for (unsigned k=rows[a.row+i];k<rows[a.row+i+1];++k) {
            const Entry e=v[a.entries+k];
            const unsigned edge=a.first+k,x=a.x+i,y=a.y+e.col;
            g.links[edge]={x,y};p[edge]=e.p;
            keys[2*edge]=x;keys[2*edge+1]=y;
            ids[2*edge]=2*edge;ids[2*edge+1]=2*edge+1;
        }
    }
}
__global__ void decodeNeighbors(Graph g,unsigned count,const unsigned *ids)
{
    const unsigned k=blockIdx.x*blockDim.x+threadIdx.x;
    if (k>=count) return;
    const unsigned id=ids[k];
    const Link e=g.links[id/2];g.neighbors[k]={id%2?e.x:e.y,id/2};
}
__global__ void rowStarts(const unsigned *keys,unsigned n,unsigned *offsets,unsigned residues)
{
    const unsigned row=blockIdx.x*blockDim.x+threadIdx.x;
    if (row>residues) return;
    unsigned lo=0,hi=n;
    while (lo<hi) {const unsigned mid=lo+(hi-lo)/2;if (keys[mid]<row) lo=mid+1;else hi=mid;}
    offsets[row]=lo;
}
__global__ void group(Graph g,const float *p,const unsigned *termStarts)
{
    const unsigned row=blockIdx.x*blockDim.x+threadIdx.x;
    if (row>=g.residues) return;
    const unsigned groups=(g.activeCount+Bridges-1)/Bridges;
    unsigned *bounds=g.bounds+row*(groups+1);
    unsigned in=g.offsets[row],out=termStarts ? termStarts[row] : in;
    const unsigned end=g.offsets[row+1];
    for (unsigned b=0;b<groups;++b) {
        bounds[b]=out;
        const unsigned zmax=g.active[min((b+1)*Bridges,g.activeCount)-1];
        while (in<end) {
            const Neighbor v=g.neighbors[in];
            const unsigned z=g.owner[v.residue];
            if (z>zmax) break;
            if (g.weight[z]) g.terms[out++]={v.residue,p[v.edge]*float(g.weight[z])};
            ++in;
        }
    }
    bounds[groups]=out;
}
__global__ void expand(Graph g,const float *p,unsigned row0)
{
    const unsigned row=row0+blockIdx.x;
    float *dst=g.dense+size_t(blockIdx.x)*g.residues;
    for (unsigned k=g.offsets[row]+threadIdx.x;k<g.offsets[row+1];k+=blockDim.x) {
        const Neighbor e=g.neighbors[k];dst[e.residue]=p[e.edge];
    }
}
__device__ float mateEvidence(Graph g,const float *left,const float *p,unsigned y,unsigned z)
{
    unsigned lo=g.offsets[y],hi=g.offsets[y+1];
    while (lo<hi) {
        const unsigned mid=lo+(hi-lo)/2;
        if (g.owner[g.neighbors[mid].residue]<z) lo=mid+1;else hi=mid;
    }
    float a=0;
    for (unsigned j=lo;j<g.offsets[y+1];++j) {
        const Neighbor v=g.neighbors[j];if (g.owner[v.residue]!=z) break;
        a=fmaf(left[v.residue],p[v.edge],a);
    }
    return a;
}
__global__ void blockedEdges(Graph g,const float *p,float *out,unsigned row0,unsigned edge0,unsigned count,float inv)
{
    // Eight CUDA lanes reproduce one CPU accumulator tree. Each takes the
    // same FMA subsequence as its corresponding host accumulator.
    const unsigned group=(blockIdx.x*blockDim.x+threadIdx.x)/8;
    const unsigned lane=threadIdx.x&7;
    if (group>=count) return;
    const unsigned k=edge0+group;
    const Link e=g.links[k];const unsigned x=g.owner[e.x],y=g.owner[e.y];
    if (!g.blocked[x*g.n+y]) return;
    const float *left=g.dense+size_t(e.x-row0)*g.residues;
    const unsigned blocks=(g.activeCount+Bridges-1)/Bridges;
    const unsigned *bound=g.bounds+e.y*(blocks+1);
    const unsigned mask=0xffu<<(threadIdx.x&24);
    float sum=2.f*p[k];
    for (unsigned b=0;b<blocks;++b) {
        const unsigned start=bound[b],end=bound[b+1],n=end-start;
        unsigned tail=start;
        if (n>=16) {
            tail=start+(n/8)*8;
            float s=lane?0.f:sum;
            for (unsigned j=start+lane;j<tail;j+=8) {
                const Term t=g.terms[j];s=fmaf(left[t.residue],t.probability,s);
            }
            // The stock GCC 9.4 CPU object reduces its eight FMA accumulators
            // as ((0+7)+(1+2)) + ((3+4)+(5+6)). Mirror each rounding step.
            const unsigned partner=lane==0 ? 7 : (lane+1)&7;
            const float pair=__fadd_rn(s,__shfl_sync(mask,s,partner,8));
            const float pair12=__shfl_sync(mask,pair,1,8);
            const float pair34=__shfl_sync(mask,pair,3,8);
            const float pair56=__shfl_sync(mask,pair,5,8);
            if (!lane) sum=__fadd_rn(__fadd_rn(pair,pair12),__fadd_rn(pair34,pair56));
        }
        if (!lane) for (unsigned j=tail;j<end;++j) {
            const Term t=g.terms[j];sum=fmaf(left[t.residue],t.probability,sum);
        }
    }
    if (!lane) {
        const unsigned a=g.mate[x],b=g.mate[y];
        if (a<g.n && a!=y) sum=fmaf(1.f-float(g.weight[a]),mateEvidence(g,left,p,e.y,a),sum);
        if (b<g.n && b!=x) sum=fmaf(1.f-float(g.weight[b]),mateEvidence(g,left,p,e.y,b),sum);
        out[k]=sum*inv;
    }
}
__global__ void pooledEdges(Graph g,const float *p,float *out,unsigned row0,unsigned edge0,unsigned count,float inv)
{
    const unsigned tid=blockIdx.x*blockDim.x+threadIdx.x;
    if (tid>=count) return;
    const unsigned k=edge0+tid;
    const Link e=g.links[k];const unsigned x=g.owner[e.x],y=g.owner[e.y];
    if (g.blocked[x*g.n+y]) return;
    const float *left=g.dense+size_t(e.x-row0)*g.residues;
    const unsigned a=g.mate[x],b=g.mate[y];
    float sum=2.f*p[k];
    for (unsigned j=g.offsets[e.y];j<g.offsets[e.y+1];++j) {
        const Neighbor v=g.neighbors[j];
        const unsigned z=g.owner[v.residue];
        const unsigned w=(z==a || z==b)?1:g.weight[z];
        sum=fmaf(left[v.residue]*float(w),p[v.edge],sum);
    }
    out[k]=sum*inv;
}
}
void indexCsr(Graph g,const CsrPair *s,unsigned count,const unsigned *rows,const Entry *v,
    float *prob,unsigned *keys,unsigned *ids)
{
    indexChunk<<<count,128>>>(g,s,rows,v,prob,keys,ids);
}
std::size_t sortNeighborsTempBytes(unsigned edges,unsigned residues)
{
    auto checked=[](cudaError_t e){if (e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));};
    const unsigned n=2*edges;
    int bits=1;while ((1u<<bits)<residues) ++bits;
    size_t bytes=0;
    checked(cub::DeviceRadixSort::SortPairs(nullptr,bytes,
        static_cast<const unsigned *>(nullptr),static_cast<unsigned *>(nullptr),
        static_cast<const unsigned *>(nullptr),static_cast<unsigned *>(nullptr),
        n,0,bits));
    return bytes;
}
void sortNeighbors(Graph g,unsigned edges,unsigned *keys,unsigned *ids,
    unsigned *ko,unsigned *io,void *scratch,std::size_t scratchBytes,unsigned *offsets)
{
    // Equal source IDs keep their original pair/row/column order under
    // CUB's stable sort, including the transposed adjacency lists.
    auto checked=[](cudaError_t e){if (e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));};
    const unsigned n=2*edges;
    int bits=1;while ((1u<<bits)<g.residues) ++bits;
    size_t bytes=scratchBytes;
    checked(cub::DeviceRadixSort::SortPairs(scratch,bytes,keys,ko,ids,io,n,0,bits));
    decodeNeighbors<<<(n+255)/256,256>>>(g,n,io);
    rowStarts<<<(g.residues+256)/256,256>>>(ko,n,offsets,g.residues);
    checked(cudaGetLastError());
}
void groupTerms(Graph g,const float *p,const unsigned *termStarts)
{
    group<<<(g.residues+127)/128,128>>>(g,p,termStarts);
}
void updateTile(Graph g,const float *p,float *out,unsigned row0,unsigned rows,unsigned edge0,unsigned edges)
{
    expand<<<rows,128>>>(g,p,row0);
    blockedEdges<<<(edges+15)/16,128>>>(g,p,out,row0,edge0,edges,1.f/g.n);
    pooledEdges<<<(edges+127)/128,128>>>(g,p,out,row0,edge0,edges,1.f/g.n);
}
}

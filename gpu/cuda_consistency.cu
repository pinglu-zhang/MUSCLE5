#include "cuda_consistency.h"
#include "cuda_pair_types.h"
#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include <stdexcept>
#include <algorithm>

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
}
void runDirectIteration(const Link *links,const Neighbor *neighbors,const unsigned *offsets,
    const float *prob,float *updated,float *dense,unsigned residues,unsigned edges,float invN)
{
    const unsigned blocks=(edges+127)/128;
    publish<<<blocks,128>>>(links,prob,dense,residues,edges);
    direct<<<blocks,128>>>(links,neighbors,offsets,prob,updated,dense,residues,edges,invN);
}

}

namespace gpu_pairs {
namespace {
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
// One warp writes the active bridge ranges of one target row. The prefix
// counts preserve the CPU's sequence and residue order within each block.
__global__ void groupIndexed(Graph g, const float *p, const unsigned *starts,
    const unsigned *bySequence)
{
    const unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= g.residues) return;
    const unsigned lane = threadIdx.x % 32;
    const unsigned groups = (g.activeCount + Bridges - 1) / Bridges;
    unsigned *bounds = g.bounds + row * (groups + 1);
    const unsigned *offsets = bySequence + size_t(row) * g.n;
    unsigned out = starts[row];
    for (unsigned b = 0; b < groups; ++b) {
        if (!lane) bounds[b] = out;
        const unsigned i = b * Bridges + lane;
        const bool active = lane < Bridges && i < g.activeCount;
        const unsigned z = active ? g.active[i] : 0;
        const unsigned first = active ? offsets[z] : 0;
        const unsigned count = active ? offsets[z + 1] - first : 0;
        unsigned prefix = count;
        for (unsigned step = 1; step < 32; step *= 2) {
            const unsigned prev = __shfl_up_sync(0xffffffff, prefix, step);
            if (lane >= step) prefix += prev;
        }
        const float weight = float(g.weight[z]);
        for (unsigned j = 0; j < count; ++j) {
            const Neighbor v = g.neighbors[first + j];
            // Encode the gather address once for all left panels in this pass.
            const unsigned pos = g.panelRows ? (v.residue&~31u)*g.panelRows+(v.residue&31u) : v.residue;
            g.terms[out + prefix - count + j] = {pos, p[v.edge] * weight};
        }
        out += __shfl_sync(0xffffffff, prefix, 31);
    }
    if (!lane) bounds[groups] = out;
}

template<bool Tiled>
struct PanelRow {
    float *data;
    unsigned stride;
    __device__ PanelRow(Graph g, unsigned row) :
        data(g.dense+size_t(row)*(Tiled ? 32 : g.residues)), stride(g.panelRows) {}
    __device__ __forceinline__ float &operator[](unsigned z) const {
        return data[Tiled ? size_t(z&~31u)*stride+(z&31u) : z];
    }
};
template<bool Tiled, bool Clear = false>
__global__ void expand(Graph g,const float *p,unsigned row0)
{
    const unsigned row=row0+blockIdx.x;
    const PanelRow<Tiled> dst(g,blockIdx.x);
    for (unsigned k=g.offsets[row]+threadIdx.x;k<g.offsets[row+1];k+=blockDim.x) {
        const Neighbor e=g.neighbors[k];dst[e.residue]=Clear ? 0.f : p[e.edge];
    }
}
template<bool Tiled>
__device__ float mateEvidence(Graph g,PanelRow<Tiled> left,const float *p,unsigned y,unsigned z,
    const unsigned *bySequence)
{
    if (bySequence) {
        const size_t slot = size_t(y) * g.n + z;
        float sum = 0;
        for (unsigned k = bySequence[slot]; k < bySequence[slot + 1]; ++k) {
            const Neighbor v = g.neighbors[k];
            sum = fmaf(left[v.residue], p[v.edge], sum);
        }
        return sum;
    }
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
template<bool Tiled>
__global__ void blockedEdges(Graph g,const float *p,float *out,unsigned row0,unsigned edge0,unsigned count,float inv,
    const unsigned *bySequence, unsigned firstBlock, unsigned endBlock)
{
    // Eight CUDA lanes reproduce one CPU accumulator tree. Each takes the
    // same FMA subsequence as its corresponding host accumulator.
    const unsigned group=(blockIdx.x*blockDim.x+threadIdx.x)/8;
    const unsigned lane=threadIdx.x&7;
    if (group>=count) return;
    const unsigned k=edge0+group;
    const Link e=g.links[k];const unsigned x=g.owner[e.x],y=g.owner[e.y];
    if (!g.blocked[x*g.n+y]) return;
    const PanelRow<Tiled> left(g,e.x-row0);
    const unsigned blocks=(g.activeCount+Bridges-1)/Bridges;
    const unsigned *bound=g.bounds+e.y*(blocks+1);
    const unsigned mask=0xffu<<(threadIdx.x&24);
    float sum = firstBlock ? out[k] : 2.f*p[k];
    for (unsigned b=firstBlock;b<endBlock;++b) {
        const unsigned start=bound[b],end=bound[b+1],n=end-start;
        unsigned tail=start;
        if (n>=16) {
            tail=start+(n/8)*8;
            float s=lane?0.f:sum;
            unsigned j = start+lane;
            for (; j+24 < tail; j += 32) {
                float values[4], weights[4];
#pragma unroll
                for (unsigned i = 0; i < 4; ++i) {
                    const Term t = g.terms[j+8*i];
                    values[i] = left.data[t.residue]; weights[i] = t.probability;
                }
#pragma unroll
                for (unsigned i = 0; i < 4; ++i) s = __fmaf_rn(values[i],weights[i],s);
            }
            for (; j < tail; j += 8) {
                const Term t = g.terms[j];
                s = __fmaf_rn(left.data[t.residue],t.probability,s);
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
        for (; tail < end; tail += 8) {
            const unsigned width = min(8u,end-tail);
            float value = 0.f, probability = 0.f;
            if (lane < width) {
                const Term t = g.terms[tail+lane];
                value = left.data[t.residue];
                probability = t.probability;
            }
            // Every lane participates in the shuffle; only lane zero's
            // sequential sum is carried into the next bridge block.
            for (unsigned i = 0; i < width; ++i) {
                const float v = __shfl_sync(mask,value,i,8);
                const float w = __shfl_sync(mask,probability,i,8);
                sum = __fmaf_rn(v,w,sum);
            }
        }
    }
    if (!lane) {
        if (endBlock < blocks) { out[k] = sum; return; }
        const unsigned a=g.mate[x],b=g.mate[y];
        if (a<g.n && a!=y) sum=fmaf(1.f-float(g.weight[a]),mateEvidence(g,left,p,e.y,a,bySequence),sum);
        if (b<g.n && b!=x) sum=fmaf(1.f-float(g.weight[b]),mateEvidence(g,left,p,e.y,b,bySequence),sum);
        out[k]=sum*inv;
    }
}
// The unpooled CPU recurrence uses one ordered FMA chain per edge. All
// lanes reading the same target row can share its bridge probabilities.
__global__ void gatherTerms(Graph g, const float *prob, unsigned size)
{
    const unsigned k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < size) {
        const Neighbor v = g.neighbors[k];
        // All tiles use this pitch, so the inner FMA loop can reuse the
        // lookup offset for every left edge and both full and partial tiles.
        g.terms[k] = {v.residue * g.panelRows, prob[v.edge]};
    }
}

template<bool Clear>
__global__ void expandByBridge(Graph g, const float *prob, unsigned row0)
{
    const unsigned row = row0 + blockIdx.x;
    for (unsigned j = g.offsets[row] + threadIdx.x; j < g.offsets[row + 1]; j += blockDim.x) {
        const Neighbor v = g.neighbors[j];
        g.dense[size_t(v.residue) * g.panelRows + blockIdx.x] = Clear ? 0.f : prob[v.edge];
    }
}

// Keep the dense left panel for a bridge slice in L2 while all targets
// visit it. Slices carry the FP32 accumulator to the next launch unchanged.
__global__ void exactByTarget(Graph g, const float *prob, float *updated, unsigned seqLo,
    unsigned seqHi, unsigned row0, const unsigned *bySequence,
    unsigned bridgeLo, unsigned bridgeHi, float inv)
{
    const unsigned y = row0 + (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (y >= g.residues || g.owner[y] <= seqLo) return;
    const unsigned *offsets = bySequence + size_t(y) * g.n;
    const unsigned end = offsets[min(seqHi, g.owner[y])];
    const unsigned first = offsets[bridgeLo], last = offsets[bridgeHi];
    for (unsigned k = offsets[seqLo] + (threadIdx.x & 31); k < end; k += 32) {
        const Neighbor x = g.neighbors[k];
        const float *col = g.dense + (x.residue - row0);
        float sum = bridgeLo ? updated[x.edge] : 2.f * prob[x.edge];
        unsigned j = first;
        for (; last-j >= 4; j += 4) {
            float value[4], weight[4];
#pragma unroll
            for (unsigned i = 0; i < 4; ++i) {
                const Term t = g.terms[j+i];
                value[i] = col[t.residue];
                weight[i] = t.probability;
            }
#pragma unroll
            for (unsigned i = 0; i < 4; ++i)
                sum = __fmaf_rn(value[i], weight[i], sum);
        }
        for (; j < last; ++j) {
            const Term t = g.terms[j];
            sum = __fmaf_rn(col[t.residue], t.probability, sum);
        }
        updated[x.edge] = bridgeHi == g.n ? __fmul_rn(sum,inv) : sum;
    }
}

template<bool Encoded>
__device__ unsigned firstBridge(const Term *terms, const unsigned *owner, unsigned first,
    unsigned end, unsigned z)
{
    while (first < end) {
        const unsigned mid = first+(end-first)/2;
        if ((Encoded ? terms[mid].residue : owner[terms[mid].residue]) < z) first = mid+1;
        else end = mid;
    }
    return first;
}

// The compact active list already contains all default contributions in
// order. Only the two endpoint mates override their default bridge weight.
template<bool Tiled>
__global__ void pooledActiveEdges(Graph g, const float *prob, float *out, unsigned row0,
    unsigned edge0, unsigned count, float inv, const unsigned *bySequence)
{
    const unsigned tid = blockIdx.x*blockDim.x+threadIdx.x;
    if (tid >= count) return;
    const unsigned k = edge0+tid;
    const Link e = g.links[k];
    const unsigned x = g.owner[e.x], y = g.owner[e.y];
    if (g.blocked[x*g.n+y]) return;
    const unsigned groups = (g.activeCount+Bridges-1)/Bridges;
    const unsigned *bounds = g.bounds+size_t(e.y)*(groups+1);
    const PanelRow<Tiled> left(g,e.x-row0);
    unsigned first = bounds[0], end = bounds[groups];
    unsigned a = g.mate[x], b = g.mate[y];
    if (a == y) a = g.n;
    if (b == x) b = g.n;
    const unsigned mates[2] = {min(a,b),max(a,b)};
    float sum = 2.f*prob[k];
    for (unsigned i = 0; ; ++i) {
        const unsigned z = i < 2 ? mates[i] : g.n;
        const unsigned stop = z < g.n ? firstBridge<Tiled>(g.terms,g.owner,first,end,Tiled ? g.panelStarts[z] : z) : end;
        unsigned j = first;
        for (; stop-j >= 8; j += 8) {
            float values[8], weights[8];
#pragma unroll
            for (unsigned h = 0; h < 8; ++h) {
                const Term t = g.terms[j+h];
                values[h] = left.data[t.residue]; weights[h] = t.probability;
            }
#pragma unroll
            for (unsigned h = 0; h < 8; ++h) sum = __fmaf_rn(values[h],weights[h],sum);
        }
        for (; j < stop; ++j) {
            const Term t = g.terms[j];
            sum = __fmaf_rn(left.data[t.residue],t.probability,sum);
        }
        if (z >= g.n) break;
        const unsigned *offsets = bySequence+size_t(e.y)*g.n+z;
        const unsigned raw = offsets[0], rawEnd = offsets[1];
        for (unsigned j = raw; j < rawEnd; ++j) {
            const Neighbor t = g.neighbors[j];
            sum = __fmaf_rn(left[t.residue],prob[t.edge],sum);
        }
        first = stop + (g.weight[z] ? rawEnd-raw : 0);
    }
    out[k] = __fmul_rn(sum,inv);
}

template<bool UnitWeights, bool Tiled>
__global__ void pooledEdges(Graph g,const float *p,float *out,unsigned row0,unsigned edge0,unsigned count,float inv)
{
    const unsigned tid=blockIdx.x*blockDim.x+threadIdx.x;
    if (tid>=count) return;
    const unsigned k=edge0+tid;
    const Link e=g.links[k];const unsigned x=g.owner[e.x],y=g.owner[e.y];
    if (g.blocked[x*g.n+y]) return;
    const PanelRow<Tiled> left(g,e.x-row0);
    const unsigned a=g.mate[x],b=g.mate[y];
    float sum=2.f*p[k];
    for (unsigned j=g.offsets[e.y];j<g.offsets[e.y+1];++j) {
        if (UnitWeights) {
            const Term t = g.terms[j];
            sum = __fmaf_rn(left.data[t.residue], t.probability, sum);
        } else {
            const Neighbor v = g.neighbors[j];
            const unsigned z = g.owner[v.residue];
            const unsigned w = (z == a || z == b) ? 1 : g.weight[z];
            sum = fmaf(left[v.residue] * float(w), p[v.edge], sum);
        }
    }
    out[k]=sum*inv;
}
}
// Independent clusters have disjoint residue ranges. Within a row the stable
// index orders neighbors by sequence and position, just like the CPU bridge loop.
__global__ void intersectClusterRows(Graph g, const float *invSize,
    const float *prob, float *updated, unsigned edges)
{
    const unsigned k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= edges) return;
    const Link e = g.links[k];
    unsigned i = g.offsets[e.x], j = g.offsets[e.y];
    const unsigned endX = g.offsets[e.x+1], endY = g.offsets[e.y+1];
    float sum = 2.f * prob[k];
    while (i < endX && j < endY) {
        const Neighbor x = g.neighbors[i], y = g.neighbors[j];
        if (x.residue == y.residue)
            sum = fmaf(prob[x.edge], prob[y.edge], sum);
        i += x.residue <= y.residue;
        j += y.residue <= x.residue;
    }
    updated[k] = sum * invSize[e.x];
}
void gatherExactTerms(Graph g, const float *p, unsigned neighbors)
{
    gatherTerms<<<(size_t(neighbors) + 255) / 256, 256>>>(g, p, neighbors);
}
void clearConsistencyTile(Graph g, unsigned row0, unsigned rows, bool exact)
{
    if (exact) expandByBridge<true><<<rows,128>>>(g, nullptr, row0);
    else if (g.panelRows) expand<true,true><<<rows,128>>>(g, nullptr, row0);
    else expand<false,true><<<rows,128>>>(g, nullptr, row0);
}
void updateExactTile(Graph g, const float *p, float *out, unsigned seqLo, unsigned seqHi,
    unsigned row0, unsigned rows, const unsigned *bySequence, std::size_t l2Budget)
{
    expandByBridge<false><<<rows,128>>>(g, p, row0);
    // Leave room in L2 for the right rows and partial sums.
    const unsigned slice = std::max(1u, unsigned(l2Budget * g.n /
        (sizeof(float) * size_t(rows) * g.residues)));
    for (unsigned z = 0; z < g.n; z += slice)
        exactByTarget<<<(g.residues-row0+3)/4,128>>>(g,p,out,seqLo,seqHi,row0,
            bySequence,z,std::min(z+slice,g.n),1.f/g.n);
}
void runClusterIteration(Graph g, const float *invSize, const float *p, float *out, unsigned edges)
{
    intersectClusterRows<<<(edges+127)/128,128>>>(g,invSize,p,out,edges);
}
__global__ void replaceCsrKernel(const CsrPair *pairs, const unsigned *rows,
    Entry *entries, const float *prob)
{
    const CsrPair pair = pairs[blockIdx.x];
    const unsigned count = rows[pair.row + pair.nx];
    for (unsigned k = threadIdx.x; k < count; k += blockDim.x)
        entries[pair.entries+k].p = prob[pair.first+k];
}
void replaceCsrProbabilities(const CsrPair *pairs, unsigned count, const unsigned *rows,
    Entry *entries, const float *prob)
{
    replaceCsrKernel<<<count,128>>>(pairs,rows,entries,prob);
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
void groupTerms(Graph g,const float *p,const unsigned *termStarts,const unsigned *bySequence)
{
    if (bySequence) {
        groupIndexed<<<(g.residues+3)/4,128>>>(g,p,termStarts,bySequence);
        return;
    }
    group<<<(g.residues+127)/128,128>>>(g,p,termStarts);
}
template<bool Tiled>
void updatePanel(Graph g, const float *p, float *out, unsigned row0, unsigned rows,
    unsigned edge0, unsigned edges, const unsigned *bySequence, bool hasBlocked, bool hasPooled, std::size_t l2Budget)
{
    expand<Tiled><<<rows,128>>>(g,p,row0);
    if (hasBlocked) {
        const unsigned blocks = (g.activeCount+Bridges-1)/Bridges;
        const unsigned slice = g.n < 256 ? blocks : std::max(1u,unsigned(l2Budget*g.n /
            (sizeof(float)*size_t(Tiled ? g.panelRows : rows)*g.residues*Bridges)));
        for (unsigned b = 0; b < blocks; b += slice)
            blockedEdges<Tiled><<<(edges+15)/16,128>>>(g,p,out,row0,edge0,edges,1.f/g.n,
                bySequence,b,std::min(b+slice,blocks));
    }
    if (hasPooled) {
        // With unit weights, groupTerms emitted every neighbor with its exact
        // probability. The compact term offsets equal the original row offsets.
        if (g.activeCount == g.n)
            pooledEdges<true,Tiled><<<(edges+127)/128,128>>>(g,p,out,row0,edge0,edges,1.f/g.n);
        else if (bySequence && g.activeCount)
            pooledActiveEdges<Tiled><<<(edges+127)/128,128>>>(g,p,out,row0,edge0,edges,1.f/g.n,bySequence);
        else
            pooledEdges<false,Tiled><<<(edges+127)/128,128>>>(g,p,out,row0,edge0,edges,1.f/g.n);
    }
}
void updateTile(Graph g, const float *p, float *out, unsigned row0, unsigned rows,
    unsigned edge0, unsigned edges, const unsigned *bySequence, bool hasBlocked, bool hasPooled, std::size_t l2Budget)
{
    if (bySequence && g.n >= 256)
        updatePanel<true>(g,p,out,row0,rows,edge0,edges,bySequence,hasBlocked,hasPooled,l2Budget);
    else
        updatePanel<false>(g,p,out,row0,rows,edge0,edges,bySequence,hasBlocked,hasPooled,l2Budget);
}
}

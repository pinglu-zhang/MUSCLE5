#include "cuda_pair_types.h"
#include <cuda_runtime.h>

namespace gpu_pairs {
namespace {
constexpr float Zero = -2.e20f;
__device__ __forceinline__ float logAdd(float a, float b)
{
    const float hi = fmaxf(a,b), lo = fminf(a,b);
    const float d = hi-lo;
    if (d >= 7.5f) return hi;
    const bool first=d<=1.f, left=d<=2.5f, third=d<=4.5f;
    const float c3=left?(first?-0.009350833524763f:-0.014532321752540f):
                         (third?-0.004605031767994f:-0.000458661602210f);
    const float c2=left?(first?0.130659527668286f:0.139942324101744f):
                         (third?0.063427417320019f:0.009695946122598f);
    const float c1=left?(first?0.498799810682272f:0.495635523139337f):
                         (third?0.695956496475118f:0.930734667215156f);
    const float c0=left?(first?0.693203116424741f:0.692140569840976f):
                         (third?0.514272634594009f:0.168037164329057f);
    return fmaf(fmaf(fmaf(c3,d,c2),d,c1),d,c0)+lo;
}
// Adjacent columns on an anti-diagonal occupy adjacent words within each tile.
__device__ __forceinline__ unsigned cell(int i, int j, int tileCols)
{
    return ((i/Tile*tileCols+j/Tile)*Tile+((i+j)&31))*Tile+(j&31);
}
template<bool Band, bool RetryOnly, bool Trace=false>
__global__ void posterior(DeviceBatch b)
{
    const int pair=blockIdx.x, j=threadIdx.x, stride=blockDim.x;
    if (RetryOnly && !b.results[pair].bandRetry) return;
    const Job job=b.jobs[pair];
    const int nx=job.nx, ny=job.ny, tileCols=(ny+31)/32;
    const Model &p=*b.model;
    const unsigned char *x=b.sequences+job.x;
    const unsigned char *y=b.sequences+job.y;
    const unsigned char aa=j>0 && j<=ny ? y[j-1] : 0;
    const float ey=p.ins[aa];
    float *matrix=b.matrix+job.cells;
    extern __shared__ float shared[];
    float *prev=shared, *curr=shared+4*stride;
    unsigned *counts=reinterpret_cast<unsigned *>(shared+8*stride);
    __shared__ float total;
    __shared__ unsigned retry;
    if (j==0) retry=0;
    if (!Trace) for (int row=j;row<nx;row+=stride) counts[row]=0;
    for (int k=0;k<4;++k) prev[k*stride+j]=Zero;
    float m=Zero, ix=Zero, jx=Zero, diag=Zero;
    __syncthreads();
    for (int d=0;d<=nx+ny;++d) {
        const int i=d-j;
        const float nextDiag=j>0?prev[3*stride+j-1]:Zero;
        const int mid=Band?(d*ny+(nx+ny)/2)/(nx+ny):0;
        const bool inBand=!Band || abs(j-mid)<=48;
        if (j<=ny && i>=0 && i<=nx && inBand) {
            float iy=Zero,jy=Zero;
            if (i && j) {
                const unsigned char a=x[i-1];
                const float ex=p.ins[a], match=p.match[a][aa];
                const float left=prev[j-1];
                iy=logAdd(prev[stride+j-1]+p.ii,left+p.mi)+ey;
                jy=logAdd(prev[2*stride+j-1]+p.jj,left+p.mj)+ey;
                ix=logAdd(ix+p.ii,m+p.mi)+ex;
                jx=logAdd(jx+p.jj,m+p.mj)+ex;
                m=((i==1 && j==1)?p.sm:diag)+match;
                matrix[cell(i-1,j-1,tileCols)]=m;
            } else {
                m=ix=jx=Zero;
                if (i) {
                    const Edge e=b.edges[job.x+i-1];
                    ix=e.fI; jx=e.fJ;
                } else if (j) {
                    const Edge e=b.edges[job.y+j-1];
                    iy=e.fI; jy=e.fJ;
                }
            }
            curr[j]=m; curr[stride+j]=iy; curr[2*stride+j]=jy;
            float s=logAdd(iy+p.im,jy+p.jm);
            s=logAdd(jx+p.jm,s);
            s=logAdd(ix+p.im,s);
            curr[3*stride+j]=logAdd(m+p.mm,s);
            if (Band && i>0 && j>0 && abs(j-mid)==48) {
                float *q=b.boundary+job.boundary+10*d+(j>mid?5:0);
                q[0]=m;q[1]=ix;q[2]=iy;q[3]=jx;q[4]=jy;
            }
            if (i==nx && j==ny) {
                s=logAdd(m+p.sm,ix+p.si);
                s=logAdd(s,iy+p.si);
                s=logAdd(s,jx+p.sj);
                total=logAdd(s,jy+p.sj);
            }
        } else if (Band) {
            m=ix=jx=Zero;for (int k=0;k<4;++k) curr[k*stride+j]=Zero;
        }
        diag=nextDiag;
        float *tmp=prev;prev=curr;curr=tmp;
        __syncthreads();
    }

    // Each column retains the two vertical states in registers. Its right
    // neighbour supplies horizontal states and the next match on d+2.
    float belowI=Zero,belowJ=Zero;
    diag=Zero;
    for (int d=nx+ny;d>=2;--d) {
        const int i=d-j;
        bool hit=false;
        const float nextDiag=j<ny?prev[3*stride+j+1]:Zero;
        const int mid=Band?(d*ny+(nx+ny)/2)/(nx+ny):0;
        const bool inBand=!Band || abs(j-mid)<=48;
        const bool interior=j>0 && j<=ny && i>0 && i<=nx;
        if (interior && inBand) {
            const unsigned char a=x[i-1];
            float iy,jy;
            if (i==nx && j==ny) {
                m=p.sm; ix=iy=p.si; jx=jy=p.sj;
            } else if (i==nx) {
                const Edge e=b.edges[job.y+j-1];
                m=e.bM;iy=e.bI;jy=e.bJ;ix=jx=Zero;
            } else if (j==ny) {
                const Edge e=b.edges[job.x+i-1];
                m=e.bM;ix=e.bI;jx=e.bJ;iy=jy=Zero;
            } else {
                const float rightI=prev[stride+j+1],rightJ=prev[2*stride+j+1];
                float s=logAdd(rightI+p.mi,rightJ+p.mj);
                s=logAdd(belowJ+p.mj,s);
                s=logAdd(belowI+p.mi,s);
                m=logAdd(diag+p.mm,s);
                ix=logAdd(belowI+p.ii,diag+p.im);
                iy=logAdd(rightI+p.ii,diag+p.im);
                jx=logAdd(belowJ+p.jj,diag+p.jm);
                jy=logAdd(rightJ+p.jj,diag+p.jm);
            }
            belowI=ix+p.ins[a]; belowJ=jx+p.ins[a];
            curr[stride+j]=iy+ey; curr[2*stride+j]=jy+ey;
            curr[3*stride+j]=m+p.match[a][aa];
            if (Band && abs(j-mid)==48) {
                const float *q=b.boundary+job.boundary+10*d+(j>mid?5:0);
                const float limit=total-18.f;
                if (q[0]+m>=limit || q[1]+ix>=limit || q[2]+iy>=limit ||
                    q[3]+jx>=limit || q[4]+jy>=limit) hit=true;
            }
            const unsigned at=cell(i-1,j-1,tileCols);
            const float s=(matrix[at]+m)-total;
            float prob=0.f;
            if (s>=p.cutoff) {
                if (s>=0.f) prob=1.f;
                else {
                    const float key=-s*ExpScale;
                    const unsigned k=__float2uint_rn(key);
                    // Use exactly the host libc expf value. If the score
                    // falls between tabulated floats, repeat this pair on CPU.
                    if (float(k)!=key) atomicExch(&retry,1u);
                    else prob=b.expTable[k];
                }
            }
            matrix[at]=prob;
            if (!Trace && prob>=0.01f) ++counts[i-1];
        } else if (Band) {
            belowI=belowJ=Zero;
            for (int k=1;k<4;++k) curr[k*stride+j]=Zero;
            if (interior) matrix[cell(i-1,j-1,tileCols)]=0.f;
        }
        diag=nextDiag;
        float *tmp=prev;prev=curr;curr=tmp;
        if (Band) {
            if (__syncthreads_or(hit)) {
                if (!j) b.results[pair].bandRetry=1;
                return;
            }
        } else __syncthreads();
    }
    if (!j) {
        Result &r=b.results[pair];
        if (!RetryOnly) r.bandRetry=0;
        r.retry=retry;
        if (!Trace) {
            unsigned *offsets=b.rows+job.rows;
            unsigned n=0;
            for (int i=0;i<nx;++i) {offsets[i]=n;n+=counts[i];}
            offsets[nx]=n;
            r.start=atomicAdd(b.used,n); r.nnz=n;
        }
    }
    // Maximum expected accuracy uses the same forward order of additions
    // and the same finite diagonal, up and left candidates as the AVX2 path.
    prev[j]=0.f;
    float up=0.f; diag=0.f;
    __syncthreads();
    for (int d=2;d<=nx+ny;++d) {
        const int i=d-j;
        const float left=j?prev[j-1]:0.f;
        if (i>=1 && i<=nx && j>=1 && j<=ny) {
            const unsigned at=cell(i-1,j-1,tileCols);
            const float via=diag+matrix[at], best=fmaxf(fmaxf(up,left),via);
            if (Trace) matrix[at]=(via==best?'B':(up==best?'X':'Y'));
            up=best;
        }
        curr[j]=up;
        diag=left;
        float *tmp=prev;prev=curr;curr=tmp;
        __syncthreads();
    }
    if (j==ny) b.results[pair].score=up;
    if (Trace && j==0) {
        int row=nx,col=ny;
        unsigned n=0;
        while (row || col) {
            const char dir=!row?'Y':(!col?'X':char(matrix[cell(row-1,col-1,tileCols)]));
            b.paths[job.pathOffset+n++]=dir;
            if (dir!='Y') --row;
            if (dir!='X') --col;
        }
        b.results[pair].pathLength=n;
    }
}

__global__ void pack(DeviceBatch b)
{
    const Job job=b.jobs[blockIdx.x];
    const Result r=b.results[blockIdx.x];
    const int lane=threadIdx.x&31, tileCols=(job.ny+31)/32;
    const unsigned *offsets=b.rows+job.rows;
    const float *mat=b.matrix+job.cells;
    for (int i=threadIdx.x/32;i<job.nx;i+=blockDim.x/32) {
        unsigned out=r.start+offsets[i];
        for (int base=0;base<job.ny;base+=32) {
            const int j=base+lane;
            const float p=j<job.ny?mat[cell(i,j,tileCols)]:0.f;
            const unsigned mask=__ballot_sync(0xffffffff,p>=0.01f);
            if (p>=0.01f) b.entries[out+__popc(mask&((1u<<lane)-1))]={p,unsigned(j)};
            out+=__popc(mask);
        }
    }
}
}
void launchPosterior(DeviceBatch b,int jobs,int threads,int maxRows,bool band,bool trace)
{
    const unsigned shared=(8*threads+maxRows)*sizeof(float);
    if (trace) {
        posterior<false,false,true><<<jobs,threads,shared>>>(b);
    } else if (band) {
        posterior<true,false><<<jobs,threads,shared>>>(b);
        posterior<false,true><<<jobs,threads,shared>>>(b);
    } else posterior<false,false><<<jobs,threads,shared>>>(b);
}
void launchPack(DeviceBatch b,int jobs)
{
    pack<<<jobs,256>>>(b);
}
}

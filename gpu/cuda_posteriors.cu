#include "cuda_pair_types.h"
#include <cuda_runtime.h>

namespace gpu_pairs {
namespace {
constexpr float Zero = -2.e20f;
__device__ __forceinline__ float logAdd(float a, float b)
{
    const float hi = fmaxf(a,b), lo = fminf(a,b);
    const float d = hi-lo;
    if (lo == Zero || d >= 7.5f) return hi;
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
__global__ void inputEdges(const Model *model, const unsigned char *letters,
    const unsigned *starts, unsigned count, Edge *edges)
{
    const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count) return;
    const unsigned begin = starts[id], end = starts[id+1];
    if (begin == end) return;
    const Model &p = *model;
    float fi = p.si + p.ins[letters[begin]], fj = p.sj + p.ins[letters[begin]];
    for (unsigned i = begin; i < end; ++i) {
        if (i != begin) {
            const float e = p.ins[letters[i]];
            fi = __fadd_rn(fi, __fadd_rn(p.ii, e));
            fj = __fadd_rn(fj, __fadd_rn(p.jj, e));
        }
        edges[i].fI = fi;
        edges[i].fJ = fj;
    }
    float bm = p.sm, bi = p.si, bj = p.sj;
    for (unsigned i = end; i > begin; ) {
        --i;
        edges[i].bM = bm;
        edges[i].bI = bi;
        edges[i].bJ = bj;
        const float e = p.ins[letters[i]];
        bi = __fadd_rn(bi, e);
        bj = __fadd_rn(bj, e);
        bm = logAdd(p.mi + bi, p.mj + bj);
        bi = __fadd_rn(p.ii, bi);
        bj = __fadd_rn(p.jj, bj);
    }
}

// Adjacent columns on an anti-diagonal occupy adjacent words within each tile.
__device__ __forceinline__ unsigned cell(int i, int j, int tileCols)
{
    return ((i/Tile*tileCols+j/Tile)*Tile+((i+j)&31))*Tile+(j&31);
}

__device__ void tracePairPath(DeviceBatch b, unsigned pair)
{
    const Job job = b.jobs[pair];
    const float *matrix = b.matrix + job.cells;
    const unsigned tileCols = (job.ny + 31) / 32;
    char *path = b.paths + job.pathOffset;
    int row = job.nx, col = job.ny;
    unsigned length = 0;
    while (row || col) {
        const char dir = !row ? 'Y' : !col ? 'X' : char(matrix[cell(row-1,col-1,tileCols)]);
        path[length++] = dir;
        if (dir != 'Y') --row;
        if (dir != 'X') --col;
    }
    b.results[pair].pathLength = length;
}

// expf8 in hmmbatchavx2.h. Every intermediate here corresponds to one AVX2
// multiply, nearest-even round or FMA, including the sign-bit coefficient blend.
__device__ __forceinline__ float batchExp(float x)
{
    const float k = rintf(__fmul_rn(x, 1.4426950408889634f));
    float r = __fmaf_rn(-k, 0.693145751953125f, x);
    r = __fmaf_rn(-k, 1.4286068203094172e-6f, r);
    const bool neg = (__float_as_uint(r) >> 31) != 0;
    float p = neg ? 0.007221378053f : 0.009639452321f;
    p = __fmaf_rn(p, r, neg ? 0.04133805947f : 0.04126037704f);
    p = __fmaf_rn(p, r, neg ? 0.1666264629f : 0.1667175303f);
    p = __fmaf_rn(p, r, neg ? 0.4999982675f : 0.4999977852f);
    p = __fmaf_rn(p, r, 1.f);
    p = __fmaf_rn(p, r, 1.f);
    return __fmul_rn(p, __uint_as_float(unsigned(int(k) + 127) << 23));
}

__device__ void publishSpan(Result &r, unsigned xl, unsigned xh, unsigned yl, unsigned yh)
{
    for (int delta = 16; delta; delta /= 2) {
        xl = min(xl, __shfl_down_sync(0xffffffffu, xl, delta));
        xh = max(xh, __shfl_down_sync(0xffffffffu, xh, delta));
        yl = min(yl, __shfl_down_sync(0xffffffffu, yl, delta));
        yh = max(yh, __shfl_down_sync(0xffffffffu, yh, delta));
    }
    if ((threadIdx.x & 31) == 0 && xl != ~0u) {
        atomicMin(&r.xLo, xl);
        atomicMax(&r.xHi, xh);
        atomicMin(&r.yLo, yl);
        atomicMax(&r.yHi, yh);
    }
}

__global__ void posteriorSpans(DeviceBatch b)
{
    const Job job = b.jobs[blockIdx.x];
    Result &r = b.results[blockIdx.x];
    if (threadIdx.x == 0) {
        r.xLo = r.yLo = ~0u;
        r.xHi = r.yHi = 0;
    }
    __syncthreads();
    unsigned xl = ~0u, yl = ~0u, xh = 0, yh = 0;
    for (int i = 0; i < job.nx; ++i) {
        for (int j = threadIdx.x; j < job.ny; j += blockDim.x) {
            if (b.matrix[job.cells + cell(i,j,(job.ny+31)/32)] >= 0.25f) {
                xl = min(xl, unsigned(i)); xh = max(xh, unsigned(i));
                yl = min(yl, unsigned(j)); yh = max(yh, unsigned(j));
            }
        }
    }
    publishSpan(r, xl, xh, yl, yh);
}

// Each thread owns one live column. The leading X axis is implicit, so all
// 1024 columns of an eligible AVX2 packet fit in a single block.
template<bool Span>
__global__ void batchScores(DeviceBatch b)
{
    const int t = threadIdx.x, j = t+1, pitch = blockDim.x;
    const Job job = b.jobs[blockIdx.x];
    const int nx = job.nx, ny = job.ny, tileCols = (ny+31)/32;
    const Model &p = *b.model;
    const unsigned char *x = b.sequences + job.x, *y = b.sequences + job.y;
    const unsigned char aa = j <= ny ? y[t] : 0;
    const float ey = p.ins[aa];
    float *tape = b.matrix + job.cells;
    Result &result = b.results[blockIdx.x];
    extern __shared__ float smem[];
    float *prev = smem, *cur = smem + 4*pitch;
    __shared__ float total;
    float m = Zero, ix = Zero, jx = Zero, diag = Zero;
    for (int k = 0; k < 4; ++k) prev[k*pitch+t] = Zero;
    __syncthreads();
    for (int d = 1; d <= nx+ny; ++d) {
        const int i = d-j;
        const float nextDiag = t ? prev[3*pitch+t-1] : Zero;
        float iy = Zero, jy = Zero;
        if (j <= ny && i >= 0 && i <= nx) {
            if (i == 0) {
                const Edge &axis = b.edges[job.y+t];
                iy = axis.fI;
                jy = axis.fJ;
            } else {
                const unsigned char a = x[i-1];
                const float ex = p.ins[a];
                const float left = t ? prev[t-1] : Zero;
                iy = logAdd((t ? prev[pitch+t-1] : Zero)+p.ii, left+p.mi)+ey;
                jy = logAdd((t ? prev[2*pitch+t-1] : Zero)+p.jj, left+p.mj)+ey;
                ix = logAdd(ix+p.ii, m+p.mi)+ex;
                jx = logAdd(jx+p.jj, m+p.mj)+ex;
                if (!t) {
                    if (i == 1) diag = p.sm;
                    else {
                        const Edge &axis = b.edges[job.x+i-2];
                        diag = logAdd(axis.fI+p.im, axis.fJ+p.jm);
                    }
                }
                m = diag+p.match[a][aa];
                tape[cell(i-1,t,tileCols)] = m;
            }
            if (i == nx && j == ny) {
                float v = logAdd(m+p.sm, ix+p.si);
                v = logAdd(v, iy+p.si);
                v = logAdd(v, jx+p.sj);
                total = logAdd(v, jy+p.sj);
            }
        }
        cur[t] = m; cur[pitch+t] = iy; cur[2*pitch+t] = jy;
        float v = logAdd(iy+p.im, jy+p.jm);
        v = logAdd(jx+p.jm,v);
        v = logAdd(ix+p.im,v);
        cur[3*pitch+t] = logAdd(m+p.mm,v);
        diag = nextDiag;
        float *swap = prev; prev = cur; cur = swap;
        __syncthreads();
    }

    for (int k = 0; k < 4; ++k) prev[k*pitch+t] = k == 0 ? 0.f : Zero;
    if (!t) {
        result.retry = result.bandRetry = 0;
        result.xLo = result.yLo = ~0u;
        result.xHi = result.yHi = 0;
    }
    float downI = Zero, downJ = Zero, downBest = 0.f, diagBest = 0.f;
    diag = Zero;
    unsigned xLo = ~0u, xHi = 0;
    __syncthreads();
    for (int d = nx+ny; d >= 2; --d) {
        const int i = d-j;
        const float nextDiag = j < ny ? prev[3*pitch+t+1] : Zero;
        const float rightBest = j < ny ? prev[t+1] : 0.f;
        float iy = Zero, jy = Zero;
        m = ix = jx = Zero;
        if (i >= 1 && i <= nx && j <= ny) {
            if (i == nx && j == ny) {
                m = p.sm; ix = iy = p.si; jx = jy = p.sj;
            } else {
                const float rightI = j < ny ? prev[pitch+t+1] : Zero;
                const float rightJ = j < ny ? prev[2*pitch+t+1] : Zero;
                float v = logAdd(rightI+p.mi, rightJ+p.mj);
                v = logAdd(downJ+p.mj,v);
                v = logAdd(downI+p.mi,v);
                m = logAdd(diag+p.mm,v);
                ix = logAdd(downI+p.ii,diag+p.im);
                iy = logAdd(rightI+p.ii,diag+p.im);
                jx = logAdd(downJ+p.jj,diag+p.jm);
                jy = logAdd(rightJ+p.jj,diag+p.jm);
            }
            const float score = __fsub_rn(__fadd_rn(tape[cell(i-1,t,tileCols)], m), total);
            const float post = score >= p.cutoff ? batchExp(fminf(0.f,score)) : 0.f;
            downBest = fmaxf(__fadd_rn(diagBest,post), fmaxf(downBest,rightBest));
            if (Span && post >= 0.25f) {
                xLo = unsigned(i-1);
                xHi = max(xHi,unsigned(i-1));
            }
            const unsigned char a = x[i-1];
            downI = ix+p.ins[a]; downJ = jx+p.ins[a];
            cur[pitch+t] = iy+ey; cur[2*pitch+t] = jy+ey;
            cur[3*pitch+t] = m+p.match[a][aa];
        } else {
            downI = downJ = Zero;
            cur[pitch+t] = cur[2*pitch+t] = cur[3*pitch+t] = Zero;
        }
        cur[t] = downBest;
        diag = nextDiag; diagBest = rightBest;
        float *swap = prev; prev = cur; cur = swap;
        __syncthreads();
    }
    if (!t) result.score = downBest;
    if (Span) publishSpan(result, xLo, xHi, xLo == ~0u ? ~0u : unsigned(t), xLo == ~0u ? 0 : unsigned(t));
}

// For L = nx+ny and mid = floor((d*ny + L/2)/L), the interval containing
// (j+49)*L - 1 - L/2 - d*ny has index j-mid+48 in units of L.  Intervals
// 0 and 96 are the two guards. This also preserves the CPU's half-up ties.
struct ShortBand {
    int length, origin;
    __device__ bool contains(unsigned offset) const { return offset < 97u*length; }
    __device__ bool right(unsigned offset) const { return offset >= 96u*length; }
    __device__ bool edge(unsigned offset) const { return offset < unsigned(length) || right(offset); }
};

template<bool GuardedBatch, bool RetryOnly, bool Trace, bool Sparse>
__global__ void posterior(DeviceBatch b)
{
    const int pair=blockIdx.x, j=threadIdx.x, stride=blockDim.x;
    if (RetryOnly && !b.results[pair].bandRetry) return;
    const Job job=b.jobs[pair];
    const int nx=job.nx, ny=job.ny, tileCols=(ny+31)/32;
    const bool band=GuardedBatch && job.radius;
    const ShortBand window{nx+ny,(j+49)*(nx+ny)-1-(nx+ny)/2};
    // Through diagonal prefix both axes are inside the strip. No interior
    // guard can fire there, so a failed backward pass never touches its tape.
    const int prefix=(band || RetryOnly) ? 48*(nx+ny)/max(nx,ny) : 0;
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
    if (Sparse && !Trace) for (int row=j;row<nx;row+=stride) counts[row]=0;
    float m=Zero, ix=Zero, jx=Zero, diag=Zero;
    if (RetryOnly && j<=prefix) {
        const float *saved=b.boundary+job.boundary+7*j;
        prev[j]=m=saved[0]; ix=saved[1]; jx=saved[2];
        prev[stride+j]=saved[3]; prev[2*stride+j]=saved[4];
        prev[3*stride+j]=saved[5]; diag=saved[6];
    } else {
        for (int k=0;k<4;++k) prev[k*stride+j]=Zero;
    }
    __syncthreads();
    for (int d=RetryOnly ? prefix+1 : 0;d<=nx+ny;++d) {
        const int i=d-j;
        const float nextDiag=j>0?prev[3*stride+j-1]:Zero;
        const unsigned offset=unsigned(window.origin-d*ny);
        const bool inBand=!band || window.contains(offset);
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
            if (band && d==prefix) {
                // Unused boundary slots [0,10*(prefix+1)) hold the exact
                // recurrence state for the next full-width diagonal.
                float *saved=b.boundary+job.boundary+7*j;
                saved[0]=m; saved[1]=ix; saved[2]=jx;
                saved[3]=iy; saved[4]=jy; saved[5]=curr[3*stride+j]; saved[6]=nextDiag;
            }
            if (band && i>0 && j>0 && window.edge(offset)) {
                float *q=b.boundary+job.boundary+10*d+(window.right(offset)?5:0);
                q[0]=m;q[1]=ix;q[2]=iy;q[3]=jx;q[4]=jy;
            }
            if (i==nx && j==ny) {
                s=logAdd(m+p.sm,ix+p.si);
                s=logAdd(s,iy+p.si);
                s=logAdd(s,jx+p.sj);
                total=logAdd(s,jy+p.sj);
            }
        } else if (band) {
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
        const unsigned offset=unsigned(window.origin-d*ny);
        const bool inBand=!band || window.contains(offset);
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
            if (band && window.edge(offset)) {
                const float *q=b.boundary+job.boundary+10*d+(window.right(offset)?5:0);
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
            if (Sparse && !Trace && prob>=0.01f) ++counts[i-1];
        } else if (band) {
            belowI=belowJ=Zero;
            for (int k=1;k<4;++k) curr[k*stride+j]=Zero;
            if (interior) matrix[cell(i-1,j-1,tileCols)]=0.f;
        }
        diag=nextDiag;
        float *tmp=prev;prev=curr;curr=tmp;
        if (band) {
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
        if (Sparse && !Trace) {
            unsigned *offsets=b.rows+job.rows;
            unsigned n=0;
            for (int i=0;i<nx;++i) {offsets[i]=n;n+=counts[i];}
            offsets[nx]=n;
            r.start=atomicAdd(b.used,n); r.nnz=n;
        } else if (!Trace) {
            r.start=0; r.nnz=0;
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
    if (Trace && j==0 && b.paths) tracePairPath(b, pair);
}

struct BandCell {
    float m, ix, iy, jx, jy;
};

// Keep only the live strip and its two halo columns on each anti-diagonal.
// The 512-radius retry uses per-pair global scratch; the usual attempts fit in shared memory.
template<bool Sparse>
__global__ void compactPosterior(DeviceBatch b, int radius, unsigned previousRadius)
{
    const Job job = b.jobs[blockIdx.x];
    Result &r = b.results[blockIdx.x];
    if (previousRadius && r.bandRetry != previousRadius) return;
    const int nx = job.nx, ny = job.ny, length = nx+ny;
    const int pitch = 2*radius+3, tilesY = (ny+31)/32;
    const Model &p = *b.model;
    const auto x = b.sequences+job.x, y = b.sequences+job.y;
    float *matrix = b.matrix+job.cells;
    unsigned *counts = reinterpret_cast<unsigned *>(b.boundary+job.boundary+8*(ny+1));
    BandCell *edges = reinterpret_cast<BandCell *>(counts+nx);
    extern __shared__ float strip[];
    BandCell *old = radius <= 256 ? reinterpret_cast<BandCell *>(strip) : edges+2*(length+1);
    BandCell *prev = old+pitch, *cur = prev+pitch;
    const BandCell empty{Zero,Zero,Zero,Zero,Zero};
    __shared__ float total;
    __shared__ unsigned retry;
    if (!threadIdx.x) retry = 0;
    if (Sparse) for (int i=threadIdx.x; i<nx; i+=blockDim.x) counts[i]=0;

    int mid1=0, mid2=0;
    for (int d=0; d<=length; ++d) {
        const int mid=(d*ny+length/2)/length;
        for (int k=threadIdx.x; k<pitch; k+=blockDim.x) {
            const int j=mid-radius-1+k, i=d-j;
            BandCell v=empty;
            if (k>0 && k+1<pitch && i>=0 && i<=nx && j>=0 && j<=ny) {
                if (!i || !j) {
                    if (i) { const Edge e=b.edges[job.x+i-1]; v.ix=e.fI; v.jx=e.fJ; }
                    if (j) { const Edge e=b.edges[job.y+j-1]; v.iy=e.fI; v.jy=e.fJ; }
                } else {
                    const auto a=x[i-1], c=y[j-1];
                    const auto u=prev[k+mid-mid1], l=prev[k+mid-mid1-1];
                    const auto diag=old[k+mid-mid2-1];
                    float sum=logAdd(diag.iy+p.im,diag.jy+p.jm);
                    sum=logAdd(diag.jx+p.jm,sum);
                    sum=logAdd(diag.ix+p.im,sum);
                    v.m=((i==1 && j==1) ? p.sm : logAdd(diag.m+p.mm,sum))+p.match[a][c];
                    v.ix=logAdd(u.ix+p.ii,u.m+p.mi)+p.ins[a];
                    v.jx=logAdd(u.jx+p.jj,u.m+p.mj)+p.ins[a];
                    v.iy=logAdd(l.iy+p.ii,l.m+p.mi)+p.ins[c];
                    v.jy=logAdd(l.jy+p.jj,l.m+p.mj)+p.ins[c];
                    matrix[cell(i-1,j-1,tilesY)]=v.m;
                    if (k==1 || k==pitch-2) edges[2*d+(k!=1)]=v;
                    if (d==length) {
                        float t=logAdd(v.m+p.sm,v.ix+p.si);
                        t=logAdd(t,v.iy+p.si);
                        t=logAdd(t,v.jx+p.sj);
                        total=logAdd(t,v.jy+p.sj);
                    }
                }
            }
            cur[k]=v;
        }
        auto tmp=old; old=prev; prev=cur; cur=tmp;
        mid2=mid1; mid1=mid;
        __syncthreads();
    }

    mid1=mid2=ny;
    for (int d=length; d>=2; --d) {
        const int mid=(d*ny+length/2)/length;
        bool hit=false;
        for (int k=threadIdx.x; k<pitch; k+=blockDim.x) {
            const int j=mid-radius-1+k, i=d-j;
            BandCell v=empty;
            if (k>0 && k+1<pitch && i>0 && i<=nx && j>0 && j<=ny) {
                if (d==length) {
                    v={p.sm,p.si,p.si,p.sj,p.sj};
                } else if (i==nx) {
                    const Edge e=b.edges[job.y+j-1];
                    v.m=e.bM; v.iy=e.bI; v.jy=e.bJ;
                } else if (j==ny) {
                    const Edge e=b.edges[job.x+i-1];
                    v.m=e.bM; v.ix=e.bI; v.jx=e.bJ;
                } else {
                    const auto down=prev[k+mid-mid1], right=prev[k+mid-mid1+1];
                    const float diag=old[k+mid-mid2+1].m;
                    float sum=logAdd(right.iy+p.mi,right.jy+p.mj);
                    sum=logAdd(down.jx+p.mj,sum);
                    sum=logAdd(down.ix+p.mi,sum);
                    v.m=logAdd(diag+p.mm,sum);
                    v.ix=logAdd(down.ix+p.ii,diag+p.im);
                    v.jx=logAdd(down.jx+p.jj,diag+p.jm);
                    v.iy=logAdd(right.iy+p.ii,diag+p.im);
                    v.jy=logAdd(right.jy+p.jj,diag+p.jm);
                }
                if (k==1 || k==pitch-2) {
                    const auto e=edges[2*d+(k!=1)];
                    const float limit=total-18.f;
                    hit |= e.m+v.m>=limit || e.ix+v.ix>=limit || e.iy+v.iy>=limit ||
                        e.jx+v.jx>=limit || e.jy+v.jy>=limit;
                }
                const unsigned at=cell(i-1,j-1,tilesY);
                const float score=__fsub_rn(__fadd_rn(matrix[at],v.m),total);
                float prob=0;
                if (score>=p.cutoff) {
                    if (score>=0) prob=1;
                    else {
                        const float key=-score*ExpScale;
                        const unsigned ix=__float2uint_rn(key);
                        if (float(ix)==key) prob=b.expTable[ix];
                        else atomicExch(&retry,1u);
                    }
                }
                matrix[at]=prob;
                if (Sparse && prob>=0.01f) atomicAdd(counts+i-1,1u);
                const auto a=x[i-1], c=y[j-1];
                v.m+=p.match[a][c]; v.ix+=p.ins[a]; v.jx+=p.ins[a];
                v.iy+=p.ins[c]; v.jy+=p.ins[c];
            }
            cur[k]=v;
        }
        auto tmp=old; old=prev; prev=cur; cur=tmp;
        mid2=mid1; mid1=mid;
        if (__syncthreads_or(hit)) {
            if (!threadIdx.x) r.bandRetry=unsigned(radius);
            return;
        }
    }
    if (!threadIdx.x) {
        r.bandRetry=previousRadius;
        r.retry=retry;
        r.start=r.nnz=0;
        if (Sparse) {
            unsigned *offsets=b.rows+job.rows;
            unsigned n=0;
            for (int i=0; i<nx; ++i) { offsets[i]=n; n+=counts[i]; }
            offsets[nx]=n;
            r.nnz=n; r.start=atomicAdd(b.used,n);
        }
    }
}

// Full rectangular MEA and dense Pair-HMM fallback for rolling pairs.
template<int RollThreads, int Slots, bool OnlyMea, bool RetryOnly, bool Trace, bool Sparse>
__global__ __launch_bounds__(RollThreads, (RollThreads <= 256) ? 2 : 1)
void rollingPosterior(DeviceBatch b, unsigned previousRadius)
{
    const int pair = blockIdx.x;
    const int tid = threadIdx.x;
    if (OnlyMea ? b.results[pair].bandRetry == previousRadius :
        (RetryOnly && b.results[pair].bandRetry != previousRadius))
        return;

    const Job job = b.jobs[pair];
    const int nx = job.nx, ny = job.ny;
    const int width = ny + 1;
    const int tileCols = (ny + 31) / 32;
    const Model &p = *b.model;
    const unsigned char *x = b.sequences + job.x;
    const unsigned char *y = b.sequences + job.y;
    float *matrix = b.matrix + job.cells;

    float *scratch = b.boundary + job.boundary;
    float *prev = scratch;
    float *curr = scratch + 4 * width;
    unsigned *counts = reinterpret_cast<unsigned *>(scratch + 8 * width);


    __shared__ float total;
    __shared__ unsigned retry;
    float regM[Slots];
    float regIX[Slots];
    float regJX[Slots];
    float regDiag[Slots];
    if (!OnlyMea) {
        if (tid == 0)
            retry = 0u;
        if (Sparse && !Trace) {
            for (int row = tid; row < nx; row += RollThreads)
                counts[row] = 0u;
        }
        for (int col = tid; col < width; col += RollThreads) {
            prev[col] = Zero;
            prev[width + col] = Zero;
            prev[2 * width + col] = Zero;
            prev[3 * width + col] = Zero;
        }

#pragma unroll
        for (int s = 0; s < Slots; ++s) {
            regM[s] = Zero;
            regIX[s] = Zero;
            regJX[s] = Zero;
            regDiag[s] = Zero;
        }
        __syncthreads();

        for (int d = 0; d <= nx + ny; ++d) {
#pragma unroll
            for (int s = 0; s < Slots; ++s) {
                const int j = tid + s * RollThreads;
                if (j <= ny) {
                    const int i = d - j;
                    const float nextDiag = j > 0 ? prev[3 * width + j - 1] : Zero;
                    if (i >= 0 && i <= nx) {
                        float m = regM[s], ix = regIX[s], jx = regJX[s];
                        float iy = Zero, jy = Zero;
                        if (i && j) {
                            const unsigned char a = x[i - 1];
                            const unsigned char aa = y[j - 1];
                            const float ex = p.ins[a], ey = p.ins[aa], match = p.match[a][aa];
                            const float left = prev[j - 1];
                            iy = __fadd_rn(logAdd(__fadd_rn(prev[width + j - 1], p.ii), __fadd_rn(left, p.mi)), ey);
                            jy = __fadd_rn(logAdd(__fadd_rn(prev[2 * width + j - 1], p.jj), __fadd_rn(left, p.mj)), ey);
                            ix = __fadd_rn(logAdd(__fadd_rn(ix, p.ii), __fadd_rn(m, p.mi)), ex);
                            jx = __fadd_rn(logAdd(__fadd_rn(jx, p.jj), __fadd_rn(m, p.mj)), ex);
                            m = __fadd_rn((i == 1 && j == 1) ? p.sm : regDiag[s], match);
                            matrix[cell(i - 1, j - 1, tileCols)] = m;
                        } else {
                            m = ix = jx = Zero;
                            if (i) {
                                const Edge e = b.edges[job.x + i - 1];
                                ix = e.fI; jx = e.fJ;
                            } else if (j) {
                                const Edge e = b.edges[job.y + j - 1];
                                iy = e.fI; jy = e.fJ;
                            }
                        }
                        regM[s] = m; regIX[s] = ix; regJX[s] = jx;
                        curr[j] = m;
                        curr[width + j] = iy;
                        curr[2 * width + j] = jy;
                        float sum = logAdd(__fadd_rn(iy, p.im), __fadd_rn(jy, p.jm));
                        sum = logAdd(__fadd_rn(jx, p.jm), sum);
                        sum = logAdd(__fadd_rn(ix, p.im), sum);
                        curr[3 * width + j] = logAdd(__fadd_rn(m, p.mm), sum);
                        if (i == nx && j == ny) {
                            float t = logAdd(__fadd_rn(m, p.sm), __fadd_rn(ix, p.si));
                            t = logAdd(t, __fadd_rn(iy, p.si));
                            t = logAdd(t, __fadd_rn(jx, p.sj));
                            total = logAdd(t, __fadd_rn(jy, p.sj));
                        }
                    }
                    regDiag[s] = nextDiag;
                }
            }
            float *tmp = prev; prev = curr; curr = tmp;
            __syncthreads();
        }

#pragma unroll
        for (int s = 0; s < Slots; ++s) {
            regIX[s] = Zero;
            regJX[s] = Zero;
            regDiag[s] = Zero;
        }

        for (int d = nx + ny; d >= 2; --d) {
#pragma unroll
            for (int s = 0; s < Slots; ++s) {
                const int j = tid + s * RollThreads;
                if (j <= ny) {
                    const int i = d - j;
                    const float nextDiag = j < ny ? prev[3 * width + j + 1] : Zero;
                    const bool interior = j > 0 && j <= ny && i > 0 && i <= nx;
                    if (interior) {
                        const unsigned char a = x[i - 1];
                        const unsigned char aa = y[j - 1];
                        const float ex = p.ins[a], ey = p.ins[aa];
                        float m, ix, iy, jx, jy;
                        const float belowI = regIX[s], belowJ = regJX[s], diag = regDiag[s];
                        if (i == nx && j == ny) {
                            m = p.sm; ix = iy = p.si; jx = jy = p.sj;
                        } else if (i == nx) {
                            const Edge e = b.edges[job.y + j - 1];
                            m = e.bM; iy = e.bI; jy = e.bJ; ix = jx = Zero;
                        } else if (j == ny) {
                            const Edge e = b.edges[job.x + i - 1];
                            m = e.bM; ix = e.bI; jx = e.bJ; iy = jy = Zero;
                        } else {
                            const float rightI = prev[width + j + 1], rightJ = prev[2 * width + j + 1];
                            float sum = logAdd(__fadd_rn(rightI, p.mi), __fadd_rn(rightJ, p.mj));
                            sum = logAdd(__fadd_rn(belowJ, p.mj), sum);
                            sum = logAdd(__fadd_rn(belowI, p.mi), sum);
                            m = logAdd(__fadd_rn(diag, p.mm), sum);
                            ix = logAdd(__fadd_rn(belowI, p.ii), __fadd_rn(diag, p.im));
                            iy = logAdd(__fadd_rn(rightI, p.ii), __fadd_rn(diag, p.im));
                            jx = logAdd(__fadd_rn(belowJ, p.jj), __fadd_rn(diag, p.jm));
                            jy = logAdd(__fadd_rn(rightJ, p.jj), __fadd_rn(diag, p.jm));
                        }
                        regIX[s] = __fadd_rn(ix, ex);
                        regJX[s] = __fadd_rn(jx, ex);
                        curr[width + j] = __fadd_rn(iy, ey);
                        curr[2 * width + j] = __fadd_rn(jy, ey);
                        curr[3 * width + j] = __fadd_rn(m, p.match[a][aa]);
                        const unsigned at = cell(i - 1, j - 1, tileCols);
                        const float sc = __fsub_rn(__fadd_rn(matrix[at], m), total);
                        float prob = 0.f;
                        if (sc >= p.cutoff) {
                            if (sc >= 0.f) prob = 1.f;
                            else {
                                const float key = -sc * ExpScale;
                                const unsigned k = __float2uint_rn(key);
                                if (float(k) != key) atomicExch(&retry, 1u);
                                else prob = b.expTable[k];
                            }
                        }
                        matrix[at] = prob;
                        if (Sparse && !Trace && prob >= 0.01f)
                            atomicAdd(&counts[i - 1], 1u);
                    }
                    regDiag[s] = nextDiag;
                }
            }
            float *tmp = prev; prev = curr; curr = tmp;
            __syncthreads();
        }

        if (!tid) {
            Result &r = b.results[pair];
            if (!RetryOnly) r.bandRetry = 0;
            r.retry = retry;
            if (Sparse && !Trace) {
                unsigned *offsets = b.rows + job.rows;
                unsigned n = 0;
                for (int i = 0; i < nx; ++i) {
                    offsets[i] = n;
                    n += counts[i];
                }
                offsets[nx] = n;
                r.start = atomicAdd(b.used, n);
                r.nnz = n;
            } else if (!Trace) {
                r.start = 0;
                r.nnz = 0;
            }
        }

    }

    for (int col = tid; col < width; col += RollThreads)
        prev[col] = 0.f;
#pragma unroll
    for (int s = 0; s < Slots; ++s) {
        regM[s] = 0.f;
        regDiag[s] = 0.f;
    }
    __syncthreads();

    for (int d = 2; d <= nx + ny; ++d) {
#pragma unroll
        for (int s = 0; s < Slots; ++s) {
            const int j = tid + s * RollThreads;
            if (j <= ny) {
                const int i = d - j;
                const float left = j ? prev[j - 1] : 0.f;
                float up = regM[s];
                if (i >= 1 && i <= nx && j >= 1 && j <= ny) {
                    const unsigned at = cell(i - 1, j - 1, tileCols);
                    const float via = __fadd_rn(regDiag[s], matrix[at]);
                    const float best = fmaxf(fmaxf(up, left), via);
                    if (Trace)
                        matrix[at] = (via == best ? 'B' : (up == best ? 'X' : 'Y'));
                    up = best;
                }
                regM[s] = up;
                curr[j] = up;
                regDiag[s] = left;
            }
        }
        float *tmp = prev; prev = curr; curr = tmp;
        __syncthreads();
    }

#pragma unroll
    for (int s = 0; s < Slots; ++s) {
        const int j = tid + s * RollThreads;
        if (j == ny)
            b.results[pair].score = regM[s];
    }
    if (Trace && tid == 0 && b.paths) tracePairPath(b, pair);
}

template<int Threads, int Slots, bool Trace, bool Sparse>
void launchRollingPasses(DeviceBatch b, int jobs, unsigned radius)
{
    if (!radius) {
        rollingPosterior<Threads,Slots,false,false,Trace,Sparse><<<jobs,Threads>>>(b, 0);
        return;
    }
    const unsigned last = radius >= 96 ? (radius == 96 ? 256 : 512) : radius;
    const unsigned smem = 3*(2*radius+3)*sizeof(BandCell);
    compactPosterior<Sparse><<<jobs,256,smem>>>(b, radius, 0);
    if (last != radius) {
        const unsigned wideSmem = last <= 256 ? 3*(2*last+3)*sizeof(BandCell) : 0;
        compactPosterior<Sparse><<<jobs,256,wideSmem>>>(b, last, radius);
    }
    rollingPosterior<Threads,Slots,true,false,Trace,Sparse><<<jobs,Threads>>>(b, last);
    rollingPosterior<Threads,Slots,false,true,Trace,Sparse><<<jobs,Threads>>>(b, last);
}

template<int Threads, int Slots>
void dispatchRollingMode(DeviceBatch b, int jobs, unsigned radius, bool trace, bool sparse)
{
    if (trace) launchRollingPasses<Threads, Slots, true, false>(b, jobs, radius);
    else if (sparse) launchRollingPasses<Threads, Slots, false, true>(b, jobs, radius);
    else launchRollingPasses<Threads, Slots, false, false>(b, jobs, radius);
}

// A long serial traceback would leave the other threads of its HMM CTA idle.
__global__ void traceBatchPaths(DeviceBatch b, unsigned count)
{
    const unsigned pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair >= count) return;
    tracePairPath(b, pair);
}

__global__ void packPaths(DeviceBatch b, const unsigned *offsets, char *packed)
{
    const unsigned k = blockIdx.x, offset = offsets[k];
    if (offset == ~0u) return;
    const char *src = b.paths + b.jobs[k].pathOffset;
    for (unsigned j = threadIdx.x; j < b.results[k].pathLength; j += blockDim.x)
        packed[offset+j] = src[j];
}

__global__ void pack(DeviceBatch b, unsigned capacity)
{
    const Job job=b.jobs[blockIdx.x];
    const Result r=b.results[blockIdx.x];
    if (!r.nnz || r.start > capacity || r.nnz > capacity-r.start) return;
    const int lane=threadIdx.x&31, tileCols=(job.ny+31)/32;
    const unsigned *offsets=b.rows+job.rows;
    const float *mat=b.matrix+job.cells;
    for (int i=threadIdx.x/32;i<job.nx;i+=blockDim.x/32) {
        unsigned out=r.start+offsets[i];
        const unsigned end=r.start+offsets[i+1];
        for (int base=0;out<end && base<job.ny;base+=32) {
            const int j=base+lane;
            const float p=j<job.ny?mat[cell(i,j,tileCols)]:0.f;
            const unsigned mask=__ballot_sync(0xffffffff,p>=0.01f);
            if (p>=0.01f) b.entries[out+__popc(mask&((1u<<lane)-1))]={p,unsigned(j)};
            out+=__popc(mask);
        }
    }
}

template<bool Trace, bool Sparse>
void launchShortPasses(DeviceBatch b, int jobs, int threads, int maxRows, int guarded)
{
    const unsigned shared=(8*threads+(Sparse ? maxRows : 0))*sizeof(float);
    if (!guarded) {
        posterior<false,false,Trace,Sparse><<<jobs,threads,shared>>>(b);
        return;
    }
    // The radius sort places guarded jobs last. Only this suffix needs a
    // retry launch, and all offsets into tape, CSR and path storage are absolute.
    posterior<true,false,Trace,Sparse><<<jobs,threads,shared>>>(b);
    b.jobs+=jobs-guarded;
    b.results+=jobs-guarded;
    posterior<false,true,Trace,Sparse><<<guarded,threads,shared>>>(b);
}
}

void launchPosterior(DeviceBatch b,int jobs,int threads,int maxRows,int guarded,bool trace,bool sparse)
{
    if (trace) launchShortPasses<true,false>(b,jobs,threads,maxRows,guarded);
    else if (sparse) launchShortPasses<false,true>(b,jobs,threads,maxRows,guarded);
    else launchShortPasses<false,false>(b,jobs,threads,maxRows,guarded);
}
void launchRollingPosterior(DeviceBatch b,int jobs,int maxY,unsigned radius,bool trace,bool sparse)
{
    if (!jobs) return;
    if (maxY < 256)
        dispatchRollingMode<256, 1>(b, jobs, radius, trace, sparse);
    else if (maxY < 512)
        dispatchRollingMode<512, 1>(b, jobs, radius, trace, sparse);
    else if (maxY < 1024)
        dispatchRollingMode<512, 2>(b, jobs, radius, trace, sparse);
    else if (maxY < 2048)
        dispatchRollingMode<512, 4>(b, jobs, radius, trace, sparse);
    else if (maxY < 4096)
        dispatchRollingMode<512, 8>(b, jobs, radius, trace, sparse);
    else if (maxY < 8192)
        dispatchRollingMode<1024, 8>(b, jobs, radius, trace, sparse);
    else
        dispatchRollingMode<512, 33>(b, jobs, radius, trace, sparse);
}
void launchBatchScores(DeviceBatch b, int jobs, int maxY, bool spans)
{
    const int threads = 32*((maxY+31)/32);
    const unsigned shared = 8*threads*sizeof(float);
    if (spans) batchScores<true><<<jobs,threads,shared>>>(b);
    else batchScores<false><<<jobs,threads,shared>>>(b);
}

void launchSpans(DeviceBatch b, int jobs)
{
    posteriorSpans<<<jobs,128>>>(b);
}

void launchInputEdges(const Model *model, const unsigned char *letters,
    const unsigned *starts, unsigned count, Edge *edges)
{
    inputEdges<<<(count + 127) / 128, 128>>>(model, letters, starts, count, edges);
}

void launchTraceBatchPaths(DeviceBatch b, unsigned jobs)
{
    traceBatchPaths<<<(jobs + 31) / 32, 32>>>(b, jobs);
}

void launchPackPaths(DeviceBatch b, unsigned count, const unsigned *offsets, char *packed)
{
    packPaths<<<count,128>>>(b, offsets, packed);
}

void launchPack(DeviceBatch b,int jobs,unsigned capacity)
{
    pack<<<jobs,256>>>(b,capacity);
}
}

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
// Adjacent columns on an anti-diagonal occupy adjacent words within each tile.
__device__ __forceinline__ unsigned cell(int i, int j, int tileCols)
{
    return ((i/Tile*tileCols+j/Tile)*Tile+((i+j)&31))*Tile+(j&31);
}
template<bool Band, bool RetryOnly, bool Trace=false, bool Sparse=true>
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
    if (Sparse && !Trace) for (int row=j;row<nx;row+=stride) counts[row]=0;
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
            if (Sparse && !Trace && prob>=0.01f) ++counts[i-1];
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

// Tiled multi-column anti-diagonal pair-HMM + MEA DP kernel covering:
//  1) Long sequences up to nx <= 8192, ny <= 8191
//  2) ny == 1024 medium pairs (32 <= nx <= 1024, optionally banded)
//  3) Narrow rectangles (longer > 256 && shorter < 32)
// Compile-time `Slots` and `#pragma unroll` keep all per-column HMM states in
// hardware registers with zero local-memory spilling.
template<int RollThreads, int Slots, bool Band, bool RetryOnly, bool Trace, bool Sparse>
__global__ __launch_bounds__(RollThreads, (RollThreads <= 256) ? 2 : 1)
void rollingPosterior(DeviceBatch b)
{
    const int pair = blockIdx.x;
    const int tid = threadIdx.x;
    if (RetryOnly && !b.results[pair].bandRetry)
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
    float *bandBuf = scratch + 8 * width + nx;

    __shared__ float total;
    __shared__ unsigned retry;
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

    float regM[Slots];
    float regIX[Slots];
    float regJX[Slots];
    float regDiag[Slots];
#pragma unroll
    for (int s = 0; s < Slots; ++s) {
        regM[s] = Zero;
        regIX[s] = Zero;
        regJX[s] = Zero;
        regDiag[s] = Zero;
    }
    __syncthreads();

    for (int d = 0; d <= nx + ny; ++d) {
        const int mid = Band ? (d * ny + (nx + ny) / 2) / (nx + ny) : 0;
#pragma unroll
        for (int s = 0; s < Slots; ++s) {
            const int j = tid + s * RollThreads;
            if (j <= ny) {
                const int i = d - j;
                const float nextDiag = j > 0 ? prev[3 * width + j - 1] : Zero;
                const bool inBand = !Band || abs(j - mid) <= 48;
                if (i >= 0 && i <= nx && inBand) {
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
                    if (Band && i > 0 && j > 0 && abs(j - mid) == 48) {
                        float *q = bandBuf + 10 * d + (j > mid ? 5 : 0);
                        q[0] = m; q[1] = ix; q[2] = iy; q[3] = jx; q[4] = jy;
                    }
                    if (i == nx && j == ny) {
                        float t = logAdd(__fadd_rn(m, p.sm), __fadd_rn(ix, p.si));
                        t = logAdd(t, __fadd_rn(iy, p.si));
                        t = logAdd(t, __fadd_rn(jx, p.sj));
                        total = logAdd(t, __fadd_rn(jy, p.sj));
                    }
                } else if (Band) {
                    regM[s] = regIX[s] = regJX[s] = Zero;
                    curr[j] = Zero;
                    curr[width + j] = Zero;
                    curr[2 * width + j] = Zero;
                    curr[3 * width + j] = Zero;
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
        bool hit = false;
        const int mid = Band ? (d * ny + (nx + ny) / 2) / (nx + ny) : 0;
#pragma unroll
        for (int s = 0; s < Slots; ++s) {
            const int j = tid + s * RollThreads;
            if (j <= ny) {
                const int i = d - j;
                const float nextDiag = j < ny ? prev[3 * width + j + 1] : Zero;
                const bool inBand = !Band || abs(j - mid) <= 48;
                const bool interior = j > 0 && j <= ny && i > 0 && i <= nx;
                if (interior && inBand) {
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
                    if (Band && abs(j - mid) == 48) {
                        const float *q = bandBuf + 10 * d + (j > mid ? 5 : 0);
                        const float limit = total - 18.f;
                        if (q[0] + m >= limit || q[1] + ix >= limit || q[2] + iy >= limit ||
                            q[3] + jx >= limit || q[4] + jy >= limit)
                            hit = true;
                    }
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
                } else if (Band) {
                    regIX[s] = regJX[s] = Zero;
                    curr[width + j] = Zero;
                    curr[2 * width + j] = Zero;
                    curr[3 * width + j] = Zero;
                    if (interior)
                        matrix[cell(i - 1, j - 1, tileCols)] = 0.f;
                }
                regDiag[s] = nextDiag;
            }
        }
        float *tmp = prev; prev = curr; curr = tmp;
        if (Band) {
            if (__syncthreads_or(hit)) {
                if (!tid) b.results[pair].bandRetry = 1;
                return;
            }
        } else {
            __syncthreads();
        }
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
    if (Trace && tid == 0) {
        int row = nx, col = ny;
        unsigned n = 0;
        while (row || col) {
            const char dir = !row ? 'Y' : (!col ? 'X' : char(matrix[cell(row - 1, col - 1, tileCols)]));
            b.paths[job.pathOffset + n++] = dir;
            if (dir != 'Y') --row;
            if (dir != 'X') --col;
        }
        b.results[pair].pathLength = n;
    }
}

template<int RollThreads, int Slots>
void dispatchRollingMode(DeviceBatch b, int jobs, bool band, bool trace, bool sparse)
{
    if (!sparse && !trace) {
        if (band) {
            rollingPosterior<RollThreads, Slots, true, false, false, false><<<jobs, RollThreads>>>(b);
            rollingPosterior<RollThreads, Slots, false, true, false, false><<<jobs, RollThreads>>>(b);
        } else {
            rollingPosterior<RollThreads, Slots, false, false, false, false><<<jobs, RollThreads>>>(b);
        }
        return;
    }
    if (trace) {
        rollingPosterior<RollThreads, Slots, false, false, true, false><<<jobs, RollThreads>>>(b);
    } else if (band) {
        rollingPosterior<RollThreads, Slots, true, false, false, true><<<jobs, RollThreads>>>(b);
        rollingPosterior<RollThreads, Slots, false, true, false, true><<<jobs, RollThreads>>>(b);
    } else {
        rollingPosterior<RollThreads, Slots, false, false, false, true><<<jobs, RollThreads>>>(b);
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
void launchPosterior(DeviceBatch b,int jobs,int threads,int maxRows,bool band,bool trace,bool sparse)
{
    if (!sparse && !trace) {
        const unsigned shared=8*threads*sizeof(float);
        if (band) {
            posterior<true,false,false,false><<<jobs,threads,shared>>>(b);
            posterior<false,true,false,false><<<jobs,threads,shared>>>(b);
        } else {
            posterior<false,false,false,false><<<jobs,threads,shared>>>(b);
        }
        return;
    }
    const unsigned shared=(8*threads+maxRows)*sizeof(float);
    if (trace) {
        posterior<false,false,true,false><<<jobs,threads,shared>>>(b);
    } else if (band) {
        posterior<true,false,false,true><<<jobs,threads,shared>>>(b);
        posterior<false,true,false,true><<<jobs,threads,shared>>>(b);
    } else posterior<false,false,false,true><<<jobs,threads,shared>>>(b);
}
void launchRollingPosterior(DeviceBatch b,int jobs,int maxY,bool band,bool trace,bool sparse)
{
    if (!jobs) return;
    if (maxY < 256)
        dispatchRollingMode<256, 1>(b, jobs, band, trace, sparse);
    else if (maxY < 512)
        dispatchRollingMode<512, 1>(b, jobs, band, trace, sparse);
    else if (maxY < 1024)
        dispatchRollingMode<512, 2>(b, jobs, band, trace, sparse);
    else if (maxY < 2048)
        dispatchRollingMode<512, 4>(b, jobs, band, trace, sparse);
    else if (maxY < 4096)
        dispatchRollingMode<512, 8>(b, jobs, band, trace, sparse);
    else
        dispatchRollingMode<1024, 8>(b, jobs, band, trace, sparse);
}
void launchPack(DeviceBatch b,int jobs)
{
    pack<<<jobs,256>>>(b);
}
}

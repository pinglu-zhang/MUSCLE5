#include "cuda_pprog.h"
#include "cuda_core.h"
#include "cuda_pair_types.h"
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <stdexcept>

namespace gpu_pairs {
namespace {

constexpr unsigned kPostCol2Tile = 256;
constexpr unsigned kPostWarpsPerBlock = 8;

__global__ void expandProfileMaps(const unsigned *masks, unsigned n1, unsigned n2,
    unsigned cols1, unsigned cols2, unsigned stridePos2, std::int16_t *left, std::uint32_t *right, unsigned *leftInverse)
{
    const unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= n1 + n2) return;
    const unsigned lane = threadIdx.x % 32;
    const bool lhs = row < n1;
    const unsigned cols = lhs ? cols1 : cols2;
    const unsigned words = (cols + 31) / 32;
    const unsigned local = lhs ? row : row - n1;
    const size_t start = lhs ? 0 : size_t(n1) * ((cols1 + 31) / 32);
    const unsigned *bits = masks + start + size_t(local) * words;
    unsigned pos = 0;
    for (unsigned w = 0; w < words; ++w) {
        const unsigned mask = bits[w];
        const unsigned col = 32 * w + lane;
        const unsigned bit = 1u << lane;
        const unsigned residue = pos + __popc(mask & (bit - 1));
        if (lhs && col < cols) {
            if (!leftInverse) left[size_t(col) * n1 + local] = (mask & bit) ? std::int16_t(residue) : -1;
            else if (mask & bit) leftInverse[size_t(local)*stridePos2+residue] = col;
        }
        else if (!lhs && (mask & bit))
            right[size_t(local) * stridePos2 + residue] = col;
        pos += __popc(mask);
    }
}

// Wide profiles have enough independent rows to assign one warp per row.
// Walk each CSR list just once rather than scanning it again for each tile.
template<bool Wide>
__global__ void accumPosteriorFlat3Kernel(
    unsigned cols1, unsigned cols2,
    unsigned u1Count, unsigned stridePos2,
    unsigned pairCount,
    const std::int16_t * __restrict__ col1ToPos1,
    const std::uint32_t * __restrict__ pos2ToCol2,
    const PProgPairDesc * __restrict__ pairs,
    float * __restrict__ d_post, const ProfileJoin *batch)
{
    __shared__ float sRow[kPostWarpsPerBlock][kPostCol2Tile];

    if (batch) {
        const ProfileJoin job = batch[blockIdx.x];
        cols1 = job.lx;
        cols2 = job.ly;
        pairs += job.firstPair;
        pairCount = job.pairCount;
        d_post += job.post;
    }
    const unsigned warpId = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned col1 = blockIdx.y * kPostWarpsPerBlock + warpId;
    const unsigned col2Base = Wide ? 0 : blockIdx.x * kPostCol2Tile;
    const unsigned col2Limit = Wide ? cols2 : min(cols2, col2Base+kPostCol2Tile);
    const unsigned tileWidth = (col2Base < cols2) ? (col2Limit - col2Base) : 0u;

    if (!Wide)
        for (unsigned c = lane; c < kPostCol2Tile; c += 32u)
            sRow[warpId][c] = 0.0f;
    __syncwarp();

    if (col1 < cols1 && tileWidth > 0) {
        float *row = Wide ? d_post + size_t(col1)*cols2 : sRow[warpId];
        const std::int16_t *pos1Row = col1ToPos1 + std::size_t(col1) * u1Count;
        for (unsigned p = 0; p < pairCount; ++p) {
            const PProgPairDesc desc = pairs[p];
            const int pos1 = int(pos1Row[desc.u1]);
            if (pos1 >= 0) {
                const unsigned beg = desc.rows[pos1];
                const unsigned end = desc.rows[pos1+1];
                const std::uint32_t *map2 = pos2ToCol2 + std::size_t(desc.u2) * stridePos2;
                // Within one (pair, pos1) row, all entries have strictly distinct pos2
                // and therefore strictly distinct col2, so all 32 lanes update disjoint cells.
                for (unsigned k = beg + lane; k < end; k += 32u) {
                    const Entry e = desc.entries[k];
                    const unsigned col2 = map2[e.col];
                    const unsigned rel = col2 - col2Base;
                    if (rel < tileWidth && e.p >= desc.minProb) {
                        const float p = desc.soften ? __fsqrt_rn(__fmul_rn(e.p,__fsqrt_rn(e.p))) : e.p;
                        row[rel] = __fadd_rn(row[rel], p);
                    }
                }
                __syncwarp();
            }
        }
        if (Wide) return;
        float *outRow = d_post + std::size_t(col1) * cols2 + col2Base;
        for (unsigned c = lane; c < tileWidth; c += 32u)
            outRow[c] = sRow[warpId][c];
    }
}

__device__ void tracePackedPath(unsigned lx, unsigned ly, unsigned tileCols,
    const std::uint64_t *tb, char *path, unsigned *pathLen, const float *support)
{
    unsigned r = lx, c = ly, n = 0;
    while (r || c) {
        char step;
        if (!r) step = 'Y';
        else if (!c) step = 'X';
        else {
            const unsigned i = (r - 1) & 31, j = (c - 1) & 31;
            const size_t tile = size_t((r - 1) / 32) * tileCols + (c - 1) / 32;
            const unsigned code = unsigned(tb[tile * 32 + j] >> (2 * i)) & 3;
            step = code == 0 ? 'B' : code == 1 ? 'X' : 'Y';
        }
        if (step != 'Y') --r;
        if (step != 'X') --c;
        path[n++] = support && step == 'B' && !support[size_t(r)*ly+c] ? 'U' : step;
    }
    *pathLen = n;
}

__global__ void classifyProfileTiles(const float *post, unsigned lx, unsigned ly, unsigned *rowMasks, unsigned *progress)
{
    if (!blockIdx.y && !threadIdx.x) {
        progress[blockIdx.x] = 0;
        if (!blockIdx.x) progress[gridDim.x] = 0;
    }
    const unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const unsigned j = blockIdx.x*32 + lane;
    unsigned mask = 0;
    for (unsigned r = warp; r < 32; r += 4) {
        const unsigned i = blockIdx.y*32+r;
        if (__any_sync(0xffffffff,i < lx && j < ly && post[std::size_t(i)*ly+j] != 0.f))
            mask |= 1u<<r;
    }
    __shared__ unsigned parts[4];
    if (!lane) parts[warp] = mask;
    __syncthreads();
    if (!threadIdx.x) rowMasks[std::size_t(blockIdx.y)*gridDim.x+blockIdx.x] =
        parts[0] | parts[1] | parts[2] | parts[3];
}

// Decode 32 path steps together so the posterior reads are independent.
// Lane zero adds the matched values in original forward path order.
__device__ double orderedCrossScore(const float *post, unsigned lx, unsigned ly,
    const char *path, unsigned length, bool reverse)
{
    const unsigned lane = threadIdx.x & 31, below = (1u << lane)-1;
    unsigned x = 0, y = 0;
    double sum = 0;
    for (unsigned base = 0; base < length; base += 32) {
        const unsigned i = base+lane;
        const char step = i < length ? path[reverse ? length-1-i : i] : 0;
        const unsigned xs = __ballot_sync(0xffffffff,step == 'B' || step == 'X');
        const unsigned ys = __ballot_sync(0xffffffff,step == 'B' || step == 'Y');
        float value = 0;
        if (step == 'B')
            value = post[size_t(x+__popc(xs & below))*ly+y+__popc(ys & below)];
        unsigned matches = xs & ys;
        while (matches) {
            const float next = __shfl_sync(0xffffffff,value,__ffs(matches)-1);
            sum = __dadd_rn(sum,double(next));
            matches &= matches-1;
        }
        x += __popc(xs);
        y += __popc(ys);
    }
    return x == lx && y == ly ? sum : -1.;
}

__global__ void finishPackedPath(unsigned lx, unsigned ly, const std::uint64_t *tb,
    char *path, unsigned *pathLen, const unsigned *rowMasks, const float *right,
    const float *post, const char *oldPath, unsigned oldLen, double *cross)
{
    if (threadIdx.x >= 32) {
        const double sum = orderedCrossScore(post,lx,ly,oldPath,oldLen,false);
        if (threadIdx.x == 32) cross[0] = sum;
        return;
    }
    // The path is monotone. Load each visited tile once with a coalesced
    // warp read, then trace its steps from registers.
    const unsigned lane = threadIdx.x;
    const unsigned tileCols = (ly + 31) / 32;
    unsigned r = lx, c = ly, length = 0;
    while (r && c) {
        const unsigned tileRow = (r - 1) / 32, tileCol = (c - 1) / 32;
        const size_t tile = size_t(tileRow) * tileCols + tileCol;
        const auto word = tb[tile * 32 + lane];
        const bool empty = rowMasks[tile] == 0;
        if (empty) {
            // In an empty tile the score is the maximum of its top and
            // left boundaries. Both are monotone. Trace diagonals while
            // either boundary still attains the score, then follow the
            // winning boundary to the tile edge (the CPU prefers X on a tie).
            const unsigned i = (r - 1) & 31, j = (c - 1) & 31;
            const float corner = tileRow && tileCol ?
                right[size_t(tileCol - 1) * lx + tileRow * 32 - 1] : 0.f;
            const float top = __uint_as_float(unsigned(word));
            const float left = __uint_as_float(unsigned(word >> 32));
            const float best = fmaxf(__shfl_sync(0xffffffff, top, j), __shfl_sync(0xffffffff, left, i));
            const unsigned lowerTop = __ballot_sync(0xffffffff, lane <= j && top < best);
            const unsigned lowerLeft = __ballot_sync(0xffffffff, lane <= i && left < best);
            const unsigned topRun = j + 1 - (32 - __clz(lowerTop)) + unsigned(!lowerTop && corner == best);
            const unsigned leftRun = i + 1 - (32 - __clz(lowerLeft)) + unsigned(!lowerLeft && corner == best);
            const unsigned limit = min(i + 1, j + 1);
            const unsigned diagonal = min(limit, max(topRun, leftRun) - 1);
            if (lane < diagonal) path[length + lane] = 'B';
            length += diagonal;
            r -= diagonal;
            c -= diagonal;
            if (diagonal < limit) {
                const bool takeX = topRun > diagonal;
                const unsigned count = (takeX ? i : j) + 1 - diagonal;
                if (lane < count) path[length + lane] = takeX ? 'X' : 'Y';
                length += count;
                if (takeX) r -= count;
                else c -= count;
            }
            continue;
        }
        while (r > tileRow * 32 && c > tileCol * 32) {
            const unsigned i = (r - 1) & 31, j = (c - 1) & 31;
            const unsigned half = i < 16 ? unsigned(word) : unsigned(word >> 32);
            const unsigned code = (__shfl_sync(0xffffffff, half, j) >> (2 * (i & 15))) & 3;
            const char step = code == 0 ? 'B' : code == 1 ? 'X' : 'Y';
            if (lane == 0) path[length] = step;
            ++length;
            if (step != 'Y') --r;
            if (step != 'X') --c;
        }
    }
    for (unsigned i = lane; i < r + c; i += 32)
        path[length + i] = r ? 'X' : 'Y';
    if (lane == 0) *pathLen = length + r + c;
    if (oldPath) {
        __syncwarp();
        const double sum = orderedCrossScore(post,lx,ly,path,length+r+c,true);
        if (!lane) cross[1] = sum;
    }
}

// Within a row the recurrence is a prefix maximum of max(diagonal + posterior,
// up). A warp owns 32 columns and publishes the boundary for the following warp.
__global__ void stripedProfileRows(const float *post, unsigned lx, unsigned ly,
    unsigned *progress, float *right, const unsigned *rowMasks, std::uint64_t *tb, float *score)
{
    __shared__ float tilePost[32][32];
    __shared__ unsigned claimed;
    const unsigned lane = threadIdx.x & 31;

    // Claim in execution order so every waiting warp has a resident predecessor.
    if (!threadIdx.x) claimed = atomicAdd(progress,1u);
    __syncthreads();
    const unsigned stripe = claimed;
    const unsigned j = stripe*32+lane, stripes = gridDim.x;
    float up = 0.f;
    for (unsigned first = 0; first < lx; first += 32) {
        const unsigned count = min(32u,lx-first);
        const std::size_t tile = std::size_t(first>>5)*stripes+stripe;
        const unsigned mask = rowMasks[tile];
        // Four warps stage the posterior while the predecessor is working.
        // Only the first warp carries the ordered DP and traceback state.
        if (mask) {
            for (unsigned r = threadIdx.x >> 5; r < count; r += blockDim.x/32)
                if (mask & (1u<<r))
                    tilePost[r][lane] = j < ly ? post[size_t(first+r)*ly+j] : 0.f;
        }
        __syncthreads();
        if (threadIdx.x < 32) {
            if (stripe && !lane) {
                cuda::atomic_ref<unsigned,cuda::thread_scope_device> ready(progress[stripe]);
                while (ready.load(cuda::memory_order_acquire) < first+count) __nanosleep(32);
            }
            __syncwarp();
            const float edge = stripe && lane < count ? right[std::size_t(stripe-1)*lx+first+lane] : 0.f;
            std::uint64_t packed;
            float lastColumn;
            if (!mask) {
                packed = std::uint64_t(__float_as_uint(edge))<<32 | __float_as_uint(up);
                lastColumn = fmaxf(__shfl_sync(0xffffffff,up,31),edge);
                up = fmaxf(up,__shfl_sync(0xffffffff,edge,count-1));
            } else {
                packed = 0;
                float prevLeft = stripe && first ? right[std::size_t(stripe-1)*lx+first-1] : 0.f;
                lastColumn = 0;
                for (unsigned r = 0; r < count; ++r) {
                    const float left = __shfl_sync(0xffffffff,edge,r);
                    float diag = __shfl_up_sync(0xffffffff,up,1);
                    if (!lane) diag = prevLeft;
                    float via = diag, best = up;
                    if (mask & (1u<<r)) {
                        via = __fadd_rn(diag,tilePost[r][lane]);
                        // The previous row is already a prefix maximum.
                        // A single improving diagonal needs one broadcast.
                        const unsigned rises = __ballot_sync(0xffffffff, via > up);
                        if (rises && !(rises & (rises - 1))) {
                            const unsigned firstRise = __ffs(rises) - 1;
                            const float peak = __shfl_sync(0xffffffff, via, firstRise);
                            if (lane >= firstRise) best = fmaxf(up, peak);
                        } else if (rises) {
                            best = fmaxf(via, up);
#pragma unroll
                            for (int offset = 1; offset < 32; offset *= 2)
                                best = fmaxf(best, __shfl_up_sync(0xffffffff, best, offset));
                        }
                    }
                    best = fmaxf(best,left);
                    packed |= std::uint64_t(via == best ? 0 : up == best ? 1 : 2) << (r*2);
                    up = best;
                    prevLeft = left;
                    const float end = __shfl_sync(0xffffffff,best,31);
                    if (lane == r) lastColumn = end;
                }
            }
            tb[tile*32+lane] = packed;
            if (lane < count) right[std::size_t(stripe)*lx+first+lane] = lastColumn;
            __syncwarp();
            if (!lane) {
                cuda::atomic_ref<unsigned,cuda::thread_scope_device> ready(progress[stripe+1]);
                ready.store(first+count,cuda::memory_order_release);
            }
        }
        __syncthreads();
    }
    if (threadIdx.x < 32 && j+1 == ly) *score = up;
}

// Single-block 32-warp persistent tile wavefront MEA DP + 2-bit packed traceback.
// Coalesces 32x32 posterior loads into bank-conflict-free shared memory and packs
// each column's 32 traceback states into a single 64-bit register written once per tile.
// Reproduces CalcAlnFlat / alnrow::Score<true> bit-for-bit:
//   via = __fadd_rn(diag, post[i * ly + j])
//   best = max(via, up, left) with tie-breaking B > X > Y.
__global__ void wavefrontAlnFlatKernel(
    const float * __restrict__ d_post,
    unsigned lx, unsigned ly,
    unsigned tileRows, unsigned tileCols,
    float * __restrict__ bottomEdge,
    float * __restrict__ rightEdge,
    float * __restrict__ corners,
    std::uint64_t * __restrict__ d_tbPacked,
    char * __restrict__ d_revPath,
    unsigned * __restrict__ d_pathLen,
    float * __restrict__ d_score, const ProfileJoin *batch, bool splitUnsupported)
{
    extern __shared__ float sPost[];
    if (batch) {
        const ProfileJoin job = batch[blockIdx.x];
        lx = job.lx;
        ly = job.ly;
        tileRows = (lx+31)/32;
        tileCols = (ly+31)/32;
        d_post += job.post;
        bottomEdge += job.path;
        rightEdge += job.path;
        corners += job.tiles;
        d_tbPacked += size_t(job.tiles)*32;
        d_revPath += job.path;
        d_pathLen += blockIdx.x;
        d_score += blockIdx.x;
    }
    const unsigned warpId = threadIdx.x >> 5;
    const unsigned numWarps = blockDim.x >> 5;
    const unsigned lj = threadIdx.x & 31u;
    float * __restrict__ tilePost = sPost + warpId * (32u * 33u);

    const unsigned totalWaves = tileRows + tileCols - 1u;
    for (unsigned wave = 0; wave < totalWaves; ++wave) {
        const unsigned trMin = (wave >= tileCols) ? (wave - tileCols + 1u) : 0u;
        const unsigned trMax = (wave < tileRows) ? wave : (tileRows - 1u);
        const unsigned tilesInWave = trMax - trMin + 1u;

        for (unsigned idx = warpId; idx < tilesInWave; idx += numWarps) {
            const unsigned tr = trMin + idx;
            const unsigned tc = wave - tr;
            const unsigned rowBase = tr * 32u;
            const unsigned colBase = tc * 32u;
            const unsigned j = colBase + lj;
            const bool validCol = (j < ly);

            const unsigned maxR = (lx - rowBase < 32u) ? (lx - rowBase) : 32u;
            for (unsigned r = 0; r < maxR; ++r) {
                tilePost[r * 33u + lj] = validCol
                    ? d_post[std::size_t(rowBase + r) * ly + j]
                    : 0.0f;
            }
            __syncwarp();

            float curBest = 0.0f;
            float prevLeft = 0.0f;

            const float topBoundaryUp = (tr > 0u && validCol) ? bottomEdge[j] : 0.0f;
            float topBoundaryDiag = 0.0f;
            if (tr > 0u && validCol) {
                if (lj == 0u)
                    topBoundaryDiag = (tc > 0u) ? corners[(tr - 1u) * tileCols + (tc - 1u)] : 0.0f;
                else
                    topBoundaryDiag = bottomEdge[j - 1u];
            }

            std::uint64_t colTb = 0ULL;
            for (unsigned d = 0; d < 63u; ++d) {
                const float shflLeft = __shfl_up_sync(0xffffffffu, curBest, 1);
                const int li = int(d) - int(lj);
                if (li >= 0 && li < 32) {
                    const unsigned uli = unsigned(li);
                    const unsigned i = rowBase + uli;
                    if (i < lx && validCol) {
                        float up, left, diag;
                        if (uli == 0u) {
                            up = topBoundaryUp;
                            diag = topBoundaryDiag;
                            left = (lj == 0u) ? ((tc > 0u) ? rightEdge[i] : 0.0f) : shflLeft;
                        } else if (lj == 0u) {
                            up = curBest;
                            left = (tc > 0u) ? rightEdge[i] : 0.0f;
                            diag = (tc > 0u) ? rightEdge[i - 1u] : 0.0f;
                        } else {
                            up = curBest;
                            left = shflLeft;
                            diag = prevLeft;
                        }

                        const float p = tilePost[uli * 33u + lj];
                        const float via = __fadd_rn(diag, p);
                        const float best = fmaxf(fmaxf(via, up), left);
                        const std::uint64_t code = (via == best)
                            ? 0ULL
                            : ((up == best) ? 1ULL : 2ULL);
                        colTb |= (code << (2u * uli));

                        curBest = best;
                        prevLeft = left;

                        if (uli == 31u) {
                            bottomEdge[j] = best;
                            if (lj == 31u)
                                corners[tr * tileCols + tc] = best;
                        }
                        if (lj == 31u)
                            rightEdge[i] = best;
                        if (i + 1u == lx && j + 1u == ly)
                            *d_score = best;
                    }
                }
            }
            d_tbPacked[(std::size_t(tr) * tileCols + tc) * 32u + lj] = colTb;
            __syncwarp();
        }
        __syncthreads();
    }

    if (threadIdx.x == 0u)
        tracePackedPath(lx,ly,tileCols,d_tbPacked,d_revPath,d_pathLen,splitUnsupported ? d_post : nullptr);
}

__global__ void computeCrossScoresKernel(
    const float * __restrict__ d_post,
    unsigned lx, unsigned ly,
    const char * __restrict__ d_oldPath, unsigned oldLen,
    const char * __restrict__ d_revNewPath, const unsigned * __restrict__ d_newLen,
    double * __restrict__ d_outBeforeAfter)
{
    const bool reverse = threadIdx.x >= 32;
    const double sum = orderedCrossScore(d_post,lx,ly,reverse ? d_revNewPath : d_oldPath,
        reverse ? *d_newLen : oldLen,reverse);
    if (!(threadIdx.x & 31)) d_outBeforeAfter[reverse] = sum;
}

} // namespace

void launchProfileBatch(const ProfileJoin *jobs, unsigned count, unsigned maxRows,
    const std::int16_t *left, const std::uint32_t *right, const PProgPairDesc *pairs,
    float *post, float *bottom, float *edge, float *corners, std::uint64_t *tb,
    char *output, bool splitUnsupported)
{
    // Each warp projects one row. The maps in this layout start at the
    // absolute offsets in each pair descriptor, with unit column stride.
    const dim3 grid(count, (maxRows+kPostWarpsPerBlock-1)/kPostWarpsPerBlock);
    accumPosteriorFlat3Kernel<true><<<grid,kPostWarpsPerBlock*32>>>(
        0,0,1,1,0,left,right,pairs,post,jobs);
    checkCuda(cudaGetLastError());
    constexpr unsigned warps = 4;
    wavefrontAlnFlatKernel<<<count,warps*32,warps*32*33*sizeof(float)>>>(
        post,0,0,0,0,bottom,edge,corners,tb,output+8*count,
        reinterpret_cast<unsigned *>(output),reinterpret_cast<float *>(output+4*count),
        jobs,splitUnsupported);
    checkCuda(cudaGetLastError());
}

void launchProfileMaps(const unsigned *masks, unsigned n1, unsigned n2, unsigned cols1,
    unsigned cols2, unsigned stridePos2, std::int16_t *left, std::uint32_t *right, unsigned *leftInverse)
{
    expandProfileMaps<<<(n1 + n2 + 3) / 4,128>>>(masks,n1,n2,cols1,cols2,stridePos2,left,right,leftInverse);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void launchAccumPosteriorFlat3(
    unsigned cols1, unsigned cols2,
    unsigned u1Count, unsigned stridePos2,
    unsigned pairCount,
    const std::int16_t *col1ToPos1,
    const std::uint32_t *pos2ToCol2,
    const PProgPairDesc *pairs,
    float *d_post)
{
    const dim3 grid((cols2 + kPostCol2Tile - 1u) / kPostCol2Tile,
                    (cols1 + kPostWarpsPerBlock - 1u) / kPostWarpsPerBlock);
    if (grid.x >= 16 && cols1 >= 2048) {
        checkCuda(cudaMemsetAsync(d_post,0,size_t(cols1)*cols2*sizeof(float)));
        accumPosteriorFlat3Kernel<true><<<dim3(1,grid.y), kPostWarpsPerBlock*32>>>(
            cols1, cols2, u1Count, stridePos2, pairCount, col1ToPos1, pos2ToCol2, pairs, d_post, nullptr);
    } else accumPosteriorFlat3Kernel<false><<<grid, kPostWarpsPerBlock * 32u>>>(
        cols1, cols2, u1Count, stridePos2, pairCount,
        col1ToPos1, pos2ToCol2, pairs, d_post, nullptr);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(err));
}

// Only the contracted refinement tree splits unsupported diagonal ties.
// Mark them after traceback, preserving both the DP score and the chosen path.
__global__ void markUnsupportedKernel(const float *post, unsigned x, unsigned y,
    char *path, const unsigned *length)
{
    const unsigned width = y;
    for (unsigned k = 0; k < *length; ++k) {
        const char step = path[k];
        x -= step != 'Y';
        y -= step != 'X';
        if (step == 'B' && post[size_t(x)*width+y] == 0.f) path[k] = 'U';
    }
}

void markUnsupported(const float *post, unsigned lx, unsigned ly, char *revPath, const unsigned *length)
{
    markUnsupportedKernel<<<1,1>>>(post,lx,ly,revPath,length);
    checkCuda(cudaGetLastError());
}

void launchWavefrontAlnFlat(
    const float *d_post,
    unsigned lx, unsigned ly,
    float *d_bottomEdge,
    float *d_rightEdge,
    float *d_corners,
    std::uint64_t *d_tbPacked,
    char *d_revPath,
    unsigned *d_pathLen,
    float *d_score, const char *oldPath, unsigned oldLen, double *cross)
{
    if (lx >= 96 && ly >= 96 && (lx-1)/32 < 65535) {
        const unsigned stripes = (ly+31)/32;
        auto *progress = reinterpret_cast<unsigned *>(d_bottomEdge);
        auto *rowMasks = reinterpret_cast<unsigned *>(d_corners);
        classifyProfileTiles<<<dim3(stripes,(lx+31)/32),128>>>(d_post,lx,ly,rowMasks,progress);
        stripedProfileRows<<<stripes,128>>>(d_post,lx,ly,progress,d_rightEdge,rowMasks,d_tbPacked,d_score);
        finishPackedPath<<<1,oldPath ? 64 : 32>>>(lx,ly,d_tbPacked,d_revPath,d_pathLen,
            rowMasks,d_rightEdge,d_post,oldPath,oldLen,cross);
        const cudaError_t status = cudaGetLastError();
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        return;
    }
    static const unsigned configuredWarps = [] {
        const auto &hw = GetCudaDeviceProfile().hardware;
        constexpr size_t perWarp = 32u * 33u * sizeof(float);
        unsigned warps = 1;
        const auto available = std::max(hw.sharedMemPerBlock, hw.sharedMemPerBlockOptin);
        while (2 * warps * perWarp <= available && 2 * warps * 32 <= unsigned(hw.maxThreadsPerBlock))
            warps *= 2;
        if (warps * perWarp > hw.sharedMemPerBlock &&
            cudaFuncSetAttribute(wavefrontAlnFlatKernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                int(warps * perWarp)) != cudaSuccess) {
            cudaGetLastError();
            while (warps * perWarp > hw.sharedMemPerBlock) warps /= 2;
        }
        return warps;
    }();
    const unsigned tileRows = (lx + 31u) / 32u;
    const unsigned tileCols = (ly + 31u) / 32u;
    const unsigned maxWaveTiles = (tileRows < tileCols) ? tileRows : tileCols;
    unsigned warps = 1u;
    while (warps < maxWaveTiles && warps < unsigned(configuredWarps))
        warps <<= 1u;
    const unsigned smemBytes = warps * 32u * 33u * sizeof(float);
    wavefrontAlnFlatKernel<<<1, warps * 32u, smemBytes>>>(
        d_post, lx, ly, tileRows, tileCols,
        d_bottomEdge, d_rightEdge, d_corners,
        d_tbPacked, d_revPath, d_pathLen, d_score, nullptr, false);
    if (oldPath)
        computeCrossScoresKernel<<<1,64>>>(d_post,lx,ly,oldPath,oldLen,d_revPath,d_pathLen,cross);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(err));
}

} // namespace gpu_pairs

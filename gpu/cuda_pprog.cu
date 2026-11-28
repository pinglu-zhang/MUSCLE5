#include "cuda_pprog.h"
#include "cuda_pair_types.h"
#include <cuda_runtime.h>
#include <stdexcept>

namespace gpu_pairs {
namespace {

constexpr unsigned kPostCol2Tile = 256;
constexpr unsigned kPostWarpsPerBlock = 8;

__global__ void accumPosteriorFlat3Kernel(
    unsigned cols1, unsigned cols2,
    unsigned u1Count, unsigned stridePos2,
    unsigned pairCount,
    const std::int16_t * __restrict__ col1ToPos1,
    const std::uint32_t * __restrict__ pos2ToCol2,
    const PProgPairDesc * __restrict__ pairs,
    const unsigned * __restrict__ csrRows,
    const Entry * __restrict__ csrEntries,
    float * __restrict__ d_post)
{
    __shared__ float sRow[kPostWarpsPerBlock][kPostCol2Tile];

    const unsigned warpId = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned col1 = blockIdx.y * kPostWarpsPerBlock + warpId;
    const unsigned col2Base = blockIdx.x * kPostCol2Tile;
    const unsigned col2Limit = (col2Base + kPostCol2Tile < cols2) ? (col2Base + kPostCol2Tile) : cols2;
    const unsigned tileWidth = (col2Base < cols2) ? (col2Limit - col2Base) : 0u;

    for (unsigned c = lane; c < kPostCol2Tile; c += 32u)
        sRow[warpId][c] = 0.0f;
    __syncwarp();

    if (col1 < cols1 && tileWidth > 0) {
        const std::int16_t *pos1Row = col1ToPos1 + std::size_t(col1) * u1Count;
        for (unsigned p = 0; p < pairCount; ++p) {
            const PProgPairDesc desc = pairs[p];
            const int pos1 = int(pos1Row[desc.u1]);
            if (pos1 >= 0) {
                const unsigned rowIdx = desc.rowBase + unsigned(pos1);
                const unsigned beg = csrRows[rowIdx];
                const unsigned end = csrRows[rowIdx + 1u];
                const std::uint32_t *map2 = pos2ToCol2 + std::size_t(desc.u2) * stridePos2;
                // Within one (pair, pos1) row, all entries have strictly distinct pos2
                // and therefore strictly distinct col2, so all 32 lanes update disjoint cells.
                for (unsigned k = beg + lane; k < end; k += 32u) {
                    const Entry e = csrEntries[desc.entryBase + k];
                    const unsigned col2 = map2[e.col];
                    const unsigned rel = col2 - col2Base;
                    if (rel < tileWidth) {
                        sRow[warpId][rel] = __fadd_rn(sRow[warpId][rel], e.p);
                    }
                }
                __syncwarp();
            }
        }
        float *outRow = d_post + std::size_t(col1) * cols2 + col2Base;
        for (unsigned c = lane; c < tileWidth; c += 32u)
            outRow[c] = sRow[warpId][c];
    }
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
    float * __restrict__ d_score)
{
    extern __shared__ float sPost[];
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

    if (threadIdx.x == 0u) {
        constexpr char kDirLut[4] = {'B', 'X', 'Y', 'B'};
        unsigned r = lx;
        unsigned c = ly;
        unsigned n = 0u;
        while (r > 0u || c > 0u) {
            char step;
            if (r == 0u) {
                step = 'Y';
                --c;
            } else if (c == 0u) {
                step = 'X';
                --r;
            } else {
                const unsigned rm1 = r - 1u;
                const unsigned cm1 = c - 1u;
                const std::uint64_t packed = d_tbPacked[
                    (std::size_t(rm1 >> 5) * tileCols + (cm1 >> 5)) * 32u + (cm1 & 31u)];
                step = kDirLut[(packed >> (2u * (rm1 & 31u))) & 3u];
                if (step != 'Y') --r;
                if (step != 'X') --c;
            }
            d_revPath[n++] = step;
        }
        *d_pathLen = n;
    }
}

__global__ void computeCrossScoresKernel(
    const float * __restrict__ d_post,
    unsigned lx, unsigned ly,
    const char * __restrict__ d_oldPath, unsigned oldLen,
    const char * __restrict__ d_revNewPath, const unsigned * __restrict__ d_newLen,
    double * __restrict__ d_outBeforeAfter)
{
    if (threadIdx.x == 0u) {
        unsigned i = 0u, j = 0u;
        double sum = 0.0;
        for (unsigned k = 0u; k < oldLen; ++k) {
            const char step = d_oldPath[k];
            if (step == 'B')
                sum = __dadd_rn(sum, double(d_post[std::size_t(i) * ly + j]));
            if (step != 'Y') ++i;
            if (step != 'X') ++j;
        }
        d_outBeforeAfter[0] = (i == lx && j == ly) ? sum : -1.0;
    } else if (threadIdx.x == 1u) {
        const unsigned n = *d_newLen;
        unsigned i = 0u, j = 0u;
        double sum = 0.0;
        for (unsigned k = n; k > 0u; --k) {
            const char step = d_revNewPath[k - 1u];
            if (step == 'B')
                sum = __dadd_rn(sum, double(d_post[std::size_t(i) * ly + j]));
            if (step != 'Y') ++i;
            if (step != 'X') ++j;
        }
        d_outBeforeAfter[1] = (i == lx && j == ly) ? sum : -1.0;
    }
}

} // namespace

void launchAccumPosteriorFlat3(
    unsigned cols1, unsigned cols2,
    unsigned u1Count, unsigned stridePos2,
    unsigned pairCount,
    const std::int16_t *col1ToPos1,
    const std::uint32_t *pos2ToCol2,
    const PProgPairDesc *pairs,
    const unsigned *csrRows,
    const Entry *csrEntries,
    float *d_post)
{
    const dim3 grid((cols2 + kPostCol2Tile - 1u) / kPostCol2Tile,
                    (cols1 + kPostWarpsPerBlock - 1u) / kPostWarpsPerBlock);
    accumPosteriorFlat3Kernel<<<grid, kPostWarpsPerBlock * 32u>>>(
        cols1, cols2, u1Count, stridePos2, pairCount,
        col1ToPos1, pos2ToCol2, pairs, csrRows, csrEntries, d_post);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(err));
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
    float *d_score)
{
    static int configuredWarps = 0;
    if (configuredWarps == 0) {
        constexpr unsigned kSmem32 = 32u * 32u * 33u * sizeof(float);
        if (cudaFuncSetAttribute(wavefrontAlnFlatKernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem32) == cudaSuccess) {
            configuredWarps = 32;
        } else {
            cudaGetLastError();
            configuredWarps = 8;
        }
    }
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
        d_tbPacked, d_revPath, d_pathLen, d_score);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(err));
}

void launchCrossScores(
    const float *d_post,
    unsigned lx, unsigned ly,
    const char *d_oldPath, unsigned oldLen,
    const char *d_revNewPath, const unsigned *d_newLen,
    double *d_outBeforeAfter)
{
    computeCrossScoresKernel<<<1, 32>>>(
        d_post, lx, ly, d_oldPath, oldLen, d_revNewPath, d_newLen, d_outBeforeAfter);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(err));
}

} // namespace gpu_pairs

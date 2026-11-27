#include "large_buildpost.h"
#include <cuda_runtime.h>
#include <stdexcept>

namespace gpu_pairs {
namespace {

constexpr unsigned TileCols = 256;
constexpr unsigned WarpsPerBlock = 4;

inline void checkBpCuda(cudaError_t status)
{
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

// One warp transposes one (v, u) sparse posterior matrix (v < u) from rows of v
// into rows of u in shared memory. Columns within each source row rv are strictly
// increasing, so every active lane in a warp step increments a distinct counts[ru],
// and each transposed row receives rv in strictly ascending order.
__global__ void transposePairsKernel(
    const BpTransJob * __restrict__ jobs,
    const std::uint32_t * __restrict__ residentRowOffsets,
    const std::uint16_t * __restrict__ residentCols,
    const float * __restrict__ residentProbs,
    std::uint32_t * __restrict__ transRowOffsets,
    std::uint16_t * __restrict__ transCols,
    float * __restrict__ transProbs)
{
    const BpTransJob job = jobs[blockIdx.x];
    const unsigned lane = threadIdx.x;
    __shared__ unsigned counts[1025];

    for (unsigned u = lane; u <= job.lu; u += 32)
        counts[u] = 0;
    __syncwarp();

    const std::uint32_t * __restrict__ srcRows = residentRowOffsets + job.srcRowBase;
    const std::uint16_t * __restrict__ srcCols = residentCols + job.srcValBase;
    const float * __restrict__ srcProbs = residentProbs + job.srcValBase;

    const unsigned totalNnz = srcRows[job.lv];
    for (unsigned k = lane; k < totalNnz; k += 32)
        atomicAdd(&counts[srcCols[k] + 1], 1u);
    __syncwarp();

    if (lane == 0) {
        unsigned sum = 0;
        for (unsigned u = 0; u <= job.lu; ++u) {
            sum += counts[u];
            counts[u] = sum;
        }
    }
    __syncwarp();

    std::uint32_t * __restrict__ dstRows = transRowOffsets + job.dstRowBase;
    for (unsigned u = lane; u <= job.lu; u += 32)
        dstRows[u] = counts[u];
    __syncwarp();

    std::uint16_t * __restrict__ dstCols = transCols + job.dstValBase;
    float * __restrict__ dstProbs = transProbs + job.dstValBase;

    for (unsigned rv = 0; rv < job.lv; ++rv) {
        const unsigned beg = srcRows[rv];
        const unsigned end = srcRows[rv + 1];
        for (unsigned kBase = beg; kBase < end; kBase += 32) {
            const unsigned k = kBase + lane;
            if (k < end) {
                const std::uint16_t ru = srcCols[k];
                const float p = srcProbs[k];
                const unsigned pos = counts[ru]++;
                dstCols[pos] = std::uint16_t(rv);
                dstProbs[pos] = p;
            }
            __syncwarp();
        }
    }
}

// 2D-tiled row/column accumulation: each warp owns one (c1, [tileLo, tileHi))
// slice in 1 KiB of shared memory. All 32 lanes prefetch 32 s2 endpoints in
// parallel (32-way MLP) and prune non-overlapping column tiles before accumulating
// overlapping pairs in exact (s1, s2) order, matching CPU BuildPost bit-for-bit.
__global__ __launch_bounds__(128, 8)
void accumulateBuildPostKernel(
    unsigned cols1, unsigned cols2,
    unsigned s1Start, unsigned batchN1, unsigned totalN1, unsigned n2,
    unsigned stridePos2, bool firstBatch,
    const std::int16_t * __restrict__ col1ToPos1,
    const std::uint32_t * __restrict__ posToCol2,
    const BpPairDesc * __restrict__ pairDescs,
    const std::uint32_t * __restrict__ residentRowOffsets,
    const std::uint16_t * __restrict__ residentCols,
    const float * __restrict__ residentProbs,
    const std::uint32_t * __restrict__ transRowOffsets,
    const std::uint16_t * __restrict__ transCols,
    const float * __restrict__ transProbs,
    float * __restrict__ post)
{
    __shared__ float shTile[WarpsPerBlock][TileCols];
    const unsigned warpInBlock = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31;
    const unsigned c1 = blockIdx.x * WarpsPerBlock + warpInBlock;
    if (c1 >= cols1)
        return;

    const unsigned tileLo = blockIdx.y * TileCols;
    const unsigned tileWidth = min(TileCols, cols2 - tileLo);
    const unsigned tileHi = tileLo + tileWidth;
    float * __restrict__ shRow = shTile[warpInBlock];
    float * __restrict__ postTile = post + std::size_t(c1) * cols2 + tileLo;

    if (firstBatch) {
        for (unsigned c = lane; c < tileWidth; c += 32)
            shRow[c] = 0.0f;
    } else {
        for (unsigned c = lane; c < tileWidth; c += 32)
            shRow[c] = postTile[c];
    }
    __syncwarp();

    const std::int16_t * __restrict__ c1Positions = col1ToPos1 + std::size_t(c1) * totalN1 + s1Start;

    for (unsigned localS1 = 0; localS1 < batchN1; ++localS1) {
        const std::int16_t r1 = c1Positions[localS1];
        if (r1 < 0)
            continue;
        const BpPairDesc * __restrict__ rowDescs = pairDescs + std::size_t(localS1) * n2;
        for (unsigned s2Base = 0; s2Base < n2; s2Base += 32) {
            const unsigned s2 = s2Base + lane;
            std::uint64_t valBase = 0;
            unsigned beg = 0, end = 0;
            unsigned isTrans = 0;
            bool overlapsTile = false;
            if (s2 < n2) {
                const BpPairDesc d = rowDescs[s2];
                valBase = d.valBase;
                isTrans = unsigned(d.rowBaseAndFlag >> 63);
                const std::uint64_t rb = d.rowBaseAndFlag & ((1ULL << 63) - 1);
                if (isTrans) {
                    beg = transRowOffsets[rb + unsigned(r1)];
                    end = transRowOffsets[rb + unsigned(r1) + 1];
                } else {
                    beg = residentRowOffsets[rb + unsigned(r1)];
                    end = residentRowOffsets[rb + unsigned(r1) + 1];
                }
                if (beg < end) {
                    const std::uint16_t * __restrict__ cPtr = isTrans ? transCols : residentCols;
                    const std::uint32_t * __restrict__ p2c = posToCol2 + std::size_t(s2) * stridePos2;
                    const unsigned minC2 = p2c[cPtr[valBase + beg]];
                    const unsigned maxC2 = (end - beg == 1) ? minC2 : p2c[cPtr[valBase + end - 1]];
                    overlapsTile = (minC2 < tileHi) && (maxC2 >= tileLo);
                }
            }
            unsigned mask = __ballot_sync(0xffffffff, overlapsTile);
            while (mask) {
                const int bit = __ffs(mask) - 1;
                mask &= mask - 1;
                const unsigned s2_b = s2Base + unsigned(bit);
                const unsigned beg_b = __shfl_sync(0xffffffff, beg, bit);
                const unsigned end_b = __shfl_sync(0xffffffff, end, bit);
                const unsigned vbLo = __shfl_sync(0xffffffff, unsigned(valBase), bit);
                const unsigned vbHi = __shfl_sync(0xffffffff, unsigned(valBase >> 32), bit);
                const std::uint64_t valBase_b = (std::uint64_t(vbHi) << 32) | vbLo;
                const unsigned trans_b = __shfl_sync(0xffffffff, isTrans, bit);

                const std::uint16_t * __restrict__ colsPtr = trans_b ? transCols : residentCols;
                const float * __restrict__ probsPtr = trans_b ? transProbs : residentProbs;
                const std::uint32_t * __restrict__ p2c = posToCol2 + std::size_t(s2_b) * stridePos2;

                for (unsigned kBase = beg_b; kBase < end_b; kBase += 32) {
                    const unsigned k = kBase + lane;
                    if (k < end_b) {
                        const std::uint16_t r2 = colsPtr[valBase_b + k];
                        const std::uint32_t c2 = p2c[r2];
                        if (c2 >= tileLo && c2 < tileHi) {
                            const float p = probsPtr[valBase_b + k];
                            shRow[c2 - tileLo] = __fadd_rn(shRow[c2 - tileLo], p);
                        }
                    }
                    __syncwarp();
                }
            }
        }
    }

    for (unsigned c = lane; c < tileWidth; c += 32)
        postTile[c] = shRow[c];
}

} // namespace

void launchBuildPostTranspose(
    const BpTransJob *jobs, unsigned jobCount,
    const std::uint32_t *residentRowOffsets,
    const std::uint16_t *residentCols,
    const float *residentProbs,
    std::uint32_t *transRowOffsets,
    std::uint16_t *transCols,
    float *transProbs)
{
    if (jobCount) {
        transposePairsKernel<<<jobCount, 32>>>(
            jobs, residentRowOffsets, residentCols, residentProbs,
            transRowOffsets, transCols, transProbs);
        checkBpCuda(cudaGetLastError());
    }
}

bool launchBuildPostAccumulate(
    unsigned cols1, unsigned cols2,
    unsigned s1Start, unsigned batchN1, unsigned totalN1, unsigned n2,
    unsigned stridePos2, bool firstBatch,
    const std::int16_t *col1ToPos1,
    const std::uint32_t *posToCol2,
    const BpPairDesc *pairDescs,
    const std::uint32_t *residentRowOffsets,
    const std::uint16_t *residentCols,
    const float *residentProbs,
    const std::uint32_t *transRowOffsets,
    const std::uint16_t *transCols,
    const float *transProbs,
    float *post)
{
    if (!cols1 || !cols2)
        return true;
    const dim3 grid((cols1 + WarpsPerBlock - 1) / WarpsPerBlock,
                    (cols2 + TileCols - 1) / TileCols);
    accumulateBuildPostKernel<<<grid, WarpsPerBlock * 32>>>(
        cols1, cols2, s1Start, batchN1, totalN1, n2, stridePos2, firstBatch,
        col1ToPos1, posToCol2, pairDescs,
        residentRowOffsets, residentCols, residentProbs,
        transRowOffsets, transCols, transProbs, post);
    checkBpCuda(cudaGetLastError());
    return true;
}

} // namespace gpu_pairs

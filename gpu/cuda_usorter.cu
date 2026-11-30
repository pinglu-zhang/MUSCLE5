#include "cuda_usorter.h"
#include <cuda_runtime.h>
#include <climits>
#include <stdexcept>

namespace gpu_pairs {
namespace {

inline void checkKernel(cudaError_t status)
{
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

__global__ void scatterTargetWordsKernel(
    const USorterTargetTriple * __restrict__ triples,
    unsigned count,
    std::uint16_t * __restrict__ wordTargetCounts,
    std::size_t targetCap)
{
    const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count)
        return;
    const USorterTargetTriple t = triples[idx];
    wordTargetCounts[std::size_t(t.word) * targetCap + t.targetIdx] = t.mult;
}

__global__ void countWordsBatchKernel(
    const std::uint16_t * __restrict__ wordTargetCounts,
    std::size_t targetCap,
    unsigned indexSize,
    const std::uint32_t * __restrict__ qOffsets,
    const std::uint16_t * __restrict__ qWords,
    const std::uint16_t * __restrict__ qMults,
    std::uint32_t * __restrict__ outU)
{
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned q = blockIdx.y;
    if (t >= indexSize)
        return;

    const std::uint32_t beg = qOffsets[q];
    const std::uint32_t end = qOffsets[q + 1];
    std::uint32_t acc = 0;
    for (std::uint32_t k = beg; k < end; ++k) {
        const std::uint16_t w = qWords[k];
        const std::uint16_t m = qMults[k];
        const std::uint16_t c = wordTargetCounts[std::size_t(w) * targetCap + t];
        acc += std::uint32_t(m) * std::uint32_t(c);
    }
    outU[std::size_t(q) * indexSize + t] = acc;
}

// Per-query block (256 threads): finds maxU across [0, indexSize), computes
// baseMinU = max(1, maxU/2 - 1), and extracts all (count, targetIdx) >= baseMinU.
__global__ void extractQueryCandidatesKernel(
    const std::uint32_t * __restrict__ outU,
    unsigned indexSize,
    unsigned * __restrict__ outMaxU,
    unsigned * __restrict__ outCandCount,
    USorterGpuCand * __restrict__ outCands)
{
    __shared__ unsigned warpMax[8];
    __shared__ unsigned sMaxU;
    __shared__ unsigned sCount;

    const unsigned q = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const std::uint32_t * __restrict__ row = outU + std::size_t(q) * indexSize;

    unsigned localMax = 0u;
    for (unsigned t = tid; t < indexSize; t += 256u) {
        const unsigned v = row[t];
        if (v > localMax)
            localMax = v;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        const unsigned other = __shfl_down_sync(0xffffffffu, localMax, offset);
        if (other > localMax)
            localMax = other;
    }
    if ((tid & 31u) == 0u)
        warpMax[tid >> 5] = localMax;
    __syncthreads();

    if (tid == 0u) {
        unsigned m = warpMax[0];
        for (unsigned w = 1u; w < 8u; ++w)
            if (warpMax[w] > m)
                m = warpMax[w];
        sMaxU = m;
        sCount = 0u;
        outMaxU[q] = m;
    }
    __syncthreads();

    const unsigned maxU = sMaxU;
    if (maxU == 0u) {
        if (tid == 0u)
            outCandCount[q] = 0u;
        return;
    }

    const unsigned minU = (maxU / 2u > 1u) ? (maxU / 2u - 1u) : 1u;
    USorterGpuCand * __restrict__ dst = outCands + std::size_t(q) * kMaxUSorterGpuCands;

    for (unsigned t = tid; t < indexSize; t += 256u) {
        const unsigned v = row[t];
        if (v >= minU) {
            const unsigned pos = atomicAdd(&sCount, 1u);
            if (pos < kMaxUSorterGpuCands)
                dst[pos] = {v, t};
        }
    }
    __syncthreads();

    if (tid == 0u)
        outCandCount[q] = (sCount <= kMaxUSorterGpuCands) ? sCount : UINT_MAX;
}

} // namespace

void launchUSorterScatterTargetWords(
    const USorterTargetTriple *triples,
    unsigned count,
    std::uint16_t *wordTargetCounts,
    std::size_t targetCap)
{
    if (!count)
        return;
    scatterTargetWordsKernel<<<(count + 255u) / 256u, 256u>>>(
        triples, count, wordTargetCounts, targetCap);
    checkKernel(cudaGetLastError());
}

void launchUSorterCountWordsBatch(
    const std::uint16_t *wordTargetCounts,
    std::size_t targetCap,
    unsigned indexSize,
    unsigned queryCount,
    const std::uint32_t *qOffsets,
    const std::uint16_t *qWords,
    const std::uint16_t *qMults,
    std::uint32_t *outU)
{
    if (!indexSize || !queryCount)
        return;
    const dim3 grid((indexSize + 255u) / 256u, queryCount);
    countWordsBatchKernel<<<grid, 256u>>>(
        wordTargetCounts, targetCap, indexSize,
        qOffsets, qWords, qMults, outU);
    checkKernel(cudaGetLastError());
}

void launchUSorterExtractCandidates(
    const std::uint32_t *outU,
    unsigned indexSize,
    unsigned queryCount,
    unsigned *outMaxU,
    unsigned *outCandCount,
    USorterGpuCand *outCands)
{
    if (!queryCount)
        return;
    extractQueryCandidatesKernel<<<queryCount, 256u>>>(
        outU, indexSize, outMaxU, outCandCount, outCands);
    checkKernel(cudaGetLastError());
}

} // namespace gpu_pairs

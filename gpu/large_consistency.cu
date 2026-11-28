#include "large_consistency.h"
#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include <stdexcept>

namespace gpu_pairs {
namespace {

inline void checkCuda(cudaError_t status)
{
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

__global__ void expandKernel(const RowOffset * __restrict__ rows,
    const BridgeValue * __restrict__ values,
    float * __restrict__ dense, unsigned batchCols)
{
    const unsigned col = blockIdx.x;
    const RowOffset end = rows[col + 1];
    for (RowOffset i = rows[col] + threadIdx.x; i < end; i += blockDim.x) {
        const BridgeValue v = values[i];
        dense[std::size_t(v.residue) * batchCols + col] = v.p;
    }
}

__global__ void iotaKernel(std::uint32_t * __restrict__ out, unsigned count)
{
    const unsigned k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < count)
        out[k] = k;
}

__global__ void gatherSortedEdgesKernel(
    const std::uint32_t * __restrict__ origSorted,
    const std::uint16_t * __restrict__ gxIn,
    const float * __restrict__ pIn,
    std::uint16_t * __restrict__ gxSorted,
    float * __restrict__ pSorted,
    unsigned count)
{
    const unsigned s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s < count) {
        const std::uint32_t orig = origSorted[s];
        gxSorted[s] = gxIn[orig];
        pSorted[s] = pIn[orig];
    }
}

__global__ void ryRowStartsKernel(
    const std::uint32_t * __restrict__ rySorted,
    unsigned edgeCount,
    std::uint32_t * __restrict__ ryOffsets,
    unsigned slabResidues)
{
    const unsigned r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r > slabResidues)
        return;
    unsigned lo = 0, hi = edgeCount;
    while (lo < hi) {
        const unsigned mid = lo + ((hi - lo) >> 1);
        if (rySorted[mid] < r)
            lo = mid + 1;
        else
            hi = mid;
    }
    ryOffsets[r] = lo;
}

// Each warp owns one target residue ry in the slab and evaluates all batch
// edges ending at ry together. Every lane walks the identical (bridge, residue)
// list j = rows[ry]..rows[ry+1]-1, broadcasting values[j] and coalescing
// reads across the row dense[v.residue * batchCols + ...], while preserving
// the exact per-edge IEEE-754 __fmaf_rn accumulation sequence of ConsPair.
__global__ __launch_bounds__(128, 8)
void updateByTargetResidueKernel(
    const RowOffset * __restrict__ rows,
    const BridgeValue * __restrict__ values,
    const float * __restrict__ dense,
    unsigned batchCols,
    unsigned slabResidues,
    const std::uint32_t * __restrict__ ryOffsets,
    const std::uint16_t * __restrict__ gxSorted,
    const float * __restrict__ pSorted,
    const std::uint32_t * __restrict__ origSorted,
    float * __restrict__ outProb,
    float scale)
{
    const unsigned ry = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (ry >= slabResidues)
        return;
    const unsigned lane = threadIdx.x & 31;
    const unsigned sBegin = ryOffsets[ry];
    const unsigned sEnd = ryOffsets[ry + 1];
    if (sBegin == sEnd)
        return;

    const RowOffset jBegin = rows[ry];
    const RowOffset jEnd = rows[ry + 1];

    for (unsigned base = sBegin; base < sEnd; base += 128) {
        const unsigned rem = sEnd - base;
        if (rem <= 32) {
            const bool a0 = lane < rem;
            const unsigned c0 = a0 ? gxSorted[base + lane] : 0;
            float sum0 = a0 ? (2.0f * pSorted[base + lane]) : 0.0f;
            for (RowOffset j = jBegin; j < jEnd; ++j) {
                const BridgeValue v = values[j];
                if (a0) {
                    const float d0 = __ldg(dense + std::size_t(v.residue) * batchCols + c0);
                    sum0 = __fmaf_rn(d0, v.p, sum0);
                }
            }
            if (a0)
                outProb[origSorted[base + lane]] = __fmul_rn(sum0, scale);
        } else if (rem <= 64) {
            const unsigned c0 = gxSorted[base + lane];
            const bool a1 = (lane + 32) < rem;
            const unsigned c1 = a1 ? gxSorted[base + 32 + lane] : c0;
            float sum0 = 2.0f * pSorted[base + lane];
            float sum1 = a1 ? (2.0f * pSorted[base + 32 + lane]) : 0.0f;
            for (RowOffset j = jBegin; j < jEnd; ++j) {
                const BridgeValue v = values[j];
                const float * __restrict__ dRow = dense + std::size_t(v.residue) * batchCols;
                const float d0 = __ldg(dRow + c0);
                const float d1 = __ldg(dRow + c1);
                sum0 = __fmaf_rn(d0, v.p, sum0);
                sum1 = __fmaf_rn(d1, v.p, sum1);
            }
            outProb[origSorted[base + lane]] = __fmul_rn(sum0, scale);
            if (a1)
                outProb[origSorted[base + 32 + lane]] = __fmul_rn(sum1, scale);
        } else {
            const unsigned c0 = gxSorted[base + lane];
            const unsigned c1 = gxSorted[base + 32 + lane];
            const bool a2 = (lane + 64) < rem;
            const bool a3 = (lane + 96) < rem;
            const unsigned c2 = a2 ? gxSorted[base + 64 + lane] : c0;
            const unsigned c3 = a3 ? gxSorted[base + 96 + lane] : c0;
            float sum0 = 2.0f * pSorted[base + lane];
            float sum1 = 2.0f * pSorted[base + 32 + lane];
            float sum2 = a2 ? (2.0f * pSorted[base + 64 + lane]) : 0.0f;
            float sum3 = a3 ? (2.0f * pSorted[base + 96 + lane]) : 0.0f;
            for (RowOffset j = jBegin; j < jEnd; ++j) {
                const BridgeValue v = values[j];
                const float * __restrict__ dRow = dense + std::size_t(v.residue) * batchCols;
                const float d0 = __ldg(dRow + c0);
                const float d1 = __ldg(dRow + c1);
                const float d2 = __ldg(dRow + c2);
                const float d3 = __ldg(dRow + c3);
                sum0 = __fmaf_rn(d0, v.p, sum0);
                sum1 = __fmaf_rn(d1, v.p, sum1);
                sum2 = __fmaf_rn(d2, v.p, sum2);
                sum3 = __fmaf_rn(d3, v.p, sum3);
            }
            outProb[origSorted[base + lane]] = __fmul_rn(sum0, scale);
            outProb[origSorted[base + 32 + lane]] = __fmul_rn(sum1, scale);
            if (a2)
                outProb[origSorted[base + 64 + lane]] = __fmul_rn(sum2, scale);
            if (a3)
                outProb[origSorted[base + 96 + lane]] = __fmul_rn(sum3, scale);
        }
    }
}

} // namespace

std::size_t largeSortScratchBytes(unsigned maxEdges, unsigned endBit)
{
    std::size_t bytes = 0;
    checkCuda(cub::DeviceRadixSort::SortPairs<std::uint32_t, std::uint32_t>(
        nullptr, bytes, nullptr, nullptr, nullptr, nullptr, int(maxEdges), 0, int(endBit)));
    return bytes ? bytes : 16;
}

void expandLargeRows(const RowOffset *rows, const BridgeValue *values,
    float *dense, unsigned batchCols, unsigned leftResidues, cudaStream_t stream)
{
    if (leftResidues)
        expandKernel<<<leftResidues, 256, 0, stream>>>(rows, values, dense, batchCols);
}

void runLargeEdgeBatch(
    const RowOffset *rows, const BridgeValue *values,
    const float *dense, unsigned batchCols, unsigned slabResidues,
    unsigned edgeCount, unsigned endBit,
    void *sortScratch, std::size_t sortScratchBytes,
    std::uint32_t *ryIn, std::uint32_t *origIn,
    std::uint32_t *rySorted, std::uint32_t *origSorted,
    const std::uint16_t *gxIn, std::uint16_t *gxSorted,
    float *pInOut, float *pSorted,
    std::uint32_t *ryOffsets, float scale, cudaStream_t stream)
{
    if (!edgeCount)
        return;
    iotaKernel<<<(edgeCount + 255) / 256, 256, 0, stream>>>(origIn, edgeCount);
    checkCuda(cub::DeviceRadixSort::SortPairs(
        sortScratch, sortScratchBytes,
        ryIn, rySorted, origIn, origSorted,
        int(edgeCount), 0, int(endBit), stream));
    gatherSortedEdgesKernel<<<(edgeCount + 255) / 256, 256, 0, stream>>>(
        origSorted, gxIn, pInOut, gxSorted, pSorted, edgeCount);
    ryRowStartsKernel<<<(slabResidues + 256) / 256, 256, 0, stream>>>(
        rySorted, edgeCount, ryOffsets, slabResidues);
    if (slabResidues) {
        updateByTargetResidueKernel<<<(slabResidues + 3) / 4, 128, 0, stream>>>(
            rows, values, dense, batchCols, slabResidues,
            ryOffsets, gxSorted, pSorted, origSorted, pInOut, scale);
    }
    checkCuda(cudaGetLastError());
}

} // namespace gpu_pairs

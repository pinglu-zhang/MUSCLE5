#include "cuda_transaln_kernels.h"
#include <cuda_runtime.h>
#include <stdexcept>

namespace gpu_pairs {
namespace {

inline void checkKernel(cudaError_t status)
{
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

__global__ void computeMaxInsertsKernel(
    const char * __restrict__ msaChars,
    unsigned msaCols,
    unsigned freshCount,
    const unsigned * __restrict__ freshToMsa,
    const unsigned * __restrict__ freshLens,
    const std::size_t * __restrict__ pwOffsets,
    const char * __restrict__ pwChars,
    unsigned * __restrict__ maxInserts,
    unsigned * __restrict__ errCode)
{
    const unsigned f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= freshCount)
        return;

    const unsigned msaIdx = freshToMsa[f];
    const char *msRow = msaChars + std::size_t(msaIdx) * msaCols;
    const std::size_t beg = pwOffsets[f];
    const std::size_t end = pwOffsets[f + 1u];
    const unsigned freshLen = freshLens[f];

    unsigned msaCol = 0u;
    unsigned curIns = 0u;
    unsigned fCount = 0u;

    for (std::size_t p = beg; p < end; ++p) {
        const char c = pwChars[p];
        if (c == 'B' || c == 'Y') {
            curIns = 0u;
            while (msaCol < msaCols && msRow[msaCol] == '-')
                ++msaCol;
            if (msaCol >= msaCols) {
                atomicExch(errCode, 1u);
                return;
            }
            if (c == 'B')
                ++fCount;
            ++msaCol;
        } else if (c == 'X') {
            ++curIns;
            atomicMax(&maxInserts[msaCol], curIns);
            ++fCount;
        } else {
            atomicExch(errCode, 2u);
            return;
        }
    }

    while (msaCol < msaCols) {
        if (msRow[msaCol] != '-') {
            atomicExch(errCode, 3u);
            return;
        }
        ++msaCol;
    }

    if (fCount != freshLen) {
        atomicExch(errCode, 4u);
        return;
    }
}

__global__ void expandMsaSlabKernel(
    const char * __restrict__ msaChars,
    unsigned msaCols,
    unsigned extCols,
    unsigned rowStart,
    unsigned slabRows,
    const unsigned * __restrict__ backboneExtCol,
    char * __restrict__ outSlab)
{
    const unsigned col = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned r = blockIdx.y;
    if (col >= msaCols || r >= slabRows)
        return;
    const char ch = msaChars[std::size_t(rowStart + r) * msaCols + col];
    if (ch != '-')
        outSlab[std::size_t(r) * extCols + backboneExtCol[col]] = ch;
}

__global__ void expandFreshSlabKernel(
    const char * __restrict__ msaChars,
    unsigned msaCols,
    unsigned extCols,
    unsigned freshStart,
    unsigned slabRows,
    const unsigned * __restrict__ freshToMsa,
    const std::size_t * __restrict__ freshCharOffsets,
    const char * __restrict__ freshChars,
    const std::size_t * __restrict__ pwOffsets,
    const char * __restrict__ pwChars,
    const unsigned * __restrict__ insSlotStart,
    const unsigned * __restrict__ backboneExtCol,
    char * __restrict__ outSlab)
{
    const unsigned r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= slabRows)
        return;

    const unsigned f = freshStart + r;
    const unsigned msaIdx = freshToMsa[f];
    const char *msRow = msaChars + std::size_t(msaIdx) * msaCols;
    const char *fSeq = freshChars + freshCharOffsets[f];
    const std::size_t pwBeg = pwOffsets[f];
    const std::size_t pwEnd = pwOffsets[f + 1u];
    char *dst = outSlab + std::size_t(r) * extCols;

    unsigned msaCol = 0u;
    unsigned curIns = 0u;
    unsigned fPos = 0u;

    for (std::size_t p = pwBeg; p < pwEnd; ++p) {
        const char c = pwChars[p];
        if (c == 'B' || c == 'Y') {
            curIns = 0u;
            while (msRow[msaCol] == '-')
                ++msaCol;
            if (c == 'B')
                dst[backboneExtCol[msaCol]] = fSeq[fPos++];
            ++msaCol;
        } else {
            dst[insSlotStart[msaCol] + curIns] = fSeq[fPos++];
            ++curIns;
        }
    }
}

} // namespace

void launchTransAlnComputeMaxInserts(
    const char *msaChars,
    unsigned msaCols,
    unsigned freshCount,
    const unsigned *freshToMsa,
    const unsigned *freshLens,
    const std::size_t *pwOffsets,
    const char *pwChars,
    unsigned *maxInserts,
    unsigned *errCode)
{
    if (!freshCount)
        return;
    computeMaxInsertsKernel<<<(freshCount + 255u) / 256u, 256u>>>(
        msaChars, msaCols, freshCount, freshToMsa, freshLens,
        pwOffsets, pwChars, maxInserts, errCode);
    checkKernel(cudaGetLastError());
}

void launchTransAlnExpandMsaSlab(
    const char *msaChars,
    unsigned msaCols,
    unsigned extCols,
    unsigned rowStart,
    unsigned slabRows,
    const unsigned *backboneExtCol,
    char *outSlab,
    cudaStream_t stream)
{
    if (!msaCols || !slabRows)
        return;
    const dim3 grid((msaCols + 255u) / 256u, slabRows);
    expandMsaSlabKernel<<<grid, 256u, 0, stream>>>(
        msaChars, msaCols, extCols, rowStart, slabRows, backboneExtCol, outSlab);
    checkKernel(cudaGetLastError());
}

void launchTransAlnExpandFreshSlab(
    const char *msaChars,
    unsigned msaCols,
    unsigned extCols,
    unsigned freshStart,
    unsigned slabRows,
    const unsigned *freshToMsa,
    const std::size_t *freshCharOffsets,
    const char *freshChars,
    const std::size_t *pwOffsets,
    const char *pwChars,
    const unsigned *insSlotStart,
    const unsigned *backboneExtCol,
    char *outSlab,
    cudaStream_t stream)
{
    if (!slabRows)
        return;
    expandFreshSlabKernel<<<(slabRows + 255u) / 256u, 256u, 0, stream>>>(
        msaChars, msaCols, extCols, freshStart, slabRows,
        freshToMsa, freshCharOffsets, freshChars,
        pwOffsets, pwChars, insSlotStart, backboneExtCol, outSlab);
    checkKernel(cudaGetLastError());
}

} // namespace gpu_pairs

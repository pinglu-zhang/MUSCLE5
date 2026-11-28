#pragma once
#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace gpu_pairs {
struct BridgeValue {
    std::uint32_t residue;
    float p;
};
using RowOffset = std::uint64_t;

std::size_t largeSortScratchBytes(unsigned maxEdges, unsigned endBit);

void expandLargeRows(const RowOffset *rows, const BridgeValue *values,
    float *dense, unsigned batchCols, unsigned leftResidues, cudaStream_t stream = nullptr);

void runLargeEdgeBatch(
    const RowOffset *rows, const BridgeValue *values,
    const float *dense, unsigned batchCols, unsigned slabResidues,
    unsigned edgeCount, unsigned endBit,
    void *sortScratch, std::size_t sortScratchBytes,
    std::uint32_t *ryIn, std::uint32_t *origIn,
    std::uint32_t *rySorted, std::uint32_t *origSorted,
    const std::uint16_t *gxIn, std::uint16_t *gxSorted,
    float *pInOut, float *pSorted,
    std::uint32_t *ryOffsets, float scale, cudaStream_t stream = nullptr);
}

class MPCFlat;
bool CudaLargeConsistency(MPCFlat &m);

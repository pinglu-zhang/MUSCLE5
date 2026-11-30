#pragma once
#include <cuda_runtime_api.h>
#include <cstddef>

namespace gpu_pairs {

void launchTransAlnComputeMaxInserts(
    const char *msaChars,
    unsigned msaCols,
    unsigned freshCount,
    const unsigned *freshToMsa,
    const unsigned *freshLens,
    const std::size_t *pwOffsets,
    const char *pwChars,
    unsigned *maxInserts,
    unsigned *errCode);

void launchTransAlnExpandMsaSlab(
    const char *msaChars,
    unsigned msaCols,
    unsigned extCols,
    unsigned rowStart,
    unsigned slabRows,
    const unsigned *backboneExtCol,
    char *outSlab,
    cudaStream_t stream = nullptr);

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
    cudaStream_t stream = nullptr);

} // namespace gpu_pairs

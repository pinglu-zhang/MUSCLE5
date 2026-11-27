#pragma once
#include <cstddef>
#include <cstdint>

namespace gpu_pairs {

struct alignas(16) BpPairDesc {
    std::uint64_t valBase;
    std::uint64_t rowBaseAndFlag;
};

struct BpTransJob {
    std::uint64_t srcValBase;
    std::uint64_t srcRowBase;
    std::uint64_t dstValBase;
    std::uint32_t dstRowBase;
    std::uint16_t lv;
    std::uint16_t lu;
};

void launchBuildPostTranspose(
    const BpTransJob *jobs, unsigned jobCount,
    const std::uint32_t *residentRowOffsets,
    const std::uint16_t *residentCols,
    const float *residentProbs,
    std::uint32_t *transRowOffsets,
    std::uint16_t *transCols,
    float *transProbs);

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
    float *post);

} // namespace gpu_pairs

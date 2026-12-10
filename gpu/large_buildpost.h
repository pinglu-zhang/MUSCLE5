#pragma once
#include <cstddef>
#include <cstdint>

namespace gpu_pairs {

struct Entry;

struct alignas(16) BpPairDesc {
    std::uint64_t valBase;
    std::uint64_t rowBaseAndFlag;
};

struct BpScatterInput {
    const unsigned *sequenceIds1, *sequenceIds2;
    const std::uint16_t *lengths;
    const std::uint64_t *valuesBase, *rowsBase, *transRowsBase;
    const unsigned *map1, *map2;
    const unsigned *rows, *transRows;
    const std::uint16_t *cols, *transCols;
    const float *probs, *transProbs;
    unsigned seqCount, n2, cols2, stride;
};

void launchOrderedProfileRows(BpScatterInput input, const std::int16_t *positions,
    unsigned n1, unsigned rows, float *post);

std::size_t buildPostSortBytes(unsigned count, int bits);
void scatterBuildPost(const BpScatterInput &input, std::size_t firstPair, unsigned pairCount,
    const unsigned *starts, unsigned *keys, float *values, unsigned *sortedKeys, float *sortedValues,
    unsigned count, int bits, void *scratch, std::size_t scratchBytes, float *post);

struct BpTransJob {
    std::uint64_t srcValBase;
    std::uint64_t srcRowBase;
    std::uint64_t dstValBase;
    std::uint64_t dstRowBase;
    std::uint16_t lv;
    std::uint16_t lu;
    std::uint32_t pad;
};

struct BpRetainedPair {
    std::uint64_t dstValBase;
    std::uint64_t dstRowBase;
    std::uint32_t consEdgeBase;
    std::uint32_t srcRowBase;
    std::uint32_t srcEntryBase;
    std::uint32_t lx;
};

void launchPopulateBuildPostChunk(
    const BpRetainedPair *pairs, unsigned pairCount,
    const unsigned *srcRows, const Entry *srcEntries,
    const float *consProbs,
    std::uint32_t *dstRowOffsets,
    std::uint16_t *dstCols,
    float *dstProbs);

void launchBuildPostTranspose(
    const BpTransJob *jobs, unsigned jobCount,
    unsigned maxSeqLen,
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

void launchBuildPostLeaf(unsigned lx, unsigned ly, const std::uint32_t *rows,
    const std::uint16_t *cols, const float *probs, float *post);

bool launchBuildPostAccumulateFull(
    unsigned seqCount,
    unsigned cols1, unsigned cols2,
    unsigned n1, unsigned n2,
    unsigned stridePos2,
    const unsigned *d_smi1,
    const unsigned *d_smi2,
    const std::int16_t *col1ToPos1,
    const std::uint32_t *posToCol2,
    const std::uint64_t *d_pairValBase,
    const std::uint64_t *d_pairRowBase,
    const std::uint64_t *d_pairTransRowBase,
    const std::uint32_t *residentRowOffsets,
    const std::uint16_t *residentCols,
    const float *residentProbs,
    const std::uint32_t *fullTransRowOffsets,
    const std::uint16_t *fullTransCols,
    const float *fullTransProbs,
    float *post);

} // namespace gpu_pairs

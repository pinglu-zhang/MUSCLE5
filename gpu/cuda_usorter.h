#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

class USorter;

constexpr unsigned kMaxUSorterGpuCands = 64;

struct USorterGpuCand {
    std::uint32_t count;
    std::uint32_t targetIdx;
};

namespace gpu_pairs {

struct USorterTargetTriple {
    std::uint32_t targetIdx;
    std::uint16_t word;
    std::uint16_t mult;
};

void launchUSorterScatterTargetWords(
    const USorterTargetTriple *triples,
    unsigned count,
    std::uint16_t *wordTargetCounts,
    std::size_t targetCap);

void launchUSorterCountWordsBatch(
    const std::uint16_t *wordTargetCounts,
    std::size_t targetCap,
    unsigned indexSize,
    unsigned queryCount,
    const std::uint32_t *qOffsets,
    const std::uint16_t *qWords,
    const std::uint16_t *qMults,
    std::uint32_t *outU);

void launchUSorterExtractCandidates(
    const std::uint32_t *outU,
    unsigned indexSize,
    unsigned queryCount,
    unsigned *outMaxU,
    unsigned *outCandCount,
    USorterGpuCand *outCands);

} // namespace gpu_pairs

bool CudaUSorterActive();
bool CudaUSorterSetBypass(bool bypass);
void CudaUSorterReset(const USorter *us);
void CudaUSorterReleaseAll();
void CudaUSorterAddSeq(const USorter *us, const unsigned char *seq, unsigned len, unsigned seqIndex);

bool CudaUSorterCountBatch(
    const USorter *us,
    const unsigned char * const *querySeqs,
    const unsigned *queryLens,
    unsigned queryCount,
    unsigned baseIndexSize,
    std::vector<std::uint32_t> &outCounts);

bool CudaUSorterCountAndExtractBatch(
    const USorter *us,
    const unsigned char * const *querySeqs,
    const unsigned *queryLens,
    unsigned queryCount,
    unsigned baseIndexSize,
    const std::uint32_t *&outCountsPtr,
    const unsigned *&outMaxUPtr,
    const unsigned *&outCandCountsPtr,
    const USorterGpuCand *&outCandsPtr);

const std::uint32_t *CudaUSorterEnsureHostCounts(
    const USorter *us,
    unsigned queryCount,
    unsigned baseIndexSize);

bool CudaUSorterSearchSingle(
    USorter &us,
    const unsigned char *seq,
    unsigned len,
    std::vector<unsigned> &topSeqIndexes,
    std::vector<unsigned> &topWordCounts,
    unsigned limit);

// Return the same qualifying prefix (including tie order) as stock USorter.
unsigned CudaRankWordCounts(const unsigned *counts, unsigned size, unsigned limit, unsigned *order);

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

constexpr unsigned WordTileSize = 512;
struct WordTile {
    const unsigned *offsets;
    const unsigned *postings;
};

void launchUSorterCountWordsBatch(const WordTile *tiles, unsigned indexSize, unsigned queryCount,
    const unsigned *offsets, const std::uint16_t *words, const std::uint16_t *mults, unsigned *counts);
void launchUSorterRank(const unsigned *counts, unsigned indexSize, unsigned queryCount,
    unsigned limit, USorterGpuCand *scratch, USorterGpuCand *ranked, const unsigned *overlaps = nullptr,
    const unsigned *added = nullptr, const unsigned *prefixes = nullptr, unsigned addedCount = 0);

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

// Return up to limit qualifying entries per query, in stock partition order.
bool CudaUSorterRankBatch(const USorter &us, const unsigned char *const *queries,
    const unsigned *lengths, unsigned count, unsigned limit, std::vector<USorterGpuCand> &ranks);
bool CudaUSorterRankAdded(const USorter &us, unsigned count, unsigned limit,
    const std::vector<unsigned> &overlaps, const std::vector<unsigned> &added,
    const std::vector<unsigned> &prefixes, std::vector<USorterGpuCand> &ranks);

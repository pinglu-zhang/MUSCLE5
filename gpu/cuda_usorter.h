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
    const unsigned *queries, unsigned *counts);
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
std::size_t CudaRankBatchSize(std::size_t targets);
bool CudaUSorterRankBatch(const USorter &us, const unsigned char *const *queries,
    const unsigned *lengths, unsigned count, unsigned limit, std::vector<USorterGpuCand> &ranks,
    const std::vector<unsigned> *packed = nullptr);
// All prefix revisions for a batch use the same intra-query overlap matrix.
bool CudaUSorterRankAdded(const USorter &us, unsigned count, unsigned limit,
    const std::vector<unsigned> &overlaps, const std::vector<unsigned> &added,
    const std::vector<unsigned> &prefixes, std::vector<USorterGpuCand> &ranks);

class MultiSequence;
bool CudaNormalizedRanks(const USorter &index, const MultiSequence &seqs,
    const std::vector<unsigned> &lengths, const std::vector<unsigned> &queries,
    unsigned limit, std::vector<std::vector<unsigned>> &ranks);

namespace gpu_pairs {
struct WordTarget {
    unsigned id, lengthIndex;
};
struct WordQuery {
    unsigned id, lengthIndex, first, end;
};
void launchNormalizedRanks(const std::size_t *offsets, const unsigned *postings,
    const WordTarget *targets, unsigned n, const float *scales, unsigned stride,
    const unsigned *words, const WordQuery *queries, unsigned count, unsigned limit,
    unsigned blocks, unsigned long long *counts, unsigned *touched, unsigned *out);
}

struct SparseDistEdge;
bool CudaProteinGuideScores(const std::vector<std::vector<unsigned char>> &letters, const int score[][21],
    const std::vector<SparseDistEdge> &edges, std::vector<int> &best);

namespace gpu_pairs {
struct GuidePair { unsigned x, y, index; };
void launchProteinGuide(const unsigned char *letters, const size_t *offsets,
    const int *score, const GuidePair *pairs, unsigned count, unsigned columns, int *best);
}

namespace gpu_pairs {
struct SeedHit { unsigned Seq, Pos; };
struct SeedWord { unsigned pos, first, count, span; };
void launchSeedRanks(const unsigned char *letters, const size_t *offsets, const int *score,
    const int *penalty, const SeedHit *index, const SeedWord *words, const unsigned *starts,
    unsigned n, unsigned limit, unsigned blocks, unsigned long long *best, unsigned *touched, unsigned *ranks);
}
bool CudaProteinGuideRows(const std::vector<std::vector<unsigned char>> &letters,
    const int score[][21], const std::vector<int> &penalty,
    const std::vector<std::vector<gpu_pairs::SeedHit>> &index, unsigned maxHits, unsigned limit,
    const std::vector<unsigned> &anchors, std::vector<std::vector<unsigned>> &rows);

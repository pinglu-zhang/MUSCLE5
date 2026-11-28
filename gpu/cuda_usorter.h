#pragma once
#include <cstdint>
#include <vector>

class USorter;

constexpr unsigned kMaxUSorterGpuCands = 512;

struct USorterGpuCand {
    std::uint32_t count;
    std::uint32_t targetIdx;
};

bool CudaUSorterActive();
void CudaUSorterSetBypass(bool bypass);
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

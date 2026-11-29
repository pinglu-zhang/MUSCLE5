#include "muscle.h"
#include "uclust.h"
#include "eacluster.h"
#include "sort.h"
#include "hmmrolling.h"
#include "cuda_clustering.h"
#include "cuda_usorter.h"
#include "cuda_pairs.h"
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <queue>
#include <unordered_map>
#ifdef __linux__
#include <sys/mman.h>
#endif

namespace {

constexpr unsigned kAminoWords = 8000;
constexpr unsigned kNucleoWords = 65536;

inline unsigned encodeAmino3(const byte *chars)
{
    const unsigned l0 = g_CharToLetter[char(chars[0])];
    const unsigned l1 = g_CharToLetter[char(chars[1])];
    const unsigned l2 = g_CharToLetter[char(chars[2])];
    if (l0 >= 20u || l1 >= 20u || l2 >= 20u)
        return UINT_MAX;
    return l0 * 400u + l1 * 20u + l2;
}

inline unsigned encodeNucleo8(const byte *chars)
{
    unsigned word = 0u;
    for (unsigned i = 0u; i < 8u; ++i) {
        const unsigned l = g_CharToLetter[char(chars[i])];
        if (l >= 4u)
            return UINT_MAX;
        word = (word << 2) | l;
    }
    return word;
}

inline bool supportedClustUSorter(const USorter &us, unsigned &wordLen, unsigned &dictSize)
{
    if (g_Alpha == ALPHA_Amino && us.m_WordLength == 3u && us.m_DictSize == kAminoWords) {
        wordLen = 3u;
        dictSize = kAminoWords;
        return true;
    }
    if (g_Alpha == ALPHA_Nucleo && us.m_WordLength == 8u && us.m_DictSize == kNucleoWords) {
        wordLen = 8u;
        dictSize = kNucleoWords;
        return true;
    }
    return false;
}

struct CompactSeqWords {
    std::vector<std::uint16_t> words;
    std::vector<std::uint16_t> mults;
};

void encodeDistinctWords(
    const byte *seq,
    unsigned len,
    unsigned wordLen,
    unsigned dictSize,
    std::vector<std::uint16_t> &scratch,
    CompactSeqWords &out)
{
    out.words.clear();
    out.mults.clear();
    if (len < wordLen)
        return;
    const unsigned wc = len + 1u - wordLen;
    for (unsigned i = 0; i < wc; ++i) {
        const unsigned w = (wordLen == 3u) ? encodeAmino3(seq + i) : encodeNucleo8(seq + i);
        if (w < dictSize) {
            if (scratch[w]++ == 0)
                out.words.push_back(std::uint16_t(w));
        }
    }
    out.mults.resize(out.words.size());
    for (std::size_t k = 0; k < out.words.size(); ++k) {
        const std::uint16_t w = out.words[k];
        out.mults[k] = scratch[w];
        scratch[w] = 0;
    }
}

void cpuCountAgainstUSorter(
    const USorter &us,
    const CompactSeqWords &qw,
    unsigned indexSize,
    std::uint32_t *outU)
{
    std::memset(outU, 0, indexSize * sizeof(std::uint32_t));
    for (std::size_t k = 0; k < qw.words.size(); ++k) {
        const unsigned w = qw.words[k];
        const std::uint32_t m = qw.mults[k];
        const auto &row = us.m_Rows[w];
        for (unsigned target : row)
            outU[target] += m;
    }
}

unsigned rankFromCounts(
    const USorter &us,
    const std::uint32_t *uRow,
    unsigned indexSize,
    unsigned limit,
    std::vector<unsigned> &orderScratch,
    std::vector<unsigned> &rankedSeqIndexes)
{
    rankedSeqIndexes.clear();
    if (!indexSize || !limit)
        return 1u;
    orderScratch.resize(indexSize);
    const unsigned count = std::min(indexSize, limit);
    if (count == indexSize)
        QuickSortOrderDesc(uRow, indexSize, orderScratch.data());
    else
        RankPrefixDescending(uRow, indexSize, count, orderScratch.data());

    const unsigned topWordCount = uRow[orderScratch[0]];
    if (topWordCount <= 1u)
        return 1u;
    unsigned minU = topWordCount / 2u > 1u ? (topWordCount / 2u - 1u) : 1u;
    for (unsigned i = 0; i < count; ++i) {
        const unsigned idx = orderScratch[i];
        const unsigned wc = uRow[idx];
        if (wc < minU)
            break;
        rankedSeqIndexes.push_back(us.m_IndexSeqIndexes[idx]);
    }
    return minU;
}

// Fast exact candidate ranking using GPU-extracted candidates >= baseMinU:
// When all candidates in the top `limit` prefix have strictly distinct counts
// (and strictly exceed the (limit+1)-th count), the ranked output is mathematically
// invariant under QuickSort pivot history and finishes in nanoseconds without
// touching the full `curIndexSize` array. Any tie falls back to `rankFromCounts`
// for 100% identical Hoare QuickSort tie-breaking.
bool tryRankFastFromExtracted(
    const USorter &us,
    unsigned baseIndexSize,
    unsigned baseMaxU,
    unsigned baseCandCount,
    const USorterGpuCand *baseCands,
    const std::vector<unsigned> &addedLocalIndices,
    const std::uint32_t *intraRow,
    unsigned limit,
    std::vector<USorterGpuCand> &candScratch,
    std::vector<unsigned> &rankedSeqIndexes,
    unsigned &outMinU)
{
    const unsigned curIndexSize = baseIndexSize + unsigned(addedLocalIndices.size());
    rankedSeqIndexes.clear();
    outMinU = 1u;
    if (!curIndexSize || !limit)
        return true;
    if (baseCandCount == UINT_MAX)
        return false;

    unsigned curMaxU = baseMaxU;
    for (unsigned loc : addedLocalIndices) {
        const unsigned v = intraRow[loc];
        if (v > curMaxU)
            curMaxU = v;
    }
    if (curMaxU <= 1u)
        return true;
    const unsigned curMinU = (curMaxU / 2u > 1u) ? (curMaxU / 2u - 1u) : 1u;
    outMinU = curMinU;

    candScratch.clear();
    for (unsigned i = 0; i < baseCandCount; ++i) {
        if (baseCands[i].count >= curMinU)
            candScratch.push_back(baseCands[i]);
    }
    for (std::size_t a = 0; a < addedLocalIndices.size(); ++a) {
        const unsigned v = intraRow[addedLocalIndices[a]];
        if (v >= curMinU)
            candScratch.push_back({v, baseIndexSize + unsigned(a)});
    }
    if (candScratch.empty())
        return true;

    std::sort(candScratch.begin(), candScratch.end(),
        [](const USorterGpuCand &a, const USorterGpuCand &b) {
            return a.count > b.count;
        });

    const unsigned cap = std::min(curIndexSize, limit);
    const unsigned take = std::min<unsigned>(unsigned(candScratch.size()), cap);
    bool hasTie = (candScratch.size() > cap && candScratch[cap - 1].count == candScratch[cap].count);
    for (unsigned i = 0; !hasTie && i + 1 < take; ++i) {
        if (candScratch[i].count == candScratch[i + 1].count)
            hasTie = true;
    }
    if (hasTie)
        return false;

    rankedSeqIndexes.resize(take);
    for (unsigned i = 0; i < take; ++i)
        rankedSeqIndexes[i] = us.m_IndexSeqIndexes[candScratch[i].targetIdx];
    return true;
}

unsigned rankFallbackWithAdded(
    const USorter &us,
    const std::uint32_t *baseURow,
    unsigned baseIndexSize,
    const std::vector<unsigned> &addedLocalIndices,
    const std::uint32_t *intraRow,
    unsigned limit,
    std::vector<std::uint32_t> &mergedUScratch,
    std::vector<unsigned> &orderScratch,
    std::vector<unsigned> &rankedSeqIndexes)
{
    const unsigned curIndexSize = baseIndexSize + unsigned(addedLocalIndices.size());
    if (addedLocalIndices.empty())
        return rankFromCounts(us, baseURow, baseIndexSize, limit, orderScratch, rankedSeqIndexes);
    mergedUScratch.resize(curIndexSize);
    if (baseIndexSize > 0)
        std::memcpy(mergedUScratch.data(), baseURow, baseIndexSize * sizeof(std::uint32_t));
    for (std::size_t a = 0; a < addedLocalIndices.size(); ++a)
        mergedUScratch[baseIndexSize + a] = intraRow[addedLocalIndices[a]];
    return rankFromCounts(us, mergedUScratch.data(), curIndexSize, limit, orderScratch, rankedSeqIndexes);
}

void computeIntraBatchCounts(
    unsigned count,
    const unsigned *queryLens,
    unsigned wordLen,
    const std::vector<CompactSeqWords> &batchWords,
    std::vector<std::vector<std::pair<unsigned, std::uint16_t>>> &wordPostings,
    std::vector<std::uint16_t> &touchedBatchWords,
    unsigned threads,
    std::vector<std::uint32_t> &intraCounts)
{
    intraCounts.assign(std::size_t(count) * count, 0u);
    touchedBatchWords.clear();
    for (unsigned i = 0; i < count; ++i) {
        if (queryLens[i] < wordLen)
            continue;
        const auto &bw = batchWords[i];
        for (std::size_t t = 0; t < bw.words.size(); ++t) {
            const std::uint16_t w = bw.words[t];
            if (wordPostings[w].empty())
                touchedBatchWords.push_back(w);
            wordPostings[w].push_back({i, bw.mults[t]});
        }
    }
#pragma omp parallel for num_threads(threads) schedule(static) if(count >= 32 && threads > 1)
    for (int j = 1; j < int(count); ++j) {
        if (queryLens[j] < wordLen)
            continue;
        std::uint32_t *row = intraCounts.data() + std::size_t(j) * count;
        const auto &qw = batchWords[j];
        for (std::size_t t = 0; t < qw.words.size(); ++t) {
            const std::uint16_t w = qw.words[t];
            const std::uint32_t qm = qw.mults[t];
            for (const auto &entry : wordPostings[w]) {
                if (entry.first >= unsigned(j))
                    break;
                row[entry.first] += qm * std::uint32_t(entry.second);
            }
        }
    }
    for (std::uint16_t w : touchedBatchWords)
        wordPostings[w].clear();
}

float scoreCentroidCpu(const Sequence &X, const Sequence &Y, float *work, std::string &path)
{
    const unsigned lx = X.GetLength();
    const unsigned ly = Y.GetLength();
    const std::size_t width = std::size_t(ly) + 1u;
    float *rows = work + (std::size_t(lx) + 1u) * width;
    char *tb = reinterpret_cast<char *>(rows + width * FWD_INSERT_FLOATS_PER_COLUMN);
    CalcCudaReferencePost(X.GetBytePtr(), lx, Y.GetBytePtr(), ly, work, false);
    return CalcAlnFlat(work, lx, ly, rows, tb, path) / std::min(lx, ly);
}

float scorePairCpuOnly(const Sequence &X, const Sequence &Y, float *work)
{
    const unsigned lx = X.GetLength();
    const unsigned ly = Y.GetLength();
    const std::size_t width = std::size_t(ly) + 1u;
    float *rows = work + (std::size_t(lx) + 1u + FWD_INSERT_FLOATS_PER_COLUMN) * width;
    CalcCudaReferencePost(X.GetBytePtr(), lx, Y.GetBytePtr(), ly, work, false);
    return CalcAlnScoreFlat(work, lx, ly, rows) / std::min(lx, ly);
}

inline std::uint64_t packPairKey(unsigned a, unsigned b)
{
    return (std::uint64_t(a) << 32) | std::uint64_t(b);
}

inline bool isUClustLenIncomp(unsigned lx, unsigned ly, unsigned med, bool tight)
{
    if (med == 0u)
        return false;
    if (!tight) {
        return ly >= med + 60u &&
            std::uint64_t(ly) * 5ULL > std::uint64_t(med) * 9ULL &&
            std::uint64_t(ly) * 5ULL > std::uint64_t(lx) * 8ULL;
    }
    if (std::uint64_t(ly) * 20ULL <= std::uint64_t(med) * 27ULL)
        return false;
    if (std::uint64_t(lx) * 4ULL >= std::uint64_t(med) * 3ULL)
        return ly >= lx + 20u && std::uint64_t(ly) * 4ULL > std::uint64_t(lx) * 5ULL;
    return ly >= med + 25u && std::uint64_t(ly) * 4ULL > std::uint64_t(med) * 5ULL;
}

inline bool hasAnyUClustLenIncomp(
    unsigned lx,
    unsigned med,
    bool tight,
    const std::vector<const Sequence *> &seqs,
    const std::vector<unsigned> &ranked)
{
    for (unsigned target : ranked) {
        if (isUClustLenIncomp(lx, seqs[target]->GetLength(), med, tight))
            return true;
    }
    return false;
}

inline void filterUClustLenIncompAndCap(
    unsigned lx,
    unsigned med,
    bool tight,
    unsigned limit,
    const std::vector<const Sequence *> &seqs,
    std::vector<unsigned> &ranked)
{
    unsigned out = 0u;
    for (unsigned target : ranked) {
        if (!isUClustLenIncomp(lx, seqs[target]->GetLength(), med, tight))
            ranked[out++] = target;
    }
    ranked.resize(std::min(out, limit));
}

inline void filterEAClusterMultiDom(
    const EACluster &EC,
    unsigned L,
    float minEA,
    std::vector<unsigned> &topSeqIndexes)
{
    if (!EC.m_MultiDomNorm || topSeqIndexes.size() <= 20u)
        return;
    auto isIncomp = [&](unsigned targetIdx) -> bool {
        const unsigned ly = EC.m_InputSeqs->GetSequence(targetIdx)->GetLength();
        const unsigned minL = std::min(L, ly);
        const unsigned maxL = std::max(L, ly);
        return IsMultiDomPairIncomp(L, ly, EC.m_MedSeqLen, EC.m_TightMultiDom) &&
            float(minL) <= minEA * float(maxL);
    };
    unsigned incompTop = 0u;
    for (unsigned i = 0u; i <= 20u; ++i) {
        if (isIncomp(topSeqIndexes[i]))
            ++incompTop;
    }
    if (incompTop >= 16u) {
        unsigned outCount = 0u;
        const unsigned rawCount = unsigned(topSeqIndexes.size());
        for (unsigned i = 0u; i < rawCount; ++i) {
            if (isIncomp(topSeqIndexes[i]))
                continue;
            topSeqIndexes[outCount++] = topSeqIndexes[i];
        }
        topSeqIndexes.resize(outCount);
    }
}

struct EACompletion {
    std::uint64_t Work;
    unsigned Rank;
    unsigned End;
    unsigned Worker;

    bool operator<(const EACompletion &other) const
    {
        if (Work != other.Work)
            return Work > other.Work;
        return Rank > other.Rank;
    }
};

} // namespace

bool CudaRunUClust(UClust &U, const std::vector<unsigned> &Order, unsigned maxRejects)
{
#if !defined(__linux__)
    (void)U; (void)Order; (void)maxRejects;
    return false;
#else
    const unsigned inputSeqCount = unsigned(Order.size());
    const bool forced = getenv("MUSCLE_CUDA_FORCE_CLUST") != nullptr;
    if ((inputSeqCount < 64 && !forced) || inputSeqCount == 0 || maxRejects == 0)
        return false;

    unsigned wordLen = 0, dictSize = 0;
    if (!supportedClustUSorter(U.m_US, wordLen, dictSize))
        return false;

    const unsigned requestedThreads = std::max(1u, GetRequestedThreadCount());
    std::vector<const Sequence *> seqs(inputSeqCount);
    unsigned longest = 0;
    for (unsigned i = 0; i < inputSeqCount; ++i) {
        seqs[i] = &GetGlobalInputSeqByLabel(U.m_InputSeqs->GetLabelStr(i));
        const unsigned len = seqs[i]->GetLength();
        if (len == 0 || len > 65535u)
            return false;
        longest = std::max(longest, len);
    }

    const std::size_t budgetFloats = (64ULL * 1024 * 1024) / sizeof(float);
    const std::uint64_t width = std::uint64_t(longest) + 1u;
    std::size_t cpuStride = 0;
    unsigned cpuWorkers = 0;
    float *cpuPages = nullptr;
    std::size_t cpuBytes = 0;
    if (width <= budgetFloats / width) {
        const std::size_t cells = std::size_t(width * width);
        cpuStride = cells + std::size_t(width) * FWD_INSERT_FLOATS_PER_COLUMN
            + (cells + sizeof(float) - 1u) / sizeof(float);
        cpuWorkers = std::min(requestedThreads, unsigned(budgetFloats / cpuStride));
        if (cpuWorkers >= 1) {
            cpuBytes = cpuWorkers * cpuStride * sizeof(float);
            void *p = mmap(nullptr, cpuBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p != MAP_FAILED)
                cpuPages = static_cast<float *>(p);
        }
    }
    struct MmapGuard {
        float *p;
        std::size_t bytes;
        ~MmapGuard() { if (p) munmap(p, bytes); CudaReleaseSeqCache(); }
    } guard{cpuPages, cpuBytes};

    struct SeqCacheScopeGuard {
        ~SeqCacheScopeGuard() { CudaReleaseSeqCache(); }
    } seqCacheGuard;
    const bool verify = getenv("MUSCLE_CUDA_VERIFY") != nullptr;
    const float minEE = 1.0f - U.m_MinEA;
    const bool useLenGuard = U.m_LenGuard && U.m_MedSeqLen > 0u;
    const unsigned medSeqLen = U.m_MedSeqLen;
    const bool tightLenGuard = U.m_TightLenGuard;
    const unsigned wideLimit = (maxRejects <= UINT_MAX / 8u) ? (maxRejects * 8u) : UINT_MAX;
    unsigned centroidCount = 0;
    unsigned memberCount = 0;
    uint lastLength = UINT_MAX;

    constexpr unsigned kBatchSize = 128;
    std::vector<CompactSeqWords> batchWords(kBatchSize);
    std::vector<std::vector<std::uint16_t>> threadScratch(requestedThreads, std::vector<std::uint16_t>(dictSize, 0));
    std::vector<std::vector<unsigned>> threadOrder(requestedThreads);
    std::vector<std::vector<USorterGpuCand>> threadCandScratch(requestedThreads);
    std::vector<std::vector<std::uint32_t>> threadMergedScratch(requestedThreads);

    std::vector<const byte *> queryPtrs(kBatchSize);
    std::vector<unsigned> queryLens(kBatchSize);
    std::vector<std::uint32_t> batchUCpu;
    std::vector<std::vector<unsigned>> initTried(kBatchSize);
    std::vector<unsigned> initMinU(kBatchSize, 1u);

    std::vector<std::vector<std::pair<unsigned, std::uint16_t>>> wordPostings(dictSize);
    std::vector<std::uint16_t> touchedBatchWords;
    touchedBatchWords.reserve(8000);

    std::unordered_map<std::uint64_t, unsigned> pairLookup;
    pairLookup.reserve(kBatchSize * maxRejects * 4u);
    std::vector<std::pair<unsigned, unsigned>> gpuPairs;
    std::vector<byte> gpuDone;
    std::vector<float> gpuScores;
    std::vector<std::string> gpuPaths;
    std::vector<std::uint32_t> intraCounts;

    unsigned k = 0;
    while (k < inputSeqCount) {
        if (U.m_CentroidSeqIndexes.empty()) {
            const unsigned seqIndex = Order[k];
            const unsigned len = U.m_InputSeqs->GetSeqLength(seqIndex);
            asserta(len <= lastLength);
            lastLength = len;
            ProgressStep(k, inputSeqCount, "UCLUST %u seqs EE<%.2f, %u centroids, %u members",
                inputSeqCount, minEE, centroidCount, memberCount);
            U.m_CentroidSeqIndexes.push_back(seqIndex);
            U.AddSeqToIndex(seqIndex);
            ++centroidCount;
            U.m_SeqIndexToPath[seqIndex].clear();
            U.m_SeqIndexToCentroidSeqIndex[seqIndex] = seqIndex;
            ++k;
            continue;
        }

        const unsigned batchStart = k;
        const unsigned count = std::min(kBatchSize, inputSeqCount - batchStart);
        const unsigned baseUSIndexSize = unsigned(U.m_US.m_IndexSeqIndexes.size());

        for (unsigned j = 0; j < count; ++j) {
            const unsigned q = Order[batchStart + j];
            queryPtrs[j] = seqs[q]->GetBytePtr();
            queryLens[j] = seqs[q]->GetLength();
        }

#pragma omp parallel for num_threads(requestedThreads) schedule(static) if(count >= 16 && requestedThreads > 1)
        for (int j = 0; j < int(count); ++j) {
            const int tid = omp_get_thread_num();
            encodeDistinctWords(queryPtrs[j], queryLens[j], wordLen, dictSize, threadScratch[tid], batchWords[j]);
        }

        const std::uint32_t *baseUPtr = nullptr;
        const unsigned *baseMaxUPtr = nullptr;
        const unsigned *baseCandCntPtr = nullptr;
        const USorterGpuCand *baseCandsPtr = nullptr;
        const bool useGpu = CudaDeviceEligible();
        const unsigned minGpuUSIndex = CudaForceGpuKernels() ? 128u : 512u;
        bool countedOnGpu = false;
        if (useGpu && baseUSIndexSize >= minGpuUSIndex) {
            countedOnGpu = CudaUSorterCountAndExtractBatch(
                &U.m_US, queryPtrs.data(), queryLens.data(),
                count, baseUSIndexSize,
                baseUPtr, baseMaxUPtr, baseCandCntPtr, baseCandsPtr);
        }
        if (!countedOnGpu && baseUSIndexSize > 0) {
            batchUCpu.resize(std::size_t(count) * baseUSIndexSize);
#pragma omp parallel for num_threads(requestedThreads) schedule(static) if(count >= 8 && requestedThreads > 1)
            for (int j = 0; j < int(count); ++j) {
                cpuCountAgainstUSorter(U.m_US, batchWords[j], baseUSIndexSize,
                    batchUCpu.data() + std::size_t(j) * baseUSIndexSize);
            }
            baseUPtr = batchUCpu.data();
        }

        const std::vector<unsigned> emptyAdded;
        std::vector<byte> needFallback(count, 0);
        std::atomic<bool> anyFallback{false};
#pragma omp parallel for num_threads(requestedThreads) schedule(static) if(count >= 8 && requestedThreads > 1)
        for (int j = 0; j < int(count); ++j) {
            const int tid = omp_get_thread_num();
            initTried[j].clear();
            initMinU[j] = 1u;
            if (queryLens[j] >= wordLen && baseUSIndexSize > 0) {
                if (countedOnGpu) {
                    if (!tryRankFastFromExtracted(
                            U.m_US, baseUSIndexSize,
                            baseMaxUPtr[j], baseCandCntPtr[j],
                            baseCandsPtr + std::size_t(j) * kMaxUSorterGpuCands,
                            emptyAdded, nullptr, maxRejects,
                            threadCandScratch[tid], initTried[j], initMinU[j])) {
                        needFallback[j] = 1;
                        anyFallback.store(true, std::memory_order_relaxed);
                    } else if (useLenGuard && !initTried[j].empty() &&
                               hasAnyUClustLenIncomp(queryLens[j], medSeqLen, tightLenGuard, seqs, initTried[j])) {
                        unsigned dummyMin = 1u;
                        if (!tryRankFastFromExtracted(
                                U.m_US, baseUSIndexSize,
                                baseMaxUPtr[j], baseCandCntPtr[j],
                                baseCandsPtr + std::size_t(j) * kMaxUSorterGpuCands,
                                emptyAdded, nullptr, wideLimit,
                                threadCandScratch[tid], initTried[j], dummyMin)) {
                            needFallback[j] = 2;
                            anyFallback.store(true, std::memory_order_relaxed);
                        } else {
                            filterUClustLenIncompAndCap(queryLens[j], medSeqLen, tightLenGuard, maxRejects, seqs, initTried[j]);
                        }
                    }
                } else {
                    const std::uint32_t *uRow = baseUPtr + std::size_t(j) * baseUSIndexSize;
                    initMinU[j] = rankFromCounts(U.m_US, uRow, baseUSIndexSize,
                        maxRejects, threadOrder[tid], initTried[j]);
                    if (useLenGuard && !initTried[j].empty() &&
                        hasAnyUClustLenIncomp(queryLens[j], medSeqLen, tightLenGuard, seqs, initTried[j])) {
                        rankFromCounts(U.m_US, uRow, baseUSIndexSize,
                            wideLimit, threadOrder[tid], initTried[j]);
                        filterUClustLenIncompAndCap(queryLens[j], medSeqLen, tightLenGuard, maxRejects, seqs, initTried[j]);
                    }
                }
            }
        }
        if (anyFallback.load(std::memory_order_relaxed)) {
            if (!baseUPtr)
                baseUPtr = CudaUSorterEnsureHostCounts(&U.m_US, count, baseUSIndexSize);
#pragma omp parallel for num_threads(requestedThreads) schedule(static) if(count >= 8 && requestedThreads > 1)
            for (int j = 0; j < int(count); ++j) {
                if (!needFallback[j])
                    continue;
                const int tid = omp_get_thread_num();
                const std::uint32_t *uRow = baseUPtr + std::size_t(j) * baseUSIndexSize;
                if (needFallback[j] == 1) {
                    initMinU[j] = rankFromCounts(U.m_US, uRow, baseUSIndexSize,
                        maxRejects, threadOrder[tid], initTried[j]);
                    if (useLenGuard && !initTried[j].empty() &&
                        hasAnyUClustLenIncomp(queryLens[j], medSeqLen, tightLenGuard, seqs, initTried[j])) {
                        rankFromCounts(U.m_US, uRow, baseUSIndexSize,
                            wideLimit, threadOrder[tid], initTried[j]);
                        filterUClustLenIncompAndCap(queryLens[j], medSeqLen, tightLenGuard, maxRejects, seqs, initTried[j]);
                    }
                } else {
                    initMinU[j] = rankFromCounts(U.m_US, uRow, baseUSIndexSize,
                        wideLimit, threadOrder[tid], initTried[j]);
                    filterUClustLenIncompAndCap(queryLens[j], medSeqLen, tightLenGuard, maxRejects, seqs, initTried[j]);
                }
            }
        }

        computeIntraBatchCounts(count, queryLens.data(), wordLen, batchWords,
            wordPostings, touchedBatchWords, requestedThreads, intraCounts);

        gpuPairs.clear();
        pairLookup.clear();
        gpuDone.clear();
        gpuScores.clear();
        gpuPaths.clear();
        if (useGpu) {
            std::pair<std::uint32_t, unsigned> topIntra[16];
            for (unsigned j = 0; j < count; ++j) {
                const unsigned q = Order[batchStart + j];
                for (unsigned target : initTried[j]) {
                    const std::uint64_t key = packPairKey(q, target);
                    if (pairLookup.emplace(key, unsigned(gpuPairs.size())).second)
                        gpuPairs.emplace_back(q, target);
                }
                if (j > 0 && queryLens[j] >= wordLen) {
                    const std::uint32_t *row = intraCounts.data() + std::size_t(j) * count;
                    const unsigned minReq = std::max(1u, initMinU[j]);
                    unsigned nCand = 0;
                    const unsigned cap = std::min(maxRejects, 16u);
                    for (unsigned i = 0; i < j; ++i) {
                        const std::uint32_t c = row[i];
                        if (c < minReq || queryLens[i] < wordLen)
                            continue;
                        if (useLenGuard && isUClustLenIncomp(queryLens[j], queryLens[i], medSeqLen, tightLenGuard))
                            continue;
                        if (nCand < cap) {
                            topIntra[nCand++] = {c, i};
                            if (nCand == cap) {
                                std::sort(topIntra, topIntra + cap, [](const auto &a, const auto &b) {
                                    return a.first != b.first ? a.first > b.first : a.second < b.second;
                                });
                            }
                        } else if (c > topIntra[cap - 1].first) {
                            topIntra[cap - 1] = {c, i};
                            for (unsigned pos = cap - 1; pos > 0 && topIntra[pos].first > topIntra[pos - 1].first; --pos)
                                std::swap(topIntra[pos], topIntra[pos - 1]);
                        }
                    }
                    if (nCand < cap) {
                        std::sort(topIntra, topIntra + nCand, [](const auto &a, const auto &b) {
                            return a.first != b.first ? a.first > b.first : a.second < b.second;
                        });
                    }
                    for (unsigned r = 0; r < nCand; ++r) {
                        const unsigned target = Order[batchStart + topIntra[r].second];
                        const std::uint64_t key = packPairKey(q, target);
                        if (pairLookup.emplace(key, unsigned(gpuPairs.size())).second)
                            gpuPairs.emplace_back(q, target);
                    }
                }
            }
            if (!gpuPairs.empty())
                CudaCentroidTrials(seqs, gpuPairs, gpuDone, gpuScores, gpuPaths);
        }

        std::vector<unsigned> addedLocalIndices;
        addedLocalIndices.reserve(count);
        std::vector<USorterGpuCand> candBuf;
        std::vector<std::uint32_t> mergedU;
        std::vector<unsigned> orderBuf;
        std::vector<unsigned> ranked;
        std::vector<unsigned> missRanks;
        std::vector<float> missScores;
        std::vector<std::string> missPaths;

        for (unsigned j = 0; j < count; ++j, ++k) {
            const unsigned q = Order[k];
            const unsigned len = queryLens[j];
            asserta(len <= lastLength);
            lastLength = len;

            ProgressStep(k, inputSeqCount, "UCLUST %u seqs EE<%.2f, %u centroids, %u members",
                inputSeqCount, minEE, centroidCount, memberCount);

            const unsigned curUSIndexSize = unsigned(U.m_US.m_IndexSeqIndexes.size());
            asserta(curUSIndexSize == baseUSIndexSize + addedLocalIndices.size());

            if (len < wordLen || curUSIndexSize == 0) {
                ranked.clear();
            } else if (addedLocalIndices.empty()) {
                ranked = initTried[j];
            } else {
                const std::uint32_t *intraRow = intraCounts.data() + std::size_t(j) * count;
                auto rankWithLimit = [&](unsigned lim) {
                    unsigned dummyMinU = 1u;
                    bool fastOk = countedOnGpu && tryRankFastFromExtracted(
                        U.m_US, baseUSIndexSize,
                        baseMaxUPtr[j], baseCandCntPtr[j],
                        baseCandsPtr + std::size_t(j) * kMaxUSorterGpuCands,
                        addedLocalIndices, intraRow, lim,
                        candBuf, ranked, dummyMinU);
                    if (!fastOk) {
                        if (countedOnGpu && !baseUPtr && baseUSIndexSize > 0)
                            baseUPtr = CudaUSorterEnsureHostCounts(&U.m_US, count, baseUSIndexSize);
                        const std::uint32_t *uRow = baseUSIndexSize > 0
                            ? (baseUPtr + std::size_t(j) * baseUSIndexSize)
                            : nullptr;
                        rankFallbackWithAdded(U.m_US, uRow, baseUSIndexSize,
                            addedLocalIndices, intraRow, lim,
                            mergedU, orderBuf, ranked);
                    }
                };
                rankWithLimit(maxRejects);
                if (useLenGuard && !ranked.empty() &&
                    hasAnyUClustLenIncomp(len, medSeqLen, tightLenGuard, seqs, ranked)) {
                    rankWithLimit(wideLimit);
                    filterUClustLenIncompAndCap(len, medSeqLen, tightLenGuard, maxRejects, seqs, ranked);
                }
            }

            if (verify) {
                std::vector<unsigned> refRanked, refCounts;
                CudaUSorterSetBypass(true);
                U.m_US.SearchSeq(queryPtrs[j], len, refRanked, refCounts, maxRejects);
                if (useLenGuard && !refRanked.empty() &&
                    hasAnyUClustLenIncomp(len, medSeqLen, tightLenGuard, seqs, refRanked)) {
                    U.m_US.SearchSeq(queryPtrs[j], len, refRanked, refCounts, wideLimit);
                    filterUClustLenIncompAndCap(len, medSeqLen, tightLenGuard, maxRejects, seqs, refRanked);
                }
                CudaUSorterSetBypass(false);
                if (refRanked.size() > maxRejects)
                    refRanked.resize(maxRejects);
                if (refRanked != ranked)
                    Die("CUDA UClust ranking mismatch at k=%u (seq=%u)", k, q);
            }

            std::string &outPath = U.m_SeqIndexToPath[q];
            unsigned repSeqIndex = UINT_MAX;

            for (std::size_t r = 0; r < ranked.size(); ++r) {
                const unsigned target = ranked[r];
                const auto it = pairLookup.find(packPairKey(q, target));
                if (it != pairLookup.end() && it->second < gpuDone.size() && gpuDone[it->second]) {
                    if (gpuScores[it->second] >= U.m_MinEA) {
                        repSeqIndex = target;
                        outPath = gpuPaths[it->second];
                        break;
                    }
                    continue;
                }

                missRanks.clear();
                for (std::size_t r2 = r; r2 < ranked.size(); ++r2) {
                    const auto it2 = pairLookup.find(packPairKey(q, ranked[r2]));
                    if (it2 == pairLookup.end() || it2->second >= gpuDone.size() || !gpuDone[it2->second])
                        missRanks.push_back(unsigned(r2));
                }
                if (cpuPages && cpuWorkers >= 2 && missRanks.size() >= 2) {
                    const unsigned wave = std::min<unsigned>(unsigned(missRanks.size()), cpuWorkers);
                    missScores.resize(wave);
                    missPaths.resize(wave);
#pragma omp parallel for num_threads(wave) schedule(static)
                    for (int m = 0; m < int(wave); ++m) {
                        const unsigned tgt = ranked[missRanks[m]];
                        missScores[m] = scoreCentroidCpu(*seqs[q], *seqs[tgt],
                            cpuPages + std::size_t(m) * cpuStride, missPaths[m]);
                    }
                    unsigned mCursor = 0;
                    bool hitFound = false;
                    for (; r < ranked.size(); ++r) {
                        const unsigned tgt = ranked[r];
                        const auto it2 = pairLookup.find(packPairKey(q, tgt));
                        if (it2 != pairLookup.end() && it2->second < gpuDone.size() && gpuDone[it2->second]) {
                            if (gpuScores[it2->second] >= U.m_MinEA) {
                                repSeqIndex = tgt;
                                outPath = gpuPaths[it2->second];
                                hitFound = true;
                                break;
                            }
                        } else {
                            if (mCursor >= wave)
                                break;
                            const float sc = missScores[mCursor];
                            if (sc >= U.m_MinEA) {
                                repSeqIndex = tgt;
                                outPath.swap(missPaths[mCursor]);
                                hitFound = true;
                                break;
                            }
                            ++mCursor;
                        }
                    }
                    if (hitFound)
                        break;
                    --r;
                } else {
                    float sc = cpuPages
                        ? scoreCentroidCpu(*seqs[q], *seqs[target], cpuPages, outPath)
                        : U.AlignSeqPair(q, target, outPath);
                    if (sc >= U.m_MinEA) {
                        repSeqIndex = target;
                        break;
                    }
                }
            }

            if (repSeqIndex == UINT_MAX) {
                U.m_CentroidSeqIndexes.push_back(q);
                const unsigned beforeUS = unsigned(U.m_US.m_IndexSeqIndexes.size());
                U.AddSeqToIndex(q);
                if (U.m_US.m_IndexSeqIndexes.size() > beforeUS)
                    addedLocalIndices.push_back(j);
                ++centroidCount;
                repSeqIndex = q;
                outPath.clear();
            } else {
                ++memberCount;
            }
            U.m_SeqIndexToCentroidSeqIndex[q] = repSeqIndex;
        }
    }
    return true;
#endif
}

bool CudaRunEACluster(EACluster &EC, float minEA)
{
    const unsigned inputSeqCount = EC.m_InputSeqs->GetSeqCount();
    const bool forced = getenv("MUSCLE_CUDA_FORCE_CLUST") != nullptr;
    if ((inputSeqCount < 64 && !forced) || inputSeqCount == 0)
        return false;

    unsigned wordLen = 0, dictSize = 0;
    if (!supportedClustUSorter(EC.m_US, wordLen, dictSize))
        return false;

    const unsigned threadCount = std::max(1u, GetRequestedThreadCount());
    std::vector<const Sequence *> seqs(inputSeqCount);
    unsigned longest = 0;
    for (unsigned i = 0; i < inputSeqCount; ++i) {
        seqs[i] = GetSequenceByGlobalLabel(EC.m_InputSeqs->GetLabelStr(i));
        if (!seqs[i] || seqs[i]->GetLength() == 0 || seqs[i]->GetLength() > 65535u)
            return false;
        longest = std::max(longest, seqs[i]->GetLength());
    }

#ifdef __linux__
    const std::size_t budgetFloats = (64ULL * 1024 * 1024) / sizeof(float);
    const std::uint64_t width = std::uint64_t(longest) + 1u;
    std::size_t cpuStride = 0;
    unsigned cpuWorkers = 0;
    float *cpuPages = nullptr;
    std::size_t cpuBytes = 0;
    if (width <= budgetFloats / width) {
        cpuStride = std::size_t((width + FWD_INSERT_FLOATS_PER_COLUMN + 2u) * width);
        cpuWorkers = std::min(threadCount, unsigned(budgetFloats / cpuStride));
        if (cpuWorkers >= 1) {
            cpuBytes = cpuWorkers * cpuStride * sizeof(float);
            void *p = mmap(nullptr, cpuBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p != MAP_FAILED)
                cpuPages = static_cast<float *>(p);
        }
    }
    struct EaMmapGuard {
        float *p;
        std::size_t bytes;
        ~EaMmapGuard() { if (p) munmap(p, bytes); }
    } eaGuard{cpuPages, cpuBytes};
#else
    float *cpuPages = nullptr;
    std::size_t cpuStride = 0;
    unsigned cpuWorkers = 0;
#endif

    struct SeqCacheScopeGuard {
        ~SeqCacheScopeGuard() { CudaReleaseSeqCache(); }
    } seqCacheGuard;
    const bool verify = getenv("MUSCLE_CUDA_VERIFY") != nullptr;
    const float minEE = 1.0f - minEA;
    unsigned clusterCount = 0;
    unsigned memberCount = 0;

    std::unordered_map<std::uint64_t, float> scoreCache;
    scoreCache.reserve(std::min<std::size_t>(std::size_t(inputSeqCount) * 48u, 1024ULL * 1024));

    constexpr unsigned kMaxBatch = 128;
    std::vector<CompactSeqWords> batchWords(kMaxBatch);
    std::vector<std::vector<std::uint16_t>> threadScratch(threadCount, std::vector<std::uint16_t>(dictSize, 0));
    std::vector<std::vector<unsigned>> threadOrder(threadCount);
    std::vector<std::vector<USorterGpuCand>> threadCandScratch(threadCount);
    std::vector<std::vector<std::uint32_t>> threadMergedScratch(threadCount);

    std::vector<const byte *> queryPtrs(kMaxBatch);
    std::vector<unsigned> queryLens(kMaxBatch);
    std::vector<std::uint32_t> batchUCpu;
    std::vector<std::vector<unsigned>> topLists(kMaxBatch);
    std::vector<unsigned> initMinU(kMaxBatch, 1u);

    std::vector<std::vector<std::pair<unsigned, std::uint16_t>>> wordPostings(dictSize);
    std::vector<std::uint16_t> touchedBatchWords;
    touchedBatchWords.reserve(8000);
    std::vector<std::uint32_t> intraCounts;

    std::vector<std::pair<unsigned, unsigned>> gpuPairs;
    std::vector<byte> gpuDone;
    std::vector<float> gpuScores;

    unsigned seqIndex = 0;
    while (seqIndex < inputSeqCount) {
        if (EC.m_CentroidSeqIndexes.empty()) {
            ProgressStep(seqIndex, inputSeqCount,
                "UCLUST %u seqs EE<%.2f, %u centroids, %u members",
                inputSeqCount, minEE, clusterCount, memberCount);
            EC.m_SeqIndexToCentroidIndex[seqIndex] = 0;
            EC.m_CentroidSeqIndexes.push_back(seqIndex);
            EC.m_CentroidIndexToSeqIndexes.push_back({seqIndex});
            ++clusterCount;
            uint L = 0;
            const byte *byteSeq = EC.m_InputSeqs->GetByteSeq(seqIndex, L);
            EC.m_US.AddSeq(byteSeq, L, seqIndex);
            EC.Validate();
            ++seqIndex;
            continue;
        }

        const unsigned batchStart = seqIndex;
        const unsigned baseUSIndexSize = unsigned(EC.m_US.m_IndexSeqIndexes.size());
        const unsigned batchCap = (baseUSIndexSize < 16u) ? 32u : kMaxBatch;
        const unsigned count = std::min(batchCap, inputSeqCount - batchStart);

        for (unsigned j = 0; j < count; ++j) {
            uint L = 0;
            queryPtrs[j] = EC.m_InputSeqs->GetByteSeq(batchStart + j, L);
            queryLens[j] = L;
        }

#pragma omp parallel for num_threads(threadCount) schedule(static) if(count >= 8 && threadCount > 1)
        for (int j = 0; j < int(count); ++j) {
            const int tid = omp_get_thread_num();
            encodeDistinctWords(queryPtrs[j], queryLens[j], wordLen, dictSize, threadScratch[tid], batchWords[j]);
        }

        const std::uint32_t *baseUPtr = nullptr;
        const unsigned *baseMaxUPtr = nullptr;
        const unsigned *baseCandCntPtr = nullptr;
        const USorterGpuCand *baseCandsPtr = nullptr;
        const bool useGpu = CudaDeviceEligible();
        const unsigned minGpuUSIndex = CudaForceGpuKernels() ? 128u : 512u;
        bool countedOnGpu = false;
        if (useGpu && baseUSIndexSize >= minGpuUSIndex) {
            countedOnGpu = CudaUSorterCountAndExtractBatch(
                &EC.m_US, queryPtrs.data(), queryLens.data(),
                count, baseUSIndexSize,
                baseUPtr, baseMaxUPtr, baseCandCntPtr, baseCandsPtr);
        }
        if (!countedOnGpu && baseUSIndexSize > 0) {
            batchUCpu.resize(std::size_t(count) * baseUSIndexSize);
#pragma omp parallel for num_threads(threadCount) schedule(static) if(count >= 8 && threadCount > 1)
            for (int j = 0; j < int(count); ++j) {
                cpuCountAgainstUSorter(EC.m_US, batchWords[j], baseUSIndexSize,
                    batchUCpu.data() + std::size_t(j) * baseUSIndexSize);
            }
            baseUPtr = batchUCpu.data();
        }

        const std::vector<unsigned> emptyAdded;
        std::vector<byte> needFallback(count, 0);
        std::atomic<bool> anyFallback{false};
#pragma omp parallel for num_threads(threadCount) schedule(static) if(count >= 8 && threadCount > 1)
        for (int j = 0; j < int(count); ++j) {
            const int tid = omp_get_thread_num();
            topLists[j].clear();
            initMinU[j] = 1u;
            if (queryLens[j] >= wordLen && baseUSIndexSize > 0) {
                if (countedOnGpu) {
                    if (!tryRankFastFromExtracted(
                            EC.m_US, baseUSIndexSize,
                            baseMaxUPtr[j], baseCandCntPtr[j],
                            baseCandsPtr + std::size_t(j) * kMaxUSorterGpuCands,
                            emptyAdded, nullptr, UINT_MAX,
                            threadCandScratch[tid], topLists[j], initMinU[j])) {
                        needFallback[j] = 1;
                        anyFallback.store(true, std::memory_order_relaxed);
                    }
                } else {
                    const std::uint32_t *uRow = baseUPtr + std::size_t(j) * baseUSIndexSize;
                    initMinU[j] = rankFromCounts(EC.m_US, uRow, baseUSIndexSize,
                        UINT_MAX, threadOrder[tid], topLists[j]);
                }
            }
        }
        if (anyFallback.load(std::memory_order_relaxed)) {
            if (!baseUPtr)
                baseUPtr = CudaUSorterEnsureHostCounts(&EC.m_US, count, baseUSIndexSize);
#pragma omp parallel for num_threads(threadCount) schedule(static) if(count >= 8 && threadCount > 1)
            for (int j = 0; j < int(count); ++j) {
                if (!needFallback[j])
                    continue;
                const int tid = omp_get_thread_num();
                const std::uint32_t *uRow = baseUPtr + std::size_t(j) * baseUSIndexSize;
                initMinU[j] = rankFromCounts(EC.m_US, uRow, baseUSIndexSize,
                    UINT_MAX, threadOrder[tid], topLists[j]);
            }
        }
        if (EC.m_MultiDomNorm) {
            for (unsigned j = 0; j < count; ++j)
                filterEAClusterMultiDom(EC, queryLens[j], minEA, topLists[j]);
        }

        computeIntraBatchCounts(count, queryLens.data(), wordLen, batchWords,
            wordPostings, touchedBatchWords, threadCount, intraCounts);

        auto maybeRescaleEA = [&](unsigned idxA, unsigned idxB, float ea) -> float {
            if (!EC.m_MultiDomNorm)
                return ea;
            return RescaleMultiDomEA(ea, seqs[idxA]->GetLength(), seqs[idxB]->GetLength(),
                EC.m_MedSeqLen, EC.m_TightMultiDom);
        };

        gpuPairs.clear();
        if (useGpu) {
            std::unordered_map<std::uint64_t, unsigned> queuedInBatch;
            queuedInBatch.reserve(count * 64u);
            auto enqueuePair = [&](unsigned q, unsigned tgt) {
                const std::uint64_t key = packPairKey(q, tgt);
                if (scoreCache.find(key) != scoreCache.end())
                    return;
                if (queuedInBatch.emplace(key, unsigned(gpuPairs.size())).second)
                    gpuPairs.emplace_back(q, tgt);
            };

            std::pair<std::uint32_t, unsigned> topIntra[16];
            for (unsigned j = 0; j < count; ++j) {
                const unsigned q = batchStart + j;
                const auto &top = topLists[j];
                const unsigned topCount = unsigned(top.size());
                if (topCount > 0) {
                    const unsigned workers = std::min(threadCount, topCount);
                    if (topCount <= workers || workers <= 1) {
                        const unsigned lim = std::min(topCount, 32u);
                        for (unsigned r = 0; r < lim; ++r)
                            enqueuePair(q, top[r]);
                    } else {
                        const unsigned base = topCount / workers;
                        const unsigned extra = topCount % workers;
                        unsigned first = 0;
                        for (unsigned w = 0; w < workers; ++w) {
                            const unsigned end = first + base + (w < extra);
                            const unsigned takeEnd = std::min(end, first + 2u);
                            for (unsigned r = first; r < takeEnd; ++r)
                                enqueuePair(q, top[r]);
                            first = end;
                        }
                    }
                }
                if (j > 0 && queryLens[j] >= wordLen && (baseUSIndexSize < 64 || topCount == 0)) {
                    const std::uint32_t *row = intraCounts.data() + std::size_t(j) * count;
                    const unsigned minReq = std::max(1u, initMinU[j]);
                    unsigned nCand = 0;
                    constexpr unsigned cap = 4u;
                    for (unsigned i = 0; i < j; ++i) {
                        const std::uint32_t c = row[i];
                        if (c < minReq || queryLens[i] < wordLen)
                            continue;
                        if (nCand < cap) {
                            topIntra[nCand++] = {c, i};
                            if (nCand == cap) {
                                std::sort(topIntra, topIntra + cap, [](const auto &a, const auto &b) {
                                    return a.first != b.first ? a.first > b.first : a.second < b.second;
                                });
                            }
                        } else if (c > topIntra[cap - 1].first) {
                            topIntra[cap - 1] = {c, i};
                            for (unsigned pos = cap - 1; pos > 0 && topIntra[pos].first > topIntra[pos - 1].first; --pos)
                                std::swap(topIntra[pos], topIntra[pos - 1]);
                        }
                    }
                    for (unsigned r = 0; r < nCand; ++r)
                        enqueuePair(q, batchStart + topIntra[r].second);
                }
            }

            if (!gpuPairs.empty()) {
                gpuDone.clear();
                gpuScores.clear();
                CudaScorePairs(seqs, gpuPairs, gpuDone, gpuScores);
                for (std::size_t p = 0; p < gpuPairs.size(); ++p) {
                    if (p < gpuDone.size() && gpuDone[p]) {
                        const float ea = maybeRescaleEA(gpuPairs[p].first, gpuPairs[p].second, gpuScores[p]);
                        scoreCache.emplace(packPairKey(gpuPairs[p].first, gpuPairs[p].second), ea);
                    }
                }
            }
        }

        std::vector<unsigned> addedLocalIndices;
        addedLocalIndices.reserve(count);
        std::vector<USorterGpuCand> candBuf;
        std::vector<std::uint32_t> mergedU;
        std::vector<unsigned> orderBuf;
        std::vector<unsigned> curTopList;

        for (unsigned j = 0; j < count; ++j) {
            const unsigned q = seqIndex;
            ProgressStep(q, inputSeqCount,
                "UCLUST %u seqs EE<%.2f, %u centroids, %u members",
                inputSeqCount, minEE, clusterCount, memberCount);

            const unsigned curUSIndexSize = unsigned(EC.m_US.m_IndexSeqIndexes.size());
            asserta(curUSIndexSize == baseUSIndexSize + addedLocalIndices.size());

            const std::vector<unsigned> *topPtr = &topLists[j];
            if (queryLens[j] < wordLen || curUSIndexSize == 0) {
                curTopList.clear();
                topPtr = &curTopList;
            } else if (!addedLocalIndices.empty()) {
                const std::uint32_t *intraRow = intraCounts.data() + std::size_t(j) * count;
                unsigned dummyMinU = 1u;
                bool fastOk = countedOnGpu && tryRankFastFromExtracted(
                    EC.m_US, baseUSIndexSize,
                    baseMaxUPtr[j], baseCandCntPtr[j],
                    baseCandsPtr + std::size_t(j) * kMaxUSorterGpuCands,
                    addedLocalIndices, intraRow, UINT_MAX,
                    candBuf, curTopList, dummyMinU);
                if (!fastOk) {
                    if (countedOnGpu && !baseUPtr && baseUSIndexSize > 0)
                        baseUPtr = CudaUSorterEnsureHostCounts(&EC.m_US, count, baseUSIndexSize);
                    const std::uint32_t *uRow = baseUSIndexSize > 0
                        ? (baseUPtr + std::size_t(j) * baseUSIndexSize)
                        : nullptr;
                    rankFallbackWithAdded(EC.m_US, uRow, baseUSIndexSize,
                        addedLocalIndices, intraRow, UINT_MAX,
                        mergedU, orderBuf, curTopList);
                }
                filterEAClusterMultiDom(EC, queryLens[j], minEA, curTopList);
                topPtr = &curTopList;
            }

            const auto &topSeqIndexes = *topPtr;
            if (verify) {
                std::vector<unsigned> refTop, refWc;
                CudaUSorterSetBypass(true);
                EC.m_US.SearchSeq(queryPtrs[j], queryLens[j], refTop, refWc);
                CudaUSorterSetBypass(false);
                filterEAClusterMultiDom(EC, queryLens[j], minEA, refTop);
                if (refTop != topSeqIndexes)
                    Die("CUDA EACluster ranking mismatch at q=%u", q);
            }

            const unsigned topCount = unsigned(topSeqIndexes.size());
            float bestEA = 0.0f;
            unsigned bestCentroidIndex = UINT_MAX;
            unsigned bestRank = UINT_MAX;

            auto consider = [&](unsigned rank, float ea) -> bool {
                if (ea > minEA && (ea > bestEA || (ea == bestEA && rank < bestRank))) {
                    bestEA = ea;
                    bestRank = rank;
                    bestCentroidIndex = EC.m_SeqIndexToCentroidIndex[topSeqIndexes[rank]];
                    asserta(bestCentroidIndex < clusterCount);
                }
                return (bestEA >= minEA && (bestEA > 0.9f || bestEA - ea > 0.3f)) ||
                    (bestEA < minEA - 0.3f && rank > 20u);
            };

            auto scoreSingleCpu = [&](unsigned rank, unsigned slot = 0) -> float {
                const unsigned tgt = topSeqIndexes[rank];
                if (cpuPages && slot < cpuWorkers) {
                    const float raw = scorePairCpuOnly(*seqs[q], *seqs[tgt], cpuPages + std::size_t(slot) * cpuStride);
                    return maybeRescaleEA(q, tgt, raw);
                }
                return EC.AlignSeqPair(
                    EC.m_InputSeqs->GetLabelStr(q),
                    EC.m_InputSeqs->GetLabelStr(tgt));
            };

            if (topCount > 0) {
                const unsigned workers = std::min(threadCount, topCount);
                if (workers == 1) {
                    for (unsigned rank = 0; rank < topCount; ++rank) {
                        const std::uint64_t key = packPairKey(q, topSeqIndexes[rank]);
                        auto it = scoreCache.find(key);
                        float ea;
                        if (it != scoreCache.end()) {
                            ea = it->second;
                        } else {
                            ea = scoreSingleCpu(rank, 0);
                            scoreCache.emplace(key, ea);
                        }
                        if (consider(rank, ea))
                            break;
                    }
                } else if (topCount == workers) {
                    std::vector<float> scores(topCount, 0.0f);
                    std::vector<unsigned> misses;
                    for (unsigned rank = 0; rank < topCount; ++rank) {
                        const auto it = scoreCache.find(packPairKey(q, topSeqIndexes[rank]));
                        if (it != scoreCache.end())
                            scores[rank] = it->second;
                        else
                            misses.push_back(rank);
                    }
                    if (!misses.empty()) {
                        const unsigned gpuMinMiss = (cpuPages && cpuWorkers >= 8) ? 24u : 8u;
                        if (misses.size() >= gpuMinMiss) {
                            std::vector<std::pair<unsigned, unsigned>> missPairs;
                            missPairs.reserve(misses.size());
                            for (unsigned rank : misses)
                                missPairs.emplace_back(q, topSeqIndexes[rank]);
                            std::vector<byte> mDone;
                            std::vector<float> mScores;
                            CudaScorePairs(seqs, missPairs, mDone, mScores);
                            std::vector<unsigned> remMisses;
                            for (std::size_t m = 0; m < misses.size(); ++m) {
                                if (m < mDone.size() && mDone[m]) {
                                    const unsigned tgt = topSeqIndexes[misses[m]];
                                    const float ea = maybeRescaleEA(q, tgt, mScores[m]);
                                    scores[misses[m]] = ea;
                                    scoreCache.emplace(packPairKey(q, tgt), ea);
                                } else {
                                    remMisses.push_back(misses[m]);
                                }
                            }
                            misses.swap(remMisses);
                        }
                        if (!misses.empty()) {
                            const unsigned parTeam = cpuPages && cpuWorkers >= 2 ? std::min<unsigned>(cpuWorkers, unsigned(misses.size())) : 1u;
#pragma omp parallel for num_threads(parTeam) if(parTeam > 1) schedule(static)
                            for (int m = 0; m < int(misses.size()); ++m)
                                scores[misses[m]] = scoreSingleCpu(misses[m], parTeam > 1 ? unsigned(omp_get_thread_num()) : 0u);
                            for (unsigned rank : misses)
                                scoreCache.emplace(packPairKey(q, topSeqIndexes[rank]), scores[rank]);
                        }
                    }
                    for (unsigned rank = 0; rank < topCount; ++rank)
                        consider(rank, scores[rank]);
                } else {
                    const unsigned L = queryLens[j];
                    auto targetLength = [&](unsigned rank) {
                        return EC.m_InputSeqs->GetSequence(topSeqIndexes[rank])->GetLength();
                    };
                    std::priority_queue<EACompletion> pending;
                    std::vector<EACompletion> toScore;
                    toScore.reserve(workers);
                    std::vector<float> workerScores(workers, 0.0f);
                    std::vector<byte> ready(workers, 0);

                    auto startTrial = [&](const EACompletion &c) {
                        pending.push(c);
                        toScore.push_back(c);
                        ready[c.Worker] = 0;
                    };

                    const unsigned base = topCount / workers;
                    const unsigned extra = topCount % workers;
                    unsigned first = 0;
                    for (unsigned w = 0; w < workers; ++w) {
                        const unsigned end = first + base + (w < extra);
                        const unsigned ly = targetLength(first);
                        const std::uint64_t offset = std::uint64_t(w) * std::min(L, ly) / std::max(1u, std::max(L, ly));
                        startTrial({2ULL * std::uint64_t(ly) + offset, first, end, w});
                        first = end;
                    }

                    bool stop = false;
                    std::vector<unsigned> missIdx;
                    while (!pending.empty()) {
                        const EACompletion c = pending.top();
                        pending.pop();
                        if (!ready[c.Worker]) {
                            missIdx.clear();
                            for (unsigned i = 0; i < toScore.size(); ++i) {
                                const auto &tr = toScore[i];
                                const auto it = scoreCache.find(packPairKey(q, topSeqIndexes[tr.Rank]));
                                if (it != scoreCache.end()) {
                                    workerScores[tr.Worker] = it->second;
                                    ready[tr.Worker] = 1;
                                } else {
                                    missIdx.push_back(i);
                                }
                            }
                            if (!missIdx.empty()) {
                                const unsigned gpuMinMiss = (cpuPages && cpuWorkers >= 8) ? 24u : 8u;
                                if (missIdx.size() >= gpuMinMiss) {
                                    std::vector<std::pair<unsigned, unsigned>> missPairs;
                                    missPairs.reserve(missIdx.size());
                                    for (unsigned idx : missIdx)
                                        missPairs.emplace_back(q, topSeqIndexes[toScore[idx].Rank]);
                                    std::vector<byte> mDone;
                                    std::vector<float> mScores;
                                    CudaScorePairs(seqs, missPairs, mDone, mScores);
                                    std::vector<unsigned> remIdx;
                                    for (std::size_t m = 0; m < missIdx.size(); ++m) {
                                        const auto &tr = toScore[missIdx[m]];
                                        if (m < mDone.size() && mDone[m]) {
                                            const unsigned tgt = topSeqIndexes[tr.Rank];
                                            const float ea = maybeRescaleEA(q, tgt, mScores[m]);
                                            workerScores[tr.Worker] = ea;
                                            ready[tr.Worker] = 1;
                                            scoreCache.emplace(packPairKey(q, tgt), ea);
                                        } else {
                                            remIdx.push_back(missIdx[m]);
                                        }
                                    }
                                    missIdx.swap(remIdx);
                                }
                                if (!missIdx.empty()) {
                                    const int nMiss = int(missIdx.size());
                                    const unsigned parTeam = cpuPages && cpuWorkers >= 2 ? std::min<unsigned>(cpuWorkers, unsigned(nMiss)) : 1u;
#pragma omp parallel for num_threads(parTeam) if(parTeam > 1) schedule(static)
                                    for (int m = 0; m < nMiss; ++m) {
                                        const EACompletion &tr = toScore[missIdx[m]];
                                        workerScores[tr.Worker] = scoreSingleCpu(tr.Rank, parTeam > 1 ? unsigned(omp_get_thread_num()) : 0u);
                                        ready[tr.Worker] = 1;
                                    }
                                    for (unsigned idx : missIdx) {
                                        const auto &tr = toScore[idx];
                                        scoreCache.emplace(packPairKey(q, topSeqIndexes[tr.Rank]), workerScores[tr.Worker]);
                                    }
                                }
                            }
                            toScore.clear();
                        }
                        if (consider(c.Rank, workerScores[c.Worker]))
                            stop = true;
                        const unsigned next = c.Rank + 1u;
                        if (!stop && next < c.End)
                            startTrial({c.Work + 2ULL * std::uint64_t(targetLength(next)), next, c.End, c.Worker});
                    }
                }
            }

            EC.m_SeqIndexToCentroidIndex[q] = bestCentroidIndex;
            if (bestCentroidIndex == UINT_MAX) {
                const unsigned clusterIndex = clusterCount++;
                EC.m_SeqIndexToCentroidIndex[q] = clusterIndex;
                EC.m_CentroidSeqIndexes.push_back(q);
                EC.m_CentroidIndexToSeqIndexes.push_back({q});
                const unsigned beforeUS = unsigned(EC.m_US.m_IndexSeqIndexes.size());
                EC.m_US.AddSeq(queryPtrs[j], queryLens[j], q);
                if (EC.m_US.m_IndexSeqIndexes.size() > beforeUS)
                    addedLocalIndices.push_back(j);
            } else {
                ++memberCount;
                asserta(bestCentroidIndex < EC.m_CentroidIndexToSeqIndexes.size());
                asserta(bestCentroidIndex < EC.m_CentroidSeqIndexes.size());
                EC.m_CentroidIndexToSeqIndexes[bestCentroidIndex].push_back(q);
            }
            EC.Validate();
            ++seqIndex;
        }
    }

    EC.MakeClusterMFAs();
    return true;
}

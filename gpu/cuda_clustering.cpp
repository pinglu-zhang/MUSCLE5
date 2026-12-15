#include "cuda_hmm_shared.h"
#include "cuda_clustering.h"
#include <mutex>

#include "muscle.h"
#include "uclust.h"
#include "eacluster.h"
#include "domain_policy.h"
#include "sort.h"
#include "hmmrolling.h"
#include "cuda_usorter.h"
#include "cuda_pairs.h"
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <unordered_map>


namespace {
using namespace gpu_pairs;

// Use the same GCC vector division as BatchHmmScratch::backward. With
// -ffast-math its lowering depends on the host ISA and compiler.
void normalizeBatch(const vector<IdPair> &pairs, const vector<ResidueSpan> &seqs,
    const vector<unsigned> &slots, vector<CudaClusterResult> &out)
{
    for (size_t first = 0; first < pairs.size(); first += 8) {
        alignas(32) float scores[8] = {};
        alignas(32) int lengths[8] = {};
        const unsigned n = unsigned(std::min(size_t(8), pairs.size()-first));
        for (unsigned k = 0; k < n; ++k) {
            const auto &pair = pairs[first+k];
            lengths[k] = int(std::min(seqs[pair.a].len, seqs[pair.b].len));
            scores[k] = out[slots[first+k]].ea;
        }
        const auto len = _mm256_max_epi32(_mm256_set1_epi32(1),
            _mm256_load_si256(reinterpret_cast<const __m256i *>(lengths)));
        const auto ea = _mm256_div_ps(_mm256_load_ps(scores),_mm256_cvtepi32_ps(len));
        _mm256_store_ps(scores,hmm_simd::rounded(ea));
        for (unsigned k = 0; k < n; ++k)
            out[slots[first+k]].ea = scores[k];
    }
}

bool sameSpan(const AlnSpanStats &a, const AlnSpanStats &b)
{
    return a.hasMatch == b.hasMatch && a.xLo == b.xLo && a.xHi == b.xHi &&
        a.yLo == b.yLo && a.yHi == b.yHi;
}
}

void CudaClusterScores(const BatchHmmTask *tasks, size_t count, bool batch8, bool spans,
    bool trace, vector<CudaClusterResult> &results, float minPathEA, bool waitForDevice)
{
    results.clear();
    if (!count || !CudaBatchDeviceEligible()) return;
    if (!CudaForceGpuKernels() && count < 8) return;
    // Fragment blocks and independent length shards arrive from OpenMP workers.
    // While the device is occupied another worker can run its AVX2 packet.
    static std::mutex device;
    std::unique_lock<std::mutex> lock(device, std::defer_lock);
    if (!CudaResidentWorker()) {
        if (waitForDevice || CudaForceGpuKernels()) lock.lock();
        else if (!lock.try_lock()) return;
    }

    try {
        WaitCudaContextWarmup();
        EnsureCudaDeviceSelected(); // cudaSetDevice is per host thread.
        std::unordered_map<const Sequence *, unsigned> ids;
        vector<ResidueSpan> seqs;
        auto index = [&](const Sequence *s) {
            auto it = ids.emplace(s, unsigned(seqs.size()));
            if (it.second) seqs.push_back({s->GetBytePtr(),s->GetLength()});
            return it.first->second;
        };
        results.resize(count);
        vector<IdPair> pairs[2];
        vector<unsigned> slots[2];
        for (size_t k = 0; k < count; ++k) {
            const auto &t = tasks[k];
            const bool fused = batch8 && t.X->GetLength() <= BatchHmmScratch::MaxLength &&
                t.Y->GetLength() <= BatchHmmScratch::MaxLength;
            const unsigned a = index(t.X), b = index(t.Y);
            pairs[fused].push_back({a,b});
            slots[fused].push_back(unsigned(k));
        }
        for (unsigned f = 0; f < 2; ++f) {
            if (pairs[f].empty()) continue;
            vector<byte> done;
            runPairHmmBatch(seqs,pairs[f],done,f ? PairHmmMode::Batch8 : PairHmmMode::Clustering,
                trace,false,nullptr,
                [&](unsigned k,const Job &j,const Result &r,const unsigned *,const Entry *,const char *rev) {
                    auto &out = results[slots[f][k]];
                    out.ea = f ? r.score : r.score / std::min(j.nx,j.ny);
                    if (spans) out.span = {r.xLo,r.xHi,r.yLo,r.yHi,r.xLo != UINT_MAX};
                    if (rev) out.path.assign(std::reverse_iterator<const char *>(rev+r.pathLength),
                        std::reverse_iterator<const char *>(rev));
                    out.done = true;
                },8,NoopBatchStart{},spans,nullptr,minPathEA);
            if (f) {
                normalizeBatch(pairs[f],seqs,slots[f],results);
                if (getenv("MUSCLE_CUDA_VERIFY")) {
                    auto &cpu = ThreadWorkspace<BatchHmmScratch>();
                    for (size_t first = 0; first < slots[f].size(); first += 8) {
                        BatchHmmPair packet[8];
                        float ea[8];
                        AlnSpanStats bounds[8];
                        const uint n = uint(std::min(size_t(8),slots[f].size()-first));
                        for (uint k = 0; k < n; ++k) {
                            const auto &t = tasks[slots[f][first+k]];
                            packet[k] = {t.X->GetBytePtr(),t.X->GetLength(),t.Y->GetBytePtr(),t.Y->GetLength()};
                        }
                        if (!cpu.Score(packet,n,ea,spans ? bounds : nullptr))
                            Die("CUDA batch verification could not allocate AVX2 scratch");
                        for (uint k = 0; k < n; ++k) {
                            const auto &r = results[slots[f][first+k]];
                            if (r.done && (std::memcmp(&ea[k], &r.ea, sizeof(float)) ||
                                (spans && !sameSpan(bounds[k],r.span))))
                                Die("CUDA Batch8 mismatch %ux%u: GPU %.9g, AVX2 %.9g",
                                    packet[k].LX,packet[k].LY,r.ea,ea[k]);
                        }
                    }
                    cpu.Trim();
                }
            }
        }
    } catch (const std::exception &e) {
        ReportCudaFallback("cluster scoring",e.what());
    }
}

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
    if (!indexSize) return;
    std::memset(outU, 0, indexSize * sizeof(std::uint32_t));
    for (std::size_t k = 0; k < qw.words.size(); ++k) {
        const unsigned w = qw.words[k];
        const std::uint32_t m = qw.mults[k];
        const auto &row = us.m_Rows[w];
        for (unsigned target : row) {
            if (target >= indexSize) break; // Posting lists grow in insertion order.
            outU[target] += m;
        }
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

float scoreCentroidCpu(const Sequence &x, const Sequence &y, ClusteringHmmScratch &scratch,
    float minEA, std::string &path)
{
    return scratch.Score(x, y, ClusteringGuardedHmmPolicy(x.GetLength(), y.GetLength()), minEA, &path);
}

inline std::uint64_t packPairKey(unsigned a, unsigned b)
{
    return (std::uint64_t(a) << 32) | std::uint64_t(b);
}

inline bool hasAnyUClustLenIncomp(
    unsigned lx,
    const DomainLengthPolicy &policy,
    const std::vector<const Sequence *> &seqs,
    const std::vector<unsigned> &ranked)
{
    for (unsigned target : ranked) {
        if (policy.RejectCentroidAbsorption(lx, seqs[target]->GetLength()))
            return true;
    }
    return false;
}

inline void filterUClustLenIncompAndCap(
    unsigned lx,
    const DomainLengthPolicy &policy,
    unsigned limit,
    const std::vector<const Sequence *> &seqs,
    std::vector<unsigned> &ranked)
{
    unsigned out = 0u;
    for (unsigned target : ranked) {
        if (!policy.RejectCentroidAbsorption(lx, seqs[target]->GetLength()))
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
    if (!EC.m_DomainPolicy.IsActive() || topSeqIndexes.size() < DomainLengthPolicy::kIncompProbeCount)
        return;
    auto isIncomp = [&](unsigned targetIdx) -> bool {
        const unsigned ly = EC.m_InputSeqs->GetSequence(targetIdx)->GetLength();
        return EC.m_DomainPolicy.FailsPairEAFilter(L, ly, minEA);
    };
    unsigned incompTop = 0u;
    for (unsigned i = 0u; i < DomainLengthPolicy::kIncompProbeCount; ++i) {
        if (isIncomp(topSeqIndexes[i]))
            ++incompTop;
    }
    if (incompTop >= DomainLengthPolicy::kIncompFilterMinHits) {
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

void scoreClusterTrials(const std::vector<const Sequence *> &seqs,
    const std::vector<std::pair<unsigned, unsigned>> &pairs, std::vector<byte> &done,
    std::vector<float> &scores, std::vector<std::string> *paths, float minPathEA = -1.f)
{
    std::vector<BatchHmmTask> tasks;
    tasks.reserve(pairs.size());
    for (const auto &pair : pairs)
        tasks.push_back({seqs[pair.first], seqs[pair.second], tasks.size()});
    std::vector<CudaClusterResult> results;
    CudaClusterScores(tasks.data(), tasks.size(), false, false, paths != nullptr, results, minPathEA);
    done.resize(results.size());
    scores.resize(results.size());
    if (paths) paths->resize(results.size());
    for (size_t i = 0; i < results.size(); ++i) {
        done[i] = results[i].done;
        scores[i] = results[i].ea;
        if (paths) (*paths)[i].swap(results[i].path);
    }
}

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
    std::vector<const Sequence *> seqs(U.m_InputSeqs->GetSeqCount());
    unsigned longest = 0;
    for (unsigned i : Order) {
        seqs[i] = &GetGlobalInputSeqByLabel(U.m_InputSeqs->GetLabelStr(i));
        const unsigned len = seqs[i]->GetLength();
        if (len == 0 || len > 65535u)
            return false;
        longest = std::max(longest, len);
    }

    const unsigned team = std::min(requestedThreads, 8u);
    const std::uint64_t estimatedBytes = 8ULL * (longest+1u) * (longest+1u);
    const unsigned cpuWorkers = std::min(team, unsigned(std::max<std::uint64_t>(1,(64ULL<<20)/estimatedBytes)));
    std::vector<ClusteringHmmScratch> cpuScratch(cpuWorkers);

    const bool verify = getenv("MUSCLE_CUDA_VERIFY") != nullptr;
    const float minEE = 1.0f - U.m_MinEA;
    const DomainLengthPolicy &policy = U.m_DomainPolicy;
    const bool useLenGuard = policy.IsActive();
    const unsigned wideLimit = (maxRejects <= UINT_MAX / 8u) ? (maxRejects * 8u) : UINT_MAX;
    unsigned centroidCount = 0;
    unsigned memberCount = 0;
    uint lastLength = UINT_MAX;

    constexpr unsigned kBatchSize = 256;
    std::vector<CompactSeqWords> batchWords(kBatchSize);
    std::vector<std::vector<std::uint16_t>> threadScratch(requestedThreads, std::vector<std::uint16_t>(dictSize, 0));
    std::vector<std::vector<unsigned>> threadOrder(team);
    std::vector<USorterGpuCand> gpuRanks;
    const unsigned rankLimit = useLenGuard ? wideLimit : maxRejects;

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

#pragma omp parallel for num_threads(team) schedule(static) if(count >= 16 && team > 1)
        for (int j = 0; j < int(count); ++j) {
            const int tid = omp_get_thread_num();
            encodeDistinctWords(queryPtrs[j], queryLens[j], wordLen, dictSize, threadScratch[tid], batchWords[j]);
        }

        const bool useGpu = CudaDeviceEligible();
        const bool countedOnGpu = useGpu && baseUSIndexSize >= (CudaForceGpuKernels() ? 128u : 512u) &&
            rankLimit <= kMaxUSorterGpuCands && CudaUSorterRankBatch(U.m_US,queryPtrs.data(),
                queryLens.data(),count,rankLimit,gpuRanks);
        std::vector<std::vector<std::uint32_t>> repairRows(count);
        auto baseRow = [&](unsigned j) -> const unsigned * {
            if (!countedOnGpu) return batchUCpu.data()+size_t(j)*baseUSIndexSize;
            auto &row = repairRows[j];
            if (row.empty()) {
                row.resize(baseUSIndexSize);
                cpuCountAgainstUSorter(U.m_US,batchWords[j],baseUSIndexSize,row.data());
            }
            return row.data();
        };
        auto installRank = [&](const USorter &index, unsigned j, std::vector<unsigned> &result) {
            result.clear();
            const auto *hits = gpuRanks.data()+size_t(j)*rankLimit;
            for (unsigned r = 0; r < rankLimit && hits[r].count; ++r) {
                const unsigned id = index.m_IndexSeqIndexes[hits[r].targetIdx];
                if (useLenGuard && policy.RejectCentroidAbsorption(queryLens[j],seqs[id]->GetLength()))
                    continue;
                result.push_back(id);
                if (result.size() == maxRejects) break;
            }
        };
        if (!countedOnGpu) batchUCpu.resize(std::max<size_t>(1,size_t(count)*baseUSIndexSize));
#pragma omp parallel for num_threads(team) schedule(static) if(count >= 8 && team > 1)
        for (int j = 0; j < int(count); ++j) {
            if (countedOnGpu) {
                installRank(U.m_US,j,initTried[j]);
                const unsigned best = gpuRanks[size_t(j)*rankLimit].count;
                initMinU[j] = best < 2 ? 1 : std::max(1u,best/2-1);
            } else {
                unsigned *row = batchUCpu.data()+size_t(j)*baseUSIndexSize;
                cpuCountAgainstUSorter(U.m_US,batchWords[j],baseUSIndexSize,row);
                initMinU[j] = rankFromCounts(U.m_US,row,baseUSIndexSize,rankLimit,
                    threadOrder[omp_get_thread_num()],initTried[j]);
                if (useLenGuard)
                    filterUClustLenIncompAndCap(queryLens[j],policy,maxRejects,seqs,initTried[j]);
            }
        }

        computeIntraBatchCounts(count, queryLens.data(), wordLen, batchWords,
            wordPostings, touchedBatchWords, team, intraCounts);

        gpuPairs.clear();
        pairLookup.clear();
        gpuDone.clear();
        gpuScores.clear();
        gpuPaths.clear();
        auto appendScores = [&](const std::vector<std::pair<unsigned,unsigned>> &more, unsigned base) {
            if (more.empty()) return;
            std::vector<byte> done;
            std::vector<float> scores;
            std::vector<std::string> paths;
            scoreClusterTrials(seqs,more,done,scores,&paths,U.m_MinEA);
            gpuDone.resize(base);
            gpuScores.resize(base);
            gpuPaths.resize(base);
            gpuDone.insert(gpuDone.end(),done.begin(),done.end());
            gpuScores.insert(gpuScores.end(),scores.begin(),scores.end());
            gpuPaths.insert(gpuPaths.end(),std::make_move_iterator(paths.begin()),std::make_move_iterator(paths.end()));
        };
        if (useGpu) {
            // Score the most likely base hit first. A second batch handles the
            // remaining base ranks only for queries which missed that hit.
            std::pair<std::uint32_t, unsigned> topIntra[8];
            for (unsigned j = 0; j < count; ++j) {
                const unsigned q = Order[batchStart + j];
                if (!initTried[j].empty()) {
                    const unsigned target = initTried[j][0];
                    const std::uint64_t key = packPairKey(q, target);
                    if (pairLookup.emplace(key, unsigned(gpuPairs.size())).second)
                        gpuPairs.emplace_back(q, target);
                }
                if (j > 0 && queryLens[j] >= wordLen) {
                    const std::uint32_t *row = intraCounts.data() + std::size_t(j) * count;
                    const unsigned minReq = std::max(1u, initMinU[j]);
                    unsigned nCand = 0;
                    const unsigned cap = std::min(maxRejects, 8u);
                    for (unsigned i = 0; i < j; ++i) {
                        const std::uint32_t c = row[i];
                        if (c < minReq || queryLens[i] < wordLen)
                            continue;
                        if (policy.RejectCentroidAbsorption(queryLens[j], queryLens[i]))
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
            scoreClusterTrials(seqs, gpuPairs, gpuDone, gpuScores, &gpuPaths, U.m_MinEA);
            const unsigned base = unsigned(gpuPairs.size());
            std::vector<std::pair<unsigned, unsigned>> remaining;
            for (unsigned j = 0; j < count; ++j) {
                const auto &tried = initTried[j];
                if (tried.size() < 2) continue;
                const unsigned q = Order[batchStart+j];
                const unsigned first = pairLookup.at(packPairKey(q,tried[0]));
                if (first < gpuDone.size() && gpuDone[first] && gpuScores[first] >= U.m_MinEA)
                    continue;
                for (size_t r = 1; r < tried.size(); ++r) {
                    if (pairLookup.emplace(packPairKey(q,tried[r]), base+unsigned(remaining.size())).second)
                        remaining.emplace_back(q,tried[r]);
                }
            }
            appendScores(remaining,base);
        }

        std::vector<unsigned> addedLocalIndices;
        addedLocalIndices.reserve(count);
        std::vector<std::uint32_t> mergedU;
        std::vector<unsigned> orderBuf;
        std::vector<unsigned> ranked;
        std::vector<unsigned> missRanks;
        std::vector<float> missScores;
        std::vector<std::string> missPaths;

        auto rankCurrent = [&](const USorter &index, const std::vector<unsigned> &added,
            unsigned j, std::vector<unsigned> &result) {
            const auto *row = intraCounts.data()+size_t(j)*count;
            rankFallbackWithAdded(index,baseRow(j),baseUSIndexSize,added,row,rankLimit,
                mergedU,orderBuf,result);
            if (useLenGuard) filterUClustLenIncompAndCap(queryLens[j],policy,maxRejects,seqs,result);
        };

        // A changed centroid prefix can introduce a new target or reorder a
        // tied base prefix. Batch those otherwise serial HMM cache misses.
        // Actual admissions below are still based on the current exact index.
        std::vector<unsigned> predicted, prefix(count);
        std::vector<std::vector<unsigned>> projectedRanks(count);
        if (useGpu && count >= 32) {
            USorter projected;
            projected.m_IndexSeqIndexes = U.m_US.m_IndexSeqIndexes;
            // Guess the admissions from scores already in the window. The
            // exact prefix (including identities) is checked before every commit.
            for (unsigned j = 0; j < count; ++j) {
                prefix[j] = unsigned(predicted.size());
                if (queryLens[j] < wordLen) continue;
                const unsigned q = Order[batchStart+j];
                auto hit = [&](unsigned target) {
                    auto it = pairLookup.find(packPairKey(q,target));
                    if (it == pairLookup.end()) return false;
                    const unsigned i = it->second;
                    return i < gpuDone.size() && gpuDone[i] && gpuScores[i] >= U.m_MinEA;
                };
                if (std::none_of(initTried[j].begin(),initTried[j].end(),hit) &&
                    std::none_of(predicted.begin(),predicted.end(),[&](unsigned k) {
                        return hit(Order[batchStart+k]);
                    })) {
                    projected.m_IndexSeqIndexes.push_back(q);
                    predicted.push_back(j);
                }
            }
            const bool revised = countedOnGpu && !predicted.empty() &&
                CudaUSorterRankAdded(U.m_US,count,rankLimit,intraCounts,predicted,prefix,gpuRanks);
            std::vector<unsigned> delta;
            std::vector<std::pair<unsigned,unsigned>> missing;
            const unsigned base = unsigned(pairLookup.size());
            for (unsigned j = 0; j < count; ++j) {
                if (queryLens[j] < wordLen) continue;
                auto &planned = projectedRanks[j];
                if (!prefix[j]) planned = initTried[j];
                else if (revised) installRank(projected,j,planned);
                else {
                    delta.assign(predicted.begin(),predicted.begin()+prefix[j]);
                    rankCurrent(projected,delta,j,planned);
                }
                const unsigned q = Order[batchStart+j];
                for (unsigned target : planned) {
                    const auto slot = pairLookup.emplace(packPairKey(q,target),base+unsigned(missing.size()));
                    if (slot.second) missing.emplace_back(q,target);
                    else {
                        const unsigned i = slot.first->second;
                        if (i < gpuDone.size() && gpuDone[i] && gpuScores[i] >= U.m_MinEA) break;
                    }
                }
            }
            appendScores(missing,base);
        }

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
            } else if (prefix[j] == addedLocalIndices.size() &&
                       std::equal(addedLocalIndices.begin(),addedLocalIndices.end(),predicted.begin())) {
                ranked = projectedRanks[j];
            } else {
                rankCurrent(U.m_US,addedLocalIndices,j,ranked);
            }

            if (verify) {
                std::vector<unsigned> refRanked, refCounts;
                CudaUSorterSetBypass(true);
                U.m_US.SearchSeq(queryPtrs[j], len, refRanked, refCounts, maxRejects);
                if (useLenGuard && !refRanked.empty() &&
                    hasAnyUClustLenIncomp(len, policy, seqs, refRanked)) {
                    U.m_US.SearchSeq(queryPtrs[j], len, refRanked, refCounts, wideLimit);
                    filterUClustLenIncompAndCap(len, policy, maxRejects, seqs, refRanked);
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
                if (cpuWorkers >= 2 && missRanks.size() >= 2) {
                    const unsigned wave = std::min<unsigned>(unsigned(missRanks.size()), cpuWorkers);
                    missScores.resize(wave);
                    missPaths.resize(wave);
#pragma omp parallel for num_threads(wave) schedule(static)
                    for (int m = 0; m < int(wave); ++m) {
                        const unsigned tgt = ranked[missRanks[m]];
                        missScores[m] = scoreCentroidCpu(*seqs[q], *seqs[tgt],
                            cpuScratch[m], U.m_MinEA, missPaths[m]);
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
                            float sc = missScores[mCursor];
                            if (sc == ClusteringHmmScratch::RetryScore)
                                sc = U.AlignSeqPair(q,tgt,missPaths[mCursor]);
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
                    float sc = scoreCentroidCpu(*seqs[q], *seqs[target], cpuScratch[0], U.m_MinEA, outPath);
                    if (sc == ClusteringHmmScratch::RetryScore)
                        sc = U.AlignSeqPair(q,target,outPath);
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
    // Large-scale queries choose scalar or eight-lane arithmetic as each
    // ranked prefix changes. The CPU scheduler dispatches those exact packets.
    if (EC.m_LargeScale) return false;
    const unsigned inputSeqCount = EC.m_InputSeqs->GetSeqCount();
    const bool forced = getenv("MUSCLE_CUDA_FORCE_CLUST") != nullptr;
    if ((inputSeqCount < 64 && !forced) || inputSeqCount == 0)
        return false;

    unsigned wordLen = 0, dictSize = 0;
    if (!supportedClustUSorter(EC.m_US, wordLen, dictSize))
        return false;

    const unsigned threadCount = std::max(1u, GetRequestedThreadCount());
    const unsigned team = std::min(threadCount, 8u);
    std::vector<const Sequence *> seqs(inputSeqCount);
    unsigned longest = 0;
    for (unsigned i = 0; i < inputSeqCount; ++i) {
        seqs[i] = &GetGlobalInputSeqByLabel(EC.m_InputSeqs->GetLabelStr(i));
        if (!seqs[i] || seqs[i]->GetLength() == 0 || seqs[i]->GetLength() > 65535u)
            return false;
        longest = std::max(longest, seqs[i]->GetLength());
    }

    const bool verify = getenv("MUSCLE_CUDA_VERIFY") != nullptr;
    const float minEE = 1.0f - minEA;
    unsigned clusterCount = 0;
    unsigned memberCount = 0;

    std::unordered_map<std::uint64_t, float> scoreCache;
    scoreCache.reserve(4096);

    constexpr unsigned kMaxBatch = 256;
    std::vector<CompactSeqWords> batchWords(kMaxBatch);
    std::vector<std::vector<std::uint16_t>> threadScratch(threadCount, std::vector<std::uint16_t>(dictSize, 0));
    std::vector<std::vector<unsigned>> threadOrder(threadCount);
    std::vector<std::vector<USorterGpuCand>> threadCandScratch(threadCount);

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
        scoreCache.clear(); // All keys have their query in this batch.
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

#pragma omp parallel for num_threads(team) schedule(static) if(count >= 8 && team > 1)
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
#pragma omp parallel for num_threads(team) schedule(static) if(count >= 8 && team > 1)
            for (int j = 0; j < int(count); ++j) {
                cpuCountAgainstUSorter(EC.m_US, batchWords[j], baseUSIndexSize,
                    batchUCpu.data() + std::size_t(j) * baseUSIndexSize);
            }
            baseUPtr = batchUCpu.data();
        }

        const std::vector<unsigned> emptyAdded;
        std::vector<byte> needFallback(count, 0);
        std::vector<std::vector<std::uint32_t>> fallbackRows(count);
        auto baseRow = [&](unsigned j) -> const std::uint32_t * {
            if (!baseUSIndexSize) return nullptr;
            if (baseUPtr) return baseUPtr + std::size_t(j) * baseUSIndexSize;
            auto &row = fallbackRows[j];
            if (row.empty()) {
                row.resize(baseUSIndexSize);
                cpuCountAgainstUSorter(EC.m_US, batchWords[j], baseUSIndexSize, row.data());
            }
            return row.data();
        };
        std::atomic<bool> anyFallback{false};
#pragma omp parallel for num_threads(team) schedule(static) if(count >= 8 && team > 1)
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
#pragma omp parallel for num_threads(team) schedule(static) if(count >= 8 && team > 1)
            for (int j = 0; j < int(count); ++j) {
                if (!needFallback[j])
                    continue;
                const int tid = omp_get_thread_num();
                const std::uint32_t *uRow = baseRow(j);
                initMinU[j] = rankFromCounts(EC.m_US, uRow, baseUSIndexSize,
                    UINT_MAX, threadOrder[tid], topLists[j]);
            }
        }
        if (EC.m_DomainPolicy.IsActive()) {
            for (unsigned j = 0; j < count; ++j)
                filterEAClusterMultiDom(EC, queryLens[j], minEA, topLists[j]);
        }

        computeIntraBatchCounts(count, queryLens.data(), wordLen, batchWords,
            wordPostings, touchedBatchWords, team, intraCounts);

        auto maybeRescaleEA = [&](unsigned idxA, unsigned idxB, float ea) -> float {
            return EC.m_DomainPolicy.RescalePairEA(ea, GetSeqLengthByGSI(GetSeqGSI(*seqs[idxA])),
                GetSeqLengthByGSI(GetSeqGSI(*seqs[idxB])));
        };

        auto cacheScores = [&]() {
            if (gpuPairs.empty()) return;
            gpuDone.clear();
            gpuScores.clear();
            scoreClusterTrials(seqs, gpuPairs, gpuDone, gpuScores, nullptr);
            for (std::size_t k = 0; k < gpuDone.size(); ++k) {
                if (!gpuDone[k]) continue;
                const auto pair = gpuPairs[k];
                scoreCache.emplace(packPairKey(pair.first,pair.second),
                    maybeRescaleEA(pair.first,pair.second,gpuScores[k]));
            }
            gpuPairs.clear();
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

            cacheScores();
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
                    const std::uint32_t *uRow = baseRow(j);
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

            std::unordered_map<unsigned, float> scores;
            for (unsigned target : topSeqIndexes) {
                const auto it = scoreCache.find(packPairKey(q, target));
                if (it != scoreCache.end()) scores.emplace(target,it->second);
            }
            float bestEA = 0;
            const unsigned bestCentroidIndex = EC.BestRankedCentroid(q, minEA, bestEA, topSeqIndexes, &scores);
            EC.m_SeqIndexToCentroidIndex[q] = bestCentroidIndex;
            if (bestCentroidIndex == UINT_MAX) {
                const unsigned clusterIndex = clusterCount++;
                EC.m_SeqIndexToCentroidIndex[q] = clusterIndex;
                EC.m_CentroidSeqIndexes.push_back(q);
                EC.m_CentroidIndexToSeqIndexes.push_back({q});
                const unsigned beforeUS = unsigned(EC.m_US.m_IndexSeqIndexes.size());
                EC.m_US.AddSeq(queryPtrs[j], queryLens[j], q);
                if (EC.m_US.m_IndexSeqIndexes.size() > beforeUS) {
                    addedLocalIndices.push_back(j);
                    if (useGpu && count-j > 8) {
                        for (unsigned future = j+1; future < count; ++future) {
                            const unsigned hits = intraCounts[std::size_t(future)*count+j];
                            if (hits >= initMinU[future] &&
                                !scoreCache.count(packPairKey(batchStart+future,q)))
                                gpuPairs.emplace_back(batchStart+future,q);
                        }
                        cacheScores();
                    }
                }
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

void CudaShardWordOverlaps(const std::vector<std::vector<unsigned>> &words, unsigned dictSize,
    std::vector<unsigned> &overlaps, std::vector<unsigned> &packed)
{
    const size_t n = words.size();
    overlaps.assign(n*n, 0);
    // Reuse the same multiplicities for every band searched by this window.
    packed.resize(n+1);
    // Collapse repeated words first. A homopolymer still takes linear
    // encoding time and contributes the product of its two multiplicities.
    using Posting = std::pair<unsigned,unsigned>;
    static thread_local std::vector<std::vector<Posting>> postings;
    static thread_local std::vector<unsigned> counts;
    postings.resize(dictSize);
    counts.resize(dictSize);
    std::vector<unsigned> used, touched;
    for (unsigned j = 0; j < n; ++j) {
        packed[j] = unsigned(packed.size());
        used.clear();
        for (unsigned w : words[j])
            if (!counts[w]++) used.push_back(w);
        for (unsigned w : used) {
            packed.push_back((counts[w]<<16) | w);
            auto &list = postings[w];
            if (list.empty()) touched.push_back(w);
            for (const Posting &hit : list)
                overlaps[j*n+hit.first] += counts[w]*hit.second;
            list.emplace_back(j,counts[w]);
            counts[w] = 0;
        }
    }
    packed[n] = unsigned(packed.size());
    for (unsigned w : touched) postings[w].clear();
}

void CudaPrefetchShard(const MultiSequence &input, const std::vector<unsigned> &queries,
    const std::vector<std::vector<unsigned>> &targets, const std::vector<float> &minEA,
    bool batchHmm, std::vector<std::vector<CudaShardTrial>> &out)
{
    out.resize(queries.size());
    std::vector<std::vector<unsigned>> slotsByRank(queries.size());
    std::vector<BatchHmmTask> tasks;
    std::vector<CudaShardTrial *> slots;
    float lowest = std::numeric_limits<float>::max();
    auto add = [&](size_t q, unsigned rank) {
        lowest = std::min(lowest,minEA[q]);
        slots.push_back(&out[q][slotsByRank[q][rank]]);
        tasks.push_back({input.GetSequence(queries[q]), input.GetSequence(targets[q][rank]), tasks.size()});
    };
    auto score = [&](bool fused) {
        if (tasks.empty()) return;
        std::vector<CudaClusterResult> results;
        CudaClusterScores(tasks.data(), tasks.size(), fused, false, !fused, results, lowest, true);
        for (size_t k = 0; k < results.size(); ++k) {
            if (!results[k].done) continue;
            auto &t = *slots[k];
            if (fused) t.batch = results[k].ea;
            else {
                t.scalar = results[k].ea;
                t.path.swap(results[k].path);
            }
        }
        slots.clear();
        tasks.clear();
        lowest = std::numeric_limits<float>::max();
    };
    for (size_t j = 0; j < queries.size(); ++j) {
        auto &trials = out[j];
        for (unsigned target : targets[j]) {
            auto it = std::find_if(trials.begin(), trials.end(),
                [target](const CudaShardTrial &trial) { return trial.target == target; });
            const unsigned slot = unsigned(it - trials.begin());
            if (it == trials.end()) {
                trials.emplace_back();
                trials.back().target = target;
            }
            slotsByRank[j].push_back(slot);
        }
        if (!targets[j].empty() && trials[slotsByRank[j][0]].scalar < 0) add(j, 0);
    }
    score(false);
    for (unsigned pass = 0; pass < 2; ++pass) {
        const bool fused = pass == 0;
        for (size_t j = 0; j < queries.size(); ++j) {
            const auto &ranks = slotsByRank[j];
            if (ranks.empty() || out[j][ranks[0]].scalar >= minEA[j]) continue;
            const bool screen = batchHmm && ranks.size() >= 4;
            for (unsigned r = 1; r < ranks.size(); ++r) {
                const auto &t = out[j][ranks[r]];
                if (fused ? (screen && t.batch < 0) :
                        (t.scalar < 0 && (!screen || t.batch >= minEA[j])))
                    add(j, r);
            }
        }
        score(fused);
    }
}

size_t CudaScoreBatchSize()
{
    return GetCudaDeviceProfile().pairBatchSize();
}

void CudaRefineMemberPaths(UClust &u, const USorter &index, const vector<unsigned> &length)
{
    const double start = CudaClockSeconds();
    const auto &seqs = *u.m_InputSeqs;
    auto &parent = u.m_SeqIndexToCentroidSeqIndex;
    auto &paths = u.m_SeqIndexToPath;
    const unsigned threads = GetRequestedThreadCount(), mxcsr = CaptureMxcsr();
    const size_t batch = GetCudaDeviceProfile().pairBatchSize();
    auto fits = [&](unsigned q, unsigned c) { return UClust::FitsMemberDP(length[q],length[c]); };
    auto value = [&](unsigned q, unsigned c, float ea) {
        const unsigned x = length[q], y = length[c];
        return ea * (float(min(x,y))/x) * sqrtf(float(x)/max(x,y));
    };
    struct Trial { unsigned q, c; };
    vector<Trial> pending;
    vector<unsigned> weak;
    vector<float> best(length.size());
    size_t device = 0, direct = 0, trials = 0, changed = 0;
    auto flush = [&](bool first) {
        if (pending.empty()) return;
        vector<BatchHmmTask> tasks;
        tasks.reserve(pending.size());
        for (auto t : pending)
            tasks.push_back({seqs.GetSequence(t.q),seqs.GetSequence(t.c),tasks.size()});
        vector<CudaClusterResult> results;
        CudaClusterScores(tasks.data(),tasks.size(),false,false,true,results);
        results.resize(tasks.size());
        const size_t done = std::count_if(results.begin(),results.end(),
            [](const CudaClusterResult &r) { return r.done; });
        device += done;
        if (done < tasks.size()) {
            #pragma omp parallel for num_threads(threads) schedule(dynamic,16)
            for (int k = 0; k < int(tasks.size()); ++k) {
                if (results[k].done) continue;
                SyncMxcsr(mxcsr);
                results[k].ea = u.AlignSeqPair(pending[k].q,pending[k].c,results[k].path);
            }
        }
        // A query may span two batches. Publish in normalized rank order, using
        // strict improvement so a later tie can never displace the earlier hit.
        for (size_t k = 0; k < pending.size(); ++k) {
            const unsigned q = pending[k].q, c = pending[k].c;
            auto &r = results[k];
            const float score = value(q,c,r.ea);
            if (first) {
                if (r.path.size() <= paths[q].size()) paths[q].swap(r.path);
                if (score < 0.75f) {
                    best[q] = score+0.05f;
                    weak.push_back(q);
                }
            } else if (score > best[q] && score >= 0.60f) {
                best[q] = score;
                parent[q] = c;
                paths[q].swap(r.path);
                ++changed;
            }
        }
        pending.clear();
    };
    for (unsigned q = 0; q < length.size(); ++q) {
        // Forest children inherit the refined path of their representative.
        if (parent[q] == UINT_MAX || parent[q] == q || !fits(q,parent[q])) continue;
        pending.push_back({q,parent[q]});
        ++direct;
        if (pending.size() == batch) flush(true);
    }
    flush(true);
    const double ranked = CudaClockSeconds();
    vector<vector<unsigned>> ranks;
    if (!weak.empty() && !CudaNormalizedRanks(index,seqs,length,weak,3,ranks)) {
        ranks.resize(weak.size());
        #pragma omp parallel num_threads(threads)
        {
            SyncMxcsr(mxcsr);
            USorter::NormalizedSearchScratch scratch(index);
            #pragma omp for schedule(dynamic,16)
            for (int64_t k = 0; k < int64_t(weak.size()); ++k) {
                const unsigned q = weak[k];
                ranks[k] = index.SearchSeqTopKNormalizedExcludeSelf(
                    seqs.GetSequence(q)->GetBytePtr(),q,length,3,scratch);
            }
        }
    }
    for (size_t k = 0; k < weak.size(); ++k) {
        const unsigned q = weak[k];
        for (unsigned c : ranks[k]) {
            if (c == parent[q] || !fits(q,c)) continue;
            pending.push_back({q,c});
            ++trials;
        }
        if (pending.size() >= batch) flush(false);
    }
    flush(false);
    Log("CUDA member paths: %zu direct, %zu weak, %zu trials, %zu improvements, %zu GPU pairs, direct %.4fs alternatives %.4fs\n",
        direct,weak.size(),trials,changed,device,ranked-start,CudaClockSeconds()-ranked);
}

// The core index is frozen here. Advance failed fragments one rank at a
// time so the first passing centroid is independent of device completion order.
void CudaClusterFragments(UClust &u, const vector<unsigned> &queries,
    const vector<vector<unsigned>> &ranks, bool packets, float minEA)
{
    const double start = CudaClockSeconds();
    const unsigned threads = GetRequestedThreadCount(), mxcsr = CaptureMxcsr();
    const size_t batch = CudaScoreBatchSize();
    const auto &seqs = *u.m_InputSeqs;
    vector<BatchHmmTask> work, next;
    auto enqueue = [&](vector<BatchHmmTask> &queue, size_t k, size_t r) {
        if (r < ranks[k].size())
            queue.push_back({seqs.GetSequence(queries[k]),seqs.GetSequence(ranks[k][r]),k});
    };
    for (size_t k = 0; k < queries.size(); ++k) enqueue(work,k,0);
    if (packets) {
        vector<float> first(queries.size());
        ScoreCudaBatchHmmTasks<false>(work.data(),work.size(),threads,
            [&](size_t k, float ea, uint, uint, const AlnSpanStats &) { first[k] = ea; });
        for (const auto &t : work)
            if (first[t.slot] < minEA) enqueue(next,t.slot,1);
        work.erase(std::remove_if(work.begin(),work.end(),
            [&](const BatchHmmTask &t) { return first[t.slot] < minEA; }),work.end());
    }
    size_t pairs = 0, hits = 0;
    for (size_t r = 0; !work.empty() || !next.empty(); ++r) {
        for (size_t i = 0; i < work.size(); i += batch) {
            const size_t n = std::min(batch, work.size()-i);
            vector<CudaClusterResult> results;
            CudaClusterScores(work.data()+i,n,false,false,true,results,minEA);
            results.resize(n);
            pairs += n;
            #pragma omp parallel for num_threads(threads) schedule(dynamic,16)
            for (int j = 0; j < int(n); ++j) {
                if (results[j].done) continue;
                SyncMxcsr(mxcsr);
                const size_t k = work[i+j].slot;
                results[j].ea = u.AlignSeqPair(queries[k],ranks[k][r],results[j].path);
            }
            for (size_t j = 0; j < n; ++j) {
                const size_t k = work[i+j].slot;
                if (results[j].ea < minEA) enqueue(next,k,r+1);
                else {
                    u.m_SeqIndexToCentroidSeqIndex[queries[k]] = ranks[k][r];
                    u.m_SeqIndexToPath[queries[k]].swap(results[j].path);
                    ++hits;
                }
            }
        }
        work.swap(next);
        next.clear();
    }
    Log("CUDA fragments: %zu queries, %zu scalar trials, %zu hits, %.4fs\n",
        queries.size(),pairs,hits,CudaClockSeconds()-start);
}

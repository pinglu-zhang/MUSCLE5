#include "muscle.h"
#include "usorter.h"
#include "sort.h"
#include "upgma5.h"
#include "cuda_core.h"
#include "cuda_usorter.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace {
using gpu_pairs::USorterTargetTriple;

constexpr unsigned kAminoDictSize = 8000;
constexpr unsigned kNucleoDictSize = 65536;
using gpu_pairs::WordTile;
using gpu_pairs::WordTileSize;
struct PostingTile {
    StreamBuffer<unsigned> offsets, postings;
};

inline unsigned encodeAminoWord3(const unsigned char *chars)
{
    const unsigned l0 = g_CharToLetter[char(chars[0])];
    const unsigned l1 = g_CharToLetter[char(chars[1])];
    const unsigned l2 = g_CharToLetter[char(chars[2])];
    if (l0 >= 20u || l1 >= 20u || l2 >= 20u)
        return UINT_MAX;
    return l0 * 400u + l1 * 20u + l2;
}

inline unsigned encodeNucleoWord8(const unsigned char *chars)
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

inline unsigned encodeUSorterWord(const unsigned char *chars, unsigned wordLen)
{
    return wordLen == 3u ? encodeAminoWord3(chars) : encodeNucleoWord8(chars);
}

inline bool supportedUSorterConfig(const USorter *us, unsigned &wordLen, unsigned &dictSize)
{
    if (!us)
        return false;
    if (g_Alpha == ALPHA_Amino && us->m_WordLength == 3u && us->m_DictSize == kAminoDictSize) {
        wordLen = 3u;
        dictSize = kAminoDictSize;
        return true;
    }
    if (g_Alpha == ALPHA_Nucleo && us->m_WordLength == 8u && us->m_DictSize == kNucleoDictSize) {
        wordLen = 8u;
        dictSize = kNucleoDictSize;
        return true;
    }
    return false;
}

struct GpuUSorterInstance {
    bool valid = true;
    unsigned wordLen = 3u;
    unsigned dictSize = kAminoDictSize;
    unsigned hostTargetCount = 0;
    unsigned syncedTargetCount = 0;
    std::vector<std::unique_ptr<PostingTile>> tiles;
    std::vector<USorterTargetTriple> openTile;
    StreamBuffer<WordTile> descriptors;
    StreamBuffer<USorterGpuCand> rankScratch, ranked;
    StreamBuffer<unsigned> overlaps, added, prefixes;

    std::vector<USorterTargetTriple> pendingTriples;
    std::vector<std::uint16_t> encodeScratch;
    std::vector<std::uint16_t> touchedWords;

    StreamBuffer<unsigned> queries, counts, maxU, candCounts;
    StreamBuffer<USorterGpuCand> cands;
    bool overlapsUploaded = false;

    PinnedHostBuffer<std::uint32_t> h_outU;
    PinnedHostBuffer<unsigned> h_maxU;
    PinnedHostBuffer<unsigned> h_candCounts;
    PinnedHostBuffer<USorterGpuCand> h_cands;
    bool h_outUValid = false;
    unsigned lastQueryCount = 0;
    unsigned lastIndexSize = 0;

    GpuUSorterInstance(unsigned wl, unsigned ds)
        : wordLen(wl), dictSize(ds), encodeScratch(ds, 0)
    {
        touchedWords.reserve(1024);
    }

    void freeDevice()
    {
        tiles.clear();
        descriptors.clear();
        rankScratch.clear();
        ranked.clear();
        overlaps.clear();
        added.clear();
        prefixes.clear();
        queries.clear();
        counts.clear();
        maxU.clear();
        candCounts.clear();
        cands.clear();
        h_outU.clear();
        h_maxU.clear();
        h_candCounts.clear();
        h_cands.clear();
        h_outUValid = false;
        lastQueryCount = 0;
        lastIndexSize = 0;
        syncedTargetCount = 0;
    }

    // Final tiles are immutable. Rebuild only the open suffix when the
    // serial cluster loop admits more centroids. Empty-word targets still
    // occupy an index and can affect the CPU tie permutation.
    void syncToDevice()
    {
        if (hostTargetCount == syncedTargetCount) return;
        size_t pos = 0;
        const unsigned last = (hostTargetCount-1)/WordTileSize;
        for (unsigned t = syncedTargetCount/WordTileSize; t <= last; ++t) {
            if (t == tiles.size()) tiles.emplace_back(new PostingTile);
            const size_t first = pos;
            while (pos < pendingTriples.size() && pendingTriples[pos].targetIdx/WordTileSize == t)
                ++pos;
            openTile.insert(openTile.end(),pendingTriples.begin()+first,pendingTriples.begin()+pos);
            std::vector<unsigned> offsets(dictSize+1);
            for (const auto &hit : openTile) ++offsets[hit.word+1];
            for (unsigned w = 0; w < dictSize; ++w) offsets[w+1] += offsets[w];
            auto cursor = offsets;
            std::vector<unsigned> postings(openTile.size());
            for (const auto &hit : openTile)
                postings[cursor[hit.word]++] = (unsigned(hit.mult)<<16) | (hit.targetIdx % WordTileSize);
            tiles[t]->offsets.upload(offsets.data(),offsets.size());
            tiles[t]->postings.upload(postings.data(),postings.size());
            if (t < last || hostTargetCount % WordTileSize == 0) openTile.clear();
        }
        std::vector<WordTile> views;
        for (const auto &t : tiles) views.push_back({t->offsets.ptr,t->postings.ptr});
        descriptors.upload(views.data(),views.size());
        pendingTriples.clear();
        syncedTargetCount = hostTargetCount;
    }
};

std::mutex &registryMutex()
{
    // Each resident shard owns its four indexes until its pass finishes.
    if (CudaResidentWorker()) {
        static thread_local std::mutex local;
        return local;
    }
    static std::mutex m;
    return m;
}

std::unordered_map<const USorter *, std::unique_ptr<GpuUSorterInstance>> &registry()
{
    using Map = std::unordered_map<const USorter *, std::unique_ptr<GpuUSorterInstance>>;
    if (CudaResidentWorker()) {
        static thread_local Map local;
        return local;
    }
    static Map map;
    return map;
}

thread_local bool g_BypassUSorterGpu = false;

bool runCountAndExtractLocked(
    const USorter *us,
    GpuUSorterInstance &inst,
    const unsigned char * const *querySeqs,
    const unsigned *queryLens,
    unsigned queryCount,
    unsigned baseIndexSize,
    bool extractCands, unsigned rankLimit = 0, const std::vector<unsigned> *packed = nullptr)
{
    if (*std::max_element(queryLens,queryLens+queryCount) > 65535u) return false;
    // Offsets address the same buffer as the (multiplicity, word) pairs.
    // Strided windows already encoded them when building the overlap matrix.
    std::vector<unsigned> local;
    if (!packed) {
        local.reserve(queryCount*size_t(320) + 1);
        local.resize(queryCount+1);
        for (unsigned q = 0; q < queryCount; ++q) {
            local[q] = unsigned(local.size());
            const unsigned len = queryLens[q];
            const auto *s = querySeqs[q];
            inst.touchedWords.clear();
            for (unsigned i = 0; i+inst.wordLen <= len; ++i) {
                const unsigned w = encodeUSorterWord(s+i,inst.wordLen);
                if (w < inst.dictSize && !inst.encodeScratch[w]++)
                    inst.touchedWords.push_back(std::uint16_t(w));
            }
            for (std::uint16_t w : inst.touchedWords) {
                local.push_back((unsigned(inst.encodeScratch[w])<<16) | w);
                inst.encodeScratch[w] = 0;
            }
        }
        local[queryCount] = unsigned(local.size());
        packed = &local;
    }

    EnsureCudaDeviceSelected();
    inst.syncToDevice();
    inst.queries.upload(packed->data(),packed->size());
    inst.overlapsUploaded = false;
    const std::size_t totalOut = std::size_t(queryCount) * baseIndexSize;
    inst.counts.reserve(totalOut);
    gpu_pairs::launchUSorterCountWordsBatch(inst.descriptors.ptr,baseIndexSize,queryCount,
        inst.queries.ptr,inst.counts.ptr);

    if (rankLimit) {
        const size_t returned = size_t(queryCount)*rankLimit;
        inst.rankScratch.reserve(totalOut);
        inst.ranked.reserve(returned);
        gpu_pairs::launchUSorterRank(inst.counts.ptr,baseIndexSize,queryCount,rankLimit,
            inst.rankScratch.ptr,inst.ranked.ptr);
        inst.h_cands.reserve(returned);
        inst.ranked.download(inst.h_cands.ptr,returned);
    } else if (extractCands) {
        inst.maxU.reserve(queryCount);
        inst.candCounts.reserve(queryCount);
        inst.cands.reserve(size_t(queryCount)*kMaxUSorterGpuCands);
        gpu_pairs::launchUSorterExtractCandidates(
            inst.counts.ptr, baseIndexSize, queryCount,
            inst.maxU.ptr, inst.candCounts.ptr, inst.cands.ptr);

        inst.h_maxU.reserve( std::max<std::size_t>(queryCount, 4096), false );
        inst.h_candCounts.reserve( std::max<std::size_t>(queryCount, 4096), false );
        const std::size_t candCountTotal = std::size_t(queryCount) * kMaxUSorterGpuCands;
        inst.h_cands.reserve( std::max<std::size_t>(candCountTotal, 4096), false );

        const std::size_t metaBytes = queryCount * sizeof(unsigned);
        const std::size_t candBytes = candCountTotal * sizeof(USorterGpuCand);
        checkCuda(cudaMemcpy(inst.h_maxU.ptr, inst.maxU.ptr, metaBytes, cudaMemcpyDeviceToHost));
        checkCuda(cudaMemcpy(inst.h_candCounts.ptr, inst.candCounts.ptr, metaBytes, cudaMemcpyDeviceToHost));
        checkCuda(cudaMemcpy(inst.h_cands.ptr, inst.cands.ptr, candBytes, cudaMemcpyDeviceToHost));
        CudaStats().bytesToHost += 2 * metaBytes + candBytes;
    }

    inst.h_outUValid = false;
    inst.lastQueryCount = queryCount;
    inst.lastIndexSize = baseIndexSize;
    const bool verify = getenv("MUSCLE_CUDA_VERIFY") != nullptr;
    if ((!extractCands && !rankLimit) || verify) {
        inst.h_outU.reserve(std::max<std::size_t>(totalOut, 4096));
        const std::size_t outBytes = totalOut * sizeof(std::uint32_t);
        checkCuda(cudaMemcpy(inst.h_outU.ptr, inst.counts.ptr, outBytes, cudaMemcpyDeviceToHost));
        CudaStats().bytesToHost += outBytes;
        inst.h_outUValid = true;
    }

    if (verify) {
        for (unsigned qCheck : {0u, queryCount - 1u}) {
            std::vector<unsigned> refU(baseIndexSize, 0);
            const unsigned len = queryLens[qCheck];
            if (len >= inst.wordLen) {
                const unsigned char *s = querySeqs[qCheck];
                for (unsigned i = 0; i + inst.wordLen <= len; ++i) {
                    const unsigned w = encodeUSorterWord(s + i, inst.wordLen);
                    if (w >= inst.dictSize)
                        continue;
                    const auto &row = us->m_Rows[w];
                    for (unsigned idx : row)
                        ++refU[idx];
                }
            }
            const std::uint32_t *got = inst.h_outU.ptr + std::size_t(qCheck) * baseIndexSize;
            if (std::memcmp(refU.data(), got, baseIndexSize * sizeof(std::uint32_t)) != 0)
                Die("CUDA USorter count mismatch on query %u (indexSize=%u)", qCheck, baseIndexSize);
        }
    }
    ++CudaStats().usorterBatches;
    return true;
}

} // namespace

bool CudaUSorterActive()
{
    return !g_BypassUSorterGpu && CudaDeviceEligible() &&
        (g_Alpha == ALPHA_Amino || g_Alpha == ALPHA_Nucleo);
}

bool CudaUSorterSetBypass(bool bypass)
{
    const bool previous = g_BypassUSorterGpu;
    g_BypassUSorterGpu = bypass;
    return previous;
}

void CudaUSorterReset(const USorter *us)
{
    if (!us)
        return;
    std::lock_guard<std::mutex> lock(registryMutex());
    auto &map = registry();
    auto it = map.find(us);
    if (it != map.end())
        map.erase(it);
}

void CudaUSorterReleaseAll()
{
    std::lock_guard<std::mutex> lock(registryMutex());
    registry().clear();
}

void CudaUSorterAddSeq(const USorter *us, const unsigned char *seq, unsigned len, unsigned /*seqIndex*/)
{
    unsigned wl = 0, ds = 0;
    if (!g_UseCudaBackend || g_BypassUSorterGpu || !supportedUSorterConfig(us, wl, ds))
        return;
    if (len < wl)
        return;

    std::lock_guard<std::mutex> lock(registryMutex());
    auto &map = registry();
    auto it = map.find(us);
    if (it == map.end()) {
        if (us->m_IndexSeqIndexes.size() != 1)
            return;
        it = map.emplace(us, std::unique_ptr<GpuUSorterInstance>(new GpuUSorterInstance(wl, ds))).first;
    }
    GpuUSorterInstance &inst = *it->second;
    if (!inst.valid || inst.wordLen != wl || inst.dictSize != ds)
        return;

    const unsigned targetIdx = unsigned(us->m_IndexSeqIndexes.size()) - 1u;
    if (targetIdx != inst.hostTargetCount || len > 65535u) {
        inst.valid = false;
        inst.freeDevice();
        return;
    }

    inst.touchedWords.clear();
    const unsigned wordCount = len + 1u - wl;
    for (unsigned i = 0; i < wordCount; ++i) {
        const unsigned w = encodeUSorterWord(seq + i, wl);
        if (w < ds) {
            if (inst.encodeScratch[w]++ == 0)
                inst.touchedWords.push_back(std::uint16_t(w));
        }
    }
    for (std::uint16_t w : inst.touchedWords) {
        inst.pendingTriples.push_back({targetIdx, w, inst.encodeScratch[w]});
        inst.encodeScratch[w] = 0;
    }
    ++inst.hostTargetCount;
}

bool CudaUSorterCountAndExtractBatch(
    const USorter *us,
    const unsigned char * const *querySeqs,
    const unsigned *queryLens,
    unsigned queryCount,
    unsigned baseIndexSize,
    const std::uint32_t *&outCountsPtr,
    const unsigned *&outMaxUPtr,
    const unsigned *&outCandCountsPtr,
    const USorterGpuCand *&outCandsPtr)
{
    unsigned wl = 0, ds = 0;
    if (!CudaUSorterActive() || !supportedUSorterConfig(us, wl, ds) || !queryCount || !baseIndexSize)
        return false;

    std::lock_guard<std::mutex> lock(registryMutex());
    auto &map = registry();
    auto it = map.find(us);
    if (it == map.end() || !it->second->valid)
        return false;
    GpuUSorterInstance &inst = *it->second;
    if (inst.wordLen != wl || inst.dictSize != ds ||
        inst.hostTargetCount != baseIndexSize || us->m_IndexSeqIndexes.size() != baseIndexSize)
        return false;

    try {
        if (!runCountAndExtractLocked(us, inst, querySeqs, queryLens, queryCount, baseIndexSize, true))
            return false;
        outCountsPtr = inst.h_outUValid ? inst.h_outU.ptr : nullptr;
        outMaxUPtr = inst.h_maxU.ptr;
        outCandCountsPtr = inst.h_candCounts.ptr;
        outCandsPtr = inst.h_cands.ptr;
        return true;
    } catch (const std::exception &e) {
        ReportCudaFallback("USorter", e.what());
        inst.valid = false;
        inst.freeDevice();
        return false;
    }
}

size_t CudaRankBatchSize(size_t targets)
{
    const size_t rowBytes = (sizeof(unsigned)+sizeof(USorterGpuCand))*targets;
    return ClampCudaSize(GetCudaDeviceProfile().workerScratchBytes()/rowBytes,64,4096);
}

bool CudaUSorterRankBatch(const USorter &us, const unsigned char *const *queries,
    const unsigned *lengths, unsigned count, unsigned limit, std::vector<USorterGpuCand> &ranks,
    const std::vector<unsigned> *packed)
{
    const size_t size = us.m_IndexSeqIndexes.size();
    if (!CudaUSorterActive() || !count || !limit || limit > kMaxUSorterGpuCands || !size || size >= INT_MAX)
        return false;
    std::lock_guard<std::mutex> lock(registryMutex());
    auto it = registry().find(&us);
    if (it == registry().end() || !it->second->valid || it->second->hostTargetCount != size)
        return false;
    auto &inst = *it->second;
    try {
        if (!runCountAndExtractLocked(&us,inst,queries,lengths,count,unsigned(size),false,limit,packed))
            return false;
        ranks.assign(inst.h_cands.ptr,inst.h_cands.ptr+size_t(count)*limit);
        return true;
    } catch (const std::exception &e) {
        ReportCudaFallback("USorter rank",e.what());
        inst.valid = false;
        inst.freeDevice();
        return false;
    }
}

bool CudaUSorterRankAdded(const USorter &us, unsigned count, unsigned limit,
    const std::vector<unsigned> &overlaps, const std::vector<unsigned> &added,
    const std::vector<unsigned> &prefixes, std::vector<USorterGpuCand> &ranks)
{
    std::lock_guard<std::mutex> lock(registryMutex());
    auto it = registry().find(&us);
    if (it == registry().end() || !it->second->valid) return false;
    auto &inst = *it->second;
    const unsigned size = inst.lastIndexSize;
    if (!count || !limit || limit > kMaxUSorterGpuCands || count != inst.lastQueryCount ||
        size != us.m_IndexSeqIndexes.size() || size+added.size() >= INT_MAX || added.empty() ||
        prefixes.size() != count || overlaps.size() != size_t(count)*count ||
        *std::max_element(added.begin(),added.end()) >= count ||
        *std::max_element(prefixes.begin(),prefixes.end()) > added.size()) return false;
    try {
        if (!inst.overlapsUploaded) {
            inst.overlaps.upload(overlaps.data(),overlaps.size());
            inst.overlapsUploaded = true;
        }
        inst.added.upload(added.data(),added.size());
        inst.prefixes.upload(prefixes.data(),prefixes.size());
        inst.rankScratch.reserve(size_t(count)*(size+added.size()));
        inst.ranked.reserve(size_t(count)*limit);
        inst.h_cands.reserve(size_t(count)*limit,false);
        gpu_pairs::launchUSorterRank(inst.counts.ptr,size,count,limit,inst.rankScratch.ptr,
            inst.ranked.ptr,inst.overlaps.ptr,inst.added.ptr,inst.prefixes.ptr,unsigned(added.size()));
        inst.ranked.download(inst.h_cands.ptr,size_t(count)*limit);
        ranks.assign(inst.h_cands.ptr,inst.h_cands.ptr+size_t(count)*limit);
        return true;
    } catch (const std::exception &e) {
        ReportCudaFallback("USorter rank",e.what());
        return false;
    }
}

const std::uint32_t *CudaUSorterEnsureHostCounts(
    const USorter *us,
    unsigned queryCount,
    unsigned baseIndexSize)
{
    if (!us || !queryCount || !baseIndexSize)
        return nullptr;
    std::lock_guard<std::mutex> lock(registryMutex());
    auto &map = registry();
    auto it = map.find(us);
    if (it == map.end() || !it->second->valid)
        return nullptr;
    GpuUSorterInstance &inst = *it->second;
    if (inst.lastQueryCount != queryCount || inst.lastIndexSize != baseIndexSize || !inst.counts.ptr)
        return nullptr;
    if (!inst.h_outUValid) {
        try {
            const std::size_t totalOut = std::size_t(queryCount) * baseIndexSize;
            inst.h_outU.reserve(std::max<std::size_t>(totalOut, 4096));
            const std::size_t outBytes = totalOut * sizeof(std::uint32_t);
            checkCuda(cudaMemcpy(inst.h_outU.ptr, inst.counts.ptr, outBytes, cudaMemcpyDeviceToHost));
            CudaStats().bytesToHost += outBytes;
            inst.h_outUValid = true;
        } catch (const std::exception &) {
            return nullptr;
        }
    }
    return inst.h_outU.ptr;
}

bool CudaUSorterCountBatch(
    const USorter *us,
    const unsigned char * const *querySeqs,
    const unsigned *queryLens,
    unsigned queryCount,
    unsigned baseIndexSize,
    std::vector<std::uint32_t> &outCounts)
{
    unsigned wl = 0, ds = 0;
    if (!CudaUSorterActive() || !supportedUSorterConfig(us, wl, ds) || !queryCount || !baseIndexSize)
        return false;

    std::lock_guard<std::mutex> lock(registryMutex());
    auto &map = registry();
    auto it = map.find(us);
    if (it == map.end() || !it->second->valid)
        return false;
    GpuUSorterInstance &inst = *it->second;
    if (inst.wordLen != wl || inst.dictSize != ds ||
        inst.hostTargetCount != baseIndexSize || us->m_IndexSeqIndexes.size() != baseIndexSize)
        return false;

    try {
        if (!runCountAndExtractLocked(us, inst, querySeqs, queryLens, queryCount, baseIndexSize, false))
            return false;
        const std::size_t totalOut = std::size_t(queryCount) * baseIndexSize;
        outCounts.resize(totalOut);
        std::memcpy(outCounts.data(), inst.h_outU.ptr, totalOut * sizeof(std::uint32_t));
        return true;
    } catch (const std::exception &e) {
        ReportCudaFallback("USorter", e.what());
        inst.valid = false;
        inst.freeDevice();
        return false;
    }
}

bool CudaUSorterSearchSingle(
    USorter &us,
    const unsigned char *seq,
    unsigned len,
    std::vector<unsigned> &topSeqIndexes,
    std::vector<unsigned> &topWordCounts,
    unsigned limit)
{
    const unsigned indexSize = unsigned(us.m_IndexSeqIndexes.size());
    if (indexSize < 2048 || limit == 0 || len < us.m_WordLength || !CudaUSorterActive())
        return false;

    const std::uint32_t *uPtr = nullptr;
    const unsigned *maxUPtr = nullptr;
    const unsigned *candCntPtr = nullptr;
    const USorterGpuCand *candsPtr = nullptr;
    if (!CudaUSorterCountAndExtractBatch(&us, &seq, &len, 1, indexSize,
            uPtr, maxUPtr, candCntPtr, candsPtr))
        return false;

    topSeqIndexes.clear();
    topWordCounts.clear();
    if (maxUPtr[0] > 1u) {
        const unsigned count = std::min(indexSize, limit);
        const unsigned cc = candCntPtr[0];
        bool fastDone = false;
        if (cc != UINT_MAX) {
            std::vector<USorterGpuCand> sorted(candsPtr, candsPtr + cc);
            std::sort(sorted.begin(), sorted.end(), [](const USorterGpuCand &a, const USorterGpuCand &b) {
                return a.count > b.count;
            });
            const unsigned take = std::min(cc, count);
            bool hasTie = (cc > count && sorted[count - 1].count == sorted[count].count);
            for (unsigned i = 0; !hasTie && i + 1 < take; ++i)
                if (sorted[i].count == sorted[i + 1].count)
                    hasTie = true;
            if (!hasTie) {
                topSeqIndexes.reserve(take);
                topWordCounts.reserve(take);
                for (unsigned i = 0; i < take; ++i) {
                    topSeqIndexes.push_back(us.m_IndexSeqIndexes[sorted[i].targetIdx]);
                    topWordCounts.push_back(sorted[i].count);
                }
                fastDone = true;
            }
        }
        if (!fastDone) {
            if (!uPtr)
                uPtr = CudaUSorterEnsureHostCounts(&us, 1, indexSize);
            if (!uPtr)
                return false;
            std::vector<unsigned> order(indexSize);
            if (count == indexSize)
                QuickSortOrderDesc(uPtr, indexSize, order.data());
            else
                RankPrefixDescending(uPtr, indexSize, count, order.data());

            const unsigned topWordCount = uPtr[order[0]];
            unsigned minU = topWordCount / 2 - 1;
            if (minU == 0)
                minU = 1;
            for (unsigned i = 0; i < count; ++i) {
                const unsigned idx = order[i];
                const unsigned wc = uPtr[idx];
                if (wc < minU)
                    break;
                topSeqIndexes.push_back(us.m_IndexSeqIndexes[idx]);
                topWordCounts.push_back(wc);
            }
        }
    }

    if (getenv("MUSCLE_CUDA_VERIFY") != nullptr) {
        std::vector<unsigned> refSeqs, refCounts;
        g_BypassUSorterGpu = true;
        us.SearchSeq(seq, len, refSeqs, refCounts, limit);
        g_BypassUSorterGpu = false;
        if (refSeqs != topSeqIndexes || refCounts != topWordCounts)
            Die("CUDA USorterSearchSingle mismatch (indexSize=%u)", indexSize);
    }
    return true;
}

unsigned CudaRankWordCounts(const unsigned *counts, unsigned size, unsigned limit, unsigned *order)
{
    if (!size || !limit) return 0;
    const unsigned maxCount = *std::max_element(counts,counts+size);
    // The unsigned stock cutoff underflows when the best count is zero or one.
    if (maxCount < 2) return 0;
    const unsigned cutoff = std::max(1u,maxCount/2-1);
    const unsigned hits = unsigned(std::count_if(counts,counts+size,
        [cutoff](unsigned n) { return n >= cutoff; }));
    const unsigned take = std::min(hits,limit);
    if (hits <= 32 && hits*4 <= size) {
        unsigned used = 0;
        for (unsigned i = 0; i < size; ++i)
            if (counts[i] >= cutoff) order[used++] = i;
        std::sort(order,order+used,[&](unsigned a,unsigned b) { return counts[a] > counts[b]; });
        unsigned i = 1;
        while (i < used && i <= take && counts[order[i-1]] != counts[order[i]]) ++i;
        if (i == used || i > take) return take;
    }
    // Hoare partitioning can permute equal hits through discarded positions.
    // Rank the original dense array for ties, stopping below the last hit.
    RankPrefixDescending(counts,size,take,order);
    return take;
}

// Compile the inverse square root on the same host as USorter. In particular,
// GCC fast-math uses an x86 reciprocal-square-root estimate and a Newton step.
static __attribute__((noinline)) float wordScale(unsigned x, unsigned y)
{
    return 1.f / std::sqrt(float(x)*float(y));
}

bool CudaNormalizedRanks(const USorter &index, const MultiSequence &seqs,
    const vector<unsigned> &lengths, const vector<unsigned> &queries,
    unsigned limit, vector<vector<unsigned>> &ranks)
{
    using namespace gpu_pairs;
    const unsigned n = unsigned(index.m_IndexSeqIndexes.size());
    if (!n || queries.empty() || !CudaDeviceEligible()) return false;
    try {
        const double start = CudaClockSeconds();
        size_t freeBytes, total;
        checkCuda(CudaMemoryInfo(freeBytes,total));
        vector<size_t> offsets(index.m_Rows.size()+1);
        for (size_t w = 0; w < index.m_Rows.size(); ++w)
            offsets[w+1] = offsets[w]+index.m_Rows[w].size();
        vector<unsigned> distinct = lengths;
        std::sort(distinct.begin(),distinct.end());
        distinct.erase(std::unique(distinct.begin(),distinct.end()),distinct.end());
        const size_t stride = distinct.size();
        const size_t table = stride*stride*sizeof(float);
        const size_t fixed = table+offsets.back()*sizeof(unsigned)+offsets.size()*sizeof(size_t)+n*sizeof(WordTarget);
        if (fixed > freeBytes/2) return false;
        vector<float> scales(stride*stride);
        for (unsigned i = 0; i < stride; ++i)
            for (unsigned j = 0; j < stride; ++j)
                if (distinct[i] && distinct[j])
                    scales[size_t(i)*stride+j] = wordScale(distinct[i],distinct[j]);
        auto code = [&](unsigned id) {
            return unsigned(std::lower_bound(distinct.begin(),distinct.end(),lengths[id])-distinct.begin());
        };
        vector<unsigned> postings(offsets.back());
        for (size_t w = 0; w < index.m_Rows.size(); ++w)
            std::copy(index.m_Rows[w].begin(),index.m_Rows[w].end(),postings.begin()+offsets[w]);
        vector<WordTarget> targets;
        targets.reserve(n);
        for (unsigned id : index.m_IndexSeqIndexes) targets.push_back({id,code(id)});
        const unsigned blocks = unsigned(std::min<size_t>({queries.size(),
            size_t(GetCudaDeviceProfile().hardware.multiProcessorCount)*12,
            (freeBytes-fixed)/2/(sizeof(unsigned long long)+sizeof(unsigned))/n}));
        if (!blocks) return false;
        StreamBuffer<size_t> dOffsets;
        StreamBuffer<WordTarget> dTargets;
        StreamBuffer<WordQuery> dQueries;
        StreamBuffer<unsigned> dPostings, dTouched, dWords, dRanks;
        StreamBuffer<unsigned long long> dCounts;
        StreamBuffer<float> dScales;
        dOffsets.upload(offsets.data(),offsets.size());
        dPostings.upload(postings.data(),postings.size());
        dTargets.upload(targets.data(),n);
        dScales.upload(scales.data(),scales.size());
        dTouched.reserve(size_t(n)*blocks);
        dCounts.reserve(size_t(n)*blocks);
        checkCuda(cudaMemsetAsync(dCounts.ptr,0,size_t(n)*blocks*sizeof(unsigned long long)));
        ranks.resize(queries.size());
        vector<unsigned> words, encoded, result;
        vector<WordQuery> batch;
        const bool verify = getenv("MUSCLE_CUDA_VERIFY");
        std::unique_ptr<USorter::NormalizedSearchScratch> scratch;
        if (verify) scratch.reset(new USorter::NormalizedSearchScratch(index));
        for (size_t first = 0; first < queries.size(); first += batch.size()) {
            words.clear();
            batch.clear();
            while (first+batch.size() < queries.size() && batch.size() < blocks*32u) {
                const unsigned id = queries[first+batch.size()];
                index.EncodeWords(seqs.GetSequence(id)->GetBytePtr(),lengths[id],encoded);
                if (!batch.empty() && words.size()+encoded.size() > (32u<<20)) break;
                const unsigned pos = unsigned(words.size());
                words.insert(words.end(),encoded.begin(),encoded.end());
                batch.push_back({id,code(id),pos,unsigned(words.size())});
            }
            dWords.upload(words.data(),words.size());
            dQueries.upload(batch.data(),batch.size());
            result.resize(batch.size()*limit);
            dRanks.reserve(result.size());
            launchNormalizedRanks(dOffsets.ptr,dPostings.ptr,dTargets.ptr,n,dScales.ptr,unsigned(stride),
                dWords.ptr,dQueries.ptr,unsigned(batch.size()),limit,blocks,dCounts.ptr,dTouched.ptr,dRanks.ptr);
            dRanks.download(result.data(),result.size());
            ++CudaStats().usorterBatches;
            for (size_t j = 0; j < batch.size(); ++j) {
                const auto it = result.begin()+j*limit;
                auto &row = ranks[first+j];
                row.assign(it,std::find(it,it+limit,UINT_MAX));
                if (verify) {
                    const unsigned id = batch[j].id;
                    const auto &ref = index.SearchSeqTopKNormalizedExcludeSelf(
                        seqs.GetSequence(id)->GetBytePtr(),id,lengths,limit,*scratch);
                    if (ref != row) Die("CUDA normalized %u-mer top %u mismatch at query %u",index.m_WordLength,limit,id);
                }
            }
        }
        Log("CUDA normalized %u-mer: %zu queries, %u targets, top %u, %.4fs\n",
            index.m_WordLength,queries.size(),n,limit,CudaClockSeconds()-start);
        return true;
    } catch (const std::exception &e) {
        ReportCudaFallback("normalized word ranking",e.what());
        ranks.clear();
        return false;
    }
}


namespace {
struct GuideInput {
    StreamBuffer<byte> dLetters;
    StreamBuffer<size_t> dOffsets;
    StreamBuffer<int> dScore;

    GuideInput(const vector<vector<byte>> &letters, const int score[][21])
    {
        vector<size_t> offsets(letters.size()+1);
        vector<byte> flat;
        for (size_t i = 0; i < letters.size(); ++i) {
            flat.insert(flat.end(),letters[i].begin(),letters[i].end());
            offsets[i+1] = flat.size();
        }
        dLetters.upload(flat.data(),flat.size());
        dOffsets.upload(offsets.data(),offsets.size());
        dScore.upload(&score[0][0],21*21);
    }
};
}

bool CudaProteinGuideRows(const vector<vector<byte>> &letters, const int score[][21],
    const vector<int> &penalty, const vector<vector<gpu_pairs::SeedHit>> &index,
    unsigned maxHits, unsigned limit, const vector<unsigned> &anchors, vector<vector<unsigned>> &rows)
{
    using namespace gpu_pairs;
    if (!CudaDeviceEligible()) return false;
    try {
        const double start = CudaClockSeconds();
        const unsigned n = unsigned(letters.size());
        // The same bounded posting list supplies both the query positions and
        // the target positions. Singletons can only encounter their own row.
        vector<unsigned> starts(n+1);
        for (const auto &list : index)
            if (list.size() > 1 && list.size() <= maxHits)
                for (auto hit : list) ++starts[hit.Seq+1];
        for (unsigned i = 0; i < n; ++i) starts[i+1] += starts[i];
        vector<unsigned> cursor = starts;
        vector<SeedWord> words(starts.back());
        vector<SeedHit> hits;
        hits.reserve(words.size());
        for (size_t w = 0; w < index.size(); ++w) {
            const auto &list = index[w];
            if (list.size() <= 1 || list.size() > maxHits) continue;
            const unsigned span = w < index.size()/2 ? 5 : 7;
            for (auto hit : list)
                words[cursor[hit.Seq]++] = {hit.Pos,unsigned(hits.size()),unsigned(list.size()),span};
            hits.insert(hits.end(),list.begin(),list.end());
        }
        GuideInput input(letters,score);
        StreamBuffer<SeedHit> dIndex;
        StreamBuffer<SeedWord> dWords;
        StreamBuffer<int> dPenalty;
        StreamBuffer<unsigned> dStarts, dRanks, dTouched;
        StreamBuffer<unsigned long long> dBest;
        dIndex.upload(hits.data(),hits.size());
        dWords.upload(words.data(),words.size());
        dPenalty.upload(penalty.data(),n);
        dStarts.upload(starts.data(),starts.size());
        vector<unsigned> ranks(size_t(n)*limit);
        dRanks.reserve(ranks.size());
        size_t freeBytes, total;
        checkCuda(CudaMemoryInfo(freeBytes,total));
        const unsigned blocks = unsigned(std::min<size_t>({n,
            size_t(GetCudaDeviceProfile().hardware.multiProcessorCount)*8,
            freeBytes/2/(sizeof(unsigned long long)+sizeof(unsigned))/n}));
        if (!blocks) return false;
        dBest.reserve(size_t(blocks)*n);
        dTouched.reserve(size_t(blocks)*n);
        checkCuda(cudaMemsetAsync(dBest.ptr,0,size_t(blocks)*n*sizeof(unsigned long long)));
        launchSeedRanks(input.dLetters.ptr,input.dOffsets.ptr,input.dScore.ptr,dPenalty.ptr,
            dIndex.ptr,dWords.ptr,dStarts.ptr,n,limit,blocks,dBest.ptr,dTouched.ptr,dRanks.ptr);
        dRanks.download(ranks.data(),ranks.size());
        for (unsigned i = 0; i < n; ++i) {
            const auto it = ranks.begin()+size_t(i)*limit;
            rows[i].assign(it,std::find(it,it+limit,UINT_MAX));
            if (rows[i].empty())
                for (unsigned a : anchors) if (a != i) rows[i].push_back(a);
        }
        Log("CUDA guide seeds: %u queries, %zu postings, %.4fs\n",n,hits.size(),CudaClockSeconds()-start);
        return true;
    } catch (const std::exception &e) {
        ReportCudaFallback("protein guide seeds",e.what());
        return false;
    }
}

bool CudaProteinGuideScores(const vector<vector<byte>> &letters, const int score[][21],
    const vector<SparseDistEdge> &edges, vector<int> &best)
{
    using namespace gpu_pairs;
    if (!CudaDeviceEligible() || edges.empty()) return false;
    const double start = CudaClockSeconds();
    try {
        GuideInput input(letters,score);
        StreamBuffer<int> dBest;
        StreamBuffer<GuidePair> dPairs;
        best.resize(edges.size());
        const size_t batch = GetCudaDeviceProfile().pairBatchSize()*8;
        vector<GuidePair> jobs[4];
        size_t completed = 0;
        for (size_t first = 0; first < edges.size(); first += batch) {
            const unsigned n = unsigned(min(batch,edges.size()-first));
            dBest.reserve(n);
            checkCuda(cudaMemsetAsync(dBest.ptr,0xff,n*sizeof(int)));
            for (unsigned i = 0; i < n; ++i) {
                const auto &e = edges[first+i];
                const size_t y = letters[e.Hi].size();
                if (y > 1024) continue;
                jobs[y <= 128 ? 0 : y <= 256 ? 1 : y <= 512 ? 2 : 3].push_back({e.Lo,e.Hi,i});
            }
            for (unsigned k = 0; k < 4; ++k) {
                auto &group = jobs[k];
                if (group.empty()) continue;
                dPairs.upload(group.data(),group.size());
                launchProteinGuide(input.dLetters.ptr,input.dOffsets.ptr,input.dScore.ptr,dPairs.ptr,unsigned(group.size()),
                    128u << k,dBest.ptr);
                completed += group.size();
                group.clear();
            }
            dBest.download(best.data()+first,n);
        }
        Log("CUDA protein guide: %zu/%zu integer scores, %.4fs\n",completed,edges.size(),CudaClockSeconds()-start);
        return true;
    } catch (const std::exception &e) {
        ReportCudaFallback("protein guide scores",e.what());
        return false;
    }
}

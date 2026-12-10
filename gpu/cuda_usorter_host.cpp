#include "muscle.h"
#include "usorter.h"
#include "sort.h"
#include "cuda_core.h"
#include "cuda_usorter.h"
#include <algorithm>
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

    std::uint32_t *d_qOffsets = nullptr;
    std::size_t d_qOffsetsCap = 0;
    std::uint16_t *d_qWords = nullptr;
    std::uint16_t *d_qMults = nullptr;
    std::size_t d_qTermsCap = 0;
    std::uint32_t *d_outU = nullptr;
    std::size_t d_outUCap = 0;

    unsigned *d_maxU = nullptr;
    unsigned *d_candCounts = nullptr;
    USorterGpuCand *d_cands = nullptr;
    std::size_t d_queryMetaCap = 0;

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

    ~GpuUSorterInstance()
    {
        freeDevice();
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
        if (d_qOffsets) { safeCudaFree(d_qOffsets); d_qOffsets = nullptr; }
        if (d_qWords) { safeCudaFree(d_qWords); d_qWords = nullptr; }
        if (d_qMults) { safeCudaFree(d_qMults); d_qMults = nullptr; }
        if (d_outU) { safeCudaFree(d_outU); d_outU = nullptr; }
        if (d_maxU) { safeCudaFree(d_maxU); d_maxU = nullptr; }
        if (d_candCounts) { safeCudaFree(d_candCounts); d_candCounts = nullptr; }
        if (d_cands) { safeCudaFree(d_cands); d_cands = nullptr; }
        h_outU.clear();
        h_maxU.clear();
        h_candCounts.clear();
        h_cands.clear();
        h_outUValid = false;
        lastQueryCount = 0;
        lastIndexSize = 0;
        d_qOffsetsCap = 0;
        d_qTermsCap = 0;
        d_outUCap = 0;
        d_queryMetaCap = 0;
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
    bool extractCands, unsigned rankLimit = 0)
{
    std::vector<std::uint32_t> qOffsets(queryCount + 1, 0);
    std::vector<std::uint16_t> qWords;
    std::vector<std::uint16_t> qMults;
    qWords.reserve(std::size_t(queryCount) * 320u);
    qMults.reserve(std::size_t(queryCount) * 320u);

    for (unsigned q = 0; q < queryCount; ++q) {
        qOffsets[q] = std::uint32_t(qWords.size());
        const unsigned len = queryLens[q];
        if (len < inst.wordLen)
            continue;
        if (len > 65535u)
            return false;
        const unsigned char *s = querySeqs[q];
        inst.touchedWords.clear();
        const unsigned wc = len + 1u - inst.wordLen;
        for (unsigned i = 0; i < wc; ++i) {
            const unsigned w = encodeUSorterWord(s + i, inst.wordLen);
            if (w < inst.dictSize) {
                if (inst.encodeScratch[w]++ == 0)
                    inst.touchedWords.push_back(std::uint16_t(w));
            }
        }
        for (std::uint16_t w : inst.touchedWords) {
            qWords.push_back(w);
            qMults.push_back(inst.encodeScratch[w]);
            inst.encodeScratch[w] = 0;
        }
    }
    qOffsets[queryCount] = std::uint32_t(qWords.size());

    EnsureCudaDeviceSelected();
    inst.syncToDevice();

    if (queryCount + 1 > inst.d_qOffsetsCap) {
        if (inst.d_qOffsets) { safeCudaFree(inst.d_qOffsets); inst.d_qOffsets = nullptr; }
        inst.d_qOffsetsCap = std::max<std::size_t>(queryCount + 1, 512);
        checkCuda(cudaMalloc(reinterpret_cast<void **>(&inst.d_qOffsets),
            inst.d_qOffsetsCap * sizeof(std::uint32_t)));
    }
    const std::size_t offBytes = (queryCount + 1) * sizeof(std::uint32_t);
    checkCuda(cudaMemcpy(inst.d_qOffsets, qOffsets.data(), offBytes, cudaMemcpyHostToDevice));
    CudaStats().bytesToDevice += offBytes;

    const std::size_t totalTerms = qWords.size();
    if (totalTerms > inst.d_qTermsCap) {
        if (inst.d_qWords) { safeCudaFree(inst.d_qWords); inst.d_qWords = nullptr; }
        if (inst.d_qMults) { safeCudaFree(inst.d_qMults); inst.d_qMults = nullptr; }
        inst.d_qTermsCap = std::max<std::size_t>(totalTerms, 65536);
        checkCuda(cudaMalloc(reinterpret_cast<void **>(&inst.d_qWords),
            inst.d_qTermsCap * sizeof(std::uint16_t)));
        checkCuda(cudaMalloc(reinterpret_cast<void **>(&inst.d_qMults),
            inst.d_qTermsCap * sizeof(std::uint16_t)));
    }
    if (totalTerms) {
        const std::size_t termBytes = totalTerms * sizeof(std::uint16_t);
        checkCuda(cudaMemcpy(inst.d_qWords, qWords.data(), termBytes, cudaMemcpyHostToDevice));
        checkCuda(cudaMemcpy(inst.d_qMults, qMults.data(), termBytes, cudaMemcpyHostToDevice));
        CudaStats().bytesToDevice += 2 * termBytes;
    }

    const std::size_t totalOut = std::size_t(queryCount) * baseIndexSize;
    if (totalOut > inst.d_outUCap) {
        if (inst.d_outU) { safeCudaFree(inst.d_outU); inst.d_outU = nullptr; }
        inst.d_outUCap = std::max({totalOut, inst.d_outUCap+inst.d_outUCap/2, size_t(256*1024)});
        checkCuda(cudaMalloc(reinterpret_cast<void **>(&inst.d_outU),
            inst.d_outUCap * sizeof(std::uint32_t)));
    }

    gpu_pairs::launchUSorterCountWordsBatch(
        inst.descriptors.ptr, baseIndexSize, queryCount,
        inst.d_qOffsets, inst.d_qWords, inst.d_qMults, inst.d_outU);

    if (rankLimit) {
        const size_t returned = size_t(queryCount)*rankLimit;
        inst.rankScratch.reserve(totalOut);
        inst.ranked.reserve(returned);
        gpu_pairs::launchUSorterRank(inst.d_outU,baseIndexSize,queryCount,rankLimit,
            inst.rankScratch.ptr,inst.ranked.ptr);
        inst.h_cands.reserve(returned);
        inst.ranked.download(inst.h_cands.ptr,returned);
    } else if (extractCands) {
        if (queryCount > inst.d_queryMetaCap) {
            if (inst.d_maxU) { safeCudaFree(inst.d_maxU); inst.d_maxU = nullptr; }
            if (inst.d_candCounts) { safeCudaFree(inst.d_candCounts); inst.d_candCounts = nullptr; }
            if (inst.d_cands) { safeCudaFree(inst.d_cands); inst.d_cands = nullptr; }
            inst.d_queryMetaCap = std::max<std::size_t>(queryCount, 256);
            checkCuda(cudaMalloc(reinterpret_cast<void **>(&inst.d_maxU),
                inst.d_queryMetaCap * sizeof(unsigned)));
            checkCuda(cudaMalloc(reinterpret_cast<void **>(&inst.d_candCounts),
                inst.d_queryMetaCap * sizeof(unsigned)));
            checkCuda(cudaMalloc(reinterpret_cast<void **>(&inst.d_cands),
                inst.d_queryMetaCap * kMaxUSorterGpuCands * sizeof(USorterGpuCand)));
        }
        gpu_pairs::launchUSorterExtractCandidates(
            inst.d_outU, baseIndexSize, queryCount,
            inst.d_maxU, inst.d_candCounts, inst.d_cands);

        inst.h_maxU.reserve( std::max<std::size_t>(queryCount, 4096), false );
        inst.h_candCounts.reserve( std::max<std::size_t>(queryCount, 4096), false );
        const std::size_t candCountTotal = std::size_t(queryCount) * kMaxUSorterGpuCands;
        inst.h_cands.reserve( std::max<std::size_t>(candCountTotal, 4096), false );

        const std::size_t metaBytes = queryCount * sizeof(unsigned);
        const std::size_t candBytes = candCountTotal * sizeof(USorterGpuCand);
        checkCuda(cudaMemcpy(inst.h_maxU.ptr, inst.d_maxU, metaBytes, cudaMemcpyDeviceToHost));
        checkCuda(cudaMemcpy(inst.h_candCounts.ptr, inst.d_candCounts, metaBytes, cudaMemcpyDeviceToHost));
        checkCuda(cudaMemcpy(inst.h_cands.ptr, inst.d_cands, candBytes, cudaMemcpyDeviceToHost));
        CudaStats().bytesToHost += 2 * metaBytes + candBytes;
    }

    inst.h_outUValid = false;
    inst.lastQueryCount = queryCount;
    inst.lastIndexSize = baseIndexSize;
    const bool verify = getenv("MUSCLE_CUDA_VERIFY") != nullptr;
    if ((!extractCands && !rankLimit) || verify) {
        inst.h_outU.reserve(std::max<std::size_t>(totalOut, 4096));
        const std::size_t outBytes = totalOut * sizeof(std::uint32_t);
        checkCuda(cudaMemcpy(inst.h_outU.ptr, inst.d_outU, outBytes, cudaMemcpyDeviceToHost));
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

bool CudaUSorterRankBatch(const USorter &us, const unsigned char *const *queries,
    const unsigned *lengths, unsigned count, unsigned limit, std::vector<USorterGpuCand> &ranks)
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
        if (!runCountAndExtractLocked(&us,inst,queries,lengths,count,unsigned(size),false,limit))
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
        inst.overlaps.upload(overlaps.data(),overlaps.size());
        inst.added.upload(added.data(),added.size());
        inst.prefixes.upload(prefixes.data(),prefixes.size());
        inst.rankScratch.reserve(size_t(count)*(size+added.size()));
        inst.ranked.reserve(size_t(count)*limit);
        inst.h_cands.reserve(size_t(count)*limit,false);
        gpu_pairs::launchUSorterRank(inst.d_outU,size,count,limit,inst.rankScratch.ptr,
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
    if (inst.lastQueryCount != queryCount || inst.lastIndexSize != baseIndexSize || !inst.d_outU)
        return nullptr;
    if (!inst.h_outUValid) {
        try {
            const std::size_t totalOut = std::size_t(queryCount) * baseIndexSize;
            inst.h_outU.reserve(std::max<std::size_t>(totalOut, 4096));
            const std::size_t outBytes = totalOut * sizeof(std::uint32_t);
            checkCuda(cudaMemcpy(inst.h_outU.ptr, inst.d_outU, outBytes, cudaMemcpyDeviceToHost));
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

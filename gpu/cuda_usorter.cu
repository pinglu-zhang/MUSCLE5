#include "muscle.h"
#include "usorter.h"
#include "sort.h"
#include "cuda_usorter.h"
#include "cuda_pairs.h"
#include "dispatch.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace {

constexpr unsigned kAminoDictSize = 8000;
constexpr unsigned kNucleoDictSize = 65536;
constexpr unsigned kInitialTargetCap = 4096;

inline void checkUsCuda(cudaError_t status)
{
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

struct TargetTriple {
    std::uint32_t targetIdx;
    std::uint16_t word;
    std::uint16_t mult;
};

__global__ void scatterTargetWordsKernel(
    const TargetTriple * __restrict__ triples,
    unsigned count,
    std::uint16_t * __restrict__ wordTargetCounts,
    std::size_t targetCap)
{
    const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count)
        return;
    const TargetTriple t = triples[idx];
    wordTargetCounts[std::size_t(t.word) * targetCap + t.targetIdx] = t.mult;
}

__global__ void countWordsBatchKernel(
    const std::uint16_t * __restrict__ wordTargetCounts,
    std::size_t targetCap,
    unsigned indexSize,
    const std::uint32_t * __restrict__ qOffsets,
    const std::uint16_t * __restrict__ qWords,
    const std::uint16_t * __restrict__ qMults,
    std::uint32_t * __restrict__ outU)
{
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned q = blockIdx.y;
    if (t >= indexSize)
        return;

    const std::uint32_t beg = qOffsets[q];
    const std::uint32_t end = qOffsets[q + 1];
    std::uint32_t acc = 0;
    for (std::uint32_t k = beg; k < end; ++k) {
        const std::uint16_t w = qWords[k];
        const std::uint16_t m = qMults[k];
        const std::uint16_t c = wordTargetCounts[std::size_t(w) * targetCap + t];
        acc += std::uint32_t(m) * std::uint32_t(c);
    }
    outU[std::size_t(q) * indexSize + t] = acc;
}

// Per-query block (256 threads): finds maxU across [0, indexSize), computes
// baseMinU = max(1, maxU/2 - 1), and extracts all (count, targetIdx) >= baseMinU.
__global__ void extractQueryCandidatesKernel(
    const std::uint32_t * __restrict__ outU,
    unsigned indexSize,
    unsigned * __restrict__ outMaxU,
    unsigned * __restrict__ outCandCount,
    USorterGpuCand * __restrict__ outCands)
{
    __shared__ unsigned warpMax[8];
    __shared__ unsigned sMaxU;
    __shared__ unsigned sCount;

    const unsigned q = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const std::uint32_t * __restrict__ row = outU + std::size_t(q) * indexSize;

    unsigned localMax = 0u;
    for (unsigned t = tid; t < indexSize; t += 256u) {
        const unsigned v = row[t];
        if (v > localMax)
            localMax = v;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        const unsigned other = __shfl_down_sync(0xffffffffu, localMax, offset);
        if (other > localMax)
            localMax = other;
    }
    if ((tid & 31u) == 0u)
        warpMax[tid >> 5] = localMax;
    __syncthreads();

    if (tid == 0u) {
        unsigned m = warpMax[0];
        for (unsigned w = 1u; w < 8u; ++w)
            if (warpMax[w] > m)
                m = warpMax[w];
        sMaxU = m;
        sCount = 0u;
        outMaxU[q] = m;
    }
    __syncthreads();

    const unsigned maxU = sMaxU;
    if (maxU == 0u) {
        if (tid == 0u)
            outCandCount[q] = 0u;
        return;
    }

    const unsigned minU = (maxU / 2u > 1u) ? (maxU / 2u - 1u) : 1u;
    USorterGpuCand * __restrict__ dst = outCands + std::size_t(q) * kMaxUSorterGpuCands;

    for (unsigned t = tid; t < indexSize; t += 256u) {
        const unsigned v = row[t];
        if (v >= minU) {
            const unsigned pos = atomicAdd(&sCount, 1u);
            if (pos < kMaxUSorterGpuCands)
                dst[pos] = {v, t};
        }
    }
    __syncthreads();

    if (tid == 0u)
        outCandCount[q] = (sCount <= kMaxUSorterGpuCands) ? sCount : UINT_MAX;
}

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

template<class T>
struct PinnedHostArray {
    T *ptr = nullptr;
    std::size_t cap = 0;
    bool pinned = false;

    ~PinnedHostArray() { release(); }

    void release()
    {
        if (!ptr)
            return;
        if (pinned) {
            if (cudaFreeHost(ptr) != cudaSuccess)
                cudaGetLastError();
        } else {
            std::free(ptr);
        }
        ptr = nullptr;
        cap = 0;
        pinned = false;
    }

    void reserve(std::size_t n)
    {
        if (n <= cap)
            return;
        release();
        std::size_t allocN = std::max<std::size_t>(n, 4096);
        void *p = nullptr;
        if (cudaHostAlloc(&p, allocN * sizeof(T), cudaHostAllocDefault) == cudaSuccess) {
            ptr = static_cast<T *>(p);
            cap = allocN;
            pinned = true;
            return;
        }
        cudaGetLastError();
        p = std::malloc(allocN * sizeof(T));
        if (!p)
            throw std::bad_alloc();
        ptr = static_cast<T *>(p);
        cap = allocN;
        pinned = false;
    }
};

struct GpuUSorterInstance {
    bool valid = true;
    unsigned wordLen = 3u;
    unsigned dictSize = kAminoDictSize;
    unsigned hostTargetCount = 0;
    unsigned syncedTargetCount = 0;
    std::size_t targetCap = 0;

    std::vector<TargetTriple> pendingTriples;
    std::vector<std::uint16_t> encodeScratch;
    std::vector<std::uint16_t> touchedWords;

    std::uint16_t *d_wordTargetCounts = nullptr;
    TargetTriple *d_triples = nullptr;
    std::size_t d_triplesCap = 0;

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

    PinnedHostArray<std::uint32_t> h_outU;
    PinnedHostArray<unsigned> h_maxU;
    PinnedHostArray<unsigned> h_candCounts;
    PinnedHostArray<USorterGpuCand> h_cands;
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
        auto safeFree = [](void *p) {
            if (p && cudaFree(p) != cudaSuccess)
                cudaGetLastError();
        };
        if (d_wordTargetCounts) { safeFree(d_wordTargetCounts); d_wordTargetCounts = nullptr; }
        if (d_triples) { safeFree(d_triples); d_triples = nullptr; }
        if (d_qOffsets) { safeFree(d_qOffsets); d_qOffsets = nullptr; }
        if (d_qWords) { safeFree(d_qWords); d_qWords = nullptr; }
        if (d_qMults) { safeFree(d_qMults); d_qMults = nullptr; }
        if (d_outU) { safeFree(d_outU); d_outU = nullptr; }
        if (d_maxU) { safeFree(d_maxU); d_maxU = nullptr; }
        if (d_candCounts) { safeFree(d_candCounts); d_candCounts = nullptr; }
        if (d_cands) { safeFree(d_cands); d_cands = nullptr; }
        h_outU.release();
        h_maxU.release();
        h_candCounts.release();
        h_cands.release();
        h_outUValid = false;
        lastQueryCount = 0;
        lastIndexSize = 0;
        targetCap = 0;
        d_triplesCap = 0;
        d_qOffsetsCap = 0;
        d_qTermsCap = 0;
        d_outUCap = 0;
        d_queryMetaCap = 0;
        syncedTargetCount = 0;
    }

    void ensureTargetCapacity(unsigned neededTargets)
    {
        if (neededTargets <= targetCap)
            return;
        const std::size_t initCap = (dictSize == kNucleoDictSize) ? 1024u : kInitialTargetCap;
        std::size_t newCap = targetCap ? targetCap : initCap;
        while (newCap < neededTargets)
            newCap *= 2;

        std::uint16_t *newBuf = nullptr;
        checkUsCuda(cudaMalloc(reinterpret_cast<void **>(&newBuf),
            std::size_t(dictSize) * newCap * sizeof(std::uint16_t)));
        checkUsCuda(cudaMemset(newBuf, 0,
            std::size_t(dictSize) * newCap * sizeof(std::uint16_t)));
        if (d_wordTargetCounts && syncedTargetCount > 0) {
            checkUsCuda(cudaMemcpy2D(
                newBuf, newCap * sizeof(std::uint16_t),
                d_wordTargetCounts, targetCap * sizeof(std::uint16_t),
                syncedTargetCount * sizeof(std::uint16_t), dictSize,
                cudaMemcpyDeviceToDevice));
        }
        if (d_wordTargetCounts)
            checkUsCuda(cudaFree(d_wordTargetCounts));
        d_wordTargetCounts = newBuf;
        targetCap = newCap;
    }

    void syncToDevice()
    {
        if (syncedTargetCount == hostTargetCount && pendingTriples.empty())
            return;
        ensureTargetCapacity(hostTargetCount);
        if (!pendingTriples.empty()) {
            const std::size_t n = pendingTriples.size();
            if (n > d_triplesCap) {
                if (d_triples) { cudaFree(d_triples); d_triples = nullptr; }
                d_triplesCap = std::max(n, std::size_t(65536));
                checkUsCuda(cudaMalloc(reinterpret_cast<void **>(&d_triples),
                    d_triplesCap * sizeof(TargetTriple)));
            }
            checkUsCuda(cudaMemcpy(d_triples, pendingTriples.data(),
                n * sizeof(TargetTriple), cudaMemcpyHostToDevice));
            scatterTargetWordsKernel<<<unsigned((n + 255) / 256), 256>>>(
                d_triples, unsigned(n), d_wordTargetCounts, targetCap);
            checkUsCuda(cudaGetLastError());
            pendingTriples.clear();
        }
        syncedTargetCount = hostTargetCount;
    }
};

std::mutex &registryMutex()
{
    static std::mutex m;
    return m;
}

std::unordered_map<const USorter *, std::unique_ptr<GpuUSorterInstance>> &registry()
{
    static std::unordered_map<const USorter *, std::unique_ptr<GpuUSorterInstance>> map;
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
    bool extractCands)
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

    checkUsCuda(cudaSetDevice(GetCudaDeviceId()));
    NoteCudaContextActive();
    inst.syncToDevice();

    if (queryCount + 1 > inst.d_qOffsetsCap) {
        if (inst.d_qOffsets) { cudaFree(inst.d_qOffsets); inst.d_qOffsets = nullptr; }
        inst.d_qOffsetsCap = std::max<std::size_t>(queryCount + 1, 512);
        checkUsCuda(cudaMalloc(reinterpret_cast<void **>(&inst.d_qOffsets),
            inst.d_qOffsetsCap * sizeof(std::uint32_t)));
    }
    checkUsCuda(cudaMemcpy(inst.d_qOffsets, qOffsets.data(),
        (queryCount + 1) * sizeof(std::uint32_t), cudaMemcpyHostToDevice));

    const std::size_t totalTerms = qWords.size();
    if (totalTerms > inst.d_qTermsCap) {
        if (inst.d_qWords) { cudaFree(inst.d_qWords); inst.d_qWords = nullptr; }
        if (inst.d_qMults) { cudaFree(inst.d_qMults); inst.d_qMults = nullptr; }
        inst.d_qTermsCap = std::max<std::size_t>(totalTerms, 65536);
        checkUsCuda(cudaMalloc(reinterpret_cast<void **>(&inst.d_qWords),
            inst.d_qTermsCap * sizeof(std::uint16_t)));
        checkUsCuda(cudaMalloc(reinterpret_cast<void **>(&inst.d_qMults),
            inst.d_qTermsCap * sizeof(std::uint16_t)));
    }
    if (totalTerms) {
        checkUsCuda(cudaMemcpy(inst.d_qWords, qWords.data(),
            totalTerms * sizeof(std::uint16_t), cudaMemcpyHostToDevice));
        checkUsCuda(cudaMemcpy(inst.d_qMults, qMults.data(),
            totalTerms * sizeof(std::uint16_t), cudaMemcpyHostToDevice));
    }

    const std::size_t totalOut = std::size_t(queryCount) * baseIndexSize;
    if (totalOut > inst.d_outUCap) {
        if (inst.d_outU) { cudaFree(inst.d_outU); inst.d_outU = nullptr; }
        inst.d_outUCap = std::max<std::size_t>(totalOut, 256 * 1024);
        checkUsCuda(cudaMalloc(reinterpret_cast<void **>(&inst.d_outU),
            inst.d_outUCap * sizeof(std::uint32_t)));
    }

    const dim3 grid((baseIndexSize + 255u) / 256u, queryCount);
    countWordsBatchKernel<<<grid, 256>>>(
        inst.d_wordTargetCounts, inst.targetCap, baseIndexSize,
        inst.d_qOffsets, inst.d_qWords, inst.d_qMults, inst.d_outU);
    checkUsCuda(cudaGetLastError());

    if (extractCands) {
        if (queryCount > inst.d_queryMetaCap) {
            if (inst.d_maxU) { cudaFree(inst.d_maxU); inst.d_maxU = nullptr; }
            if (inst.d_candCounts) { cudaFree(inst.d_candCounts); inst.d_candCounts = nullptr; }
            if (inst.d_cands) { cudaFree(inst.d_cands); inst.d_cands = nullptr; }
            inst.d_queryMetaCap = std::max<std::size_t>(queryCount, 256);
            checkUsCuda(cudaMalloc(reinterpret_cast<void **>(&inst.d_maxU),
                inst.d_queryMetaCap * sizeof(unsigned)));
            checkUsCuda(cudaMalloc(reinterpret_cast<void **>(&inst.d_candCounts),
                inst.d_queryMetaCap * sizeof(unsigned)));
            checkUsCuda(cudaMalloc(reinterpret_cast<void **>(&inst.d_cands),
                inst.d_queryMetaCap * kMaxUSorterGpuCands * sizeof(USorterGpuCand)));
        }
        extractQueryCandidatesKernel<<<queryCount, 256>>>(
            inst.d_outU, baseIndexSize, inst.d_maxU, inst.d_candCounts, inst.d_cands);
        checkUsCuda(cudaGetLastError());

        inst.h_maxU.reserve(queryCount);
        inst.h_candCounts.reserve(queryCount);
        inst.h_cands.reserve(std::size_t(queryCount) * kMaxUSorterGpuCands);
        checkUsCuda(cudaMemcpy(inst.h_maxU.ptr, inst.d_maxU,
            queryCount * sizeof(unsigned), cudaMemcpyDeviceToHost));
        checkUsCuda(cudaMemcpy(inst.h_candCounts.ptr, inst.d_candCounts,
            queryCount * sizeof(unsigned), cudaMemcpyDeviceToHost));
        checkUsCuda(cudaMemcpy(inst.h_cands.ptr, inst.d_cands,
            std::size_t(queryCount) * kMaxUSorterGpuCands * sizeof(USorterGpuCand),
            cudaMemcpyDeviceToHost));
    }

    inst.h_outUValid = false;
    inst.lastQueryCount = queryCount;
    inst.lastIndexSize = baseIndexSize;
    const bool verify = getenv("MUSCLE_CUDA_VERIFY") != nullptr;
    if (!extractCands || verify) {
        inst.h_outU.reserve(totalOut);
        checkUsCuda(cudaMemcpy(inst.h_outU.ptr, inst.d_outU,
            totalOut * sizeof(std::uint32_t), cudaMemcpyDeviceToHost));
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
    return true;
}

} // namespace

bool CudaUSorterActive()
{
    return !g_BypassUSorterGpu && CudaDeviceEligible() &&
        (g_Alpha == ALPHA_Amino || g_Alpha == ALPHA_Nucleo);
}

void CudaUSorterSetBypass(bool bypass)
{
    g_BypassUSorterGpu = bypass;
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
    unsigned wl = 0, ds = 0;
    if (g_UseCudaBackend && supportedUSorterConfig(us, wl, ds))
        map[us].reset(new GpuUSorterInstance(wl, ds));
}

void CudaUSorterReleaseAll()
{
    std::lock_guard<std::mutex> lock(registryMutex());
    registry().clear();
}

void CudaUSorterAddSeq(const USorter *us, const unsigned char *seq, unsigned len, unsigned /*seqIndex*/)
{
    unsigned wl = 0, ds = 0;
    if (!g_UseCudaBackend || !supportedUSorterConfig(us, wl, ds))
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
        Log("CUDA USorter fallback: %s\n", e.what());
        inst.valid = false;
        inst.freeDevice();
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
            inst.h_outU.reserve(totalOut);
            checkUsCuda(cudaMemcpy(inst.h_outU.ptr, inst.d_outU,
                totalOut * sizeof(std::uint32_t), cudaMemcpyDeviceToHost));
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
        Log("CUDA USorter fallback: %s\n", e.what());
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

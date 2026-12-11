#include "cuda_hmm_shared.h"
#include "large_buildpost.h"
#include "cuda_pprog.h"
#include "sparseposttranspose.h"

namespace {
using namespace gpu_pairs;

struct CachedBuildPost {
    const MPCFlat *owner = nullptr;
    const MPCFlat *declinedOwner = nullptr;
    const void *activeBank = nullptr;
    const MySparseMx *firstMx = nullptr;
    const byte *firstData = nullptr;
    unsigned seqCount = 0;
    unsigned maxSeqLen = 0;
    bool hostMaterialized = true;
    bool prepareHostTranspose = false;
    bool hasFullTranspose = false;
    std::uint64_t totalEntries = 0;
    std::uint64_t totalRows = 0;
    std::uint64_t totalTransRows = 0;

    std::vector<std::uint64_t> pairValBaseHost;
    std::vector<std::uint64_t> pairRowBaseHost;
    std::vector<std::uint64_t> pairTransRowBaseHost;
    std::vector<std::uint32_t> pairNnzHost;
    std::vector<std::uint16_t> seqLenHost;

    StreamBuffer<float> residentProbs;
    StreamBuffer<std::uint16_t> residentCols;
    StreamBuffer<std::uint32_t> residentRowOffsets;

    StreamBuffer<std::uint32_t> fullTransRowOffsets;
    StreamBuffer<std::uint16_t> fullTransCols;
    StreamBuffer<float> fullTransProbs;

    StreamBuffer<std::uint64_t> d_pairValBase;
    StreamBuffer<std::uint64_t> d_pairRowBase;
    StreamBuffer<std::uint64_t> d_pairTransRowBase;
    StreamBuffer<unsigned> d_smi1;
    StreamBuffer<unsigned> d_smi2;
    StreamBuffer<BpRetainedPair> d_retPairs;

    StreamBuffer<unsigned> posToCol1, keys, sortedKeys;
    StreamBuffer<float> values, sortedValues;
    StreamBuffer<byte> sortScratch;
    StreamBuffer<unsigned> scatterStarts;
    StreamBuffer<std::uint16_t> lengths;
    StreamBuffer<float> post;
    StreamBuffer<byte> d_joinPack;
    CappedPinnedBuffer<byte> h_joinPack;
    StreamBuffer<std::int16_t> col1ToPos1;
    StreamBuffer<std::uint32_t> posToCol2;
    StreamBuffer<BpPairDesc> pairDescs;
    StreamBuffer<BpTransJob> transJobs;
    StreamBuffer<std::uint32_t> transRowOffsets;
    StreamBuffer<std::uint16_t> transCols;
    StreamBuffer<float> transProbs;

    void reset()
    {
        owner = nullptr;
        declinedOwner = nullptr;
        activeBank = nullptr;
        firstMx = nullptr;
        firstData = nullptr;
        seqCount = 0;
        maxSeqLen = 0;
        hostMaterialized = true;
        prepareHostTranspose = false;
        hasFullTranspose = false;
        totalEntries = 0;
        totalRows = 0;
        totalTransRows = 0;
        pairValBaseHost.clear();
        pairRowBaseHost.clear();
        pairTransRowBaseHost.clear();
        pairNnzHost.clear();
        seqLenHost.clear();
    }

    void clear()
    {
        reset();
        residentProbs.clear();
        residentCols.clear();
        residentRowOffsets.clear();
        fullTransRowOffsets.clear();
        fullTransCols.clear();
        fullTransProbs.clear();
        d_pairValBase.clear();
        d_pairRowBase.clear();
        d_pairTransRowBase.clear();
        d_smi1.clear();
        d_smi2.clear();
        d_retPairs.clear();
        posToCol1.clear();
        keys.clear();
        sortedKeys.clear();
        values.clear();
        sortedValues.clear();
        sortScratch.clear();
        scatterStarts.clear();
        lengths.clear();
        post.clear();
        d_joinPack.clear();
        h_joinPack.clear();
        col1ToPos1.clear();
        posToCol2.clear();
        pairDescs.clear();
        transJobs.clear();
        transRowOffsets.clear();
        transCols.clear();
        transProbs.clear();
    }

    bool matches(const MPCFlat &m) const
    {
        if (owner != &m || seqCount != m.GetSeqCount() || activeBank != m.m_ptrSparsePosts)
            return false;
        if (!hostMaterialized)
            return true;
        if (!m.m_ptrSparsePosts || m.m_ptrSparsePosts->empty())
            return false;
        const MySparseMx *mx0 = (*m.m_ptrSparsePosts)[0];
        return mx0 == firstMx && (mx0 ? mx0->m_ValueVec : nullptr) == firstData;
    }
};

CachedBuildPost &buildPostCache()
{
    if (CudaResidentWorker()) {
        static thread_local CachedBuildPost local;
        return local;
    }
    static CachedBuildPost cache;
    return cache;
}

bool buildLeafPost(const MPCFlat &model, CachedBuildPost &cache,
    const MultiSequence &left, const MultiSequence &right)
{
    if (left.GetSeqCount() != 1 || right.GetSeqCount() != 1)
        return false;
    const unsigned u = model.GetMyInputSeqIndex(left.GetLabelStr(0));
    const unsigned v = model.GetMyInputSeqIndex(right.GetLabelStr(0));
    const unsigned lx = left.GetColCount(), ly = right.GetColCount();
    if (lx != cache.seqLenHost[u] || ly != cache.seqLenHost[v] || (u > v && !cache.hasFullTranspose))
        return false;
    const unsigned pair = model.GetPairIndex(std::min(u,v), std::max(u,v));
    const auto first = cache.pairValBaseHost[pair];
    if (u < v)
        launchBuildPostLeaf(lx, ly, cache.residentRowOffsets.ptr + cache.pairRowBaseHost[pair],
            cache.residentCols.ptr + first, cache.residentProbs.ptr + first, cache.post.ptr);
    else
        launchBuildPostLeaf(lx, ly, cache.fullTransRowOffsets.ptr + cache.pairTransRowBaseHost[pair],
            cache.fullTransCols.ptr + first, cache.fullTransProbs.ptr + first, cache.post.ptr);
    return true;
}

void tryPretransposeBuildPostCache(const MPCFlat &m, CachedBuildPost &cache)
{
    cache.hasFullTranspose = false;
    const unsigned numPairs = unsigned(m.m_Pairs.size());
    if (!numPairs || !cache.totalEntries || cache.maxSeqLen > 8192u)
        return;

    std::vector<std::uint64_t> transRowBase(numPairs, 0);
    std::uint64_t totalTransRows = 0;
    for (unsigned p = 0; p < numPairs; ++p) {
        const auto ends = m.GetPair(p);
        transRowBase[p] = totalTransRows;
        totalTransRows += std::uint64_t(cache.seqLenHost[ends.second]) + 1ULL;
    }

    constexpr unsigned chunkCap = 131072u;
    const bool keepJobs = CudaResidentWorker() && GetCudaDeviceProfile().budgetBytes > (16ULL << 30);
    // A reused transpose needs no device allocation, including its descriptors.
    const bool fits = totalTransRows <= cache.fullTransRowOffsets.capacity &&
        cache.totalEntries <= std::min(cache.fullTransCols.capacity, cache.fullTransProbs.capacity) &&
        numPairs <= std::min({cache.d_pairValBase.capacity, cache.d_pairRowBase.capacity,
            cache.d_pairTransRowBase.capacity}) && cache.seqLenHost.size() <= cache.lengths.capacity &&
        std::min(numPairs, chunkCap) <= cache.transJobs.capacity;
    if (!fits) {
        std::size_t freeBytes, totalBytes;
        if (CudaMemoryInfo(freeBytes, totalBytes) != cudaSuccess)
            return;
        const std::size_t needBytes = std::size_t(cache.totalEntries) * (sizeof(float) + sizeof(std::uint16_t))
            + std::size_t(totalTransRows) * sizeof(std::uint32_t)
            + std::size_t(numPairs) * (3 * sizeof(std::uint64_t) + sizeof(BpTransJob));
        const std::size_t keepFree = AdaptiveVramReserveBytes(totalBytes, 16, 256, 2048);
        if (freeBytes <= keepFree || needBytes > freeBytes - keepFree)
            return;
    }

    try {
        cache.fullTransRowOffsets.reserve(totalTransRows);
        cache.fullTransCols.reserve(cache.totalEntries);
        cache.fullTransProbs.reserve(cache.totalEntries);
        cache.d_pairValBase.upload(cache.pairValBaseHost.data(), numPairs);
        cache.d_pairRowBase.upload(cache.pairRowBaseHost.data(), numPairs);
        cache.d_pairTransRowBase.upload(transRowBase.data(), numPairs);
        cache.lengths.upload(cache.seqLenHost.data(), cache.seqLenHost.size());

        std::vector<BpTransJob> jobs;
        jobs.reserve(std::min(numPairs, chunkCap));
        for (unsigned pLo = 0; pLo < numPairs; pLo += chunkCap) {
            const unsigned pHi = std::min(numPairs, pLo + chunkCap);
            jobs.clear();
            for (unsigned p = pLo; p < pHi; ++p) {
                const auto ends = m.GetPair(p);
                jobs.push_back({
                    cache.pairValBaseHost[p],
                    cache.pairRowBaseHost[p],
                    cache.pairValBaseHost[p],
                    transRowBase[p],
                    cache.seqLenHost[ends.first],
                    cache.seqLenHost[ends.second],
                    0u
                });
            }
            cache.transJobs.upload(jobs.data(), jobs.size());
            launchBuildPostTranspose(
                cache.transJobs.ptr, unsigned(jobs.size()), cache.maxSeqLen,
                cache.residentRowOffsets.ptr, cache.residentCols.ptr, cache.residentProbs.ptr,
                cache.fullTransRowOffsets.ptr, cache.fullTransCols.ptr, cache.fullTransProbs.ptr);
        }
        if (!keepJobs)
            cache.transJobs.clear();
        cache.pairTransRowBaseHost.swap(transRowBase);
        cache.totalTransRows = totalTransRows;
        cache.hasFullTranspose = true;
    } catch (const std::exception &) {
        cache.hasFullTranspose = false;
        cache.fullTransRowOffsets.clear();
        cache.fullTransCols.clear();
        cache.fullTransProbs.clear();
    }
}

BpScatterInput profileInputs(CachedBuildPost &cache, const unsigned *deviceIds,
    unsigned n1, unsigned n2, unsigned cols2)
{
    return {deviceIds, deviceIds + n1, cache.lengths.ptr, cache.d_pairValBase.ptr,
        cache.d_pairRowBase.ptr, cache.d_pairTransRowBase.ptr, cache.posToCol1.ptr, cache.posToCol2.ptr,
        cache.residentRowOffsets.ptr, cache.fullTransRowOffsets.ptr, cache.residentCols.ptr,
        cache.fullTransCols.ptr, cache.residentProbs.ptr, cache.fullTransProbs.ptr,
        cache.seqCount, n2, cols2, cache.maxSeqLen};
}

constexpr unsigned MaxScatterPairs = 65536;
struct ScatterRange {
    size_t first;
    unsigned pairs, entries;
};

// Prefix offsets are local to each bounded radix sort. Concatenating the
// chunks in profile order preserves the order in which a cell receives sums.
template<class Submit>
void scatterRanges(CachedBuildPost &cache, MPCFlat &m, unsigned n1, unsigned n2,
    const unsigned *host1, const unsigned *host2, unsigned *starts, bool packed, Submit submit)
{
    ScatterRange range{};
    for (unsigned a = 0; a < n1; ++a) {
        for (unsigned b = 0; b < n2; ++b) {
            const unsigned x = host1[a], y = host2[b];
            const unsigned pair = m.GetPairIndex(std::min(x,y), std::max(x,y));
            const unsigned nnz = cache.pairNnzHost[pair];
            if (range.pairs && (size_t(range.entries)+nnz > 2u*1024*1024 || range.pairs == MaxScatterPairs)) {
                submit(range);
                range.first += range.pairs;
                range.pairs = range.entries = 0;
            }
            starts[(packed ? range.first : 0)+range.pairs] = range.entries;
            ++range.pairs;
            range.entries += nnz;
        }
    }
    if (range.pairs) submit(range);
}

void scatterRange(CachedBuildPost &cache, const BpScatterInput &input, const ScatterRange &range,
    const unsigned *starts, unsigned bits)
{
    const unsigned count = range.entries;
    if (!count) return;
    cache.keys.reserve(count);
    cache.values.reserve(count);
    cache.sortedKeys.reserve(count);
    cache.sortedValues.reserve(count);
    cache.sortScratch.reserve(buildPostSortBytes(count, bits));
    scatterBuildPost(input,range.first,range.pairs,starts,
        cache.keys.ptr,cache.values.ptr,cache.sortedKeys.ptr,cache.sortedValues.ptr,
        count,bits,cache.sortScratch.ptr,cache.sortScratch.capacity,cache.post.ptr);
}

void scatterProfile(CachedBuildPost &cache, const BpScatterInput &input, unsigned cols1, unsigned cols2,
    const std::vector<ScatterRange> &ranges, const unsigned *starts)
{
    const unsigned cells = cols1 * cols2;
    const int bits = 32 - __builtin_clz(cells);
    checkCuda(cudaMemsetAsync(cache.post.ptr, 0, size_t(cells) * sizeof(float)));
    for (const auto &range : ranges) {
        scatterRange(cache,input,range,starts+range.first,bits);
    }
}

bool ensureBuildPostCache(MPCFlat &m)
{
    auto &cache = buildPostCache();
    if (cache.matches(m))
        return true;
    if (cache.declinedOwner == &m && cache.activeBank == m.m_ptrSparsePosts)
        return false;

    cache.clear();
    const unsigned n = m.GetSeqCount();
    const unsigned numPairs = unsigned(m.m_Pairs.size());
    const bool forced = CudaForceGpuKernels();
    if ((n <= 1024 && !forced) || n < 24 || !numPairs || !m.m_ptrSparsePosts || m.m_ptrSparsePosts->size() < numPairs) {
        cache.declinedOwner = &m;
        cache.activeBank = m.m_ptrSparsePosts;
        return false;
    }

    unsigned maxLen = 0;
    std::vector<std::uint16_t> seqLens(n);
    for (unsigned i = 0; i < n; ++i) {
        const unsigned len = m.GetSeqLength(i);
        if (!len || len > 16384u) {
            cache.declinedOwner = &m;
            cache.activeBank = m.m_ptrSparsePosts;
            return false;
        }
        seqLens[i] = std::uint16_t(len);
        maxLen = std::max(maxLen, len);
    }

    std::vector<std::uint64_t> valBase(numPairs), rowBase(numPairs);
    std::vector<std::uint32_t> nnzList(numPairs);
    std::uint64_t totalEntries = 0, totalRows = 0;
    for (unsigned p = 0; p < numPairs; ++p) {
        const MySparseMx *mx = (*m.m_ptrSparsePosts)[p];
        if (!mx || !mx->m_Offsets) {
            cache.declinedOwner = &m;
            cache.activeBank = m.m_ptrSparsePosts;
            return false;
        }
        const unsigned lx = mx->m_LX;
        const unsigned cnt = mx->m_Offsets[lx];
        valBase[p] = totalEntries;
        rowBase[p] = totalRows;
        nnzList[p] = cnt;
        totalEntries += cnt;
        totalRows += lx + 1;
    }
    if (!totalEntries) {
        cache.declinedOwner = &m;
        cache.activeBank = m.m_ptrSparsePosts;
        return false;
    }

    try {
        retainedPosteriors().clear();
        WaitCudaContextWarmup();

        std::size_t freeBytes = 0, totalBytes = 0;
        checkCuda(CudaMemoryInfo(freeBytes, totalBytes));
        const std::size_t residentBytes = std::size_t(totalEntries) * (sizeof(float) + sizeof(std::uint16_t))
            + std::size_t(totalRows) * sizeof(std::uint32_t);
        const std::size_t reserveForWork = AdaptiveVramReserveBytes(totalBytes, 16, 256, 3072);
        if (freeBytes <= reserveForWork || residentBytes > freeBytes - reserveForWork) {
            pairHmmWorkspace().releaseScratch();
            consWorkspace().clear();
            ReleasePProgWorkspace();
            checkCuda(CudaMemoryInfo(freeBytes, totalBytes));
        }
        if (freeBytes <= reserveForWork || residentBytes > freeBytes - reserveForWork) {
            cache.declinedOwner = &m;
            cache.activeBank = m.m_ptrSparsePosts;
            return false;
        }

        cache.residentProbs.reserve(totalEntries);
        cache.residentCols.reserve(totalEntries);
        cache.residentRowOffsets.reserve(totalRows);

        const size_t maxChunkEntries = std::min<size_t>(totalEntries, ClampCudaSize(freeBytes / 240, 16u << 20, 192u << 20));
        const std::size_t maxChunkRows = std::min<std::uint64_t>(totalRows, 64ULL * 1024 * 1024);
        PinnedHostBuffer<float> hProbs;
        PinnedHostBuffer<std::uint16_t> hCols;
        PinnedHostBuffer<std::uint32_t> hRows;
        hProbs.reserve(std::max(std::size_t(1024), maxChunkEntries), false);
        hCols.reserve(std::max(std::size_t(1024), maxChunkEntries), false);
        hRows.reserve(std::max(std::size_t(1025), maxChunkRows), false);

        const unsigned threads = std::max(1u, GetRequestedThreadCount());
        for (unsigned pLo = 0; pLo < numPairs; ) {
            // A single dense outlier may exceed the staging chunk on a small
            // device. Keep its CSR row offsets and stream its values in order.
            if (nnzList[pLo] > hProbs.capacity) {
                const MySparseMx &mx = *(*m.m_ptrSparsePosts)[pLo];
                const size_t rows = mx.m_LX + 1;
                checkCuda(cudaMemcpy(cache.residentRowOffsets.ptr+rowBase[pLo], mx.m_Offsets,
                    rows*sizeof(unsigned), cudaMemcpyHostToDevice));
                for (size_t k = 0; k < nnzList[pLo]; k += hProbs.capacity) {
                    const size_t count = std::min<size_t>(nnzList[pLo]-k, hProbs.capacity);
                    for (size_t i = 0; i < count; ++i) {
                        hProbs.ptr[i] = mx.GetProb_Offset(unsigned(k+i));
                        hCols.ptr[i] = std::uint16_t(mx.GetCol_Offset(unsigned(k+i)));
                    }
                    checkCuda(cudaMemcpy(cache.residentProbs.ptr+valBase[pLo]+k, hProbs.ptr,
                        count*sizeof(float), cudaMemcpyHostToDevice));
                    checkCuda(cudaMemcpy(cache.residentCols.ptr+valBase[pLo]+k, hCols.ptr,
                        count*sizeof(std::uint16_t), cudaMemcpyHostToDevice));
                }
                CudaStats().bytesToDevice += rows*sizeof(unsigned) +
                    size_t(nnzList[pLo])*(sizeof(float) + sizeof(std::uint16_t));
                ++pLo;
                continue;
            }
            unsigned pHi = pLo;
            std::uint64_t chunkEntries = 0, chunkRows = 0;
            while (pHi < numPairs) {
                const MySparseMx &mx = *(*m.m_ptrSparsePosts)[pHi];
                const unsigned cnt = nnzList[pHi];
                const unsigned rows = mx.m_LX + 1;
                if (pHi > pLo && (chunkEntries + cnt > hProbs.capacity || chunkRows + rows > hRows.capacity))
                    break;
                chunkEntries += cnt;
                chunkRows += rows;
                ++pHi;
            }

            const std::uint64_t baseVal0 = valBase[pLo];
            const std::uint64_t baseRow0 = rowBase[pLo];
#pragma omp parallel for num_threads(threads) schedule(dynamic, 64)
            for (int p = int(pLo); p < int(pHi); ++p) {
                const MySparseMx &mx = *(*m.m_ptrSparsePosts)[p];
                const std::uint64_t vOff = valBase[p] - baseVal0;
                const std::uint64_t rOff = rowBase[p] - baseRow0;
                const unsigned lx = mx.m_LX;
                const unsigned cnt = nnzList[p];
                std::memcpy(hRows.ptr + rOff, mx.m_Offsets, (lx + 1) * sizeof(std::uint32_t));
                float *dstP = hProbs.ptr + vOff;
                std::uint16_t *dstC = hCols.ptr + vOff;
                for (unsigned k = 0; k < cnt; ++k) {
                    dstP[k] = mx.GetProb_Offset(k);
                    dstC[k] = std::uint16_t(mx.GetCol_Offset(k));
                }
            }

            if (chunkEntries) {
                checkCuda(cudaMemcpy(cache.residentProbs.ptr + baseVal0, hProbs.ptr,
                    chunkEntries * sizeof(float), cudaMemcpyHostToDevice));
                checkCuda(cudaMemcpy(cache.residentCols.ptr + baseVal0, hCols.ptr,
                    chunkEntries * sizeof(std::uint16_t), cudaMemcpyHostToDevice));
                CudaStats().bytesToDevice += chunkEntries * (sizeof(float) + sizeof(std::uint16_t));
            }
            if (chunkRows) {
                checkCuda(cudaMemcpy(cache.residentRowOffsets.ptr + baseRow0, hRows.ptr,
                    chunkRows * sizeof(std::uint32_t), cudaMemcpyHostToDevice));
                CudaStats().bytesToDevice += chunkRows * sizeof(std::uint32_t);
            }
            pLo = pHi;
        }

        cache.owner = &m;
        cache.activeBank = m.m_ptrSparsePosts;
        cache.firstMx = (*m.m_ptrSparsePosts)[0];
        cache.firstData = cache.firstMx->m_ValueVec;
        cache.seqCount = n;
        cache.maxSeqLen = maxLen;
        cache.hostMaterialized = true;
        cache.totalEntries = totalEntries;
        cache.totalRows = totalRows;
        cache.pairValBaseHost.swap(valBase);
        cache.pairRowBaseHost.swap(rowBase);
        cache.pairNnzHost.swap(nnzList);
        cache.seqLenHost.swap(seqLens);

        tryPretransposeBuildPostCache(m, cache);
        return true;
    } catch (const std::exception &e) {
        ReportCudaFallback("buildpost cache", e.what());
        cache.clear();
        cache.declinedOwner = &m;
        cache.activeBank = m.m_ptrSparsePosts;
        return false;
    }
}

} // namespace

bool CudaPopulateBuildPostFromRetained(
    MPCFlat &m,
    const RetainedPosteriors &ret,
    const float *d_consProbs,
    const std::vector<unsigned> &edgeBase)
{
    auto &cache = buildPostCache();
    cache.reset();

    const unsigned n = m.GetSeqCount();
    const unsigned numPairs = unsigned(m.m_Pairs.size());
    if (!numPairs || ret.model != &m || ret.pairs != numPairs)
        return false;

    unsigned maxLen = 0;
    std::vector<std::uint16_t> seqLens(n);
    for (unsigned i = 0; i < n; ++i) {
        const unsigned len = m.GetSeqLength(i);
        if (!len || len > 16384u)
            return false;
        seqLens[i] = std::uint16_t(len);
        maxLen = std::max(maxLen, len);
    }

    std::vector<std::uint64_t> valBase(numPairs), rowBase(numPairs);
    std::vector<std::uint32_t> nnzList(numPairs);
    std::uint64_t totalEntries = 0, totalRows = 0;
    for (unsigned p = 0; p < numPairs; ++p) {
        const auto ends = m.GetPair(p);
        const unsigned lx = seqLens[ends.first];
        const unsigned cnt = edgeBase[p + 1] - edgeBase[p];
        valBase[p] = totalEntries;
        rowBase[p] = totalRows;
        nnzList[p] = cnt;
        totalEntries += cnt;
        totalRows += std::uint64_t(lx) + 1ULL;
    }
    if (!totalEntries || totalEntries != ret.nnz)
        return false;

    try {
        cache.residentProbs.reserve(totalEntries);
        cache.residentCols.reserve(totalEntries);
        cache.residentRowOffsets.reserve(totalRows);

        std::vector<BpRetainedPair> hostPairs;
        for (const auto &chunk : ret.chunks) {
            hostPairs.clear();
            hostPairs.reserve(chunk->sources.size());
            for (const auto &src : chunk->sources) {
                const auto ends = m.GetPair(src.pair);
                hostPairs.push_back({
                    valBase[src.pair],
                    rowBase[src.pair],
                    edgeBase[src.pair],
                    src.rows,
                    src.entries,
                    unsigned(seqLens[ends.first])
                });
            }
            cache.d_retPairs.upload(hostPairs.data(), hostPairs.size());
            launchPopulateBuildPostChunk(
                cache.d_retPairs.ptr, unsigned(hostPairs.size()),
                chunk->rows.ptr, chunk->entries.ptr, d_consProbs,
                cache.residentRowOffsets.ptr, cache.residentCols.ptr, cache.residentProbs.ptr);
        }
        cache.d_retPairs.clear();

        cache.owner = &m;
        cache.activeBank = m.m_ptrSparsePosts;
        cache.firstMx = (m.m_ptrSparsePosts && !m.m_ptrSparsePosts->empty()) ? (*m.m_ptrSparsePosts)[0] : nullptr;
        cache.firstData = cache.firstMx ? cache.firstMx->m_ValueVec : nullptr;
        cache.seqCount = n;
        cache.maxSeqLen = maxLen;
        // The host may have the original posteriors, but both consistency passes ran on device.
        cache.hostMaterialized = false;
        cache.totalEntries = totalEntries;
        cache.totalRows = totalRows;
        cache.pairValBaseHost.swap(valBase);
        cache.pairRowBaseHost.swap(rowBase);
        cache.pairNnzHost.swap(nnzList);
        cache.seqLenHost.swap(seqLens);

        tryPretransposeBuildPostCache(m, cache);
        return true;
    } catch (const std::exception &e) {
        ReportCudaFallback("D2D buildpost cache", e.what());
        cache.clear();
        return false;
    }
}

const float *CudaGetCachedBuildPostDevicePtr()
{
    return buildPostCache().post.ptr;
}

bool CudaResidentRefinementPosts(MPCFlat &m, bool &prepared)
{
    if (CudaHostClusterWorker()) return false;
    auto &cache = buildPostCache();
    if (!cache.matches(m) || cache.hostMaterialized)
        return false;
    // A retained bank has completed both consistency passes. Each spare
    // already has capacity for all entries and both row orientations.
    const unsigned n = m.GetSeqCount();
    prepared = m.m_RefineIterCount >= 8 &&
        (m.m_AllowFastConvergence ? n >= 8 :
            n >= 32 && GetRequestedThreadCount() >= 2 && cache.totalEntries >= 500000) &&
        std::all_of(m.m_Weights.begin(), m.m_Weights.end(), [](float w) { return w == 1.f; });
    cache.prepareHostTranspose = prepared;
    return true;
}

void CudaEnsureHostSparsePosts(MPCFlat &m)
{
    if (CudaHostClusterWorker()) return;
    auto &cache = buildPostCache();
    if (cache.owner != &m || cache.hostMaterialized)
        return;

    const unsigned numPairs = unsigned(m.m_Pairs.size());
    std::vector<std::uint32_t> hRows(cache.totalRows);
    std::vector<std::uint16_t> hCols(cache.totalEntries);
    std::vector<float> hProbs(cache.totalEntries);
    cache.residentRowOffsets.download(hRows.data(), cache.totalRows);
    cache.residentCols.download(hCols.data(), cache.totalEntries);
    cache.residentProbs.download(hProbs.data(), cache.totalEntries);

    for (unsigned p = 0; p < numPairs; ++p) {
        const auto ends = m.GetPair(p);
        const unsigned lx = cache.seqLenHost[ends.first];
        const unsigned ly = cache.seqLenHost[ends.second];
        const unsigned cnt = cache.pairNnzHost[p];
        MySparseMx &mx = m.GetSparsePost(p);
        mx.AllocLX(lx);
        mx.AllocVec(cnt);
        mx.m_LX = lx;
        mx.m_LY = ly;
        mx.m_VecSize = cnt;
        mx.m_X = m.GetBytePtr(ends.first);
        mx.m_Y = m.GetBytePtr(ends.second);
        std::memcpy(mx.m_Offsets, hRows.data() + cache.pairRowBaseHost[p], (lx + 1u) * sizeof(unsigned));
        const std::uint16_t *srcC = hCols.data() + cache.pairValBaseHost[p];
        const float *srcP = hProbs.data() + cache.pairValBaseHost[p];
        for (unsigned k = 0; k < cnt; ++k) {
            mx.SetCol_Offset(k, srcC[k]);
            mx.SetProb_Offset(k, srcP[k]);
        }
        // Both blocked consistency passes reserve the transpose dimensions.
        // PrepareRefinementPosts uses these capacities in its convergence predicate.
        MySparseMx &sp = m.GetUpdatedSparsePost(p);
        ReserveSparseRows(sp, std::max(lx, ly));
        sp.AllocVec(cnt);
        if (cache.prepareHostTranspose)
            TransposeSparsePost(mx, sp);
    }

    cache.firstMx = (*m.m_ptrSparsePosts)[0];
    cache.firstData = cache.firstMx ? cache.firstMx->m_ValueVec : nullptr;
    cache.hostMaterialized = true;
}

void CudaReleaseBuildPost(const MPCFlat *model)
{
    if (CudaHostClusterWorker()) return;
    auto &cache = buildPostCache();
    if (!model || cache.totalEntries > 32000000) {
        if (!model || cache.owner == model || cache.declinedOwner == model) cache.clear();
    } else if (cache.owner == model || cache.declinedOwner == model) {
        cache.reset();
    }
}

bool CudaBuildPost(MPCFlat &m, const MultiSequence &msa1, const MultiSequence &msa2, float *post)
{
    static thread_local bool inVerify = false;
    if (inVerify || !CudaDeviceEligible())
        return false;

    const unsigned n = m.GetSeqCount();
    const unsigned n1 = msa1.GetSeqCount(), n2 = msa2.GetSeqCount();
    const unsigned cols1 = msa1.GetColCount(), cols2 = msa2.GetColCount();
    if (!cols1 || !cols2 || std::uint64_t(cols1) * cols2 > UINT_MAX)
        return false;
    if (m.m_Weights.size() == n) {
        for (float w : m.m_Weights)
            if (w != 1.0f)
                return false;
    } else if (!m.m_Weights.empty()) {
        return false;
    }

    auto &cache = buildPostCache();
    if (!cache.matches(m)) {
        if (!ensureBuildPostCache(m))
            return false;
    }

    if (cache.hostMaterialized && !CudaForceGpuKernels()) {
        const std::uint64_t minPairs = cache.hasFullTranspose ? 16ULL : 4096ULL;
        if (std::uint64_t(n1) * n2 < minPairs || std::uint64_t(cols1) * cols2 < 24000ULL)
            return false;
    }

    ++CudaStats().buildPostCandidates;
    const unsigned stridePos2 = cache.maxSeqLen;
    const unsigned threads = std::max(1u, GetRequestedThreadCount());
    const unsigned threads1 = std::min<std::uint64_t>(threads, 1 + std::uint64_t(n1)*cols1 / 65536);
    const unsigned threads2 = std::min<std::uint64_t>(threads, 1 + std::uint64_t(n2)*cols2 / 65536);

    try {
        const std::size_t postCells = std::size_t(cols1) * cols2;
        cache.post.reserve(postCells);

        const bool leaf = buildLeafPost(m, cache, msa1, msa2);
        if (!leaf && cache.hasFullTranspose) {
            const unsigned words1 = (cols1+31)/32, words2 = (cols2+31)/32;
            const size_t leftWords = size_t(n1)*words1;
            const size_t pairs = size_t(n1)*n2;
            const bool directRows = cols2 <= 1792 && pairs >= 64 && pairs <= 1024;
            const bool scatter = !directRows && pairs >= 128 &&
                (n < 400 || n > 1024 || pairs >= 8192 ||
                 std::max(cols1,cols2) > 3 * stridePos2);
            const size_t mapWords = size_t(n1)+n2+leftWords+size_t(n2)*words2;
            // Larger joins stream prefix offsets in chunks after uploading their maps.
            const bool packedStarts = scatter && pairs <= MaxScatterPairs;
            const size_t bytes = (mapWords+(packedStarts ? pairs : 0))*sizeof(unsigned);
            cache.h_joinPack.reserve(bytes, true, m.m_Pairs.size() * sizeof(BpPairDesc));
            auto *smi1 = reinterpret_cast<unsigned *>(cache.h_joinPack.ptr);
            unsigned *smi2 = smi1+n1;
            unsigned *masks = smi2+n2;
            for (unsigned i = 0; i < n1; ++i) {
                const Sequence &seq = *msa1.GetSequence(i);
                smi1[i] = m.GetMyInputSeqIndex(seq.m_Label);
                const unsigned len = packProfileRow(seq.GetCharPtr(),cols1,masks+size_t(i)*words1);
                asserta(len==cache.seqLenHost[smi1[i]]);
            }
            for (unsigned i = 0; i < n2; ++i) {
                const Sequence &seq = *msa2.GetSequence(i);
                smi2[i] = m.GetMyInputSeqIndex(seq.m_Label);
                const unsigned len = packProfileRow(seq.GetCharPtr(),cols2,masks+leftWords+size_t(i)*words2);
                asserta(len==cache.seqLenHost[smi2[i]]);
            }
            std::vector<ScatterRange> ranges;
            if (packedStarts)
                scatterRanges(cache,m,n1,n2,smi1,smi2,smi1+mapWords,true,
                    [&](const ScatterRange &range) { ranges.push_back(range); });
            cache.d_joinPack.upload(cache.h_joinPack.ptr,bytes);
            const auto *ids = reinterpret_cast<const unsigned *>(cache.d_joinPack.ptr);
            if (scatter) cache.posToCol1.reserve(size_t(stridePos2)*n1);
            else cache.col1ToPos1.reserve(size_t(cols1)*n1);
            cache.posToCol2.reserve(size_t(stridePos2)*n2);
            launchProfileMaps(ids+n1+n2,n1,n2,cols1,cols2,stridePos2,cache.col1ToPos1.ptr,cache.posToCol2.ptr,scatter ? cache.posToCol1.ptr : nullptr);
            if (directRows)
                launchOrderedProfileRows(profileInputs(cache,ids,n1,n2,cols2),cache.col1ToPos1.ptr,
                    n1,cols1,cache.post.ptr);
            else if (packedStarts)
                scatterProfile(cache,profileInputs(cache,ids,n1,n2,cols2),cols1,cols2,ranges,ids+mapWords);
            else if (scatter) {
                // Reuse a bounded host/device prefix buffer on large joins.
                std::vector<unsigned> starts(MaxScatterPairs);
                const auto input = profileInputs(cache,ids,n1,n2,cols2);
                const unsigned cells = cols1*cols2, bits = 32-__builtin_clz(cells);
                checkCuda(cudaMemsetAsync(cache.post.ptr,0,size_t(cells)*sizeof(float)));
                scatterRanges(cache,m,n1,n2,smi1,smi2,starts.data(),false,[&](const ScatterRange &range) {
                    if (!range.entries) return;
                    cache.scatterStarts.upload(starts.data(),range.pairs);
                    scatterRange(cache,input,range,cache.scatterStarts.ptr,bits);
                });
            } else if (!launchBuildPostAccumulateFull(
                    n,cols1,cols2,n1,n2,stridePos2,ids,ids+n1,
                    cache.col1ToPos1.ptr, cache.posToCol2.ptr,
                    cache.d_pairValBase.ptr, cache.d_pairRowBase.ptr, cache.d_pairTransRowBase.ptr,
                    cache.residentRowOffsets.ptr, cache.residentCols.ptr, cache.residentProbs.ptr,
                    cache.fullTransRowOffsets.ptr, cache.fullTransCols.ptr, cache.fullTransProbs.ptr,
                    cache.post.ptr)) {
                return false;
            }
        } else if (!leaf) {
            std::vector<unsigned> smi1(n1), smi2(n2);
            for (unsigned s1 = 0; s1 < n1; ++s1)
                smi1[s1] = m.GetMyInputSeqIndex(msa1.GetSequence(s1)->m_Label);
            for (unsigned s2 = 0; s2 < n2; ++s2)
                smi2[s2] = m.GetMyInputSeqIndex(msa2.GetSequence(s2)->m_Label);

            std::vector<std::uint32_t> hostPos2(std::size_t(n2) * stridePos2, 0);
#pragma omp parallel for num_threads(threads2) schedule(static) if(threads2 > 1)
            for (int s2 = 0; s2 < int(n2); ++s2) {
                const char *chars = msa2.GetSequence(s2)->GetCharPtr();
                std::uint32_t *dst = hostPos2.data() + std::size_t(s2) * stridePos2;
                unsigned pos = 0;
                for (unsigned c = 0; c < cols2; ++c) {
                    if (chars[c] != '-')
                        dst[pos++] = c;
                }
                asserta(pos == cache.seqLenHost[smi2[s2]]);
            }

            std::vector<std::int16_t> hostCol1ToPos1(std::size_t(cols1) * n1, -1);
#pragma omp parallel for num_threads(threads1) schedule(static) if(threads1 > 1)
            for (int s1 = 0; s1 < int(n1); ++s1) {
                const char *chars = msa1.GetSequence(s1)->GetCharPtr();
                unsigned pos = 0;
                for (unsigned c = 0; c < cols1; ++c) {
                    if (chars[c] != '-')
                        hostCol1ToPos1[std::size_t(c) * n1 + s1] = std::int16_t(pos++);
                }
                asserta(pos == cache.seqLenHost[smi1[s1]]);
            }

            cache.posToCol2.upload(hostPos2.data(), hostPos2.size());
            cache.col1ToPos1.upload(hostCol1ToPos1.data(), hostCol1ToPos1.size());
            // A join can use existing scratch without asking every other stream
            // to stop in cudaMemGetInfo. On small devices check every growth.
            const size_t total = GetCudaDeviceProfile().budgetBytes;
            const size_t smallBytes = total <= (16ULL << 30) ? 0 :
                AdaptiveVramReserveBytes(total, 4096, 1, 8);
            const size_t entryCapacity = std::min(cache.transCols.capacity, cache.transProbs.capacity);
            size_t maxTransEntries = std::max(entryCapacity, smallBytes / (sizeof(float) + sizeof(std::uint16_t)));
            size_t maxTransRows = std::max(cache.transRowOffsets.capacity, smallBytes / sizeof(unsigned));
            bool checkedGrowth = false;
            std::vector<BpPairDesc> hostDescs;
            std::vector<BpTransJob> hostJobs;

            for (unsigned s1Start = 0, s2Start = 0; s1Start < n1; ) {
                unsigned s1End = s1Start, s2End = n2;
                std::uint64_t transEntries = 0;
                std::uint64_t transRows = 0;
                while (s1End < n1 && (s1End - s1Start) < 256u) {
                    const unsigned u = smi1[s1End];
                    const std::uint16_t lu = cache.seqLenHost[u];
                    std::uint64_t rowTransEntries = 0;
                    std::uint64_t rowTransRows = 0;
                    for (unsigned s2 = s2Start; s2 < n2; ++s2) {
                        const unsigned v = smi2[s2];
                        if (v >= u) continue;
                        const size_t entries = cache.pairNnzHost[m.GetPairIndex(v, u)];
                        const size_t rows = size_t(lu) + 1;
                        if (!checkedGrowth && (transEntries + rowTransEntries + entries > maxTransEntries ||
                                transRows + rowTransRows + rows > maxTransRows)) {
                            size_t freeBytes, totalBytes;
                            checkCuda(CudaMemoryInfo(freeBytes, totalBytes));
                            maxTransEntries = std::max(maxTransEntries, std::min<size_t>(freeBytes / 180, 256u << 20));
                            maxTransRows = std::max(maxTransRows, std::min<size_t>(
                                freeBytes / (8 * sizeof(unsigned)), 262144ULL * (cache.maxSeqLen + 1ULL)));
                            checkedGrowth = true;
                        }
                        // Split even a single left row if its right partners
                        // exceed the window. Partial sums stay in profile order.
                        if (s1End == s1Start && (rowTransEntries + entries > maxTransEntries ||
                                rowTransRows + rows > maxTransRows)) {
                            if (s2 == s2Start) return false;
                            s2End = s2;
                            break;
                        }
                        rowTransEntries += entries;
                        rowTransRows += rows;
                    }
                    if (s1End > s1Start &&
                        (transEntries + rowTransEntries > maxTransEntries ||
                         transRows + rowTransRows > maxTransRows))
                        break;
                    transEntries += rowTransEntries;
                    transRows += rowTransRows;
                    ++s1End;
                    if (s2Start || s2End < n2) break;
                }

                const unsigned batchN1 = s1End - s1Start;
                const unsigned batchN2 = s2End - s2Start;
                hostDescs.resize(std::size_t(batchN1) * batchN2);
                hostJobs.clear();
                std::uint64_t curTransVal = 0;
                std::uint64_t curTransRow = 0;
                constexpr std::uint64_t TransFlag = 1ULL << 63;

                for (unsigned localS1 = 0; localS1 < batchN1; ++localS1) {
                    const unsigned u = smi1[s1Start + localS1];
                    const std::uint16_t lu = cache.seqLenHost[u];
                    BpPairDesc *descRow = hostDescs.data() + std::size_t(localS1) * batchN2;
                    for (unsigned s2 = 0; s2 < batchN2; ++s2) {
                        const unsigned v = smi2[s2Start+s2];
                        if (u < v) {
                            const unsigned p = m.GetPairIndex(u, v);
                            descRow[s2] = {cache.pairValBaseHost[p], cache.pairRowBaseHost[p]};
                        } else {
                            const unsigned p = m.GetPairIndex(v, u);
                            const std::uint16_t lv = cache.seqLenHost[v];
                            hostJobs.push_back({
                                cache.pairValBaseHost[p],
                                cache.pairRowBaseHost[p],
                                curTransVal,
                                curTransRow,
                                lv,
                                lu,
                                0u
                            });
                            descRow[s2] = {curTransVal, curTransRow | TransFlag};
                            curTransVal += cache.pairNnzHost[p];
                            curTransRow += std::uint64_t(lu) + 1ULL;
                        }
                    }
                }

                cache.pairDescs.upload(hostDescs.data(), hostDescs.size());
                if (!hostJobs.empty()) {
                    cache.transJobs.upload(hostJobs.data(), hostJobs.size());
                    cache.transRowOffsets.reserve(std::max<size_t>(1,curTransRow), maxTransRows);
                    cache.transCols.reserve(std::max<size_t>(1,curTransVal), maxTransEntries);
                    cache.transProbs.reserve(std::max<size_t>(1,curTransVal), maxTransEntries);
                    launchBuildPostTranspose(
                        cache.transJobs.ptr, unsigned(hostJobs.size()), cache.maxSeqLen,
                        cache.residentRowOffsets.ptr, cache.residentCols.ptr, cache.residentProbs.ptr,
                        cache.transRowOffsets.ptr, cache.transCols.ptr, cache.transProbs.ptr);
                }

                if (!launchBuildPostAccumulate(
                        cols1, cols2,
                        s1Start, batchN1, n1, batchN2,
                        stridePos2, s1Start == 0 && s2Start == 0,
                        cache.col1ToPos1.ptr, cache.posToCol2.ptr + size_t(s2Start)*stridePos2, cache.pairDescs.ptr,
                        cache.residentRowOffsets.ptr, cache.residentCols.ptr, cache.residentProbs.ptr,
                        cache.transRowOffsets.ptr, cache.transCols.ptr, cache.transProbs.ptr,
                        cache.post.ptr)) {
                    return false;
                }
                s2Start = s2End == n2 ? 0 : s2End;
                if (!s2Start) s1Start = s1End;
            }
        }

        if (post != nullptr)
            cache.post.download(post, postCells);
        ++CudaStats().buildPostCalls;

        if (getenv("MUSCLE_CUDA_VERIFY") != nullptr || getenv("MUSCLE_CUDA_VERIFY_POST") != nullptr) {
            CudaEnsureHostSparsePosts(m);
            std::vector<float> gotBuf;
            const float *gotPtr = post;
            if (gotPtr == nullptr) {
                gotBuf.resize(postCells);
                cache.post.download(gotBuf.data(), postCells);
                gotPtr = gotBuf.data();
            }
            std::vector<float> expected(postCells, 0.0f);
            inVerify = true;
            try {
                m.BuildPost(msa1, msa2, expected.data());
            } catch (...) {
                inVerify = false;
                throw;
            }
            inVerify = false;
            for (std::size_t idx = 0; idx < postCells; ++idx) {
                if (std::memcmp(&expected[idx], &gotPtr[idx], sizeof(float)) != 0)
                    Die("CUDA BuildPost mismatch at cell %zu (%ux%u): GPU=%.9g CPU=%.9g",
                        idx, cols1, cols2, gotPtr[idx], expected[idx]);
            }
        }
        return true;
    } catch (const std::exception &e) {
        ReportCudaFallback("buildpost", e.what());
        return false;
    }
}

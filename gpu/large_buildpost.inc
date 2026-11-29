// Included by the opt-in CUDA adapter to accelerate progressive and iterative
// refinement profile posterior builds while keeping bit-exact CPU sums.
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
    bool hasFullTranspose = false;
    std::uint64_t totalEntries = 0;
    std::uint64_t totalRows = 0;
    std::uint64_t totalTransRows = 0;

    vector<std::uint64_t> pairValBaseHost;
    vector<std::uint64_t> pairRowBaseHost;
    vector<std::uint64_t> pairTransRowBaseHost;
    vector<std::uint32_t> pairNnzHost;
    vector<std::uint16_t> seqLenHost;

    DeviceBuffer<float> residentProbs;
    DeviceBuffer<std::uint16_t> residentCols;
    DeviceBuffer<std::uint32_t> residentRowOffsets;

    DeviceBuffer<std::uint32_t> fullTransRowOffsets;
    DeviceBuffer<std::uint16_t> fullTransCols;
    DeviceBuffer<float> fullTransProbs;

    DeviceBuffer<std::uint64_t> d_pairValBase;
    DeviceBuffer<std::uint64_t> d_pairRowBase;
    DeviceBuffer<std::uint64_t> d_pairTransRowBase;
    DeviceBuffer<unsigned> d_smi1;
    DeviceBuffer<unsigned> d_smi2;
    DeviceBuffer<BpRetainedPair> d_retPairs;

    DeviceBuffer<float> post;
    DeviceBuffer<byte> d_joinPack;
    PinnedStaging<byte> h_joinPack;
    DeviceBuffer<std::int16_t> col1ToPos1;
    DeviceBuffer<std::uint32_t> posToCol2;
    DeviceBuffer<BpPairDesc> pairDescs;
    DeviceBuffer<BpTransJob> transJobs;
    DeviceBuffer<std::uint32_t> transRowOffsets;
    DeviceBuffer<std::uint16_t> transCols;
    DeviceBuffer<float> transProbs;

    void clear()
    {
        owner = nullptr;
        declinedOwner = nullptr;
        activeBank = nullptr;
        firstMx = nullptr;
        firstData = nullptr;
        seqCount = 0;
        maxSeqLen = 0;
        hostMaterialized = true;
        hasFullTranspose = false;
        totalEntries = 0;
        totalRows = 0;
        totalTransRows = 0;
        pairValBaseHost.clear();
        pairValBaseHost.shrink_to_fit();
        pairRowBaseHost.clear();
        pairRowBaseHost.shrink_to_fit();
        pairTransRowBaseHost.clear();
        pairTransRowBaseHost.shrink_to_fit();
        pairNnzHost.clear();
        pairNnzHost.shrink_to_fit();
        seqLenHost.clear();
        seqLenHost.shrink_to_fit();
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
    static CachedBuildPost cache;
    return cache;
}

static void tryPretransposeBuildPostCache(const MPCFlat &m, CachedBuildPost &cache)
{
    cache.hasFullTranspose = false;
    const unsigned numPairs = unsigned(m.m_Pairs.size());
    if (!numPairs || !cache.totalEntries || cache.maxSeqLen > 8192u)
        return;

    vector<std::uint64_t> transRowBase(numPairs, 0);
    std::uint64_t totalTransRows = 0;
    for (unsigned p = 0; p < numPairs; ++p) {
        const auto ends = m.GetPair(p);
        transRowBase[p] = totalTransRows;
        totalTransRows += std::uint64_t(cache.seqLenHost[ends.second]) + 1ULL;
    }

    size_t freeBytes = 0, totalBytes = 0;
    if (cudaMemGetInfo(&freeBytes, &totalBytes) != cudaSuccess)
        return;
    const size_t needBytes = size_t(cache.totalEntries) * (sizeof(float) + sizeof(std::uint16_t))
        + size_t(totalTransRows) * sizeof(std::uint32_t)
        + size_t(numPairs) * (3 * sizeof(std::uint64_t) + sizeof(BpTransJob));
    const size_t keepFree = 2ULL << 30;
    if (freeBytes <= keepFree || needBytes > freeBytes - keepFree)
        return;

    try {
        cache.fullTransRowOffsets.reserve(totalTransRows);
        cache.fullTransCols.reserve(cache.totalEntries);
        cache.fullTransProbs.reserve(cache.totalEntries);
        cache.d_pairValBase.upload(cache.pairValBaseHost.data(), numPairs);
        cache.d_pairRowBase.upload(cache.pairRowBaseHost.data(), numPairs);
        cache.d_pairTransRowBase.upload(transRowBase.data(), numPairs);

        const unsigned chunkCap = 131072u;
        vector<BpTransJob> jobs;
        jobs.reserve(min(numPairs, chunkCap));
        for (unsigned pLo = 0; pLo < numPairs; pLo += chunkCap) {
            const unsigned pHi = min(numPairs, pLo + chunkCap);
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

static bool populateBuildPostFromRetainedDevice(
    MPCFlat &m,
    const RetainedPosteriors &ret,
    const float *d_consProbs,
    const vector<unsigned> &edgeBase,
    bool hostAlreadyMaterialized)
{
    auto &cache = buildPostCache();
    cache.clear();

    const unsigned n = m.GetSeqCount();
    const unsigned numPairs = unsigned(m.m_Pairs.size());
    if (!numPairs || ret.model != &m || ret.pairs != numPairs)
        return false;

    unsigned maxLen = 0;
    vector<std::uint16_t> seqLens(n);
    for (unsigned i = 0; i < n; ++i) {
        const unsigned len = m.GetSeqLength(i);
        if (!len || len > 16384u)
            return false;
        seqLens[i] = std::uint16_t(len);
        maxLen = max(maxLen, len);
    }

    vector<std::uint64_t> valBase(numPairs), rowBase(numPairs);
    vector<std::uint32_t> nnzList(numPairs);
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

        vector<BpRetainedPair> hostPairs;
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
        cache.hostMaterialized = hostAlreadyMaterialized;
        cache.totalEntries = totalEntries;
        cache.totalRows = totalRows;
        cache.pairValBaseHost.swap(valBase);
        cache.pairRowBaseHost.swap(rowBase);
        cache.pairNnzHost.swap(nnzList);
        cache.seqLenHost.swap(seqLens);

        tryPretransposeBuildPostCache(m, cache);
        return true;
    } catch (const std::exception &e) {
        Log("CUDA D2D buildpost cache fallback: %s\n", e.what());
        cache.clear();
        return false;
    }
}

static bool populateBuildPostFromDirectDevice(
    MPCFlat &m,
    const float *d_consProbs,
    bool hostAlreadyMaterialized)
{
    auto &cache = buildPostCache();
    cache.clear();

    const unsigned n = m.GetSeqCount();
    const unsigned numPairs = unsigned(m.m_Pairs.size());
    if (n < 24 || !numPairs || !m.m_ptrSparsePosts || m.m_ptrSparsePosts->size() < numPairs)
        return false;

    unsigned maxLen = 0;
    vector<std::uint16_t> seqLens(n);
    for (unsigned i = 0; i < n; ++i) {
        const unsigned len = m.GetSeqLength(i);
        if (!len || len > 16384u)
            return false;
        seqLens[i] = std::uint16_t(len);
        maxLen = max(maxLen, len);
    }

    vector<std::uint64_t> valBase(numPairs), rowBase(numPairs);
    vector<std::uint32_t> nnzList(numPairs);
    std::uint64_t totalEntries = 0, totalRows = 0;
    for (unsigned p = 0; p < numPairs; ++p) {
        const MySparseMx *mx = (*m.m_ptrSparsePosts)[p];
        if (!mx || !mx->m_Offsets)
            return false;
        const unsigned lx = mx->m_LX;
        const unsigned cnt = mx->m_Offsets[lx];
        valBase[p] = totalEntries;
        rowBase[p] = totalRows;
        nnzList[p] = cnt;
        totalEntries += cnt;
        totalRows += std::uint64_t(lx) + 1ULL;
    }
    if (!totalEntries)
        return false;

    try {
        cache.residentProbs.reserve(totalEntries);
        cache.residentCols.reserve(totalEntries);
        cache.residentRowOffsets.reserve(totalRows);

        vector<std::uint16_t> hCols(totalEntries);
        vector<std::uint32_t> hRows(totalRows);
        for (unsigned p = 0; p < numPairs; ++p) {
            const MySparseMx &mx = *(*m.m_ptrSparsePosts)[p];
            memcpy(hRows.data() + rowBase[p], mx.m_Offsets, (mx.m_LX + 1u) * sizeof(std::uint32_t));
            std::uint16_t *dstC = hCols.data() + valBase[p];
            const unsigned cnt = nnzList[p];
            for (unsigned k = 0; k < cnt; ++k)
                dstC[k] = std::uint16_t(mx.GetCol_Offset(k));
        }

        check(cudaMemcpy(cache.residentProbs.ptr, d_consProbs,
            totalEntries * sizeof(float), cudaMemcpyDeviceToDevice));
        cache.residentCols.upload(hCols.data(), totalEntries);
        cache.residentRowOffsets.upload(hRows.data(), totalRows);

        cache.owner = &m;
        cache.activeBank = m.m_ptrSparsePosts;
        cache.firstMx = (*m.m_ptrSparsePosts)[0];
        cache.firstData = cache.firstMx->m_ValueVec;
        cache.seqCount = n;
        cache.maxSeqLen = maxLen;
        cache.hostMaterialized = hostAlreadyMaterialized;
        cache.totalEntries = totalEntries;
        cache.totalRows = totalRows;
        cache.pairValBaseHost.swap(valBase);
        cache.pairRowBaseHost.swap(rowBase);
        cache.pairNnzHost.swap(nnzList);
        cache.seqLenHost.swap(seqLens);

        tryPretransposeBuildPostCache(m, cache);
        return true;
    } catch (const std::exception &) {
        cache.clear();
        return false;
    }
}

static bool ensureBuildPostCache(MPCFlat &m)
{
    auto &cache = buildPostCache();
    if (cache.matches(m))
        return true;
    if (cache.declinedOwner == &m && cache.activeBank == m.m_ptrSparsePosts)
        return false;

    cache.clear();
    const unsigned n = m.GetSeqCount();
    const unsigned numPairs = unsigned(m.m_Pairs.size());
    const bool forced = getenv("MUSCLE_CUDA_FORCE_BUILDPOST") != nullptr;
    if ((n <= 1024 && !forced) || n < 24 || !numPairs || !m.m_ptrSparsePosts || m.m_ptrSparsePosts->size() < numPairs) {
        cache.declinedOwner = &m;
        cache.activeBank = m.m_ptrSparsePosts;
        return false;
    }

    unsigned maxLen = 0;
    vector<std::uint16_t> seqLens(n);
    for (unsigned i = 0; i < n; ++i) {
        const unsigned len = m.GetSeqLength(i);
        if (!len || len > 16384u) {
            cache.declinedOwner = &m;
            cache.activeBank = m.m_ptrSparsePosts;
            return false;
        }
        seqLens[i] = std::uint16_t(len);
        maxLen = max(maxLen, len);
    }

    vector<std::uint64_t> valBase(numPairs), rowBase(numPairs);
    vector<std::uint32_t> nnzList(numPairs);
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
        retained.clear();
        if (contextWarmup().valid())
            check(contextWarmup().get());

        size_t freeBytes = 0, totalBytes = 0;
        check(cudaMemGetInfo(&freeBytes, &totalBytes));
        const size_t residentBytes = size_t(totalEntries) * (sizeof(float) + sizeof(std::uint16_t))
            + size_t(totalRows) * sizeof(std::uint32_t);
        const size_t reserveForWork = 3ULL << 30;
        if (freeBytes <= reserveForWork || residentBytes > freeBytes - reserveForWork) {
            workspace().releaseScratch();
            consWorkspace().clear();
            clearPProgWorkspace();
            check(cudaMemGetInfo(&freeBytes, &totalBytes));
        }
        if (freeBytes <= reserveForWork || residentBytes > freeBytes - reserveForWork) {
            cache.declinedOwner = &m;
            cache.activeBank = m.m_ptrSparsePosts;
            return false;
        }

        cache.residentProbs.reserve(totalEntries);
        cache.residentCols.reserve(totalEntries);
        cache.residentRowOffsets.reserve(totalRows);

        const size_t maxChunkEntries = min<std::uint64_t>(totalEntries, 128ULL * 1024 * 1024);
        const size_t maxChunkRows = min<std::uint64_t>(totalRows, 64ULL * 1024 * 1024);
        HostStagingBuffer<float> hProbs;
        HostStagingBuffer<std::uint16_t> hCols;
        HostStagingBuffer<std::uint32_t> hRows;
        hProbs.reserve(max(size_t(1024), maxChunkEntries));
        hCols.reserve(max(size_t(1024), maxChunkEntries));
        hRows.reserve(max(size_t(1025), maxChunkRows));

        const unsigned threads = max(1u, GetRequestedThreadCount());
        for (unsigned pLo = 0; pLo < numPairs; ) {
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
                memcpy(hRows.ptr + rOff, mx.m_Offsets, (lx + 1) * sizeof(std::uint32_t));
                float *dstP = hProbs.ptr + vOff;
                std::uint16_t *dstC = hCols.ptr + vOff;
                for (unsigned k = 0; k < cnt; ++k) {
                    dstP[k] = mx.GetProb_Offset(k);
                    dstC[k] = std::uint16_t(mx.GetCol_Offset(k));
                }
            }

            if (chunkEntries) {
                check(cudaMemcpy(cache.residentProbs.ptr + baseVal0, hProbs.ptr,
                    chunkEntries * sizeof(float), cudaMemcpyHostToDevice));
                check(cudaMemcpy(cache.residentCols.ptr + baseVal0, hCols.ptr,
                    chunkEntries * sizeof(std::uint16_t), cudaMemcpyHostToDevice));
                bytesToDevice += chunkEntries * (sizeof(float) + sizeof(std::uint16_t));
            }
            if (chunkRows) {
                check(cudaMemcpy(cache.residentRowOffsets.ptr + baseRow0, hRows.ptr,
                    chunkRows * sizeof(std::uint32_t), cudaMemcpyHostToDevice));
                bytesToDevice += chunkRows * sizeof(std::uint32_t);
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
        Log("CUDA buildpost cache fallback: %s\n", e.what());
        cache.clear();
        cache.declinedOwner = &m;
        cache.activeBank = m.m_ptrSparsePosts;
        return false;
    }
}

} // namespace

void CudaEnsureHostSparsePosts(MPCFlat &m)
{
    auto &cache = buildPostCache();
    if (cache.owner != &m || cache.hostMaterialized)
        return;

    const unsigned numPairs = unsigned(m.m_Pairs.size());
    vector<std::uint32_t> hRows(cache.totalRows);
    vector<std::uint16_t> hCols(cache.totalEntries);
    vector<float> hProbs(cache.totalEntries);
    cache.residentRowOffsets.download(hRows.data(), cache.totalRows);
    cache.residentCols.download(hCols.data(), cache.totalEntries);
    cache.residentProbs.download(hProbs.data(), cache.totalEntries);

    const bool needSpare = CudaHasPreparedRowPosts(&m);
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
        memcpy(mx.m_Offsets, hRows.data() + cache.pairRowBaseHost[p], (lx + 1u) * sizeof(unsigned));
        const std::uint16_t *srcC = hCols.data() + cache.pairValBaseHost[p];
        const float *srcP = hProbs.data() + cache.pairValBaseHost[p];
        for (unsigned k = 0; k < cnt; ++k) {
            mx.SetCol_Offset(k, srcC[k]);
            mx.SetProb_Offset(k, srcP[k]);
        }
        if (needSpare) {
            MySparseMx &sp = m.GetUpdatedSparsePost(p);
            ReserveSparseRows(sp, max(lx, ly));
            sp.AllocVec(cnt);
            TransposeSparsePost(mx, sp);
        }
    }

    cache.firstMx = (*m.m_ptrSparsePosts)[0];
    cache.firstData = cache.firstMx ? cache.firstMx->m_ValueVec : nullptr;
    cache.hostMaterialized = true;
}

void CudaReleaseBuildPost(const MPCFlat *model)
{
    auto &cache = buildPostCache();
    if (!model || cache.owner == model || cache.declinedOwner == model)
        cache.clear();
}

bool CudaBuildPost(MPCFlat &m, const MultiSequence &msa1, const MultiSequence &msa2, float *post)
{
    static thread_local bool inVerify = false;
    if (inVerify || !CudaDeviceEligible())
        return false;

    const unsigned n = m.GetSeqCount();
    const unsigned n1 = msa1.GetSeqCount(), n2 = msa2.GetSeqCount();
    const unsigned cols1 = msa1.GetColCount(), cols2 = msa2.GetColCount();
    if (n <= 192 || !cols1 || !cols2 || uint64_t(cols1) * cols2 > UINT_MAX)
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
        const uint64_t minPairs = cache.hasFullTranspose ? 16ULL : 4096ULL;
        if (uint64_t(n1) * n2 < minPairs || uint64_t(cols1) * cols2 < 24000ULL)
            return false;
    }

    ++buildPostCandidates;
    const unsigned stridePos2 = cache.maxSeqLen;
    const unsigned threads = max(1u, GetRequestedThreadCount());

    try {
        const size_t postCells = size_t(cols1) * cols2;
        cache.post.reserve(postCells);

        if (cache.hasFullTranspose) {
            const size_t offSmi1 = 0;
            const size_t offSmi2 = offSmi1 + size_t(n1) * sizeof(unsigned);
            const size_t offPos2 = offSmi2 + size_t(n2) * sizeof(unsigned);
            const size_t offCol1 = offPos2 + size_t(n2) * stridePos2 * sizeof(std::uint32_t);
            const size_t totalPackBytes = offCol1 + size_t(cols1) * n1 * sizeof(std::int16_t);

            cache.h_joinPack.reserve(max<size_t>(64, totalPackBytes));
            byte *hBase = cache.h_joinPack.ptr;
            unsigned *smi1 = reinterpret_cast<unsigned *>(hBase + offSmi1);
            unsigned *smi2 = reinterpret_cast<unsigned *>(hBase + offSmi2);
            std::uint32_t *hostPos2 = reinterpret_cast<std::uint32_t *>(hBase + offPos2);
            std::int16_t *hostCol1ToPos1 = reinterpret_cast<std::int16_t *>(hBase + offCol1);

            for (unsigned s1 = 0; s1 < n1; ++s1)
                smi1[s1] = m.GetMyInputSeqIndex(msa1.GetSequence(s1)->m_Label);
            for (unsigned s2 = 0; s2 < n2; ++s2)
                smi2[s2] = m.GetMyInputSeqIndex(msa2.GetSequence(s2)->m_Label);

#pragma omp parallel for num_threads(threads) schedule(static) if(n2 >= 32 && threads > 1)
            for (int s2 = 0; s2 < int(n2); ++s2) {
                const char *chars = msa2.GetSequence(s2)->GetCharPtr();
                std::uint32_t *dst = hostPos2 + size_t(s2) * stridePos2;
                unsigned pos = 0;
                for (unsigned c = 0; c < cols2; ++c) {
                    if (chars[c] != '-')
                        dst[pos++] = c;
                }
                asserta(pos == cache.seqLenHost[smi2[s2]]);
            }

            memset(hostCol1ToPos1, 0xff, size_t(cols1) * n1 * sizeof(std::int16_t));
#pragma omp parallel for num_threads(threads) schedule(static) if(n1 >= 32 && threads > 1)
            for (int s1 = 0; s1 < int(n1); ++s1) {
                const char *chars = msa1.GetSequence(s1)->GetCharPtr();
                unsigned pos = 0;
                for (unsigned c = 0; c < cols1; ++c) {
                    if (chars[c] != '-')
                        hostCol1ToPos1[size_t(c) * n1 + s1] = std::int16_t(pos++);
                }
                asserta(pos == cache.seqLenHost[smi1[s1]]);
            }

            cache.d_joinPack.upload(hBase, totalPackBytes);
            byte *dBase = cache.d_joinPack.ptr;

            if (!launchBuildPostAccumulateFull(
                    n, cols1, cols2, n1, n2, stridePos2,
                    reinterpret_cast<const unsigned *>(dBase + offSmi1),
                    reinterpret_cast<const unsigned *>(dBase + offSmi2),
                    reinterpret_cast<const std::int16_t *>(dBase + offCol1),
                    reinterpret_cast<const std::uint32_t *>(dBase + offPos2),
                    cache.d_pairValBase.ptr, cache.d_pairRowBase.ptr, cache.d_pairTransRowBase.ptr,
                    cache.residentRowOffsets.ptr, cache.residentCols.ptr, cache.residentProbs.ptr,
                    cache.fullTransRowOffsets.ptr, cache.fullTransCols.ptr, cache.fullTransProbs.ptr,
                    cache.post.ptr)) {
                return false;
            }
        } else {
            vector<unsigned> smi1(n1), smi2(n2);
            for (unsigned s1 = 0; s1 < n1; ++s1)
                smi1[s1] = m.GetMyInputSeqIndex(msa1.GetSequence(s1)->m_Label);
            for (unsigned s2 = 0; s2 < n2; ++s2)
                smi2[s2] = m.GetMyInputSeqIndex(msa2.GetSequence(s2)->m_Label);

            vector<std::uint32_t> hostPos2(size_t(n2) * stridePos2, 0);
#pragma omp parallel for num_threads(threads) schedule(static) if(n2 >= 128 && threads > 1)
            for (int s2 = 0; s2 < int(n2); ++s2) {
                const char *chars = msa2.GetSequence(s2)->GetCharPtr();
                std::uint32_t *dst = hostPos2.data() + size_t(s2) * stridePos2;
                unsigned pos = 0;
                for (unsigned c = 0; c < cols2; ++c) {
                    if (chars[c] != '-')
                        dst[pos++] = c;
                }
                asserta(pos == cache.seqLenHost[smi2[s2]]);
            }

            vector<std::int16_t> hostCol1ToPos1(size_t(cols1) * n1, -1);
#pragma omp parallel for num_threads(threads) schedule(static) if(n1 >= 128 && threads > 1)
            for (int s1 = 0; s1 < int(n1); ++s1) {
                const char *chars = msa1.GetSequence(s1)->GetCharPtr();
                unsigned pos = 0;
                for (unsigned c = 0; c < cols1; ++c) {
                    if (chars[c] != '-')
                        hostCol1ToPos1[size_t(c) * n1 + s1] = std::int16_t(pos++);
                }
                asserta(pos == cache.seqLenHost[smi1[s1]]);
            }

            cache.posToCol2.upload(hostPos2.data(), hostPos2.size());
            cache.col1ToPos1.upload(hostCol1ToPos1.data(), hostCol1ToPos1.size());
            const std::uint64_t maxTransEntries = 160ULL * 1024 * 1024;
            const std::uint64_t maxTransRows = 262144ULL * (std::uint64_t(cache.maxSeqLen) + 1ULL);
            vector<BpPairDesc> hostDescs;
            vector<BpTransJob> hostJobs;

            for (unsigned s1Start = 0; s1Start < n1; ) {
                unsigned s1End = s1Start;
                std::uint64_t transEntries = 0;
                std::uint64_t transRows = 0;
                while (s1End < n1 && (s1End - s1Start) < 256u) {
                    const unsigned u = smi1[s1End];
                    const std::uint16_t lu = cache.seqLenHost[u];
                    std::uint64_t rowTransEntries = 0;
                    std::uint64_t rowTransRows = 0;
                    for (unsigned s2 = 0; s2 < n2; ++s2) {
                        const unsigned v = smi2[s2];
                        if (v < u) {
                            const unsigned p = m.GetPairIndex(v, u);
                            rowTransEntries += cache.pairNnzHost[p];
                            rowTransRows += std::uint64_t(lu) + 1ULL;
                        }
                    }
                    if (s1End > s1Start &&
                        (transEntries + rowTransEntries > maxTransEntries ||
                         transRows + rowTransRows > maxTransRows))
                        break;
                    transEntries += rowTransEntries;
                    transRows += rowTransRows;
                    ++s1End;
                }

                const unsigned batchN1 = s1End - s1Start;
                hostDescs.resize(size_t(batchN1) * n2);
                hostJobs.clear();
                std::uint64_t curTransVal = 0;
                std::uint64_t curTransRow = 0;
                constexpr std::uint64_t TransFlag = 1ULL << 63;

                for (unsigned localS1 = 0; localS1 < batchN1; ++localS1) {
                    const unsigned u = smi1[s1Start + localS1];
                    const std::uint16_t lu = cache.seqLenHost[u];
                    BpPairDesc *descRow = hostDescs.data() + size_t(localS1) * n2;
                    for (unsigned s2 = 0; s2 < n2; ++s2) {
                        const unsigned v = smi2[s2];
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
                    cache.transRowOffsets.reserve(curTransRow ? curTransRow : 1);
                    cache.transCols.reserve(curTransVal ? curTransVal : 1);
                    cache.transProbs.reserve(curTransVal ? curTransVal : 1);
                    launchBuildPostTranspose(
                        cache.transJobs.ptr, unsigned(hostJobs.size()), cache.maxSeqLen,
                        cache.residentRowOffsets.ptr, cache.residentCols.ptr, cache.residentProbs.ptr,
                        cache.transRowOffsets.ptr, cache.transCols.ptr, cache.transProbs.ptr);
                }

                if (!launchBuildPostAccumulate(
                        cols1, cols2,
                        s1Start, batchN1, n1, n2,
                        stridePos2, s1Start == 0,
                        cache.col1ToPos1.ptr, cache.posToCol2.ptr, cache.pairDescs.ptr,
                        cache.residentRowOffsets.ptr, cache.residentCols.ptr, cache.residentProbs.ptr,
                        cache.transRowOffsets.ptr, cache.transCols.ptr, cache.transProbs.ptr,
                        cache.post.ptr)) {
                    return false;
                }
                s1Start = s1End;
            }
        }

        if (post != nullptr)
            cache.post.download(post, postCells);
        ++buildPostCalls;

        if (getenv("MUSCLE_CUDA_VERIFY") != nullptr || getenv("MUSCLE_CUDA_VERIFY_POST") != nullptr) {
            CudaEnsureHostSparsePosts(m);
            vector<float> gotBuf;
            const float *gotPtr = post;
            if (gotPtr == nullptr) {
                gotBuf.resize(postCells);
                cache.post.download(gotBuf.data(), postCells);
                gotPtr = gotBuf.data();
            }
            vector<float> expected(postCells, 0.0f);
            inVerify = true;
            try {
                m.BuildPost(msa1, msa2, expected.data());
            } catch (...) {
                inVerify = false;
                throw;
            }
            inVerify = false;
            for (size_t idx = 0; idx < postCells; ++idx) {
                if (memcmp(&expected[idx], &gotPtr[idx], sizeof(float)) != 0)
                    Die("CUDA BuildPost mismatch at cell %zu (%ux%u): GPU=%.9g CPU=%.9g",
                        idx, cols1, cols2, gotPtr[idx], expected[idx]);
            }
        }
        return true;
    } catch (const std::exception &e) {
        Log("CUDA buildpost fallback: %s\n", e.what());
        return false;
    }
}

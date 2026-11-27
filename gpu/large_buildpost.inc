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

    vector<std::uint64_t> pairValBaseHost;
    vector<std::uint64_t> pairRowBaseHost;
    vector<std::uint32_t> pairNnzHost;
    vector<std::uint16_t> seqLenHost;

    DeviceBuffer<float> residentProbs;
    DeviceBuffer<std::uint16_t> residentCols;
    DeviceBuffer<std::uint32_t> residentRowOffsets;

    DeviceBuffer<float> post;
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
        pairValBaseHost.clear();
        pairValBaseHost.shrink_to_fit();
        pairRowBaseHost.clear();
        pairRowBaseHost.shrink_to_fit();
        pairNnzHost.clear();
        pairNnzHost.shrink_to_fit();
        seqLenHost.clear();
        seqLenHost.shrink_to_fit();
        residentProbs.clear();
        residentCols.clear();
        residentRowOffsets.clear();
        post.clear();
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
    if ((n <= 1024 && !forced) || n < 32 || !numPairs || !m.m_ptrSparsePosts || m.m_ptrSparsePosts->size() < numPairs) {
        cache.declinedOwner = &m;
        cache.activeBank = m.m_ptrSparsePosts;
        return false;
    }

    unsigned maxLen = 0;
    vector<std::uint16_t> seqLens(n);
    for (unsigned i = 0; i < n; ++i) {
        const unsigned len = m.GetSeqLength(i);
        if (!len || len > 1024u) {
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
        if (!mx) {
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
        workspace().releaseScratch();
        retained.clear();
        if (contextWarmup().valid())
            check(contextWarmup().get());

        size_t freeBytes = 0, totalBytes = 0;
        check(cudaMemGetInfo(&freeBytes, &totalBytes));
        const size_t residentBytes = size_t(totalEntries) * (sizeof(float) + sizeof(std::uint16_t))
            + size_t(totalRows) * sizeof(std::uint32_t);
        const size_t reserveForWork = 3ULL << 30; // 3 GiB for batch transposes and Post matrix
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
        cache.pairValBaseHost.swap(valBase);
        cache.pairRowBaseHost.swap(rowBase);
        cache.pairNnzHost.swap(nnzList);
        cache.seqLenHost.swap(seqLens);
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

void CudaReleaseBuildPost(const MPCFlat *model)
{
    auto &cache = buildPostCache();
    if (!model || cache.owner == model || cache.declinedOwner == model)
        cache.clear();
}

bool CudaBuildPost(MPCFlat &m, const MultiSequence &msa1, const MultiSequence &msa2, float *post)
{
    static thread_local bool inVerify = false;
    if (inVerify || !optset_align || !CudaProfileEnabled())
        return false;

    const unsigned n = m.GetSeqCount();
    const unsigned n1 = msa1.GetSeqCount(), n2 = msa2.GetSeqCount();
    const unsigned cols1 = msa1.GetColCount(), cols2 = msa2.GetColCount();
    const bool forced = getenv("MUSCLE_CUDA_FORCE_BUILDPOST") != nullptr;
    if ((n <= 1024 && !forced) || n < 32 || uint64_t(n1) * n2 < 4096 || !cols1 || !cols2)
        return false;
    if (uint64_t(cols1) * cols2 > UINT_MAX)
        return false;
    if (m.m_Weights.size() == n) {
        for (float w : m.m_Weights)
            if (w != 1.0f)
                return false;
    } else if (!m.m_Weights.empty()) {
        return false;
    }

    ++buildPostCandidates;
    if (!ensureBuildPostCache(m))
        return false;

    auto &cache = buildPostCache();
    const unsigned stridePos2 = cache.maxSeqLen;
    const unsigned threads = max(1u, GetRequestedThreadCount());

    try {
        vector<unsigned> smi1(n1), smi2(n2);
        for (unsigned s1 = 0; s1 < n1; ++s1)
            smi1[s1] = m.GetMyInputSeqIndex(msa1.GetSequence(s1)->m_Label);
        for (unsigned s2 = 0; s2 < n2; ++s2)
            smi2[s2] = m.GetMyInputSeqIndex(msa2.GetSequence(s2)->m_Label);

        vector<std::uint32_t> hostPos2(size_t(n2) * stridePos2, 0);
#pragma omp parallel for num_threads(threads) schedule(static) if(n2 >= 128)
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
#pragma omp parallel for num_threads(threads) schedule(static) if(n1 >= 128)
        for (int s1 = 0; s1 < int(n1); ++s1) {
            const char *chars = msa1.GetSequence(s1)->GetCharPtr();
            unsigned pos = 0;
            for (unsigned c = 0; c < cols1; ++c) {
                if (chars[c] != '-')
                    hostCol1ToPos1[size_t(c) * n1 + s1] = std::int16_t(pos++);
            }
            asserta(pos == cache.seqLenHost[smi1[s1]]);
        }

        const size_t postCells = size_t(cols1) * cols2;
        cache.post.reserve(postCells);
        cache.posToCol2.upload(hostPos2.data(), hostPos2.size());
        cache.col1ToPos1.upload(hostCol1ToPos1.data(), hostCol1ToPos1.size());

        // Bound batch transpose scratch to ~960 MiB (~160M entries).
        const std::uint64_t maxTransEntries = 160ULL * 1024 * 1024;
        const std::uint32_t maxTransRows = 262144u * 1025u;
        vector<BpPairDesc> hostDescs;
        vector<BpTransJob> hostJobs;

        for (unsigned s1Start = 0; s1Start < n1; ) {
            unsigned s1End = s1Start;
            std::uint64_t transEntries = 0;
            std::uint32_t transRows = 0;
            while (s1End < n1 && (s1End - s1Start) < 256u) {
                const unsigned u = smi1[s1End];
                const std::uint16_t lu = cache.seqLenHost[u];
                std::uint64_t rowTransEntries = 0;
                std::uint32_t rowTransRows = 0;
                for (unsigned s2 = 0; s2 < n2; ++s2) {
                    const unsigned v = smi2[s2];
                    if (v < u) {
                        const unsigned p = m.GetPairIndex(v, u);
                        rowTransEntries += cache.pairNnzHost[p];
                        rowTransRows += unsigned(lu) + 1u;
                    }
                }
                if (s1End > s1Start &&
                    (transEntries + rowTransEntries > maxTransEntries ||
                     uint64_t(transRows) + rowTransRows > maxTransRows))
                    break;
                transEntries += rowTransEntries;
                transRows += rowTransRows;
                ++s1End;
            }

            const unsigned batchN1 = s1End - s1Start;
            hostDescs.resize(size_t(batchN1) * n2);
            hostJobs.clear();
            std::uint64_t curTransVal = 0;
            std::uint32_t curTransRow = 0;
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
                            lu
                        });
                        descRow[s2] = {curTransVal, std::uint64_t(curTransRow) | TransFlag};
                        curTransVal += cache.pairNnzHost[p];
                        curTransRow += unsigned(lu) + 1u;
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
                    cache.transJobs.ptr, unsigned(hostJobs.size()),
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

        cache.post.download(post, postCells);
        ++buildPostCalls;

        if (getenv("MUSCLE_CUDA_VERIFY") != nullptr || getenv("MUSCLE_CUDA_VERIFY_POST") != nullptr) {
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
                if (memcmp(&expected[idx], &post[idx], sizeof(float)) != 0)
                    Die("CUDA BuildPost mismatch at cell %zu (%ux%u): GPU=%.9g CPU=%.9g",
                        idx, cols1, cols2, post[idx], expected[idx]);
            }
        }
        return true;
    } catch (const std::exception &e) {
        Log("CUDA buildpost fallback: %s\n", e.what());
        return false;
    }
}

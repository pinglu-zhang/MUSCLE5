#include "cuda_hmm_shared.h"
#include "cuda_pprog.h"
#include "eacluster.h"
#include <unordered_map>

namespace {
using namespace gpu_pairs;

struct PProgWorkspace {
    DeviceBuffer<float> post, bottomEdge, rightEdge, corners, score;
    DeviceBuffer<std::int16_t> col1ToPos1;
    DeviceBuffer<std::uint32_t> pos2ToCol2;
    DeviceBuffer<PProgPairDesc> pairDescs;
    DeviceBuffer<unsigned> csrRows, pathLen;
    DeviceBuffer<Entry> csrEntries;
    DeviceBuffer<std::uint64_t> tb;
    DeviceBuffer<char> dOutPack, oldPath;
    CappedPinnedBuffer<char> hOutPack;
    DeviceBuffer<double> crossScores;

    void clear()
    {
        post.clear();
        bottomEdge.clear();
        rightEdge.clear();
        corners.clear();
        score.clear();
        col1ToPos1.clear();
        pos2ToCol2.clear();
        pairDescs.clear();
        csrRows.clear();
        pathLen.clear();
        csrEntries.clear();
        tb.clear();
        dOutPack.clear();
        hOutPack.clear();
        oldPath.clear();
        crossScores.clear();
    }
};

PProgWorkspace &pprogWorkspace()
{
    static PProgWorkspace pws;
    return pws;
}

const MPCFlat *g_PreparedRowPostsOwner = nullptr;

bool runDeviceAlnFlat(const float *d_post, unsigned lx, unsigned ly,
    const std::string *oldPath, double *outGain, float &outScore, std::string &outPath)
{
    if (!lx || !ly || !d_post)
        return false;
    const std::size_t cells = std::size_t(lx) * ly;

    auto &pws = pprogWorkspace();
    const unsigned tileRows = (lx + 31u) / 32u;
    const unsigned tileCols = (ly + 31u) / 32u;
    pws.bottomEdge.reserve(std::size_t(tileCols) * 32u);
    pws.rightEdge.reserve(std::size_t(tileRows) * 32u);
    pws.corners.reserve(std::size_t(tileRows) * tileCols);
    pws.tb.reserve(std::size_t(tileRows) * tileCols * 32u);

    // Pack [pathLen (4B), score (4B), crossPair (16B), revPath (lx+ly)] into 1 contiguous buffer.
    const std::size_t maxPathBytes = std::size_t(lx) + ly;
    const std::size_t headerBytes = 32u;
    const std::size_t totalOutBytes = headerBytes + maxPathBytes;
    pws.dOutPack.reserve(totalOutBytes);
    pws.hOutPack.reserve(totalOutBytes);

    unsigned *dPathLen = reinterpret_cast<unsigned *>(pws.dOutPack.ptr + 0);
    float *dScore = reinterpret_cast<float *>(pws.dOutPack.ptr + 4);
    double *dCross = reinterpret_cast<double *>(pws.dOutPack.ptr + 8);
    char *dRevPath = pws.dOutPack.ptr + headerBytes;

    launchWavefrontAlnFlat(
        d_post, lx, ly,
        pws.bottomEdge.ptr, pws.rightEdge.ptr, pws.corners.ptr,
        pws.tb.ptr, dRevPath, dPathLen, dScore);

    if (oldPath != nullptr) {
        const unsigned oldLen = unsigned(oldPath->size());
        pws.oldPath.reserve(std::max(1u, oldLen));
        if (oldLen)
            pws.oldPath.upload(oldPath->data(), oldLen);
        launchCrossScores(
            d_post, lx, ly,
            pws.oldPath.ptr, oldLen,
            dRevPath, dPathLen,
            dCross);
    }

    pws.dOutPack.download(pws.hOutPack.ptr, totalOutBytes);
    unsigned n = 0;
    std::memcpy(&n, pws.hOutPack.ptr + 0, sizeof(unsigned));
    std::memcpy(&outScore, pws.hOutPack.ptr + 4, sizeof(float));
    double crossPair[2] = {0.0, 0.0};
    if (oldPath != nullptr) {
        std::memcpy(crossPair, pws.hOutPack.ptr + 8, 2 * sizeof(double));
        if (crossPair[0] < 0.0 || crossPair[1] < 0.0)
            return false;
        if (outGain != nullptr)
            *outGain = std::fabs(crossPair[1] - crossPair[0]) / std::max(1.0, crossPair[0]);
    }
    outPath.resize(n);
    if (n) {
        const char *hRev = pws.hOutPack.ptr + headerBytes;
        for (unsigned k = 0; k < n; ++k)
            outPath[k] = hRev[n - 1u - k];
    }

    if (getenv("MUSCLE_CUDA_VERIFY") != nullptr) {
        std::vector<float> hPost(cells);
        checkCuda(cudaMemcpy(hPost.data(), d_post, cells * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<float> dp(2u * (std::size_t(ly) + 1u));
        std::vector<char> tbHost((std::size_t(lx) + 1u) * (std::size_t(ly) + 1u));
        std::string refPath;
        const float refScore = CalcAlnFlat(hPost.data(), lx, ly, dp.data(), tbHost.data(), refPath);
        if (std::memcmp(&refScore, &outScore, sizeof(float)) != 0 || refPath != outPath)
            Die("CUDA wavefront CalcAlnFlat mismatch (%ux%u): GPU=%.9g CPU=%.9g",
                lx, ly, outScore, refScore);
        if (oldPath != nullptr) {
            auto hostCross = [&](const std::string &merge) {
                unsigned i = 0, j = 0;
                double sum = 0.0;
                for (char step : merge) {
                    if (step == 'B')
                        sum += hPost[std::size_t(i) * ly + j];
                    if (step != 'Y')
                        ++i;
                    if (step != 'X')
                        ++j;
                }
                return sum;
            };
            const double refBefore = hostCross(*oldPath);
            const double refAfter = hostCross(outPath);
            if (std::memcmp(&refBefore, &crossPair[0], sizeof(double)) != 0 ||
                std::memcmp(&refAfter, &crossPair[1], sizeof(double)) != 0)
                Die("CUDA crossScore mismatch (%ux%u)", lx, ly);
        }
    }
    return true;
}

} // namespace

void ReleasePProgWorkspace()
{
    pprogWorkspace().clear();
}

void CudaNotePreparedRowPosts(const MPCFlat *m, bool ready)
{
    if (ready)
        g_PreparedRowPostsOwner = m;
    else if (!m || g_PreparedRowPostsOwner == m)
        g_PreparedRowPostsOwner = nullptr;
}

bool CudaHasPreparedRowPosts(const MPCFlat *m)
{
    return m != nullptr && g_PreparedRowPostsOwner == m;
}

bool CudaBuildAndAlignAlns(MPCFlat &m, const MultiSequence &msa1, const MultiSequence &msa2,
    bool /*useRowPosts*/, const std::string *oldPath, double *outGain,
    float &outScore, std::string &outPath)
{
    if (!CudaDeviceEligible())
        return false;
    if (!CudaBuildPost(m, msa1, msa2, nullptr))
        return false;
    try {
        return runDeviceAlnFlat(CudaGetCachedBuildPostDevicePtr(),
            msa1.GetColCount(), msa2.GetColCount(), oldPath, outGain, outScore, outPath);
    } catch (const std::exception &e) {
        ReportCudaFallback("wavefront AlnFlat", e.what());
        return false;
    }
}

bool CudaAlignMSAsFlat(const std::string &progressStr,
    const MultiSequence &msa1, const MultiSequence &msa2,
    const std::vector<unsigned> &seqIndexes1,
    const std::vector<unsigned> &seqIndexes2,
    std::string &outPath, float &outAvgEA)
{
    const unsigned pairCount = unsigned(seqIndexes1.size());
    if (pairCount < 8 || !CudaDeviceEligible())
        return false;

    const unsigned cols1 = msa1.GetColCount();
    const unsigned cols2 = msa2.GetColCount();
    if (!cols1 || !cols2)
        return false;
    const std::uint64_t postCells64 = std::uint64_t(cols1) * cols2;
    if (postCells64 > 200ULL * 1024 * 1024 || postCells64 > UINT_MAX)
        return false;
    const std::size_t postCells = static_cast<std::size_t>(postCells64);

    const unsigned seqCount1 = msa1.GetSeqCount();
    const unsigned seqCount2 = msa2.GetSeqCount();

    std::vector<int> mapS1(seqCount1, -1), mapS2(seqCount2, -1);
    std::vector<unsigned> u1ToS1, u2ToS2;
    u1ToS1.reserve(std::min(seqCount1, pairCount));
    u2ToS2.reserve(std::min(seqCount2, pairCount));

    std::vector<ResidueSpan> seqSpans;
    seqSpans.reserve(std::min(seqCount1, pairCount) + std::min(seqCount2, pairCount));

    for (unsigned p = 0; p < pairCount; ++p) {
        const unsigned s1 = seqIndexes1[p];
        if (mapS1[s1] < 0) {
            mapS1[s1] = int(u1ToS1.size());
            u1ToS1.push_back(s1);
            seqSpans.push_back(globalSeqSpan(msa1.GetLabelStr(s1)));
        }
    }
    const unsigned u1Count = unsigned(u1ToS1.size());
    unsigned maxLen2 = 0;
    for (unsigned p = 0; p < pairCount; ++p) {
        const unsigned s2 = seqIndexes2[p];
        if (mapS2[s2] < 0) {
            mapS2[s2] = int(u2ToS2.size());
            u2ToS2.push_back(s2);
            const ResidueSpan sp = globalSeqSpan(msa2.GetLabelStr(s2));
            maxLen2 = std::max(maxLen2, sp.len);
            seqSpans.push_back(sp);
        }
    }
    const unsigned u2Count = unsigned(u2ToS2.size());
    if (!u1Count || !u2Count || !maxLen2)
        return false;

    const bool allowBand = cudaGuardedPolicy();
    std::vector<int> letterOffsets(seqSpans.size(), -1);
    std::vector<Prepared> work;
    work.reserve(pairCount);
    std::size_t letters = 0;
    std::uint64_t pairCells = 0;
    for (unsigned p = 0; p < pairCount; ++p) {
        const unsigned idA = unsigned(mapS1[seqIndexes1[p]]);
        const unsigned idB = u1Count + unsigned(mapS2[seqIndexes2[p]]);
        const unsigned nx = seqSpans[idA].len;
        const unsigned ny = seqSpans[idB].len;
        const bool fastDiag = fitsFastDiagonal(int(nx), int(ny));
        if (!fastDiag && !fitsRolling(int(nx), int(ny)))
            return false;
        for (unsigned id : {idA, idB}) {
            if (letterOffsets[id] >= 0)
                continue;
            if (letters + seqSpans[id].len > INT_MAX)
                return false;
            letterOffsets[id] = int(letters);
            letters += seqSpans[id].len;
        }
        const bool cpuDiag = usesCpuDiagonal(int(nx), int(ny));
        const bool band = allowBand && cpuDiag && std::min(nx, ny) >= 160 && 5 * std::min(nx, ny) >= 3 * std::max(nx, ny);
        work.push_back({p, {letterOffsets[idA], letterOffsets[idB], int(nx), int(ny), 0, 0, 0, band, 0}, !fastDiag});
        pairCells += std::uint64_t(nx + 1u) * (ny + 1u);
    }
    if (!CudaForceGpuKernels()) {
        const unsigned effThreads = std::min(32u, std::max(1u, GetRequestedThreadCount()));
        if (pairCells + postCells64 < 4096ULL * effThreads)
            return false;
    }

    const unsigned loSeq = std::min(seqCount1, seqCount2);
    const unsigned hiSeq = std::max(seqCount1, seqCount2);
    ProgressStep(0, pairCount, "%s [%u x %u, %u pairs]", progressStr.c_str(), loSeq, hiSeq, pairCount);

    CudaBatchStats &postStats = CudaStats().post;
    postStats.candidates += pairCount;
    std::stable_sort(work.begin(), work.end(), [](const Prepared &a, const Prepared &b) {
        if (a.rolling != b.rolling) return !a.rolling;
        if (a.job.band != b.job.band) return !a.job.band;
        return a.job.ny / 32 < b.job.ny / 32;
    });

    const bool verify = getenv("MUSCLE_CUDA_VERIFY") != nullptr;

    try {
        PairHmmWorkspace &ws = pairHmmWorkspace();
        auto &pws = pprogWorkspace();
        WaitCudaContextWarmup();
        ws.initExp();
        const Model &model = syncPairHmmModel(ws);

        std::vector<byte> lettersHost(letters);
        std::vector<Edge> edgesHost(letters);
        const int nSpans = int(seqSpans.size());
        const int nThreads = int(std::max(1u, GetRequestedThreadCount()));
#pragma omp parallel for num_threads(nThreads) schedule(static) if(nSpans >= 64 && nThreads > 1 && !omp_in_parallel())
        for (int i = 0; i < nSpans; ++i) {
            if (letterOffsets[i] >= 0) {
                std::memcpy(lettersHost.data() + letterOffsets[i], seqSpans[i].data, seqSpans[i].len);
                makePairHmmEdges(seqSpans[i], model, edgesHost.data() + letterOffsets[i]);
            }
        }
        ws.seq.upload(lettersHost.data(), letters);
        ws.edges.upload(edgesHost.data(), letters);

        unsigned maxCells = 256u * 1024 * 1024;
        if (work.size() >= 4096) {
            std::size_t freeBytes = 0, totalBytes = 0;
            if (cudaMemGetInfo(&freeBytes, &totalBytes) == cudaSuccess) {
                const std::size_t availCells = (freeBytes / 3) / sizeof(float);
                maxCells = unsigned(std::min<std::size_t>(1024ULL * 1024 * 1024,
                    std::max<std::size_t>(128ULL * 1024 * 1024, availCells)));
            }
        }
        const unsigned maxBoundaryFloats = 256u * 1024 * 1024;

        std::vector<float> pairScores(pairCount, 0.0f);
        std::vector<PProgPairDesc> hostPairDescs(pairCount);
        unsigned totalCsrRows = 0;
        unsigned totalCsrEntries = 0;

        struct SubChunk {
            std::vector<unsigned> pairIdx;
            std::vector<Job> jobs;
            std::vector<Result> res;
            DeviceBuffer<unsigned> extraRows;
            DeviceBuffer<Entry> extraEntries;
            unsigned *rowsPtr = nullptr;
            Entry *entriesPtr = nullptr;
            unsigned rowsCount = 0;
            unsigned nnzCount = 0;
        };
        std::vector<std::unique_ptr<SubChunk>> chunks;

        std::size_t begin = 0;
        unsigned attempts = 0, retries = 0;
        std::vector<unsigned> cpuRetryPairs;

        while (begin < work.size()) {
            std::unique_ptr<SubChunk> chPtr(new SubChunk);
            SubChunk &ch = *chPtr;
            const bool useWsPrimary = chunks.empty();
            unsigned cells = 0, rows = 0, boundary = 0;
            int maxX = 0, maxY = 0;
            const bool band = work[begin].job.band;
            const bool rolling = work[begin].rolling;
            while (begin + ch.jobs.size() < work.size()) {
                const Prepared &cand = work[begin + ch.jobs.size()];
                if (cand.rolling != rolling || cand.job.band != band)
                    break;
                Job j = cand.job;
                const std::uint64_t n = std::uint64_t(tiles(j.nx)) * tiles(j.ny) * Tile * Tile;
                const std::uint64_t bNeed = rolling ? rollingScratchFloats(j.nx, j.ny, band)
                    : (band ? std::uint64_t(10 * (j.nx + j.ny + 1)) : 0ULL);
                if (!ch.jobs.empty() && (std::uint64_t(cells) + n > maxCells ||
                    std::uint64_t(boundary) + bNeed > maxBoundaryFloats || ch.jobs.size() == 8192))
                    break;
                j.cells = cells;
                j.rows = rows;
                j.boundary = boundary;
                j.pathOffset = 0;
                boundary += unsigned(bNeed);
                ch.pairIdx.push_back(cand.index);
                ch.jobs.push_back(j);
                cells += unsigned(n);
                rows += unsigned(j.nx) + 1u;
                maxX = std::max(maxX, j.nx);
                maxY = std::max(maxY, j.ny);
            }
            const unsigned count = unsigned(ch.jobs.size());
            const unsigned zero = 0;
            ws.jobs.upload(ch.jobs.data(), count);
            ws.results.reserve(count);
            ws.matrix.reserve(cells);
            ws.boundary.reserve(std::max(1u, boundary));
            DeviceBuffer<unsigned> &rowBuf = useWsPrimary ? ws.rows : ch.extraRows;
            DeviceBuffer<Entry> &entBuf = useWsPrimary ? ws.entries : ch.extraEntries;
            rowBuf.reserve(rows);
            ch.rowsPtr = rowBuf.ptr;
            ws.used.upload(&zero, 1);

            DeviceBatch b{ws.model.ptr, ws.seq.ptr, ws.edges.ptr, ws.expTable.ptr, ws.jobs.ptr,
                ws.matrix.ptr, ch.rowsPtr, ws.used.ptr, ws.results.ptr, nullptr, ws.boundary.ptr, nullptr};
            if (rolling)
                launchRollingPosterior(b, int(count), maxY, band, false, true);
            else
                launchPosterior(b, int(count), 32 * ((maxY + 32) / 32), maxX, band, false, true);
            checkCuda(cudaGetLastError());

            unsigned nnz = 0;
            ws.used.download(&nnz, 1);
            entBuf.reserve(std::max(1u, nnz));
            ch.entriesPtr = entBuf.ptr;
            b.entries = ch.entriesPtr;
            launchPack(b, int(count));
            checkCuda(cudaGetLastError());

            ch.res.resize(count);
            ws.results.download(ch.res.data(), count);
            ch.rowsCount = rows;
            ch.nnzCount = nnz;

            if (verify) {
                std::vector<unsigned> hRows(rows);
                std::vector<Entry> hEnt(nnz);
                rowBuf.download(hRows.data(), rows);
                if (nnz)
                    entBuf.download(hEnt.data(), nnz);
                for (unsigned k = 0; k < count; ++k) {
                    if (ch.res[k].retry)
                        continue;
                    const unsigned pIdx = ch.pairIdx[k];
                    const unsigned idA = unsigned(mapS1[seqIndexes1[pIdx]]);
                    const unsigned idB = u1Count + unsigned(mapS2[seqIndexes2[pIdx]]);
                    verifyPairHmmResult(seqSpans[idA], seqSpans[idB], ch.res[k],
                        hRows.data() + ch.jobs[k].rows,
                        ch.res[k].nnz ? hEnt.data() + ch.res[k].start : nullptr,
                        nullptr, allowBand, true);
                }
            }

            for (unsigned k = 0; k < count; ++k) {
                if (band) {
                    ++attempts;
                    retries += ch.res[k].bandRetry;
                }
                const unsigned pIdx = ch.pairIdx[k];
                if (ch.res[k].retry) {
                    cpuRetryPairs.push_back(pIdx);
                } else {
                    pairScores[pIdx] = ch.res[k].score / std::min(ch.jobs[k].nx, ch.jobs[k].ny);
                    ++postStats.gpu;
                }
            }

            totalCsrRows += rows;
            totalCsrEntries += nnz;
            chunks.push_back(std::move(chPtr));
            begin += count;
        }
        postStats.attempts += attempts;
        postStats.retries += retries;

        std::vector<unsigned> retryRowsHost;
        std::vector<Entry> retryEntriesHost;
        for (unsigned pIdx : cpuRetryPairs) {
            const unsigned u1 = unsigned(mapS1[seqIndexes1[pIdx]]);
            const unsigned u2 = unsigned(mapS2[seqIndexes2[pIdx]]);
            const ResidueSpan &x = seqSpans[u1];
            const ResidueSpan &y = seqSpans[u1Count + u2];
            std::vector<float> workBuf((std::size_t(x.len) + 1u + FWD_INSERT_FLOATS_PER_COLUMN) * (y.len + 1u));
            CalcCudaReferencePost(x.data, x.len, y.data, y.len, workBuf.data(), allowBand);
            std::vector<float> dp(2u * (y.len + 1u));
            const float sc = CalcAlnScoreFlat(workBuf.data(), x.len, y.len, dp.data());
            pairScores[pIdx] = sc / std::min(x.len, y.len);
            MySparseMx mx;
            mx.FromPost(workBuf.data(), x.len, y.len);
            const unsigned rBase = totalCsrRows + unsigned(retryRowsHost.size());
            const unsigned eBase = totalCsrEntries + unsigned(retryEntriesHost.size());
            retryRowsHost.insert(retryRowsHost.end(), mx.m_Offsets, mx.m_Offsets + x.len + 1u);
            const Entry *srcEnt = reinterpret_cast<const Entry *>(mx.m_ValueVec);
            retryEntriesHost.insert(retryEntriesHost.end(), srcEnt, srcEnt + mx.m_VecSize);
            hostPairDescs[pIdx] = {u1, u2, rBase, eBase};
        }

        const unsigned allRows = totalCsrRows + unsigned(retryRowsHost.size());
        const unsigned allEntries = totalCsrEntries + unsigned(retryEntriesHost.size());

        const unsigned *dCsrRowsPtr = nullptr;
        const Entry *dCsrEntriesPtr = nullptr;
        if (chunks.size() == 1 && cpuRetryPairs.empty()) {
            SubChunk &ch = *chunks[0];
            for (unsigned k = 0; k < ch.jobs.size(); ++k) {
                const unsigned pIdx = ch.pairIdx[k];
                const unsigned u1 = unsigned(mapS1[seqIndexes1[pIdx]]);
                const unsigned u2 = unsigned(mapS2[seqIndexes2[pIdx]]);
                hostPairDescs[pIdx] = {u1, u2, ch.jobs[k].rows, ch.res[k].start};
            }
            dCsrRowsPtr = ch.rowsPtr;
            dCsrEntriesPtr = ch.entriesPtr;
        } else {
            pws.csrRows.reserve(std::max(1u, allRows));
            pws.csrEntries.reserve(std::max(1u, allEntries));
            unsigned curR = 0, curE = 0;
            for (const auto &chPtr : chunks) {
                SubChunk &ch = *chPtr;
                if (ch.rowsCount)
                    checkCuda(cudaMemcpy(pws.csrRows.ptr + curR, ch.rowsPtr,
                        ch.rowsCount * sizeof(unsigned), cudaMemcpyDeviceToDevice));
                if (ch.nnzCount)
                    checkCuda(cudaMemcpy(pws.csrEntries.ptr + curE, ch.entriesPtr,
                        ch.nnzCount * sizeof(Entry), cudaMemcpyDeviceToDevice));
                for (unsigned k = 0; k < ch.jobs.size(); ++k) {
                    if (ch.res[k].retry)
                        continue;
                    const unsigned pIdx = ch.pairIdx[k];
                    const unsigned u1 = unsigned(mapS1[seqIndexes1[pIdx]]);
                    const unsigned u2 = unsigned(mapS2[seqIndexes2[pIdx]]);
                    hostPairDescs[pIdx] = {u1, u2, curR + ch.jobs[k].rows, curE + ch.res[k].start};
                }
                curR += ch.rowsCount;
                curE += ch.nnzCount;
            }
            if (!retryRowsHost.empty()) {
                checkCuda(cudaMemcpy(pws.csrRows.ptr + curR, retryRowsHost.data(),
                    retryRowsHost.size() * sizeof(unsigned), cudaMemcpyHostToDevice));
                CudaStats().bytesToDevice += retryRowsHost.size() * sizeof(unsigned);
            }
            if (!retryEntriesHost.empty()) {
                checkCuda(cudaMemcpy(pws.csrEntries.ptr + curE, retryEntriesHost.data(),
                    retryEntriesHost.size() * sizeof(Entry), cudaMemcpyHostToDevice));
                CudaStats().bytesToDevice += retryEntriesHost.size() * sizeof(Entry);
            }
            dCsrRowsPtr = pws.csrRows.ptr;
            dCsrEntriesPtr = pws.csrEntries.ptr;
        }

        float sumEA = 0.0f;
        for (unsigned p = 0; p < pairCount; ++p)
            sumEA += pairScores[p];
        outAvgEA = sumEA / pairCount;
        ProgressStep(pairCount - 1u, pairCount, "%s [%u x %u, %u pairs]",
            progressStr.c_str(), loSeq, hiSeq, pairCount);

        const unsigned threads = std::max(1u, GetRequestedThreadCount());
        std::vector<std::int16_t> hostCol1ToPos1(std::size_t(cols1) * u1Count, -1);
#pragma omp parallel for num_threads(threads) schedule(static) if(u1Count >= 64 && threads > 1)
        for (int i = 0; i < int(u1Count); ++i) {
            const char *chars = msa1.GetSequence(u1ToS1[i])->GetCharPtr();
            unsigned pos = 0;
            for (unsigned c = 0; c < cols1; ++c) {
                if (chars[c] != '-')
                    hostCol1ToPos1[std::size_t(c) * u1Count + unsigned(i)] = std::int16_t(pos++);
            }
        }

        std::vector<std::uint32_t> hostPos2ToCol2(std::size_t(u2Count) * maxLen2, 0u);
#pragma omp parallel for num_threads(threads) schedule(static) if(u2Count >= 64 && threads > 1)
        for (int j = 0; j < int(u2Count); ++j) {
            const char *chars = msa2.GetSequence(u2ToS2[j])->GetCharPtr();
            std::uint32_t *dst = hostPos2ToCol2.data() + std::size_t(j) * maxLen2;
            unsigned pos = 0;
            for (unsigned c = 0; c < cols2; ++c) {
                if (chars[c] != '-')
                    dst[pos++] = c;
            }
        }

        pws.col1ToPos1.upload(hostCol1ToPos1.data(), hostCol1ToPos1.size());
        pws.pos2ToCol2.upload(hostPos2ToCol2.data(), hostPos2ToCol2.size());
        pws.pairDescs.upload(hostPairDescs.data(), hostPairDescs.size());
        pws.post.reserve(postCells);

        launchAccumPosteriorFlat3(
            cols1, cols2, u1Count, maxLen2, pairCount,
            pws.col1ToPos1.ptr, pws.pos2ToCol2.ptr, pws.pairDescs.ptr,
            dCsrRowsPtr, dCsrEntriesPtr, pws.post.ptr);

        if (verify) {
            std::vector<unsigned> hAllR(std::max(1u, allRows));
            std::vector<Entry> hAllE(std::max(1u, allEntries));
            if (allRows)
                checkCuda(cudaMemcpy(hAllR.data(), dCsrRowsPtr, allRows * sizeof(unsigned), cudaMemcpyDeviceToHost));
            if (allEntries)
                checkCuda(cudaMemcpy(hAllE.data(), dCsrEntriesPtr, allEntries * sizeof(Entry), cudaMemcpyDeviceToHost));
            std::vector<MySparseMx *> refMxs(pairCount, nullptr);
            for (unsigned p = 0; p < pairCount; ++p) {
                const auto &d = hostPairDescs[p];
                const unsigned lx = seqSpans[d.u1].len;
                const unsigned ly = seqSpans[u1Count + d.u2].len;
                const unsigned *rOff = hAllR.data() + d.rowBase;
                const unsigned nnz = rOff[lx];
                MySparseMx *mx = new MySparseMx;
                mx->AllocLX(lx);
                mx->AllocVec(nnz);
                mx->m_LX = lx;
                mx->m_LY = ly;
                mx->m_VecSize = nnz;
                std::memcpy(mx->m_Offsets, rOff, (lx + 1u) * sizeof(unsigned));
                if (nnz)
                    std::memcpy(mx->m_ValueVec, hAllE.data() + d.entryBase, nnz * sizeof(Entry));
                refMxs[p] = mx;
            }
            std::vector<float> refPost(postCells, 0.0f);
            CalcPosteriorFlat3(msa1, msa2, seqIndexes1, seqIndexes2, refMxs, refPost.data());
            for (MySparseMx *mx : refMxs)
                delete mx;
            std::vector<float> gotPost(postCells);
            pws.post.download(gotPost.data(), postCells);
            for (std::size_t idx = 0; idx < postCells; ++idx) {
                if (std::memcmp(&refPost[idx], &gotPost[idx], sizeof(float)) != 0)
                    Die("CUDA CalcPosteriorFlat3 mismatch at %zu (%ux%u): GPU=%.9g CPU=%.9g",
                        idx, cols1, cols2, gotPost[idx], refPost[idx]);
            }
        }

        float alnScore = 0.0f;
        if (!runDeviceAlnFlat(pws.post.ptr, cols1, cols2, nullptr, nullptr, alnScore, outPath)) {
            std::vector<float> hostPost(postCells);
            pws.post.download(hostPost.data(), postCells);
            std::vector<float> dp(2u * (std::size_t(cols2) + 1u));
            std::vector<char> tbHost((std::size_t(cols1) + 1u) * (std::size_t(cols2) + 1u));
            CalcAlnFlat(hostPost.data(), cols1, cols2, dp.data(), tbHost.data(), outPath);
        }
        ++CudaStats().pprogJoins;
        return true;
    } catch (const std::exception &e) {
        ReportCudaFallback("AlignMSAsFlat", e.what());
        return false;
    }
}

bool CudaCalcEADistMx(const MultiSequence &sequences,
    const std::vector<unsigned> &seqIndexes1,
    const std::vector<unsigned> &seqIndexes2,
    std::vector<std::vector<float>> &distMx,
    bool multiDomNorm, unsigned medSeqLen, bool tightMultiDom)
{
    const unsigned pairCount = unsigned(seqIndexes1.size());
    if (pairCount < 8 || !CudaDeviceEligible())
        return false;

    const unsigned seqCount = sequences.GetSeqCount();
    std::vector<ResidueSpan> seqs;
    seqs.reserve(seqCount);
    for (unsigned i = 0; i < seqCount; ++i) {
        const ResidueSpan sp = globalSeqSpan(sequences.GetSequence(i)->m_Label);
        if (!sp.data || sp.len == 0)
            return false;
        seqs.push_back(sp);
    }

    std::vector<IdPair> pairs(pairCount);
    std::uint64_t totalCells = 0;
    for (unsigned p = 0; p < pairCount; ++p) {
        pairs[p] = {seqIndexes1[p], seqIndexes2[p]};
        totalCells += std::uint64_t(seqs[seqIndexes1[p]].len + 1u) * (seqs[seqIndexes2[p]].len + 1u);
    }
    if (!CudaForceGpuKernels()) {
        const unsigned effThreads = std::min(32u, std::max(1u, GetRequestedThreadCount()));
        if (totalCells < 4096ULL * effThreads)
            return false;
    }

    ProgressStep(0, pairCount, "%u consensus seqs, mean EE %.2g", seqCount, 1.0);
    std::vector<byte> done;
    std::vector<float> scores(pairCount, 0.0f);
    runPairHmmBatch(seqs, pairs, done, false, false, false, nullptr,
        [&](unsigned idx, const Job &j, const Result &r, const unsigned *, const Entry *, const char *) {
            scores[idx] = r.score / std::min(j.nx, j.ny);
        });
    if (done.size() != pairCount)
        return false;

    float sumEA = 0.0f;
    unsigned completed = 0;
    std::vector<unsigned> misses;
    for (unsigned p = 0; p < pairCount; ++p) {
        if (done[p]) {
            const unsigned i = seqIndexes1[p], j = seqIndexes2[p];
            float ea = scores[p];
            if (multiDomNorm)
                ea = RescaleMultiDomEA(ea, seqs[i].len, seqs[j].len, medSeqLen, tightMultiDom);
            distMx[i][j] = distMx[j][i] = ea;
            sumEA += ea;
            ++completed;
        } else {
            misses.push_back(p);
        }
    }

    if (!misses.empty()) {
        const unsigned threads = std::max(1u, GetRequestedThreadCount());
        std::vector<float> missScores(misses.size(), 0.0f);
#pragma omp parallel for num_threads(threads) if(misses.size() > 1) schedule(dynamic)
        for (int m = 0; m < int(misses.size()); ++m) {
            const unsigned p = misses[m];
            std::string dummyPath;
            missScores[m] = AlignPairFlat(
                sequences.GetSequence(seqIndexes1[p])->m_Label,
                sequences.GetSequence(seqIndexes2[p])->m_Label,
                dummyPath);
        }
        for (std::size_t m = 0; m < misses.size(); ++m) {
            const unsigned p = misses[m];
            const unsigned i = seqIndexes1[p], j = seqIndexes2[p];
            float ea = missScores[m];
            if (multiDomNorm)
                ea = RescaleMultiDomEA(ea, seqs[i].len, seqs[j].len, medSeqLen, tightMultiDom);
            distMx[i][j] = distMx[j][i] = ea;
            sumEA += ea;
            ++completed;
        }
    }

    const double meanEA = pairCount ? (sumEA / pairCount) : 0.0;
    ProgressStep(pairCount - 1u, pairCount, "%u consensus seqs, mean EE %.2g", seqCount, 1.0 - meanEA);
    ++CudaStats().eaDistBatches;
    return true;
}

void CudaAlignMSAsByPathFast(const MultiSequence &msa1, const MultiSequence &msa2,
    const std::string &path, MultiSequence &msa12)
{
    const unsigned lx = msa1.GetColCount();
    const unsigned ly = msa2.GetColCount();
    const unsigned l12 = unsigned(path.size());
    std::vector<unsigned> map1, map2;
    map1.reserve(lx);
    map2.reserve(ly);
    for (unsigned c = 0; c < l12; ++c) {
        const char ch = path[c];
        switch (ch) {
        case 'B':
        case 'M':
            map1.push_back(c);
            map2.push_back(c);
            break;
        case 'X':
            map1.push_back(c);
            break;
        case 'Y':
            map2.push_back(c);
            break;
        default:
            asserta(false);
        }
    }
    asserta(map1.size() == lx && map2.size() == ly);

    const unsigned n1 = msa1.GetSeqCount();
    const unsigned n2 = msa2.GetSeqCount();
    const unsigned total = n1 + n2;
    std::vector<Sequence *> outSeqs(total);
    for (unsigned i = 0; i < total; ++i) {
        Sequence *s = Sequence::NewSequence();
        outSeqs[i] = s;
        msa12.AddSequence(s, true);
    }

    const unsigned threads = std::max(1u, GetRequestedThreadCount());
#pragma omp parallel for num_threads(threads) schedule(static) if(total >= 64 && threads > 1)
    for (int idx = 0; idx < int(total); ++idx) {
        Sequence *dst = outSeqs[idx];
        dst->m_CharVec.assign(l12, '-');
        char *out = dst->m_CharVec.data();
        if (unsigned(idx) < n1) {
            const Sequence *src = msa1.GetSequence(idx);
            dst->m_Label = src->m_Label;
            const char *in = src->GetCharPtr();
            for (unsigned k = 0; k < lx; ++k)
                out[map1[k]] = in[k];
        } else {
            const Sequence *src = msa2.GetSequence(unsigned(idx) - n1);
            dst->m_Label = src->m_Label;
            const char *in = src->GetCharPtr();
            for (unsigned k = 0; k < ly; ++k)
                out[map2[k]] = in[k];
        }
    }
}

void CudaVerifyJoinInvariants(const char *file, unsigned line,
    const MultiSequence &msa1, const MultiSequence &msa2, const MultiSequence &msa12)
{
    const MultiSequence &globalMS = GetGlobalInputMS();
    const unsigned gn = GetGlobalMSSeqCount();
    const unsigned n1 = msa1.GetSeqCount();
    const unsigned n2 = msa2.GetSeqCount();
    const unsigned n12 = msa12.GetSeqCount();
    if (n1 + n2 != n12) {
        _AssertSameSeqsJoin(file, line, msa1, msa2, msa12);
        return;
    }

    std::unordered_map<std::string, unsigned> labelToIdx12;
    labelToIdx12.reserve(n12 * 2u);
    std::vector<std::uint8_t> gsi12(gn, 0u);
    for (unsigned i = 0; i < n12; ++i) {
        const Sequence *s = msa12.GetSequence(i);
        labelToIdx12.emplace(s->m_Label, i);
        const unsigned gsi = GetGSIByLabel(s->m_Label);
        if (gsi >= gn || gsi12[gsi] != 0u || s->m_Label != globalMS.GetLabel(gsi)) {
            _AssertSameLabels(file, line, msa12);
            _AssertSameSeqsJoin(file, line, msa1, msa2, msa12);
            return;
        }
        gsi12[gsi] = 1u;
    }

    std::vector<std::uint8_t> gsiComb(gn, 0u);
    std::vector<unsigned> matchIdx(n1 + n2, UINT_MAX);
    for (unsigned i = 0; i < n1 + n2; ++i) {
        const Sequence *s = (i < n1) ? msa1.GetSequence(i) : msa2.GetSequence(i - n1);
        const unsigned gsi = GetGSIByLabel(s->m_Label);
        if (gsi >= gn || gsiComb[gsi] != 0u || !gsi12[gsi] || s->m_Label != globalMS.GetLabel(gsi)) {
            _AssertSameSeqsJoin(file, line, msa1, msa2, msa12);
            return;
        }
        gsiComb[gsi] = 1u;
        const auto it = labelToIdx12.find(s->m_Label);
        if (it == labelToIdx12.end()) {
            _AssertSeqsEq(file, line, i < n1 ? msa1 : msa2, msa12);
            return;
        }
        matchIdx[i] = it->second;
    }

    const unsigned threads = std::max(1u, GetRequestedThreadCount());
    int failed = 0;
#pragma omp parallel for num_threads(threads) schedule(static) if(n12 >= 64 && threads > 1)
    for (int i = 0; i < int(n1 + n2); ++i) {
        const Sequence *sA = (unsigned(i) < n1) ? msa1.GetSequence(i) : msa2.GetSequence(unsigned(i) - n1);
        const Sequence *sB = msa12.GetSequence(matchIdx[i]);
        const char *a = sA->GetCharPtr();
        const unsigned la = sA->GetLength();
        const char *b = sB->GetCharPtr();
        const unsigned lb = sB->GetLength();
        unsigned pa = 0, pb = 0;
        bool ok = true;
        for (;;) {
            while (pa < la && a[pa] == '-') ++pa;
            while (pb < lb && b[pb] == '-') ++pb;
            if (pa == la || pb == lb) {
                if (pa != la || pb != lb)
                    ok = false;
                break;
            }
            if (a[pa] != b[pb]) {
                ok = false;
                break;
            }
            ++pa;
            ++pb;
        }
        if (!ok) {
#pragma omp atomic write
            failed = 1;
        }
    }

    if (failed) {
        _AssertSeqsEq(file, line, msa1, msa12);
        _AssertSeqsEq(file, line, msa2, msa12);
    }
}

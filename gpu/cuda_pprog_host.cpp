#include "cuda_hmm_shared.h"
#include "cuda_pprog.h"
#include "pprog.h"
#include <unordered_map>

namespace gpu_pairs {
unsigned packProfileRow(const char *chars, unsigned cols, unsigned *masks)
{
    const __m256i gap = _mm256_set1_epi8('-');
    unsigned c = 0, residues = 0;
    for (; cols - c >= 32; c += 32) {
        const __m256i letters = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(chars + c));
        const unsigned present = ~unsigned(_mm256_movemask_epi8(_mm256_cmpeq_epi8(letters,gap)));
        masks[c / 32] = present;
        residues += __builtin_popcount(present);
    }
    if (c < cols) {
        unsigned present = 0;
        for (unsigned i = 0; i < cols - c; ++i)
            present |= unsigned(chars[c+i] != '-') << i;
        masks[c / 32] = present;
        residues += __builtin_popcount(present);
    }
    return residues;
}
}

namespace {
using namespace gpu_pairs;

struct PProgWorkspace {
    StreamBuffer<float> post, bottomEdge, rightEdge, corners;
    StreamBuffer<std::int16_t> col1ToPos1;
    StreamBuffer<unsigned> masks;
    CappedPinnedBuffer<unsigned> hostMasks;
    StreamBuffer<std::uint32_t> pos2ToCol2;
    StreamBuffer<PProgPairDesc> pairDescs;
    StreamBuffer<std::uint64_t> tb;
    StreamBuffer<char> dOutPack, oldPath;
    CappedPinnedBuffer<char> hOutPack;

    void clear()
    {
        post.clear();
        bottomEdge.clear();
        rightEdge.clear();
        corners.clear();
        col1ToPos1.clear();
        masks.clear();
        hostMasks.clear();
        pos2ToCol2.clear();
        pairDescs.clear();
        tb.clear();
        dOutPack.clear();
        hOutPack.clear();
        oldPath.clear();
    }
};

PProgWorkspace &pprogWorkspace()
{
    if (CudaResidentWorker()) {
        static thread_local PProgWorkspace local;
        return local;
    }
    static PProgWorkspace pws;
    return pws;
}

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
    pws.rightEdge.reserve(lx >= 96 && ly >= 96 ? std::size_t(tileCols) * lx : std::size_t(tileRows) * 32u);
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

    const unsigned oldLen = oldPath ? unsigned(oldPath->size()) : 0;
    if (oldPath) {
        pws.oldPath.reserve(std::max(1u,oldLen));
        pws.oldPath.upload(oldPath->data(),oldLen);
    }
    launchWavefrontAlnFlat(d_post,lx,ly,pws.bottomEdge.ptr,pws.rightEdge.ptr,pws.corners.ptr,
        pws.tb.ptr,dRevPath,dPathLen,dScore,oldPath ? pws.oldPath.ptr : nullptr,oldLen,dCross);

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
        CudaStats().bytesToHost += cells * sizeof(float);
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

bool CudaAlignMSAsFlat(PProg &pp, const std::string &progress,
    const MultiSequence &msa1, const MultiSequence &msa2,
    const std::vector<unsigned> &seqIndexes1, const std::vector<unsigned> &seqIndexes2,
    std::string &outPath, float &avgEA)
{
    const unsigned pairCount = unsigned(seqIndexes1.size());
    if (!CudaDeviceEligible() || !pairCount) return false;
    const unsigned cols1 = msa1.GetColCount(), cols2 = msa2.GetColCount();
    const std::size_t postCells = std::size_t(cols1)*cols2;
    if (!postCells || (cols1+7ULL)/8 > 65535) return false;
    if (!CudaForceGpuKernels() && (pairCount < 8 || postCells < 65536)) return false;
    try {
        size_t maxPostCells = 32u << 20;
        if (postCells > maxPostCells) {
            size_t freeBytes, totalBytes;
            checkCuda(CudaMemoryInfo(freeBytes, totalBytes));
            maxPostCells = ClampCudaSize(freeBytes / (6 * sizeof(float)), maxPostCells, 256u << 20);
            if (postCells > maxPostCells) return false;
        }
        auto &pws = pprogWorkspace();
        std::vector<int> map1(msa1.GetSeqCount(), -1), map2(msa2.GetSeqCount(), -1);
        std::vector<unsigned> u1ToS1, u2ToS2;
        std::vector<ResidueSpan> seqs;
        auto addRows = [&](const MultiSequence &msa, const std::vector<unsigned> &indexes,
            std::vector<int> &map, std::vector<unsigned> &used) {
            for (unsigned row : indexes) {
                if (map[row] >= 0) continue;
                map[row] = int(used.size());
                used.push_back(row);
                seqs.push_back(globalSeqSpan(msa.GetLabelStr(row)));
            }
        };
        addRows(msa1, seqIndexes1, map1, u1ToS1);
        addRows(msa2, seqIndexes2, map2, u2ToS2);
        std::vector<IdPair> pairs(pairCount);
        std::vector<PProgPairDesc> hostPairDescs(pairCount);
        unsigned maxLen2 = 0;
        for (unsigned p = 0; p < pairCount; ++p) {
            const unsigned x = unsigned(map1[seqIndexes1[p]]), y = unsigned(map2[seqIndexes2[p]]);
            pairs[p] = {x, unsigned(u1ToS1.size()) + y};
            const unsigned lx = seqs[x].len, ly = seqs[pairs[p].b].len;
            maxLen2 = std::max(maxLen2, ly);
            const bool prune = pp.m_LargeScale && pp.m_DomainPolicy.IsActive() &&
                pp.m_DomainPolicy.IsCrossDomainPair(lx, ly);
            hostPairDescs[p] = {x, y, nullptr, nullptr, prune ? 0.08f : 0.f};
        }
        std::vector<float> scores(pairCount);
        std::vector<byte> done;
        std::vector<std::unique_ptr<SavedCsr>> chunks;
        runPairHmmBatch(seqs, pairs, done, PairHmmMode::Profile, false, true, nullptr,
            [&](unsigned p, const Job &job, const Result &r, const unsigned *, const Entry *, const char *) {
                scores[p] = r.score / std::min(job.nx, job.ny);
            }, 8, NoopBatchStart{}, false, &chunks);
        if (chunks.empty() || done.size() != pairCount || std::find(done.begin(), done.end(), 0) != done.end())
            return false;
        float sum = 0;
        for (float score : scores) sum += score;
        avgEA = sum / pairCount;
        for (const auto &chunk : chunks)
            for (const auto &src : chunk->sources) {
                hostPairDescs[src.pair].rows = chunk->rows.ptr + src.rows;
                hostPairDescs[src.pair].entries = chunk->entries.ptr + src.entries;
            }
        const unsigned u1Count = unsigned(u1ToS1.size()), u2Count = unsigned(u2ToS2.size());
        const unsigned words1 = (cols1+31)/32, words2 = (cols2+31)/32;
        const size_t leftWords = size_t(u1Count)*words1;
        const size_t words = leftWords+size_t(u2Count)*words2;
        pws.hostMasks.reserve(words);
        for (unsigned i = 0; i < u1Count; ++i) {
            const char *chars = msa1.GetSequence(u1ToS1[i])->GetCharPtr();
            const unsigned length = packProfileRow(chars, cols1, pws.hostMasks.ptr + size_t(i)*words1);
            asserta(length == seqs[i].len);
        }
        for (unsigned i = 0; i < u2Count; ++i) {
            const char *chars = msa2.GetSequence(u2ToS2[i])->GetCharPtr();
            const unsigned length = packProfileRow(chars, cols2, pws.hostMasks.ptr + leftWords + size_t(i)*words2);
            asserta(length == seqs[u1Count+i].len);
        }
        pws.masks.upload(pws.hostMasks.ptr,words);
        pws.col1ToPos1.reserve(size_t(cols1)*u1Count);
        pws.pos2ToCol2.reserve(size_t(maxLen2)*u2Count);
        launchProfileMaps(pws.masks.ptr,u1Count,u2Count,cols1,cols2,maxLen2,pws.col1ToPos1.ptr,pws.pos2ToCol2.ptr);
        pws.pairDescs.upload(hostPairDescs.data(), hostPairDescs.size());
        pws.post.reserve(postCells, maxPostCells);

        launchAccumPosteriorFlat3(
            cols1, cols2, u1Count, maxLen2, pairCount,
            pws.col1ToPos1.ptr, pws.pos2ToCol2.ptr, pws.pairDescs.ptr,
            pws.post.ptr);

        if (getenv("MUSCLE_CUDA_VERIFY")) {
            std::vector<float> ref(postCells), got(postCells);
            std::vector<MySparseMx *> posts;
            const float refEA = pp.GetPostPairsAlignedFlat(progress, msa1, msa2, seqIndexes1, seqIndexes2, posts);
            if (std::memcmp(&refEA, &avgEA, sizeof(float))) Die("CUDA sampled profile EA mismatch");
            CalcPosteriorFlat3(msa1, msa2, seqIndexes1, seqIndexes2, posts, ref.data());
            for (MySparseMx *mx : posts) delete mx;
            pws.post.download(got.data(), postCells);
            if (std::memcmp(got.data(), ref.data(), postCells*sizeof(float)))
                Die("CUDA sampled profile posterior mismatch (%ux%u)", cols1, cols2);
        }
        float score = 0;
        if (!runDeviceAlnFlat(pws.post.ptr, cols1, cols2, nullptr, nullptr, score, outPath)) return false;
        // Reuse the last chunk's allocations for the next join.
        chunks.back()->rows.swap(pairHmmWorkspace().rows);
        chunks.back()->entries.swap(pairHmmWorkspace().entries);
        ++CudaStats().pprogJoins;
        return true;
    } catch (const std::exception &e) {
        ReportCudaFallback("sampled profile alignment", e.what());
        return false;
    }
}

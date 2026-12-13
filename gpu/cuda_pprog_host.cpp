#include "cuda_hmm_shared.h"
#include "cuda_pprog.h"
#include "pprog.h"
#include <unordered_map>

namespace gpu_pairs {
static inline unsigned profileWord(const char *chars)
{
    const __m256i letters = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(chars));
    return ~unsigned(_mm256_movemask_epi8(_mm256_cmpeq_epi8(letters,_mm256_set1_epi8('-'))));
}

// A sparse traceback only needs the set bits in ascending column order.
void profileColumns(const char *chars, unsigned cols, std::vector<unsigned> &columns)
{
    columns.clear();
    unsigned c = 0;
    for (; cols-c >= 32; c += 32)
        for (unsigned mask = profileWord(chars+c); mask; mask &= mask-1)
            columns.push_back(c+__builtin_ctz(mask));
    for (; c < cols; ++c)
        if (chars[c] != '-') columns.push_back(c);
}

unsigned packProfileRow(const char *chars, unsigned cols, unsigned *masks)
{
    unsigned c = 0, residues = 0;
    for (; cols - c >= 32; c += 32) {
        const unsigned present = profileWord(chars+c);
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
    StreamBuffer<ProfileJoin> joins;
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
        joins.clear();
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

// A ready set contains disjoint subtrees. Preserve the sampled order inside
// each subtree even though the HMM scheduler groups pairs by sequence length.
void alignBatch(PProg &pp, const std::vector<CudaProfileTask *> &tasks, bool splitUnsupported)
{
    std::vector<ProfileJoin> jobs;
    std::vector<IdPair> pairs;
    std::vector<ResidueSpan> seqs;
    std::vector<PProgPairDesc> descs;
    std::vector<std::int16_t> left;
    std::vector<unsigned> right;
    const bool soften = UseSmallProteinModel();
    unsigned cells = 0, pathBytes = 0, tiles = 0, maxRows = 0;
    for (const CudaProfileTask *t : tasks) {
        const unsigned lx = t->left->GetColCount(), ly = t->right->GetColCount();
        const unsigned n = unsigned(t->first->size());
        jobs.push_back({lx, ly, unsigned(pairs.size()), n, cells, tiles, pathBytes});
        cells += lx*ly;
        pathBytes += lx+ly;
        tiles += ((lx+31)/32)*((ly+31)/32);
        maxRows = std::max(maxRows,lx);
        struct Row { unsigned seq, offset; };
        std::vector<Row> a(t->left->GetSeqCount(), {UINT_MAX,0});
        std::vector<Row> b(t->right->GetSeqCount(), {UINT_MAX,0});
        auto map = [&](const MultiSequence &msa, unsigned i, bool lhs, Row &row) {
            if (row.seq != UINT_MAX) return;
            row = {unsigned(seqs.size()), unsigned(lhs ? left.size() : right.size())};
            seqs.push_back(globalSeqSpan(msa.GetLabelStr(i)));
            const Sequence &s = *msa.GetSequence(i);
            unsigned pos = 0;
            for (unsigned c = 0; c < s.GetLength(); ++c) {
                const bool present = s.GetChar(c) != '-';
                if (lhs) left.push_back(present ? std::int16_t(pos) : -1);
                else if (present) right.push_back(c);
                pos += present;
            }
            asserta(pos == seqs.back().len);
        };
        for (unsigned p = 0; p < n; ++p) {
            const unsigned i = (*t->first)[p], j = (*t->second)[p];
            map(*t->left, i, true, a[i]);
            map(*t->right, j, false, b[j]);
            pairs.push_back({a[i].seq,b[j].seq});
            const bool prune = pp.m_LargeScale && pp.m_DomainPolicy.IsActive() &&
                pp.m_DomainPolicy.IsCrossDomainPair(seqs[a[i].seq].len,seqs[b[j].seq].len);
            descs.push_back({a[i].offset,b[j].offset,nullptr,nullptr,prune ? 0.08f : 0.f,soften});
        }
    }
    std::vector<byte> done;
    std::vector<std::unique_ptr<SavedCsr>> chunks;
    runPairHmmBatch(seqs,pairs,done,PairHmmMode::Profile,false,true,nullptr,
        [](unsigned,const Job &,const Result &,const unsigned *,const Entry *,const char *) {},
        8,NoopBatchStart{},false,&chunks);
    if (chunks.empty() || done.size() != pairs.size() || std::find(done.begin(),done.end(),0) != done.end())
        return;
    for (const auto &chunk : chunks)
        for (const auto &s : chunk->sources) {
            descs[s.pair].rows = chunk->rows.ptr+s.rows;
            descs[s.pair].entries = chunk->entries.ptr+s.entries;
        }
    auto &ws = pprogWorkspace();
    ws.joins.upload(jobs.data(),jobs.size());
    ws.pairDescs.upload(descs.data(),descs.size());
    ws.col1ToPos1.upload(left.data(),left.size());
    ws.pos2ToCol2.upload(right.data(),right.size());
    ws.post.reserve(cells);
    checkCuda(cudaMemsetAsync(ws.post.ptr,0,size_t(cells)*sizeof(float)));
    ws.bottomEdge.reserve(pathBytes);
    ws.rightEdge.reserve(pathBytes);
    ws.corners.reserve(tiles);
    ws.tb.reserve(size_t(tiles)*32);
    const size_t bytes = 8*jobs.size()+pathBytes;
    ws.dOutPack.reserve(bytes);
    ws.hOutPack.reserve(bytes);
    launchProfileBatch(ws.joins.ptr,unsigned(jobs.size()),maxRows,ws.col1ToPos1.ptr,
        ws.pos2ToCol2.ptr,ws.pairDescs.ptr,ws.post.ptr,ws.bottomEdge.ptr,ws.rightEdge.ptr,
        ws.corners.ptr,ws.tb.ptr,ws.dOutPack.ptr,splitUnsupported);
    ws.dOutPack.download(ws.hOutPack.ptr,bytes);
    for (unsigned i = 0; i < jobs.size(); ++i) {
        unsigned n;
        std::memcpy(&n,ws.hOutPack.ptr+4*i,4);
        const char *rev = ws.hOutPack.ptr+8*jobs.size()+jobs[i].path;
        auto &path = tasks[i]->path;
        path.reserve(jobs[i].lx+jobs[i].ly);
        while (n) {
            const char step = rev[--n];
            if (step == 'U') path += "XY";
            else path += step;
        }
    }
    chunks.back()->rows.swap(pairHmmWorkspace().rows);
    chunks.back()->entries.swap(pairHmmWorkspace().entries);
    ++CudaStats().profileBatches;
    CudaStats().batchedProfileJoins += jobs.size();
    CudaStats().pprogJoins += jobs.size();
}

bool runDeviceAlnFlat(const float *d_post, unsigned lx, unsigned ly,
    const std::string *oldPath, double *outGain, float &outScore, std::string &outPath, bool splitUnsupported = false)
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

    if (splitUnsupported) markUnsupported(d_post,lx,ly,dRevPath,dPathLen);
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
        if (splitUnsupported) {
            unsigned x = 0, y = 0;
            for (char &step : refPath) {
                if (step == 'B' && !hPost[size_t(x)*ly+y]) step = 'U';
                x += step != 'Y';
                y += step != 'X';
            }
        }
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
    if (splitUnsupported) {
        std::string split;
        split.reserve(lx+ly);
        for (char step : outPath) {
            if (step == 'U') split += "XY";
            else split += step;
        }
        outPath.swap(split);
    }
    return true;
}

} // namespace

void CudaAlignProfileBatch(PProg &pp, std::vector<CudaProfileTask> &batch, bool splitUnsupported)
{
    const auto &profile = GetCudaDeviceProfile();
    const size_t maxCells = profile.workerScratchBytes() / 16;
    const size_t maxPairs = std::min<size_t>(profile.pairBatchSize(), 32768);
    std::vector<CudaProfileTask *> tasks;
    size_t cells = 0, pairs = 0, maps = 0;
    auto flush = [&] {
        if (tasks.size() > 1) alignBatch(pp,tasks,splitUnsupported);
        tasks.clear();
        cells = pairs = maps = 0;
    };
    try {
        for (auto &task : batch) {
            const size_t x = task.left->GetColCount(), y = task.right->GetColCount();
            const size_t count = task.first->size();
            if (!x || !y || !count || x > 2048 || y > 2048 || x*y > (1u<<20) || count > maxPairs)
                continue;
            const size_t words = x*std::min<size_t>(count,task.left->GetSeqCount()) +
                y*std::min<size_t>(count,task.right->GetSeqCount());
            if (words > maxCells) continue;
            if (cells+x*y > maxCells || pairs+count > maxPairs || maps+words > maxCells) flush();
            tasks.push_back(&task);
            cells += x*y;
            pairs += count;
            maps += words;
        }
        flush();
    } catch (const std::exception &e) {
        ReportCudaFallback("batched profile joins", e.what());
    }
}

void ReleasePProgWorkspace()
{
    pprogWorkspace().clear();
}

// Scan the path once per child. A very wide profile usually needs just a few
// insertions, so all rows share the same list of contiguous copies.
void CudaMergeProfiles(const MultiSequence &a, const MultiSequence &b, const std::string &path,
    MultiSequence &out, std::vector<bool> *ownersA, std::vector<bool> *ownersB, bool verify)
{
    struct Run { unsigned src, dst, size; };
    const unsigned width = unsigned(path.size());
    auto plan = [&](const MultiSequence &msa, char gap) {
        std::vector<Run> runs;
        unsigned src = 0;
        for (unsigned dst = 0; dst < width; ) {
            if (path[dst] == gap) { ++dst; continue; }
            const unsigned begin = dst;
            while (dst < width && path[dst] != gap) ++dst;
            runs.push_back({src,begin,dst-begin});
            src += dst-begin;
        }
        asserta(src == msa.GetColCount());
        return runs;
    };
    const auto left = plan(a,'Y'), right = plan(b,'X');
    const unsigned na = a.GetSeqCount(), n = na+b.GetSeqCount();
    out.m_Seqs.resize(n);
    out.m_Owners.assign(n,true);
    // Only intermediate children which this join consumes can transfer rows.
    // Preserve the original data for the final independent sequence check.
    if (verify && a.GetColCount() != width) ownersA = nullptr;
    if (verify && b.GetColCount() != width) ownersB = nullptr;
    const unsigned threads = n >= 512 && !omp_in_parallel() ? GetRequestedThreadCount() : 1;
#pragma omp parallel for num_threads(threads) if(threads > 1) schedule(static)
    for (int64_t i = 0; i < n; ++i) {
        const unsigned row = i < na ? unsigned(i) : unsigned(i)-na;
        const Sequence *s = (i < na ? a : b).GetSequence(row);
        const auto *owners = i < na ? ownersA : ownersB;
        const bool take = owners && (*owners)[row];
        if (s->GetLength() == width) {
            out.m_Seqs[i] = take ? s : s->Clone();
            continue;
        }
        const auto &runs = i < na ? left : right;
        Sequence *dst = take ? const_cast<Sequence *>(s) : NewSequence();
        if (!take) {
            dst->m_Label = s->m_Label;
            dst->m_GSI = s->m_GSI;
        }
        auto &data = dst->m_CharVec;
        if (take && data.capacity() >= width) {
            // Grow backwards. An unchanged prefix is already in place.
            data.resize(width);
            unsigned end = width;
            for (auto it = runs.rbegin(); it != runs.rend(); ++it) {
                const unsigned next = it->dst+it->size;
                std::memset(data.data()+next,'-',end-next);
                if (it->src != it->dst)
                    std::memmove(data.data()+it->dst,data.data()+it->src,it->size);
                end = it->dst;
            }
            std::memset(data.data(),'-',end);
        } else {
            std::vector<char> result;
            result.reserve(size_t(width)+(verify ? 0 : width/32));
            for (const auto &run : runs) {
                result.resize(run.dst,'-');
                const char *p = s->GetCharPtr()+run.src;
                result.insert(result.end(),p,p+run.size);
            }
            result.resize(width,'-');
            result.swap(data);
        }
        out.m_Seqs[i] = dst;
    }
    // vector<bool> uses packed words; clear after all workers finish reading.
    if (ownersA) std::fill(ownersA->begin(),ownersA->end(),false);
    if (ownersB) std::fill(ownersB->begin(),ownersB->end(),false);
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
    std::string &outPath, float &avgEA, bool splitUnsupported)
{
    const unsigned pairCount = unsigned(seqIndexes1.size());
    if (!CudaDeviceEligible() || !pairCount) return false;
    const unsigned cols1 = msa1.GetColCount(), cols2 = msa2.GetColCount();
    const std::size_t postCells = std::size_t(cols1)*cols2;
    // Above 64 MiB of dense posterior, project the GPU CSR into the sparse
    // row scorer instead of launching a wavefront over mostly empty columns.
    constexpr size_t maxPostCells = 16u << 20;
    if (!postCells || postCells > maxPostCells || (cols1+7ULL)/8 > 65535) return false;
    if (!CudaForceGpuKernels() && (pairCount < 8 || postCells < 65536)) return false;
    try {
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
        const bool soften = UseSmallProteinModel();
        unsigned maxLen2 = 0;
        for (unsigned p = 0; p < pairCount; ++p) {
            const unsigned x = unsigned(map1[seqIndexes1[p]]), y = unsigned(map2[seqIndexes2[p]]);
            pairs[p] = {x, unsigned(u1ToS1.size()) + y};
            const unsigned lx = seqs[x].len, ly = seqs[pairs[p].b].len;
            maxLen2 = std::max(maxLen2, ly);
            const bool prune = pp.m_LargeScale && pp.m_DomainPolicy.IsActive() &&
                pp.m_DomainPolicy.IsCrossDomainPair(lx, ly);
            hostPairDescs[p] = {x, y, nullptr, nullptr, prune ? 0.08f : 0.f, soften};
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
        if (!runDeviceAlnFlat(pws.post.ptr, cols1, cols2, nullptr, nullptr, score, outPath, splitUnsupported)) return false;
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

// A zero posterior cannot raise the score above its up/left neighbours,
// but can still win a traceback tie. Keep the running prefix maxima at
// nonzero cells, then undo each row to recover its exact predecessor scores.
void CudaSparseProfileTrace(unsigned nx, unsigned ny, const std::vector<size_t> &offsets,
    const std::vector<CudaProfileTerm> &terms, std::string &path)
{
    struct Change { unsigned index; float old; };
    std::vector<Change> history;
    std::vector<size_t> start(nx);
    std::vector<float> tree(size_t(ny)+1), post(ny);
    std::vector<unsigned> touched;
    auto prefix = [&](unsigned j) {
        float best = 0;
        for (; j; j &= j-1) best = std::max(best,tree[j]);
        return best;
    };
    for (unsigned i = 0; i < nx; ++i) {
        start[i] = history.size();
        // Accumulate in the original sampled-pair order before any DP addition.
        touched.clear();
        for (size_t k = offsets[i]; k < offsets[i+1]; ++k) {
            const auto &t = terms[k];
            if (t.Prob && !post[t.Column]) touched.push_back(t.Column);
            post[t.Column] += t.Prob;
        }
        // All diagonals on this row read the previous row's prefix.
        for (unsigned c : touched) post[c] += prefix(c);
        for (unsigned c : touched) {
            const float score = post[c];
            post[c] = 0;
            for (size_t u = size_t(c)+1; u <= ny && tree[u] < score; u += u & -u) {
                history.push_back({unsigned(u),tree[u]});
                tree[u] = score;
            }
        }
    }
    path.clear();
    path.reserve(size_t(nx)+ny);
    float best = prefix(ny);
    unsigned j = ny;
    unsigned i = nx;
    while (i && j) {
        --i;
        while (history.size() > start[i]) {
            const auto &change = history.back();
            tree[change.index] = change.old;
            history.pop_back();
        }
        for (size_t k = offsets[i]; k < offsets[i+1]; ++k)
            post[terms[k].Column] += terms[k].Prob;
        // Best3 prefers B, then X, then Y. A horizontal step leaves best unchanged.
        while (j && prefix(j-1) + post[j-1] != best && prefix(j) != best) {
            --j;
            path.push_back('Y');
        }
        const float diag = j ? prefix(j-1) : 0;
        if (j && diag + post[j-1] == best) {
            best = diag;
            --j;
            path.push_back('B');
        } else
            path.push_back('X');
        for (size_t k = offsets[i]; k < offsets[i+1]; ++k) post[terms[k].Column] = 0;
    }
    path.append(i, 'X');
    path.append(j, 'Y');
    std::reverse(path.begin(),path.end());
    ++CudaStats().sparseProfileJoins;
}

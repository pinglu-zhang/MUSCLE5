#include "cuda_hmm_shared.h"
#include "large_consistency.h"
#include "cuda_pprog.h"
#include "sparseposttranspose.h"
#include <unordered_map>

using namespace gpu_pairs;

namespace {

Model loadHostPairHmmModel()
{
#include "hmmscores.h"
    Model p{tSM, tSI, tSJ, tMM, tMI, tMJ, tIM, tII, tJM, tJJ, MIN_SPARSE_SCORE, {}, {}};
    std::memcpy(p.ins, InsScore, sizeof(p.ins));
    std::memcpy(p.match, MatchScore, sizeof(p.match));
    return p;
}

const SeqTableCache *ensureSeqTableCache(PairHmmWorkspace &ws, const std::vector<const Sequence *> &input)
{
    if (input.size() < 64)
        return nullptr;
    auto &sc = ws.seqCache;
    try {
        WaitCudaContextWarmup();
        ws.initExp();
        const Model &p = syncPairHmmModel(ws);
        if (sc.dataPtr == input.data() && sc.count == input.size() &&
            sc.firstSeq == input.front() && sc.lastSeq == input.back() &&
            sc.seq.ptr && sc.edges.ptr)
            return &sc;
        std::size_t total = 0;
        std::vector<int> offs(input.size());
        for (std::size_t i = 0; i < input.size(); ++i) {
            const unsigned len = input[i]->GetLength();
            if (!len || total + len > std::size_t(INT_MAX))
                return nullptr;
            offs[i] = int(total);
            total += len;
        }
        std::vector<byte> lettersHost(total);
        std::vector<Edge> edgesHost(total);
        const int nSeq = int(input.size());
        const int nThreads = int(std::max(1u, GetRequestedThreadCount()));
#pragma omp parallel for num_threads(nThreads) schedule(static) if(nSeq >= 64 && nThreads > 1 && !omp_in_parallel())
        for (int i = 0; i < nSeq; ++i) {
            const byte *ptr = input[i]->GetBytePtr();
            const unsigned len = input[i]->GetLength();
            std::memcpy(lettersHost.data() + offs[i], ptr, len);
            makePairHmmEdges({ptr, len}, p, edgesHost.data() + offs[i]);
        }
        sc.seq.upload(lettersHost.data(), total);
        sc.edges.upload(edgesHost.data(), total);
        sc.dataPtr = input.data();
        sc.count = input.size();
        sc.firstSeq = input.front();
        sc.lastSeq = input.back();
        sc.offsets.swap(offs);
        sc.totalLetters = total;
        return &sc;
    } catch (const std::exception &) {
        sc.clear();
        return nullptr;
    }
}

bool shouldKeepConsistencyInVram(const MPCFlat &m, std::uint64_t nnz)
{
    if (m.GetSeqCount() <= 192)
        return false;
    if (CudaForceGpuKernels())
        return true;
    if (m.m_RefineIterCount == 0)
        return false;

    // Four million probabilities alone occupy 16 MiB. A smaller sparse bank
    // offers little work per launch; repeated refinement amortizes its transpose.
    constexpr std::uint64_t kMinResidentNnzPerLaunch = 4ULL * 1024 * 1024;
    constexpr std::uint64_t kMinResidentTotalWork = 250000000ULL; // sparse entry-iterations
    // consistencyEdgeLimit bounds both the estimated and measured nnz to 32 bits.
    const std::uint64_t buildPostWork = nnz * m.m_RefineIterCount;
    return nnz >= kMinResidentNnzPerLaunch && buildPostWork >= kMinResidentTotalWork;
}

std::size_t consistencyTileCells(std::size_t residues, unsigned longest, bool indexed)
{
    const std::size_t usual = 128u * 1024 * 1024;
    return indexed ? std::max(usual, residues * longest) : usual;
}

std::size_t consistencyEdgeLimit(MPCFlat &m)
{
    const unsigned n = m.GetSeqCount();
    if (m.m_ConsistencyIterCount != 2 || n < 48)
        return 0;
    if (n <= 192) {
        for (unsigned i = 0; i < n; ++i) {
            const unsigned length = m.GetSeqLength(i);
            if (!length || length > 1024)
                return 0;
        }
        return 32000000;
    }
    if (n > 1024)
        return 0;
    std::size_t residues = 0;
    unsigned longest = 0;
    for (unsigned i = 0; i < n; ++i) {
        const unsigned length = m.GetSeqLength(i);
        if (!length || length > 1024)
            return 0;
        residues += length;
        longest = std::max(longest, length);
    }
    std::size_t freeBytes = 0, totalBytes = 0;
    if (cudaMemGetInfo(&freeBytes, &totalBytes) != cudaSuccess)
        return 0;
    const std::size_t lookup = consistencyTileCells(residues, longest, true) * sizeof(float);
    const std::size_t fixed = (std::size_t(1) << 29) + lookup + (residues * n + 1) * sizeof(unsigned);
    const std::size_t budget = freeBytes - freeBytes / 4;
    const std::size_t perEdge = sizeof(Link) + 2 * sizeof(Neighbor) + 2 * sizeof(Term) + 2 * sizeof(float);
    return budget > fixed ? std::min((budget - fixed) / perEdge, std::size_t(INT_MAX / 2)) : 0;
}

void publishIteration(MPCFlat &m, const std::vector<float> &values, unsigned iter, bool blocked)
{
    std::size_t k = 0;
    for (unsigned p = 0; p < m.m_Pairs.size(); ++p) {
        auto &src = m.GetSparsePost(p);
        auto &dst = iter ? src : m.GetUpdatedSparsePost(p);
        const unsigned entries = src.m_Offsets[src.m_LX];
        if (!iter) {
            if (blocked)
                ReserveSparseRows(dst, std::max(src.m_LX, src.m_LY));
            else
                dst.AllocLX(src.m_LX);
            dst.AllocVec(entries);
            dst.m_LX = src.m_LX;
            dst.m_LY = src.m_LY;
            dst.m_X = src.m_X;
            dst.m_Y = src.m_Y;
            std::memcpy(dst.m_Offsets, src.m_Offsets, (src.m_LX + 1) * sizeof(unsigned));
            if (entries)
                std::memcpy(dst.m_ValueVec, src.m_ValueVec, entries * sizeof(Entry));
        }
        for (unsigned j = 0; j < entries; ++j)
            dst.SetProb_Offset(j, values[k++]);
    }
}

template<class Visit>
void visitRetainedCsr(const MPCFlat &m, const std::vector<unsigned> &start,
    const std::vector<unsigned> &edgeBase, Visit visit)
{
    auto &descriptors = consWorkspace().descriptors;
    std::vector<CsrPair> pairs;
    for (const auto &chunk : retainedPosteriors().chunks) {
        pairs.clear();
        for (const auto &v : chunk->sources) {
            const auto p = m.GetPair(v.pair);
            pairs.push_back({start[p.first], start[p.second], m.GetSeqLength(p.first),
                v.rows, v.entries, edgeBase[v.pair], m.GetSeqLength(p.second)});
        }
        descriptors.upload(pairs.data(), pairs.size());
        visit(descriptors.ptr, unsigned(pairs.size()), chunk->rows.ptr, chunk->entries.ptr);
    }
}

void downloadIndexedPass(MPCFlat &m, const DeviceBuffer<float> &src,
    const std::vector<unsigned> &edgeBase, std::vector<float> &tile, unsigned iter, bool verify)
{
    const unsigned pairs = unsigned(m.m_Pairs.size());
    for (unsigned first = 0; first < pairs; ) {
        unsigned end = first + 1;
        while (end < pairs && edgeBase[end + 1] - edgeBase[first] <= tile.size())
            ++end;
        const std::size_t count = edgeBase[end] - edgeBase[first];
        asserta(count <= tile.size());
        if (count) {
            checkCuda(cudaMemcpy(tile.data(), src.ptr + edgeBase[first],
                count * sizeof(float), cudaMemcpyDeviceToHost));
            CudaStats().bytesToHost += count * sizeof(float);
        }
        for (unsigned p = first; p < end; ++p) {
            const auto &active = m.GetSparsePost(p);
            const unsigned entries = edgeBase[p + 1] - edgeBase[p];
            const float *values = tile.data() + (edgeBase[p] - edgeBase[first]);
            if (verify) {
                for (unsigned j = 0; j < entries; ++j) {
                    const float expected = active.GetProb_Offset(j);
                    if (std::memcmp(&expected, values + j, sizeof(float)))
                        Die("CUDA indexed consistency: iter %u pair %u entry %u: %.9g vs CPU %.9g",
                            iter, p, j, values[j], expected);
                }
                continue;
            }
            auto &dst = m.GetUpdatedSparsePost(p);
            ReserveSparseRows(dst, std::max(active.m_LX, active.m_LY));
            dst.AllocVec(entries);
            dst.m_LX = active.m_LX;
            dst.m_LY = active.m_LY;
            dst.m_X = active.m_X;
            dst.m_Y = active.m_Y;
            std::memcpy(dst.m_Offsets, active.m_Offsets, (active.m_LX + 1) * sizeof(unsigned));
            for (unsigned j = 0; j < entries; ++j) {
                dst.SetCol_Offset(j, active.GetCol_Offset(j));
                dst.SetProb_Offset(j, values[j]);
            }
        }
        first = end;
    }
    if (!verify)
        std::swap(m.m_ptrSparsePosts, m.m_ptrUpdatedSparsePosts);
}

bool cudaBlockedConsistency(MPCFlat &m)
{
    RetainedPosteriors &retained = retainedPosteriors();
    struct Release {
        MPCFlat &model;
        RetainedPosteriors &ret;
        ~Release()
        {
            if (ret.hostSkipped && ret.model == &model)
                materializeRetainedToHost(model, ret);
            ret.clear();
        }
    } release{m, retained};

    const unsigned n = m.GetSeqCount();
    if (retained.model != &m || retained.pairs != m.m_Pairs.size())
        return false;
    CudaBridgeSchedule plan[2];
    if (!BuildCudaBridgeSchedule(m, 0, plan[0]) || !BuildCudaBridgeSchedule(m, 1, plan[1]))
        return false;
    std::vector<unsigned> start(n + 1), firstEdge(n + 1);
    for (unsigned x = 0; x < n; ++x)
        start[x + 1] = start[x] + m.GetSeqLength(x);
    const unsigned residues = start[n];
    std::size_t count = 0;
    std::vector<unsigned> edgeBase(m.m_Pairs.size() + 1);
    for (unsigned k = 0; k < m.m_Pairs.size(); ++k) {
        const auto pair = m.GetPair(k);
        const auto &mx = m.GetSparsePost(k);
        const unsigned cnt = mx.m_Offsets ? mx.m_Offsets[mx.m_LX] : mx.m_VecSize;
        edgeBase[k] = unsigned(count);
        count += cnt;
        if (count > retained.edgeLimit)
            return false;
        firstEdge[pair.first + 1] = unsigned(count);
    }
    if (!count || count != retained.nnz)
        return false;
    firstEdge[n] = edgeBase.back() = unsigned(count);
    const unsigned nnz = unsigned(count);
    const bool indexed = n > 192;
    const bool verify = getenv("MUSCLE_CUDA_VERIFY") != nullptr || getenv("MUSCLE_CUDA_VERIFY_CONS") != nullptr;
    if (verify && retained.hostSkipped)
        materializeRetainedToHost(m, retained);

    unsigned checked = 0;
    // A CPU retry can resume only after a result has been published to the model.
    unsigned publishedPasses = 0;
    try {
        unsigned longest = 0;
        for (unsigned x = 0; x < n; ++x)
            longest = std::max(longest, m.GetSeqLength(x));
        const unsigned tileRows = unsigned(consistencyTileCells(residues, longest, indexed) / residues);
        if (longest > tileRows)
            return false;
        std::vector<unsigned> owners(residues);
        for (unsigned x = 0; x < n; ++x)
            std::fill(owners.begin() + start[x], owners.begin() + start[x + 1], x);
        auto &cw = consWorkspace();
        auto &links = cw.links;
        auto &neighbors = cw.neighbors;
        auto &terms = cw.terms;
        auto &a = cw.a;
        auto &b = cw.b;
        auto &ds = cw.ds;
        auto &owner = cw.owner;
        auto &weight = cw.weight;
        auto &mate = cw.mate;
        auto &active = cw.active;
        auto &bounds = cw.bounds;
        auto &blocked = cw.blocked;
        auto &dense = pairHmmWorkspace().matrix;
        dense.reserve(std::size_t(std::min(tileRows, residues)) * residues);
        a.reserve(nnz);
        links.reserve(nnz);
        neighbors.reserve(2 * nnz);
        ds.reserve(residues + 1);
        owner.upload(owners.data(), owners.size());
        Graph g{links.ptr, neighbors.ptr, nullptr, ds.ptr, owner.ptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, dense.ptr, residues, n, 0};
        auto &termStarts = cw.termStarts;
        unsigned termCapacity = 2 * nnz;
        if (indexed) {
            auto &offsets = cw.offsets;
            const std::size_t cells = std::size_t(residues) * n + 1;
            offsets.reserve(cells);
            checkCuda(cudaMemset(offsets.ptr, 0, cells * sizeof(unsigned)));
            visitRetainedCsr(m, start, edgeBase, [&](const CsrPair *d, unsigned size,
                const unsigned *rows, const Entry *entries) {
                countCsrRows(g, d, size, rows, entries, offsets.ptr);
            });
            prefixCsrRows(offsets.ptr, ds.ptr, n, residues);
            termCapacity = 0;
            for (unsigned iter = 0; iter < 2; ++iter) {
                const auto &ids = plan[iter].active;
                active.upload(ids.data(), ids.size());
                termStarts[iter].reserve(residues + 1);
                const unsigned used = activeTermStarts(offsets.ptr, termStarts[iter].ptr, n,
                    residues, active.ptr, unsigned(ids.size()));
                CudaStats().bytesToHost += sizeof(used);
                termCapacity = std::max(termCapacity, used);
            }
            visitRetainedCsr(m, start, edgeBase, [&](const CsrPair *d, unsigned size,
                const unsigned *rows, const Entry *entries) {
                scatterCsrRows(g, d, size, rows, entries, offsets.ptr, a.ptr);
            });
        } else {
            auto &keys = cw.keys;
            auto &ids = cw.ids;
            keys.reserve(2 * nnz);
            ids.reserve(2 * nnz);
            visitRetainedCsr(m, start, edgeBase, [&](const CsrPair *d, unsigned size,
                const unsigned *rows, const Entry *entries) {
                indexCsr(g, d, size, rows, entries, a.ptr, keys.ptr, ids.ptr);
                checkCuda(cudaGetLastError());
            });
            cw.sortKeysOut.reserve(2 * nnz);
            cw.sortIdsOut.reserve(2 * nnz);
            const std::size_t tempBytes = sortNeighborsTempBytes(nnz, residues);
            cw.sortScratch.reserve(std::max<std::size_t>(1, tempBytes));
            sortNeighbors(g, nnz, keys.ptr, ids.ptr, cw.sortKeysOut.ptr, cw.sortIdsOut.ptr,
                cw.sortScratch.ptr, cw.sortScratch.capacity, ds.ptr);
        }

        bool keepInVram = indexed && !verify && CudaDeviceEligible() && shouldKeepConsistencyInVram(m, nnz);
        if (keepInVram) {
            std::size_t freeB = 0, totalB = 0;
            const std::size_t needMore = std::size_t(nnz) * sizeof(float) +
                std::size_t(termCapacity) * sizeof(Term) + (512ULL << 20);
            if (cudaMemGetInfo(&freeB, &totalB) != cudaSuccess || freeB < needMore) {
                if (retained.hostSkipped)
                    materializeRetainedToHost(m, retained);
                retained.clear();
                keepInVram = false;
            }
        } else {
            if (retained.hostSkipped)
                materializeRetainedToHost(m, retained);
            retained.clear();
        }

        b.reserve(nnz);
        terms.reserve(termCapacity);
        g.terms = terms.ptr;
        std::vector<float> download(keepInVram ? 0 : (indexed ? std::min(nnz, 2u * 1024 * 1024) : nnz));
        for (unsigned iter = 0; iter < 2; ++iter) {
            const unsigned pairs = unsigned(m.m_Pairs.size());
            if (!verify)
                ProgressStep(0, pairs, "Consistency (%u/%u)", iter + 1, 2u);
            auto &ps = plan[iter];
            auto &src = iter ? b : a;
            auto &dst = iter ? a : b;
            weight.upload(ps.weight.data(), n);
            mate.upload(ps.mate.data(), n);
            active.upload(ps.active.data(), ps.active.size());
            blocked.upload(ps.blocked.data(), ps.blocked.size());
            g.weight = weight.ptr;
            g.mate = mate.ptr;
            g.active = active.ptr;
            g.blocked = blocked.ptr;
            g.activeCount = unsigned(ps.active.size());
            bounds.reserve(residues * ((g.activeCount + 23) / 24 + 1));
            g.bounds = bounds.ptr;
            groupTerms(g, src.ptr, indexed ? termStarts[iter].ptr : nullptr);
            checkCuda(cudaGetLastError());
            for (unsigned lo = 0; lo + 1 < n; ) {
                unsigned hi = lo + 1;
                while (hi + 1 < n && start[hi + 1] - start[lo] <= tileRows)
                    ++hi;
                const unsigned rows = start[hi] - start[lo], edges = firstEdge[hi] - firstEdge[lo];
                if (edges) {
                    checkCuda(cudaMemset(dense.ptr, 0, std::size_t(rows) * residues * sizeof(float)));
                    updateTile(g, src.ptr, dst.ptr, start[lo], rows, firstEdge[lo], edges);
                    checkCuda(cudaGetLastError());
                }
                lo = hi;
            }
            checkCuda(cudaDeviceSynchronize());
            if (!verify)
                ProgressStep(pairs - 1, pairs, "Consistency (%u/%u)", iter + 1, 2u);

            if (keepInVram) {
                if (iter == 0)
                    continue;
                if (CudaPopulateBuildPostFromRetained(m, retained, dst.ptr, edgeBase)) {
                    bool weightsOne = true;
                    for (float w : m.m_Weights)
                        if (w != 1.0f)
                            weightsOne = false;
                    const bool prep = (m.m_RefineIterCount >= 8 && n >= 32 && GetRequestedThreadCount() >= 2 &&
                        weightsOne && nnz >= 500000);
                    CudaNotePreparedRowPosts(&m, prep);
                    retained.hostSkipped = false;
                    retained.clear();
                    publishedPasses = iter + 1;
                    continue;
                }
                if (retained.hostSkipped)
                    materializeRetainedToHost(m, retained);
                retained.clear();
                download.resize(indexed ? std::min(nnz, 2u * 1024 * 1024) : nnz);
            }

            if (!verify && !indexed && iter == 0)
                continue;
            if (verify) {
                m.ConsIter(iter);
                ++checked;
            }
            if (indexed) {
                downloadIndexedPass(m, dst, edgeBase, download, iter, verify);
                publishedPasses = iter + 1;
                continue;
            }
            dst.download(download.data(), nnz);
            if (!verify) {
                if (iter == 1) {
                    std::size_t cur = 0;
                    for (unsigned p = 0; p < m.m_Pairs.size(); ++p) {
                        auto &act = m.GetSparsePost(p);
                        auto &sp = m.GetUpdatedSparsePost(p);
                        ReserveSparseRows(sp, std::max(act.m_LX, act.m_LY));
                        sp.AllocVec(act.m_VecSize);
                        for (unsigned j = 0; j < act.m_VecSize; ++j)
                            act.SetProb_Offset(j, download[cur++]);
                    }
                } else {
                    publishIteration(m, download, iter, true);
                }
                publishedPasses = iter + 1;
                continue;
            }
            unsigned edge = 0;
            for (unsigned k = 0; k < m.m_Pairs.size(); ++k) {
                auto &xy = m.GetSparsePost(k);
                for (unsigned j = 0; j < xy.m_Offsets[xy.m_LX]; ++j, ++edge) {
                    const float value = download[edge];
                    if (xy.GetProb_Offset(j) != value) {
                        const auto p = m.GetPair(k);
                        Die("CUDA blocked consistency: iter %u pair %u,%u route %u entry %u %.9g vs CPU %.9g",
                            iter, p.first, p.second, unsigned(ps.blocked[p.first * n + p.second]),
                            j, value, xy.GetProb_Offset(j));
                    }
                }
            }
        }
        CudaStats().blockedConsPasses += 2u;
        Log("CUDA %s consistency: %u sequences, %u entries, 2 iterations\n",
            indexed ? "indexed" : "blocked", n, nnz);
        return true;
    } catch (const std::exception &e) {
        if (checked)
            Die("CUDA consistency check interrupted: %s", e.what());
        if (retained.hostSkipped)
            materializeRetainedToHost(m, retained);
        retained.clear();
        ReportCudaFallback("blocked consistency", e.what());
        CudaStats().blockedConsPasses += publishedPasses;
        if (!publishedPasses)
            return false;
        for (unsigned iter = publishedPasses; iter < 2; ++iter)
            m.ConsIter(iter);
        return true;
    }
}

} // namespace

PairHmmWorkspace &pairHmmWorkspace()
{
    static PairHmmWorkspace ws;
    return ws;
}

ConsistencyWorkspace &consWorkspace()
{
    static ConsistencyWorkspace cw;
    return cw;
}

RetainedPosteriors &retainedPosteriors()
{
    static RetainedPosteriors ret;
    return ret;
}

void InitPairHmmExpTable()
{
    pairHmmWorkspace().initExp();
}

void ReleasePairHmmWorkspace()
{
    retainedPosteriors().clear();
    pairHmmWorkspace().releaseAll();
    consWorkspace().clear();
}

void CudaReleaseSeqCache()
{
    pairHmmWorkspace().seqCache.clear();
}

const Model &syncPairHmmModel(PairHmmWorkspace &ws)
{
    const Model cur = loadHostPairHmmModel();
    if (!ws.model.ptr || !ws.hasHostModel || std::memcmp(&ws.hostModel, &cur, sizeof(Model)) != 0) {
        ws.model.upload(&cur, 1);
        ws.hostModel = cur;
        ws.hasHostModel = true;
        ws.seqCache.clear();
    }
    return ws.hostModel;
}

bool cudaGuardedPolicy()
{
    return optset_super5 && g_Alpha == ALPHA_Amino && !optset_hmmin &&
        (!optset_perturb || opt_perturb == 0);
}

void makePairHmmEdges(const ResidueSpan &s, const Model &p, Edge *out)
{
    float fi = p.si + p.ins[s.data[0]], fj = p.sj + p.ins[s.data[0]];
    out[0].fI = fi;
    out[0].fJ = fj;
    for (unsigned i = 1; i < s.len; ++i) {
        volatile float di = p.ii + p.ins[s.data[i]], dj = p.jj + p.ins[s.data[i]];
        fi = di + fi;
        fj = dj + fj;
        out[i].fI = fi;
        out[i].fJ = fj;
    }
    Edge &last = out[s.len - 1];
    last.bM = p.sm;
    last.bI = p.si;
    last.bJ = p.sj;
    for (int i = int(s.len) - 2; i >= 0; --i) {
        const float e = p.ins[s.data[i + 1]];
        const float bi = out[i + 1].bI + e, bj = out[i + 1].bJ + e;
        out[i].bM = LOG_ADD(p.mi + bi, p.mj + bj);
        out[i].bI = p.ii + bi;
        out[i].bJ = p.jj + bj;
    }
}

void assignSparsePost(MySparseMx &out, const Job &j, const Result &r, const unsigned *offsets, const Entry *entries)
{
    static_assert(sizeof(Entry) == 8 && offsetof(Entry, col) == 4, "sparse entry layout");
    out.AllocLX(j.nx);
    out.AllocVec(r.nnz);
    out.m_LX = j.nx;
    out.m_LY = j.ny;
    out.m_VecSize = r.nnz;
    std::memcpy(out.m_Offsets, offsets, (j.nx + 1) * sizeof(unsigned));
    if (r.nnz)
        std::memcpy(out.m_ValueVec, entries, r.nnz * sizeof(Entry));
}

void materializeRetainedToHost(MPCFlat &m, RetainedPosteriors &ret)
{
    if (!ret.hostSkipped || ret.model != &m)
        return;
    auto &ws = pairHmmWorkspace();
    for (const auto &chunk : ret.chunks) {
        if (chunk->sources.empty())
            continue;
        unsigned maxRowEnd = 0, maxEntEnd = 0;
        for (const auto &s : chunk->sources) {
            const auto ends = m.GetPair(s.pair);
            const unsigned lx = m.GetSeqLength(ends.first);
            const unsigned cnt = m.GetSparsePost(s.pair).m_VecSize;
            maxRowEnd = std::max(maxRowEnd, s.rows + lx + 1u);
            maxEntEnd = std::max(maxEntEnd, s.entries + cnt);
        }
        ws.hRows.reserve(std::max<std::size_t>(1, maxRowEnd));
        ws.hEntries.reserve(std::max<std::size_t>(1, maxEntEnd));
        chunk->rows.download(ws.hRows.ptr, maxRowEnd);
        if (maxEntEnd)
            chunk->entries.download(ws.hEntries.ptr, maxEntEnd);
        for (const auto &s : chunk->sources) {
            const auto ends = m.GetPair(s.pair);
            auto &out = m.GetSparsePost(s.pair);
            const int nx = int(m.GetSeqLength(ends.first));
            const int ny = int(m.GetSeqLength(ends.second));
            Job j{0, 0, nx, ny, 0, s.rows, 0, false, 0};
            Result r{0.f, s.entries, out.m_VecSize, 0, 0, 0};
            assignSparsePost(out, j, r, ws.hRows.ptr + s.rows,
                out.m_VecSize ? ws.hEntries.ptr + s.entries : nullptr);
            out.m_X = m.GetBytePtr(ends.first);
            out.m_Y = m.GetBytePtr(ends.second);
        }
    }
    ret.hostSkipped = false;
}

void verifyPairHmmResult(const ResidueSpan &x, const ResidueSpan &y, const Result &r,
    const unsigned *offsets, const Entry *entries, const char *path, bool allowBand, bool needSparse)
{
    std::vector<float> work((std::size_t(x.len) + 1 + FWD_INSERT_FLOATS_PER_COLUMN) * (y.len + 1));
    CalcCudaReferencePost(x.data, x.len, y.data, y.len, work.data(), !path && allowBand);
    std::vector<float> dp(2 * (y.len + 1));
    if (path) {
        std::vector<char> tb((x.len + 1) * (y.len + 1));
        std::string reference;
        const float score = CalcAlnFlat(work.data(), x.len, y.len, dp.data(), tb.data(), reference);
        if (score != r.score || reference.size() != r.pathLength ||
            !std::equal(reference.rbegin(), reference.rend(), path))
            Die("CUDA verify: EA score or traceback for %ux%u", x.len, y.len);
        return;
    }
    const float score = CalcAlnScoreFlat(work.data(), x.len, y.len, dp.data());
    if (!needSparse) {
        if (score != r.score)
            Die("CUDA verify: score-only EA %.9g vs %.9g for %ux%u", r.score, score, x.len, y.len);
        return;
    }
    MySparseMx expected;
    expected.FromPost(work.data(), x.len, y.len);
    if (r.nnz != expected.m_VecSize || std::memcmp(offsets, expected.m_Offsets, (x.len + 1) * 4))
        Die("CUDA verify: sparse layout %ux%u, GPU nnz=%u CPU nnz=%u",
            x.len, y.len, r.nnz, expected.m_VecSize);
    for (unsigned k = 0; k < r.nnz; ++k) {
        if (entries[k].col != expected.GetCol_Offset(k) || entries[k].p != expected.GetProb_Offset(k))
            Die("CUDA verify: entry %u in %ux%u, GPU=(%u,%.9g) CPU=(%u,%.9g)",
                k, x.len, y.len, entries[k].col, entries[k].p,
                expected.GetCol_Offset(k), expected.GetProb_Offset(k));
    }
    if (score != r.score)
        Die("CUDA verify: EA %.9g vs %.9g for %ux%u", r.score, score, x.len, y.len);
}

void CudaMpcPosteriors(MPCFlat &m, std::vector<byte> &done, bool showStartProgress)
{
    RetainedPosteriors &retained = retainedPosteriors();
    retained.clear();
    CudaReleaseBuildPost(&m);
    if (!CudaDeviceEligible() || m.m_Pairs.size() < 16)
        return;
    std::vector<ResidueSpan> seqs;
    std::vector<IdPair> pairs;
    const unsigned n = m.GetSeqCount();
    std::uint64_t residues = 0;
    seqs.reserve(n);
    pairs.reserve(m.m_Pairs.size());
    for (unsigned i = 0; i < n; ++i) {
        seqs.push_back(globalSeqSpan(m.GetLabel(i)));
        residues += seqs.back().len;
    }
    for (auto p : m.m_Pairs)
        pairs.push_back({p.first, p.second});
    retained.edgeLimit = consistencyEdgeLimit(m);
    if (retained.edgeLimit && CudaDeviceEligible()) {
        retained.model = &m;
        // Estimate 2*(Li + Lj) entries per pair until the posterior supplies the exact count.
        const std::uint64_t expectedNnz = 2ULL * (n - 1) * residues;
        retained.skipHostDownload = shouldKeepConsistencyInVram(m, expectedNnz);
    }
    const unsigned pairCount = unsigned(pairs.size());
    runPairHmmBatch(
        seqs, pairs, done, cudaGuardedPolicy(), false, true, &retained,
        [&](unsigned index, const Job &j, const Result &r, const unsigned *rows, const Entry *entries, const char *) {
            const auto p = pairs[index];
            auto &out = m.GetSparsePost(index);
            if (rows) {
                assignSparsePost(out, j, r, rows, entries);
            } else {
                out.m_LX = j.nx;
                out.m_LY = j.ny;
                out.m_VecSize = r.nnz;
            }
            out.m_X = m.GetBytePtr(p.a);
            out.m_Y = m.GetBytePtr(p.b);
            m.m_DistMx[p.a][p.b] = m.m_DistMx[p.b][p.a] = r.score / std::min(j.nx, j.ny);
        },
        16u, nullptr, nullptr,
        [showStartProgress, pairCount]() {
            if (showStartProgress)
                ProgressStep(0, pairCount, "Calc posteriors");
        });
    if (done.size() != pairs.size() || std::find(done.begin(), done.end(), 0) != done.end()) {
        if (retained.hostSkipped)
            materializeRetainedToHost(m, retained);
        retained.clear();
    }
}

void CudaProfilePosteriors(const MultiSequence &a, const MultiSequence &b,
    const std::vector<unsigned> &rows, const std::vector<unsigned> &cols,
    std::vector<MySparseMx *> &posts, std::vector<float> &scores, std::vector<byte> &done,
    const char *progressDesc)
{
    if (!CudaDeviceEligible() || rows.size() < 16)
        return;
    std::vector<ResidueSpan> seqs;
    std::vector<IdPair> pairs;
    for (unsigned i = 0; i < a.GetSeqCount(); ++i)
        seqs.push_back(globalSeqSpan(a.GetLabelStr(i)));
    const unsigned split = unsigned(seqs.size());
    for (unsigned j = 0; j < b.GetSeqCount(); ++j)
        seqs.push_back(globalSeqSpan(b.GetLabelStr(j)));
    for (unsigned i = 0; i < rows.size(); ++i)
        pairs.push_back({rows[i], split + cols[i]});
    scores.assign(rows.size(), 0);
    const unsigned pairCount = unsigned(rows.size());
    const unsigned lo = std::min(a.GetSeqCount(), b.GetSeqCount());
    const unsigned hi = std::max(a.GetSeqCount(), b.GetSeqCount());
    runPairHmmBatch(
        seqs, pairs, done, cudaGuardedPolicy(), false, true, nullptr,
        [&](unsigned index, const Job &j, const Result &r, const unsigned *offsets, const Entry *entries, const char *) {
            std::unique_ptr<MySparseMx> out(new MySparseMx);
            assignSparsePost(*out, j, r, offsets, entries);
            scores[index] = r.score / std::min(j.nx, j.ny);
            posts[index] = out.release();
        },
        16u, nullptr, nullptr,
        [progressDesc, pairCount, lo, hi]() {
            if (progressDesc != nullptr)
                ProgressStep(0, pairCount, "%s [%u x %u, %u pairs]", progressDesc, lo, hi, pairCount);
        });
}

void CudaCentroidTrials(const std::vector<const Sequence *> &input,
    const std::vector<std::pair<unsigned, unsigned>> &ranked, std::vector<byte> &done,
    std::vector<float> &scores, std::vector<std::string> &paths)
{
    if (!CudaDeviceEligible() || ranked.size() < 8)
        return;
    if (!CudaForceGpuKernels()) {
        const unsigned effThreads = std::min(32u, std::max(1u, GetRequestedThreadCount()));
        const std::uint64_t minCells = 4096ULL * effThreads;
        std::uint64_t batchCells = 0;
        for (const auto &p : ranked) {
            batchCells += std::uint64_t(input[p.first]->GetLength() + 1u) * (input[p.second]->GetLength() + 1u);
            if (batchCells >= minCells)
                break;
        }
        if (batchCells < minCells)
            return;
    }
    auto storeFn = [&](unsigned idx, const Job &j, const Result &r, const unsigned *, const Entry *, const char *rev) {
        scores[idx] = r.score / std::min(j.nx, j.ny);
        paths[idx].assign(rev, rev + r.pathLength);
        std::reverse(paths[idx].begin(), paths[idx].end());
    };
    if (const SeqTableCache *cached = ensureSeqTableCache(pairHmmWorkspace(), input)) {
        std::vector<ResidueSpan> dummy;
        std::vector<IdPair> pairs(ranked.size());
        for (std::size_t i = 0; i < ranked.size(); ++i)
            pairs[i] = {ranked[i].first, ranked[i].second};
        scores.resize(pairs.size());
        paths.resize(pairs.size());
        runPairHmmBatch(dummy, pairs, done, false, true, false, nullptr, storeFn, 8u, cached, &input);
        return;
    }
    std::vector<ResidueSpan> seqs;
    std::vector<IdPair> pairs;
    std::unordered_map<unsigned, unsigned> index;
    auto compact = [&](unsigned id) {
        auto p = index.emplace(id, unsigned(seqs.size()));
        if (p.second)
            seqs.push_back({input[id]->GetBytePtr(), input[id]->GetLength()});
        return p.first->second;
    };
    for (const auto &p : ranked)
        pairs.push_back({compact(p.first), compact(p.second)});
    scores.resize(pairs.size());
    paths.resize(pairs.size());
    runPairHmmBatch(seqs, pairs, done, false, true, false, nullptr, storeFn, 8u);
}

void CudaScorePairs(const std::vector<const Sequence *> &input,
    const std::vector<std::pair<unsigned, unsigned>> &inPairs, std::vector<byte> &done,
    std::vector<float> &scores)
{
    if (!CudaDeviceEligible() || inPairs.size() < 8)
        return;
    if (!CudaForceGpuKernels()) {
        const unsigned effThreads = std::min(32u, std::max(1u, GetRequestedThreadCount()));
        const std::uint64_t minCells = 4096ULL * effThreads;
        std::uint64_t batchCells = 0;
        for (const auto &p : inPairs) {
            batchCells += std::uint64_t(input[p.first]->GetLength() + 1u) * (input[p.second]->GetLength() + 1u);
            if (batchCells >= minCells)
                break;
        }
        if (batchCells < minCells)
            return;
    }
    auto storeFn = [&](unsigned idx, const Job &j, const Result &r, const unsigned *, const Entry *, const char *) {
        scores[idx] = r.score / std::min(j.nx, j.ny);
    };
    if (const SeqTableCache *cached = ensureSeqTableCache(pairHmmWorkspace(), input)) {
        std::vector<ResidueSpan> dummy;
        std::vector<IdPair> pairs(inPairs.size());
        for (std::size_t i = 0; i < inPairs.size(); ++i)
            pairs[i] = {inPairs[i].first, inPairs[i].second};
        scores.assign(pairs.size(), 0.f);
        runPairHmmBatch(dummy, pairs, done, false, false, false, nullptr, storeFn, 8u, cached, &input);
        return;
    }
    std::vector<ResidueSpan> seqs;
    std::vector<IdPair> pairs;
    std::unordered_map<unsigned, unsigned> index;
    auto compact = [&](unsigned id) {
        auto p = index.emplace(id, unsigned(seqs.size()));
        if (p.second)
            seqs.push_back({input[id]->GetBytePtr(), input[id]->GetLength()});
        return p.first->second;
    };
    for (const auto &p : inPairs)
        pairs.push_back({compact(p.first), compact(p.second)});
    scores.assign(pairs.size(), 0.f);
    runPairHmmBatch(seqs, pairs, done, false, false, false, nullptr, storeFn, 8u);
}

bool CudaDirectConsistency(MPCFlat &m)
{
    RetainedPosteriors &retained = retainedPosteriors();
    if (!CudaDeviceEligible()) {
        if (retained.hostSkipped && retained.model == &m)
            materializeRetainedToHost(m, retained);
        return false;
    }
    const unsigned n = m.GetSeqCount(), iterations = m.m_ConsistencyIterCount;
    if (iterations != 2) {
        if (retained.hostSkipped && retained.model == &m)
            materializeRetainedToHost(m, retained);
        return false;
    }
    if (!PollCudaContextWarmupOk()) {
        if (retained.hostSkipped && retained.model == &m)
            materializeRetainedToHost(m, retained);
        return false;
    }
    CudaReleaseBuildPost(&m);
    if (n > 1024 && optset_align) {
        consWorkspace().clear();
        return CudaLargeConsistency(m);
    }
    if (n >= 48)
        return cudaBlockedConsistency(m);
    if (n < 12 && !HasCudaContextWarmup())
        return false;

    std::vector<unsigned> starts(n + 1);
    std::size_t count = 0;
    for (unsigned i = 0; i < n; ++i) {
        const std::size_t next = std::size_t(starts[i]) + m.GetSeqLength(i);
        if (next > 10000)
            return false;
        starts[i + 1] = unsigned(next);
    }
    for (unsigned k = 0; k < m.m_Pairs.size(); ++k)
        count += m.GetSparsePost(k).m_VecSize;
    if (!count || count > 2 * 1024 * 1024)
        return false;

    const bool verify = getenv("MUSCLE_CUDA_VERIFY") != nullptr || getenv("MUSCLE_CUDA_VERIFY_CONS") != nullptr;
    unsigned checked = 0;
    try {
        const unsigned residues = starts[n], nnz = unsigned(count);
        std::vector<Link> links(nnz);
        std::vector<float> prob(nnz);
        std::vector<unsigned> offsets(residues + 1, 0);
        unsigned e = 0;
        for (unsigned p = 0; p < m.m_Pairs.size(); ++p) {
            const auto pair = m.GetPair(p);
            const auto &xy = m.GetSparsePost(p);
            for (unsigned i = 0; i < xy.m_LX; ++i) {
                const unsigned x = starts[pair.first] + i;
                for (unsigned j = xy.m_Offsets[i]; j < xy.m_Offsets[i + 1]; ++j) {
                    const unsigned y = starts[pair.second] + xy.GetCol_Offset(j);
                    links[e] = {x, y};
                    prob[e++] = xy.GetProb_Offset(j);
                    ++offsets[x + 1];
                    ++offsets[y + 1];
                }
            }
        }
        for (unsigned i = 0; i < residues; ++i)
            offsets[i + 1] += offsets[i];
        std::vector<unsigned> cursor = offsets;
        std::vector<Neighbor> neighbors(2 * nnz);
        for (unsigned k = 0; k < nnz; ++k) {
            const Link l = links[k];
            neighbors[cursor[l.x]++] = {l.y, k};
            neighbors[cursor[l.y]++] = {l.x, k};
        }
        auto &ws = pairHmmWorkspace();
        ws.matrix.reserve(std::size_t(residues) * residues);
        checkCuda(cudaMemset(ws.matrix.ptr, 0, std::size_t(residues) * residues * sizeof(float)));
        auto &cw = consWorkspace();
        auto &dl = cw.links;
        auto &dn = cw.neighbors;
        auto &dr = cw.ds;
        auto &a = cw.a;
        auto &b = cw.b;
        dl.upload(links.data(), nnz);
        dn.upload(neighbors.data(), neighbors.size());
        dr.upload(offsets.data(), offsets.size());
        a.upload(prob.data(), nnz);
        b.reserve(nnz);
        for (unsigned iter = 0; iter < iterations; ++iter) {
            const unsigned pairs = unsigned(m.m_Pairs.size());
            if (!verify)
                ProgressStep(0, pairs, "Consistency (%u/%u)", iter + 1, iterations);
            DeviceBuffer<float> &src = iter % 2 ? b : a, &dst = iter % 2 ? a : b;
            runDirectIteration(dl.ptr, dn.ptr, dr.ptr, src.ptr, dst.ptr, ws.matrix.ptr, residues, nnz, 1.f / n);
            checkCuda(cudaGetLastError());
            if (!verify) {
                checkCuda(cudaDeviceSynchronize());
                ProgressStep(pairs - 1, pairs, "Consistency (%u/%u)", iter + 1, iterations);
            }
            if (!verify && iter == 0 && iterations == 2)
                continue;
            dst.download(prob.data(), nnz);
            if (verify) {
                m.ConsIter(iter);
                ++checked;
                unsigned k = 0;
                for (unsigned p = 0; p < m.m_Pairs.size(); ++p) {
                    const auto &xy = m.GetSparsePost(p);
                    for (unsigned j = 0; j < xy.m_Offsets[xy.m_LX]; ++j, ++k) {
                        if (xy.GetProb_Offset(j) != prob[k])
                            Die("CUDA consistency: iter %u pair %u entry %u %.9g vs CPU %.9g",
                                iter, p, j, prob[k], xy.GetProb_Offset(j));
                    }
                }
            } else if (iter == 1 && iterations == 2) {
                std::size_t cur = 0;
                for (unsigned p = 0; p < m.m_Pairs.size(); ++p) {
                    auto &act = m.GetSparsePost(p);
                    auto &sp = m.GetUpdatedSparsePost(p);
                    sp.AllocLX(act.m_LX);
                    sp.AllocVec(act.m_VecSize);
                    for (unsigned j = 0; j < act.m_VecSize; ++j)
                        act.SetProb_Offset(j, prob[cur++]);
                }
            } else {
                publishIteration(m, prob, iter, false);
            }
        }
        CudaStats().directConsPasses += iterations;
        return true;
    } catch (const std::exception &e) {
        if (checked)
            Die("CUDA consistency verification interrupted: %s", e.what());
        ReportCudaFallback("direct consistency", e.what());
        return false;
    }
}

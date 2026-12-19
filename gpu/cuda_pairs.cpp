#include "cuda_hmm_shared.h"
#include "large_consistency.h"
#include "cuda_pprog.h"
#include "sparseposttranspose.h"
#include <unordered_map>

using namespace gpu_pairs;

namespace {

std::size_t consistencyTileCells(const CudaDeviceProfile &profile, std::size_t residues, unsigned longest,
    bool indexed, unsigned sequences, size_t edges = 0)
{
    const bool exactLarge = sequences > 1024;
    const size_t sequenceRows = residues * sequences;
    // The dense panel reuses the HMM matrix included in each worker's admission.
    size_t bytes = CudaResidentWorker() ? profile.workerScratchBytes() / 4 :
        AdaptiveVramReserveBytes(profile.budgetBytes, 32, 128, exactLarge ? 1536 : 768);
    if (exactLarge) {
        // Each target warp revisits its adjacency list for every L2 slice.
        // Size the panel so a slice can cover at least two warps of bridges.
        const size_t bridges = 2 * unsigned(profile.hardware.warpSize);
        bytes = std::min(bytes, profile.l2SliceBytes() * sequences / bridges);
    } else if (indexed && sequences >= 256 && !CudaResidentWorker() && edges > sequenceRows) {
        // Two directed adjacency lists share each edge. Denser lists benefit
        // from carrying more bridge groups through each pass over the targets.
        // Admission has no edge count yet and budgets the full panel.
        const size_t groups = std::min<size_t>(3, (edges + sequenceRows - 1) / sequenceRows);
        const size_t cacheBytes = profile.l2SliceBytes() * sequences / (Bridges * groups);
        bytes = std::min(bytes, std::max<size_t>(128u << 20, cacheBytes));
    }
    const size_t cells = bytes / sizeof(float);
    return indexed ? std::max(cells, residues * longest) : cells;
}

bool deviceIterations(unsigned n, unsigned iterations)
{
    return iterations == 2 || (iterations == 3 && n <= 1024);
}

std::size_t consistencyEdgeLimit(MPCFlat &m, size_t &liveFree)
{
    const unsigned n = m.GetSeqCount();
    if (!deviceIterations(n,m.m_ConsistencyIterCount) || n < 3)
        return 0;
    std::size_t residues = 0;
    unsigned longest = 0;
    for (unsigned i = 0; i < n; ++i) {
        const unsigned length = m.GetSeqLength(i);
        if (!length || length > 16384)
            return 0;
        residues += length;
        longest = std::max(longest, length);
    }
    // The row index is scanned by CUB with a signed item count.
    if (residues > (INT_MAX - 1u) / n)
        return 0;
    if (n > 1024 && (!optset_align || optset_super5 || longest > 1024 ||
        CudaEnvFlag("MUSCLE_CUDA_FORCE_SLABS") || CudaEnvFlag("MUSCLE_CUDA_FORCE_BATCH_COLS") ||
        !std::all_of(m.m_Weights.begin(), m.m_Weights.end(), [](float w) { return w == 1.f; })))
        return 0;
    const auto &profile = GetCudaDeviceProfile();
    const bool indexed = n >= 48 && longest <= 1024;
    const size_t cells = consistencyTileCells(profile, residues, longest, indexed, n);
    const size_t pitch = indexed && n >= 256 && n <= 1024 ? (residues + 31) & ~size_t(31) : residues;
    const size_t lookup = std::min(cells / residues, residues) * pitch * sizeof(float);
    const std::size_t fixed = AdaptiveVramReserveBytes(profile.budgetBytes, 64, 128, 512) + lookup +
        (indexed ? (residues * n + 1) * sizeof(unsigned) : 0);
    const std::size_t perEdge = sizeof(Link) + 2 * sizeof(Neighbor) + 2 * sizeof(Term) + 2 * sizeof(float);
    const size_t limit = n <= 192 ? 32000000 : INT_MAX / 2;
    // A resident queue already owns this share of the live admission budget.
    size_t budget = CudaAdmittedClusterBytes();
    if (profile.budgetBytes <= (16ULL << 30) || !budget) {
        size_t freeBytes, totalBytes;
        if (CudaMemoryInfo(freeBytes, totalBytes) != cudaSuccess)
            return 0;
        liveFree = freeBytes;
        budget = freeBytes - freeBytes / 4;
    }
    return budget > fixed ? std::min((budget - fixed) / perEdge, limit) : 0;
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

void downloadIndexedPass(MPCFlat &m, const StreamBuffer<float> &src,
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
    const unsigned iterations = m.m_ConsistencyIterCount;
    CudaBridgeSchedule plan[3];
    const bool exactLarge = n > 1024;
    if (exactLarge && !std::all_of(m.m_Weights.begin(), m.m_Weights.end(), [](float w) { return w == 1.f; }))
        return false;
    if (!exactLarge && n >= 48) {
        for (unsigned iter = 0; iter < iterations; ++iter)
            if (!BuildCudaBridgeSchedule(m,iter,plan[iter])) return false;
    } else if (!exactLarge) {
        // The CPU's exact pass visits every bridge in sequence order.
        for (unsigned iter = 0; iter < iterations; ++iter) {
            auto &ps = plan[iter];
            ps.weight.assign(n, 1);
            ps.mate.assign(n, UINT_MAX);
            ps.blocked.assign(n * n, 0);
        }
    }
    std::vector<unsigned> start(n + 1), firstEdge(n + 1);
    unsigned longest = 0;
    for (unsigned x = 0; x < n; ++x) {
        const unsigned len = m.GetSeqLength(x);
        longest = std::max(longest, len);
        start[x + 1] = start[x] + len;
    }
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
    // The indexed kernels use one shared counter per target column. Use
    // the length-independent stable radix sort for larger targets.
    const bool indexed = n >= 48 && longest <= 1024;
    const bool verify = CudaEnvFlag("MUSCLE_CUDA_VERIFY") || CudaEnvFlag("MUSCLE_CUDA_VERIFY_CONS");
    if (verify && retained.hostSkipped)
        materializeRetainedToHost(m, retained);

    unsigned checked = 0;
    // A CPU retry can resume only after a result has been published to the model.
    unsigned publishedPasses = 0;
    try {
        const auto &profile = GetCudaDeviceProfile();
        const size_t l2Budget = profile.l2SliceBytes();
        const size_t cells = consistencyTileCells(profile, residues, longest, indexed, n, nnz);
        const unsigned tileRows = unsigned(cells / residues);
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
        const bool tiled = indexed && !exactLarge && n >= 256;
        const size_t pitch = tiled ? ((size_t(residues)+31)&~size_t(31)) : residues;
        const size_t panelCells = std::size_t(std::min(tileRows, residues)) * pitch;
        dense.reserve(panelCells, panelCells);
        a.reserve(nnz);
        links.reserve(nnz);
        neighbors.reserve(2 * nnz);
        ds.reserve(residues + 1);
        owner.upload(owners.data(), owners.size());
        Graph g{links.ptr, neighbors.ptr, nullptr, ds.ptr, owner.ptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, dense.ptr, residues, n, 0, 0, nullptr};
        if (tiled || exactLarge)
            g.panelRows = std::min(tileRows, residues);
        if (tiled) {
            std::vector<unsigned> panelStarts(n);
            for (unsigned i = 0; i < n; ++i)
                panelStarts[i] = (start[i]&~31u)*g.panelRows + (start[i]&31u);
            cw.panelStarts.upload(panelStarts.data(),n);
            g.panelStarts = cw.panelStarts.ptr;
        }
        auto &termStarts = cw.termStarts;
        unsigned termCapacity = 2 * nnz;
        const unsigned *termBase[3] = {};
        if (indexed) {
            auto &offsets = cw.offsets;
            const std::size_t cells = std::size_t(residues) * n + 1;
            offsets.reserve(cells);
            checkCuda(cudaMemset(offsets.ptr, 0, cells * sizeof(unsigned)));
            visitRetainedCsr(m, start, edgeBase, [&](const CsrPair *d, unsigned size,
                const unsigned *rows, const Entry *entries) {
                countCsrRows(g, d, size, rows, entries, offsets.ptr);
            });
            // Keep CUB scratch on this worker's stream across the index and all passes.
            auto &scratch = cw.sortScratch;
            scratch.reserve(std::max(csrScanBytes(unsigned(cells)), csrScanBytes(residues + 1)));
            prefixCsrRows(offsets.ptr, ds.ptr, n, residues, scratch.ptr, scratch.capacity);
            if (!exactLarge) termCapacity = 0;
            for (unsigned iter = 0; !exactLarge && iter < iterations; ++iter) {
                const auto &ids = plan[iter].active;
                if (ids.size() == n) {
                    termBase[iter] = ds.ptr;
                    termCapacity = 2*nnz;
                    continue;
                }
                if (iter && ids == plan[0].active) {
                    termBase[iter] = termBase[0];
                    continue;
                }
                active.upload(ids.data(), ids.size());
                termStarts[iter].reserve(residues + 1);
                const unsigned used = activeTermStarts(offsets.ptr, termStarts[iter].ptr, n,
                    residues, active.ptr, unsigned(ids.size()), scratch.ptr, scratch.capacity);
                termBase[iter] = termStarts[iter].ptr;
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

        // Three-pass small proteins convert the final probabilities in MPCFlat::Run.
        // Publish that bank to the host before its single sqrtf pass.
        bool keepInVram = !verify && iterations == 2;
        // The admission limit for a resident graph already accounts for
        // both probability buffers and two directed terms per retained edge.
        const bool admitted = CudaAdmittedClusterBytes() && profile.budgetBytes > (16ULL << 30);
        if (keepInVram && !admitted) {
            size_t freeBytes, totalBytes;
            const size_t needMore = size_t(nnz) * sizeof(float) + size_t(termCapacity) * sizeof(Term) +
                AdaptiveVramReserveBytes(profile.budgetBytes, 64, 128, 512);
            keepInVram = CudaMemoryInfo(freeBytes, totalBytes) == cudaSuccess && freeBytes >= needMore;
        }
        if (!keepInVram) {
            if (retained.hostSkipped)
                materializeRetainedToHost(m, retained);
            retained.clear();
        }

        b.reserve(nnz);
        terms.reserve(termCapacity);
        g.terms = terms.ptr;
        unsigned downloadSize = indexed ? std::min(nnz, 2u * 1024 * 1024) : nnz;
        for (unsigned k = 0; k+1 < edgeBase.size(); ++k)
            downloadSize = std::max(downloadSize, edgeBase[k+1]-edgeBase[k]);
        std::vector<float> download(keepInVram ? 0 : downloadSize);
        const bool sparsePanel = uint64_t(nnz) * 64 < uint64_t(residues) * residues;
        for (unsigned iter = 0; iter < iterations; ++iter) {
            const unsigned pairs = unsigned(m.m_Pairs.size());
            if (!verify && !CudaResidentWorker())
                ProgressStep(0, pairs, "Consistency (%u/%u)", iter + 1, iterations);
            auto &ps = plan[iter];
            auto &src = iter % 2 ? b : a;
            auto &dst = iter % 2 ? a : b;
            const unsigned *bySequence = indexed ? cw.offsets.ptr : nullptr;
            if (exactLarge) {
                gatherExactTerms(g, src.ptr, 2 * nnz);
            } else {
                weight.upload(ps.weight.data(), n);
                mate.upload(ps.mate.data(), n);
                active.upload(ps.active.data(), ps.active.size());
                blocked.upload(ps.blocked.data(), ps.blocked.size());
                g.weight = weight.ptr;
                g.mate = mate.ptr;
                g.active = active.ptr;
                g.blocked = blocked.ptr;
                g.activeCount = unsigned(ps.active.size());
                bounds.reserve(residues * ((g.activeCount + Bridges - 1) / Bridges + 1));
                g.bounds = bounds.ptr;
                groupTerms(g, src.ptr, termBase[iter], bySequence);
                checkCuda(cudaGetLastError());
            }
            if (sparsePanel)
                checkCuda(cudaMemsetAsync(dense.ptr, 0, panelCells * sizeof(float)));
            for (unsigned lo = 0; lo + 1 < n; ) {
                unsigned hi = lo + 1;
                while (hi + 1 < n && start[hi + 1] - start[lo] <= tileRows)
                    ++hi;
                const unsigned rows = start[hi] - start[lo], edges = firstEdge[hi] - firstEdge[lo];
                if (edges) {
                    if (!sparsePanel)
                        checkCuda(cudaMemsetAsync(dense.ptr, 0, size_t(g.panelRows ? g.panelRows : rows)*pitch*sizeof(float)));
                    if (exactLarge)
                        updateExactTile(g, src.ptr, dst.ptr, lo, hi, start[lo], rows, bySequence, l2Budget);
                    else {
                        bool hasBlocked = false, hasPooled = false;
                        for (unsigned x = lo; x < hi && !(hasBlocked && hasPooled); ++x) {
                            const auto first = ps.blocked.begin() + size_t(x) * n + x + 1;
                            const auto end = ps.blocked.begin() + size_t(x + 1) * n;
                            hasBlocked |= std::find(first, end, 1) != end;
                            hasPooled |= std::find(first, end, 0) != end;
                        }
                        updateTile(g, src.ptr, dst.ptr, start[lo], rows, firstEdge[lo], edges,
                            bySequence, hasBlocked, hasPooled, l2Budget);
                    }
                    // Only expand's scattered cells can be nonzero. Restore them
                    // before the next tile reuses the allocation with a new row base.
                    if (sparsePanel && hi + 1 < n)
                        clearConsistencyTile(g, start[lo], rows, exactLarge);
                    checkCuda(cudaGetLastError());
                }
                lo = hi;
            }
            checkCuda(cudaStreamSynchronize(nullptr));
            if (!verify && !CudaResidentWorker())
                ProgressStep(pairs - 1, pairs, "Consistency (%u/%u)", iter + 1, iterations);

            if (keepInVram) {
                if (iter == 0)
                    continue;
                if (CudaPopulateBuildPostFromRetained(m, retained, dst.ptr, edgeBase)) {
                    retained.hostSkipped = false;
                    retained.clear();
                    publishedPasses = iter + 1;
                    continue;
                }
                if (retained.hostSkipped)
                    materializeRetainedToHost(m, retained);
                retained.clear();
                download.resize(downloadSize);
            }

            if (!verify && !indexed && iter+1 < iterations)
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
                if (iter+1 == iterations) {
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
                    const float expected = xy.GetProb_Offset(j);
                    if (std::memcmp(&expected,&value,sizeof(float))) {
                        const auto p = m.GetPair(k);
                        Die("CUDA blocked consistency: iter %u pair %u,%u route %u entry %u %.9g vs CPU %.9g",
                            iter, p.first, p.second, unsigned(ps.blocked[p.first * n + p.second]),
                            j, value, xy.GetProb_Offset(j));
                    }
                }
            }
        }
        (exactLarge ? CudaStats().largeConsPasses : n < 48 ? CudaStats().directConsPasses : CudaStats().blockedConsPasses) += iterations;
        Log("CUDA %s consistency: %u sequences, %u entries, %u iterations\n",
            exactLarge ? "resident exact" : n < 48 ? "direct" : (indexed ? "indexed" : "blocked"), n, nnz, iterations);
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
        for (unsigned iter = publishedPasses; iter < iterations; ++iter)
            m.ConsIter(iter);
        return true;
    }
}

} // namespace

PairHmmWorkspace &pairHmmWorkspace()
{
    if (CudaResidentWorker()) {
        static thread_local PairHmmWorkspace local;
        return local;
    }
    static PairHmmWorkspace ws;
    return ws;
}

ConsistencyWorkspace &consWorkspace()
{
    if (CudaResidentWorker()) {
        static thread_local ConsistencyWorkspace local;
        return local;
    }
    static ConsistencyWorkspace cw;
    return cw;
}

RetainedPosteriors &retainedPosteriors()
{
    if (CudaResidentWorker()) {
        static thread_local RetainedPosteriors local;
        return local;
    }
    static RetainedPosteriors ret;
    return ret;
}

void ReleasePairHmmWorkspace()
{
    retainedPosteriors().clear();
    pairHmmWorkspace().releaseAll();
    consWorkspace().clear();
}

void syncPairHmmModel(PairHmmWorkspace &ws)
{
    // Compare the source tables in place. Small profile joins normally reuse
    // the model and need no temporary 256 KiB match matrix.
#include "hmmscores.h"
    const float scores[]{tSM, tSI, tSJ, tMM, tMI, tMJ, tIM, tII, tJM, tJJ, MIN_SPARSE_SCORE};
    static_assert(sizeof(scores) == offsetof(Model, ins), "HMM score layout");
    Model &cur = ws.hostModel;
    if (ws.model.ptr && ws.hasHostModel &&
        !std::memcmp(&cur, scores, sizeof(scores)) &&
        !std::memcmp(cur.ins, InsScore, sizeof(cur.ins)) &&
        !std::memcmp(cur.match, MatchScore, sizeof(cur.match)))
        return;
    std::memcpy(&cur, scores, sizeof(scores));
    std::memcpy(cur.ins, InsScore, sizeof(cur.ins));
    std::memcpy(cur.match, MatchScore, sizeof(cur.match));
    ws.hasHostModel = false;
    ws.model.upload(&cur, 1);
    ws.hasHostModel = true;
    ws.inputEdgesReady = false;
}

namespace {
const PairHmmWorkspace *sharedInput = nullptr;

bool prepareResidentInput(PairHmmWorkspace &ws)
{
    const unsigned n = GetGlobalMSSeqCount();
    if (!optset_super5 || n < 64 || ws.inputTableDeclined) return false;
    if (ws.inputOffsets.empty()) {
        std::vector<unsigned> starts(n+1);
        std::size_t total = 0, freeBytes = 0, deviceBytes = 0;
        for (unsigned i = 0; i < n; ++i) {
            total += GetSeqLengthByGSI(i);
            if (total > INT_MAX) break;
            starts[i+1] = unsigned(total);
        }
        if (!total || total > INT_MAX || CudaMemoryInfo(freeBytes, deviceBytes) != cudaSuccess ||
            total * (sizeof(Edge)+1) > freeBytes / 4) {
            ws.inputTableDeclined = true;
            return false;
        }
        try {
            std::vector<byte> letters(total);
            ws.inputOffsets.reserve(n);
            for (unsigned i = 0; i < n; ++i) {
                const byte *s = GetByteSeqByGSI(i);
                const unsigned length = starts[i+1]-starts[i];
                if (length) {
                    std::memcpy(letters.data()+starts[i], s, length);
                    ws.inputOffsets.emplace(s, starts[i]);
                }
            }
            ws.inputStarts.upload(starts.data(), starts.size());
            ws.inputLetters.upload(letters.data(), total);
            ws.inputEdges.reserve(total);
        } catch (const std::exception &) {
            ws.inputTableDeclined = true;
            ws.inputStarts.clear();
            ws.inputLetters.clear();
            ws.inputEdges.clear();
            ws.inputOffsets.clear();
            return false;
        }
    }
    if (!ws.inputEdgesReady) {
        launchInputEdges(ws.model.ptr, ws.inputLetters.ptr, ws.inputStarts.ptr, n, ws.inputEdges.ptr);
        checkCuda(cudaGetLastError());
        ws.inputEdgesReady = true;
    }
    return true;
}
}

CudaSharedInputScope::CudaSharedInputScope(bool enable)
{
    if (!enable || sharedInput || !CudaDeviceEligible() || omp_in_parallel()) return;
    auto &ws = pairHmmWorkspace();
    try {
        WaitCudaContextWarmup();
        syncPairHmmModel(ws);
        if (!prepareResidentInput(ws)) return;
        ws.initExp();
        // Finish the upload before workers on independent streams read the table.
        checkCuda(cudaStreamSynchronize(nullptr));
        sharedInput = &ws;
        owner = true;
    } catch (const std::exception &e) {
        ws.inputEdgesReady = false;
        ReportCudaFallback("shared input",e.what());
    }
}

// Workers use the same read-only host expf values as the owning stream.
const float *pairHmmExpTable(PairHmmWorkspace &ws)
{
    if (sharedInput) return sharedInput->expTable.ptr;
    ws.initExp();
    return ws.expTable.ptr;
}

CudaSharedInputScope::~CudaSharedInputScope()
{
    if (owner) sharedInput = nullptr;
}

const PairHmmWorkspace *useResidentInput(PairHmmWorkspace &ws, const std::vector<ResidueSpan> &seqs,
    const std::vector<IdPair> &pairs, std::vector<Prepared> &work)
{
    const PairHmmWorkspace *source = sharedInput;
    if (!source) {
        if (CudaResidentWorker() || !prepareResidentInput(ws)) return nullptr;
        source = &ws;
    }
    std::vector<int> offsets;
    offsets.reserve(seqs.size());
    for (const auto &s : seqs) {
        auto it = source->inputOffsets.find(s.data);
        if (it == source->inputOffsets.end()) return nullptr; // A new Super4 consensus.
        offsets.push_back(int(it->second));
    }
    for (Prepared &w : work) {
        const auto &ids = pairs[w.index];
        w.job.x = offsets[ids.a];
        w.job.y = offsets[ids.b];
    }
    return source;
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
    const unsigned *offsets, const Entry *entries, const char *path, bool allowBand, bool needSparse, bool wantSpan)
{
    std::vector<float> work((std::size_t(x.len) + 1 + FWD_INSERT_FLOATS_PER_COLUMN) * (y.len + 1));
    CalcCudaReferencePost(x.data, x.len, y.data, y.len, work.data(), allowBand);
    if (wantSpan) {
        AlnSpanStats span;
        span.FromPost(work.data(), x.len, y.len);
        if (span.xLo != r.xLo || span.yLo != r.yLo || span.xHi != r.xHi || span.yHi != r.yHi)
            Die("CUDA verify: posterior span for %ux%u", x.len, y.len);
    }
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
    if (!CudaDeviceEligible() || (!CudaForceGpuKernels() && m.m_Pairs.size() < 16))
        return;
    std::vector<ResidueSpan> seqs;
    std::vector<IdPair> pairs;
    const unsigned n = m.GetSeqCount();
    seqs.reserve(n);
    pairs.reserve(m.m_Pairs.size());
    for (unsigned i = 0; i < n; ++i) {
        seqs.push_back(globalSeqSpan(m.GetLabel(i)));
    }
    for (auto p : m.m_Pairs)
        pairs.push_back({p.first, p.second});
    if (deviceIterations(n,m.m_ConsistencyIterCount) && n >= 3)
        retained.model = &m;
    const unsigned pairCount = unsigned(pairs.size());
    runPairHmmBatch(
        seqs, pairs, done, PairHmmMode::Profile, false, true, &retained,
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
        16u,
        [showStartProgress, pairCount, &retained, &m](size_t &liveFree) {
            retained.edgeLimit = consistencyEdgeLimit(m, liveFree);
            if (retained.edgeLimit)
                retained.skipHostDownload = true;
            else
                retained.clear();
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
    if (!CudaDeviceEligible() || (!CudaForceGpuKernels() && rows.size() < 16))
        return;
    std::vector<ResidueSpan> seqs;
    std::vector<IdPair> pairs;
    std::unordered_map<const Sequence *, unsigned> ids;
    auto add = [&](const MultiSequence &msa, unsigned row) {
        const Sequence &s = GetGlobalInputSeqByLabel(msa.GetLabelStr(row));
        auto id = ids.emplace(&s, unsigned(seqs.size()));
        if (id.second) seqs.push_back({s.GetBytePtr(),s.GetLength()});
        return id.first->second;
    };
    for (unsigned i = 0; i < rows.size(); ++i) {
        const unsigned x = add(a, rows[i]), y = add(b, cols[i]);
        pairs.push_back({x,y});
    }
    scores.assign(rows.size(), 0);
    const unsigned pairCount = unsigned(rows.size());
    const unsigned lo = std::min(a.GetSeqCount(), b.GetSeqCount());
    const unsigned hi = std::max(a.GetSeqCount(), b.GetSeqCount());
    runPairHmmBatch(
        seqs, pairs, done, PairHmmMode::Profile, false, true, nullptr,
        [&](unsigned index, const Job &j, const Result &r, const unsigned *offsets, const Entry *entries, const char *) {
            std::unique_ptr<MySparseMx> out(new MySparseMx);
            assignSparsePost(*out, j, r, offsets, entries);
            scores[index] = r.score / std::min(j.nx, j.ny);
            posts[index] = out.release();
        },
        16u,
        [progressDesc, pairCount, lo, hi](size_t &) {
            if (progressDesc != nullptr)
                ProgressStep(0, pairCount, "%s [%u x %u, %u pairs]", progressDesc, lo, hi, pairCount);
        });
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
    if (!deviceIterations(n,iterations)) {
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
    if (n > 1024 && optset_align && !optset_super5) {
        if (retained.model == &m && cudaBlockedConsistency(m)) return true;
        consWorkspace().clear();
        return CudaLargeConsistency(m);
    }
    if (n >= 48 || (retained.model == &m && retained.pairs == m.m_Pairs.size()))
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

    const bool verify = CudaEnvFlag("MUSCLE_CUDA_VERIFY") || CudaEnvFlag("MUSCLE_CUDA_VERIFY_CONS");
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
            if (!verify && !CudaResidentWorker())
                ProgressStep(0, pairs, "Consistency (%u/%u)", iter + 1, iterations);
            StreamBuffer<float> &src = iter % 2 ? b : a, &dst = iter % 2 ? a : b;
            runDirectIteration(dl.ptr, dn.ptr, dr.ptr, src.ptr, dst.ptr, ws.matrix.ptr, residues, nnz, 1.f / n);
            checkCuda(cudaGetLastError());
            if (!verify) {
                checkCuda(cudaStreamSynchronize(nullptr));
                if (!CudaResidentWorker()) ProgressStep(pairs - 1, pairs, "Consistency (%u/%u)", iter + 1, iterations);
            }
            if (!verify && iter+1 < iterations)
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
            } else if (iter+1 == iterations) {
                std::size_t cur = 0;
                for (unsigned p = 0; p < m.m_Pairs.size(); ++p) {
                    auto &act = m.GetSparsePost(p);
                    auto &sp = m.GetUpdatedSparsePost(p);
                    ReserveSparseRows(sp, std::max(act.m_LX, act.m_LY));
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

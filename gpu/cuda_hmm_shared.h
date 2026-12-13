#pragma once
#include "muscle.h"
#include "hmmrolling.h"
#include "cuda_core.h"
#include "cuda_pairs.h"
#include "cuda_pair_types.h"
#include "cuda_consistency.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <vector>

struct PairHmmWorkspace {
    StreamBuffer<gpu_pairs::Model> model;
    StreamBuffer<byte> seq;
    StreamBuffer<gpu_pairs::Edge> edges;
    StreamBuffer<float> expTable, matrix, boundary;
    StreamBuffer<unsigned> rows, used;
    StreamBuffer<gpu_pairs::Job> jobs;
    StreamBuffer<gpu_pairs::Result> results;
    StreamBuffer<gpu_pairs::Entry> entries;
    StreamBuffer<char> paths, packedPaths;
    StreamBuffer<unsigned> traceOffsets, localStarts;
    gpu_pairs::Model hostModel{};
    bool hasHostModel = false;
    // SetGlobalInputMS installs immutable ungapped rows for the command.
    StreamBuffer<byte> inputLetters;
    StreamBuffer<gpu_pairs::Edge> inputEdges;
    StreamBuffer<unsigned> inputStarts;
    std::unordered_map<const byte *, unsigned> inputOffsets;
    bool inputEdgesReady = false, inputTableDeclined = false;

    CappedPinnedBuffer<gpu_pairs::Result> hResults;
    CappedPinnedBuffer<unsigned> hRows;
    CappedPinnedBuffer<gpu_pairs::Entry> hEntries;
    CappedPinnedBuffer<char> hPaths;

    void initExp()
    {
        if (expTable.ptr)
            return;
        static const std::vector<float> lut = [] {
            std::vector<float> table(5 * gpu_pairs::ExpScale + 1);
            float (*volatile hostExp)(float) = ::expf;
            for (unsigned k = 0; k < table.size(); ++k)
                table[k] = hostExp(-float(k) / gpu_pairs::ExpScale);
            return table;
        }();
        expTable.upload(lut.data(), lut.size());
    }

    void releaseScratch()
    {
        model.clear();
        hasHostModel = false;
        inputLetters.clear();
        inputEdges.clear();
        inputStarts.clear();
        inputOffsets.clear();
        inputEdgesReady = inputTableDeclined = false;
        seq.clear();
        edges.clear();
        matrix.clear();
        boundary.clear();
        rows.clear();
        used.clear();
        jobs.clear();
        results.clear();
        entries.clear();
        paths.clear();
        packedPaths.clear();
        traceOffsets.clear();
        localStarts.clear();
        hResults.clear();
        hRows.clear();
        hEntries.clear();
        hPaths.clear();
    }

    void releaseAll()
    {
        releaseScratch();
        expTable.clear();
    }
};

struct SavedCsr {
    struct Source {
        unsigned pair;
        unsigned rows;
        unsigned entries;
    };
    std::vector<Source> sources;
    unsigned rowsUsed = 0, entriesUsed = 0;
    StreamBuffer<gpu_pairs::Entry> entries;
    StreamBuffer<unsigned> rows;
};

struct RetainedPosteriors {
    const MPCFlat *model = nullptr;
    bool skipHostDownload = false;
    bool hostSkipped = false;
    std::size_t nnz = 0;
    std::size_t pairs = 0;
    std::size_t edgeLimit = 0;
    std::vector<std::unique_ptr<SavedCsr>> chunks;

    void clear()
    {
        chunks.clear();
        model = nullptr;
        skipHostDownload = false;
        hostSkipped = false;
        nnz = 0;
        pairs = 0;
        edgeLimit = 0;
    }
};

// Pack large batches directly into multi-chunk CSR allocations. Descriptors
// keep pair-local row offsets; only their bases change when a slab is shared.
inline SavedCsr &reserveRetainedCsr(RetainedPosteriors &ret, unsigned rows,
    unsigned entries, unsigned jobs, size_t remaining)
{
    if (!ret.chunks.empty()) {
        auto &last = *ret.chunks.back();
        if (rows <= last.rows.capacity-last.rowsUsed &&
            entries <= last.entries.capacity-last.entriesUsed)
            return last;
    }
    auto slab = std::unique_ptr<SavedCsr>(new SavedCsr);
    const size_t batches = std::min<size_t>(8, (remaining+jobs-1)/jobs);
    const size_t entryCap = std::min<size_t>({size_t(entries)*batches,
        ret.edgeLimit-ret.nnz, 16u<<20});
    slab->entries.reserve(std::max<size_t>({1,entries,entryCap}));
    slab->rows.reserve(std::max<size_t>(rows,std::min<size_t>(size_t(rows)*batches,8u<<20)));
    slab->sources.reserve(std::min(remaining,size_t(jobs)*batches));
    ret.chunks.push_back(std::move(slab));
    return *ret.chunks.back();
}

struct ConsistencyWorkspace {
    StreamBuffer<gpu_pairs::Link> links;
    StreamBuffer<gpu_pairs::Neighbor> neighbors;
    StreamBuffer<gpu_pairs::Term> terms;
    StreamBuffer<float> a, b;
    StreamBuffer<unsigned> ds, owner, weight, mate, active, bounds;
    StreamBuffer<unsigned> termStarts[3], panelStarts;
    StreamBuffer<unsigned> offsets, keys, ids, sortKeysOut, sortIdsOut;
    StreamBuffer<byte> blocked, sortScratch;
    StreamBuffer<gpu_pairs::CsrPair> descriptors;

    void clear()
    {
        links.clear();
        neighbors.clear();
        terms.clear();
        a.clear();
        b.clear();
        ds.clear();
        owner.clear();
        weight.clear();
        mate.clear();
        active.clear();
        bounds.clear();
        panelStarts.clear();
        for (auto &starts : termStarts) starts.clear();
        offsets.clear();
        keys.clear();
        ids.clear();
        sortKeysOut.clear();
        sortIdsOut.clear();
        blocked.clear();
        sortScratch.clear();
        descriptors.clear();
    }
};

struct ResidueSpan {
    const byte *data;
    unsigned len;
};

struct IdPair {
    unsigned a;
    unsigned b;
};

struct Prepared {
    unsigned index;
    gpu_pairs::Job job;
    bool rolling;
};

PairHmmWorkspace &pairHmmWorkspace();
ConsistencyWorkspace &consWorkspace();
RetainedPosteriors &retainedPosteriors();

void syncPairHmmModel(PairHmmWorkspace &ws);
const float *pairHmmExpTable(PairHmmWorkspace &ws);
const PairHmmWorkspace *useResidentInput(PairHmmWorkspace &ws, const std::vector<ResidueSpan> &seqs,
    const std::vector<IdPair> &pairs, std::vector<Prepared> &work);

inline bool fitsFastDiagonal(int nx, int ny)
{
    if (nx <= 0 || ny <= 0 || nx > 1024 || ny >= 1024)
        return false;
    const int shorter = std::min(nx, ny), longer = std::max(nx, ny);
    if (longer > 256 && shorter < 32)
        return false;
    return true;
}

inline bool fitsRolling(int nx, int ny)
{
    return nx > 0 && ny > 0 && nx <= 16384 && ny <= 16384 &&
        (std::uint64_t(nx) + 1) * (ny + 1) <= 64ULL * 1024 * 1024;
}

enum class PairHmmMode { Profile, SmallCluster, Clustering, Batch8 };

inline bool isProfileHmm(PairHmmMode mode)
{
    return mode == PairHmmMode::Profile || mode == PairHmmMode::SmallCluster;
}

inline unsigned firstBandRadius(unsigned nx, unsigned ny, PairHmmMode mode)
{
    const bool guarded = isProfileHmm(mode) ? Super5GuardedHmmPolicy() :
        mode == PairHmmMode::Clustering && ClusteringGuardedHmmPolicy(nx, ny);
    const unsigned hi = std::max(nx, ny), lo = std::min(nx, ny);
    if (!guarded || lo < 160 || 5ULL * lo < 3ULL * hi)
        return 0;
    return hi <= 1024 ? 48 : (hi <= 2560 ? 96 : 256);
}

inline unsigned rollingScratchFloats(int nx, int ny, unsigned radius)
{
    const unsigned base = 8u * unsigned(ny + 1) + unsigned(nx);
    return base + (radius ? 10u * unsigned(nx + ny + 1) : 0u) +
        (radius == 256 ? 3u*(2u*512+3)*5u : 0u);
}

inline ResidueSpan globalSeqSpan(const std::string &label)
{
    return {GetGlobalByteSeqByLabel(label), GetSeqLengthByGlobalLabel(label)};
}

void assignSparsePost(MySparseMx &out, const gpu_pairs::Job &j, const gpu_pairs::Result &r,
    const unsigned *offsets, const gpu_pairs::Entry *entries);
void materializeRetainedToHost(MPCFlat &m, RetainedPosteriors &ret);
void verifyPairHmmResult(const ResidueSpan &x, const ResidueSpan &y, const gpu_pairs::Result &r,
    const unsigned *offsets, const gpu_pairs::Entry *entries, const char *path,
    bool allowBand, bool needSparse, bool wantSpan);

bool CudaPopulateBuildPostFromRetained(MPCFlat &m, const RetainedPosteriors &ret,
    const float *d_consProbs, const std::vector<unsigned> &edgeBase);
const float *CudaGetCachedBuildPostDevicePtr();

struct NoopBatchStart {
    void operator()(size_t &) const {}
};

template<class Store, class OnStart = NoopBatchStart>
void runPairHmmBatch(
    const std::vector<ResidueSpan> &seqs,
    const std::vector<IdPair> &pairs,
    std::vector<byte> &done,
    PairHmmMode mode,
    bool needPath,
    bool needSparse,
    RetainedPosteriors *keep,
    Store store,
    unsigned minWorkPairs = 8,
    OnStart onStart = NoopBatchStart{},
    bool wantSpan = false,
    std::vector<std::unique_ptr<SavedCsr>> *profileChunks = nullptr,
    float minPathEA = -1.f)
{
    const bool fused = mode == PairHmmMode::Batch8;
    if (!(isProfileHmm(mode) ? CudaDeviceEligible() : CudaBatchDeviceEligible()))
        return;
    std::vector<int> offsets(seqs.size(), -1);
    std::vector<Prepared> work;
    work.reserve(pairs.size());
    std::size_t letters = 0;
    std::vector<unsigned> usedSequences;
    std::uint64_t workCells = 0, paddedCells = 0;
    for (unsigned k = 0; k < pairs.size(); ++k) {
        const IdPair ids = pairs[k];
        const unsigned nx = seqs[ids.a].len, ny = seqs[ids.b].len;
        const bool fastDiag = fitsFastDiagonal(int(nx), int(ny));
        if ((fused && (!nx || !ny || nx > 1024 || ny > 1024)) ||
            (!fastDiag && !fitsRolling(int(nx), int(ny))))
            continue;
        for (unsigned i : {ids.a, ids.b}) {
            if (offsets[i] >= 0) continue;
            if (letters + seqs[i].len > INT_MAX) return;
            usedSequences.push_back(i);
            offsets[i] = int(letters);
            letters += seqs[i].len;
        }
        const int offA = offsets[ids.a], offB = offsets[ids.b];
        const unsigned radius = firstBandRadius(nx, ny, mode);
        work.push_back({k, {offA, offB, int(nx), int(ny), 0, 0, 0, radius, 0}, !fused && !fastDiag});
        workCells += std::uint64_t(nx + 1u) * (ny + 1u);
        paddedCells += std::uint64_t(gpu_pairs::tiles(nx)) * gpu_pairs::tiles(ny) *
            gpu_pairs::Tile * gpu_pairs::Tile;
    }

    CudaRuntimeStats &allStats = CudaStats();
    CudaBatchStats &stats = needPath ? allStats.center : (needSparse ? allStats.post : allStats.score);
    stats.candidates += pairs.size();
    if (work.empty() || (!CudaForceGpuKernels() && work.size() < minWorkPairs))
        return;
    if (!CudaForceGpuKernels()) {
        const unsigned effThreads = std::min(32u, std::max(1u, GetRequestedThreadCount()));
        const std::uint64_t minCells = std::uint64_t((keep && keep->model != nullptr) ? 2048u : 4096u) * effThreads;
        if (workCells < minCells)
            return;
    }

    const bool trace = getenv("MUSCLE_CUDA_TIMING") != nullptr;
    const double start = trace ? CudaClockSeconds() : 0.0;
    double kernel = 0.0, transfer = 0.0, install = 0.0;
    std::stable_sort(work.begin(), work.end(), [](const Prepared &a, const Prepared &b) {
        if (a.rolling != b.rolling) return !a.rolling;
        if (a.job.radius != b.job.radius) return a.job.radius < b.job.radius;
        return (a.job.ny-1) / 64 < (b.job.ny-1) / 64;
    });

    try {
        PairHmmWorkspace &ws = pairHmmWorkspace();
        WaitCudaContextWarmup();
        const float *expTable = pairHmmExpTable(ws);
        syncPairHmmModel(ws);
        const auto *resident = useResidentInput(ws, seqs, pairs, work);
        if (!resident) {
            std::vector<byte> local(letters);
            std::vector<unsigned> starts;
            starts.reserve(usedSequences.size()+1);
            for (unsigned i : usedSequences) {
                starts.push_back(unsigned(offsets[i]));
                std::memcpy(local.data()+offsets[i], seqs[i].data, seqs[i].len);
            }
            starts.push_back(unsigned(letters));
            ws.seq.upload(local.data(), letters);
            ws.localStarts.upload(starts.data(), starts.size());
            ws.edges.reserve(letters);
            gpu_pairs::launchInputEdges(ws.model.ptr,ws.seq.ptr,ws.localStarts.ptr,
                unsigned(usedSequences.size()),ws.edges.ptr);
            checkCuda(cudaGetLastError());
        }
        const byte *dSeq = resident ? resident->inputLetters.ptr : ws.seq.ptr;
        const gpu_pairs::Edge *dEdges = resident ? resident->inputEdges.ptr : ws.edges.ptr;
        done.assign(pairs.size(), 0);
        const auto &profile = GetCudaDeviceProfile();
        const size_t maxJobs = std::min<size_t>(profile.pairBatchSize(),65535);
        ws.hResults.reserve(std::min(work.size(), maxJobs), true,
            work.size() * sizeof(gpu_pairs::Result));
        // The retention and matrix checks can share this live reading, taken
        // after input uploads and before either workspace starts to grow.
        size_t liveFree = std::numeric_limits<size_t>::max();
        onStart(liveFree);
        const bool verify = getenv("MUSCLE_CUDA_VERIFY") != nullptr;
        bool skipHostSparse = needSparse && !verify && keep && keep->model != nullptr && keep->skipHostDownload;
        if (skipHostSparse)
            keep->hostSkipped = true;

        // Group several CTA waves per launch while bounding the DP scratch in VRAM.
        const size_t total = profile.budgetBytes;
        const size_t minCells = ClampCudaSize(total / (64 * sizeof(float)), 32u << 20, 128u << 20);
        const size_t gridJobs = size_t(profile.hardware.multiProcessorCount) *
            profile.hardware.maxThreadsPerMultiProcessor / 64;
        const size_t waves = ClampCudaSize(total >> 34, 1, 8);
        const size_t cellsForGrid = (workCells / work.size()) * gridJobs * waves;
        size_t maxCells = ClampCudaSize(cellsForGrid, minCells, 3ULL << 30);
        if (CudaResidentWorker())
            maxCells = std::min(maxCells, profile.workerScratchBytes() / sizeof(float));
        const size_t demand = std::min<std::uint64_t>(paddedCells, maxCells);
        const size_t unchecked = CudaAdmittedClusterBytes() ? profile.workerScratchBytes() / sizeof(float) : minCells;
        if (demand > ws.matrix.capacity &&
            (total <= (16ULL << 30) || work.size() >= 4096 || demand > unchecked)) {
            if (liveFree == std::numeric_limits<size_t>::max()) {
                size_t totalBytes;
                checkCuda(CudaMemoryInfo(liveFree, totalBytes));
            }
            // reserve releases the old matrix on this stream before growing it.
            maxCells = std::min(maxCells, ws.matrix.capacity + liveFree / (4 * sizeof(float)));
        }
        if (skipHostSparse && work.size() >= 4096 && workCells >= maxCells)
            ws.matrix.reserve(maxCells, maxCells);
        const size_t maxBoundaryFloats = ClampCudaSize(total / (32 * sizeof(float)), 32u << 20, 256u << 20);
        std::size_t begin = 0;
        unsigned attempts = 0, retries = 0, widened = 0, mixed = 0;
        while (begin < work.size()) {
            std::vector<gpu_pairs::Job> jobs;
            unsigned cells = 0, rows = 0, boundary = 0, pathBytes = 0, guarded = 0;
            int maxX = 0, maxY = 0;
            const unsigned radius = work[begin].job.radius;
            const bool rolling = work[begin].rolling;
            while (begin + jobs.size() < work.size()) {
                const Prepared &cand = work[begin + jobs.size()];
                // Short pairs share a single upload, launch and CSR packing
                // pass. Rolling pairs have radius-specific scratch layouts.
                if (cand.rolling != rolling || (rolling && cand.job.radius != radius))
                    break;
                if (jobs.size() >= std::min(gridJobs,size_t(4096)) && (cand.job.ny-1)/64 != (work[begin].job.ny-1)/64)
                    break;
                gpu_pairs::Job j = cand.job;
                const std::uint64_t n = std::uint64_t(gpu_pairs::tiles(j.nx)) * gpu_pairs::tiles(j.ny) *
                    gpu_pairs::Tile * gpu_pairs::Tile;
                const std::uint64_t bNeed = rolling ? rollingScratchFloats(j.nx, j.ny, radius)
                    : (j.radius ? std::uint64_t(10 * (j.nx + j.ny + 1)) : 0ULL);
                if (!jobs.empty() && (std::uint64_t(cells) + n > maxCells ||
                    std::uint64_t(boundary) + bNeed > maxBoundaryFloats || jobs.size() == maxJobs))
                    break;
                j.cells = cells;
                j.rows = needSparse ? rows : 0;
                j.boundary = boundary;
                j.pathOffset = pathBytes;
                if (needPath)
                    pathBytes += j.nx + j.ny;
                boundary += unsigned(bNeed);
                guarded += j.radius != 0;
                jobs.push_back(j);
                cells += unsigned(n);
                if (needSparse)
                    rows += j.nx + 1;
                maxX = std::max(maxX, j.nx);
                maxY = std::max(maxY, j.ny);
            }
            const unsigned count = unsigned(jobs.size());
            // A single long alignment may exceed either soft batch target.
            // Admit its actual padded allocations before making an exception.
            if ((cells > maxCells || boundary > maxBoundaryFloats) &&
                (cells > ws.matrix.capacity || boundary > ws.boundary.capacity)) {
                size_t freeBytes, totalBytes;
                checkCuda(CudaMemoryInfo(freeBytes, totalBytes));
                const size_t growth = cells - std::min<size_t>(cells, ws.matrix.capacity) +
                    boundary - std::min<size_t>(boundary, ws.boundary.capacity);
                if (growth > freeBytes / (2 * sizeof(float))) {
                    begin += count;
                    continue;
                }
            }
            ws.jobs.upload(jobs.data(), count);
            ws.results.reserve(count);
            ws.matrix.reserve(cells, std::max<size_t>(cells, maxCells));
            if (rolling && radius) checkCuda(cudaMemset(ws.matrix.ptr, 0, size_t(cells)*sizeof(float)));
            ws.boundary.reserve(std::max(1u, boundary), std::max<size_t>(boundary, maxBoundaryFloats));
            // HMM row counts can go straight to an existing retained slab.
            // The entry count becomes known when the HMM results return.
            SavedCsr *rowSlab = nullptr;
            if (skipHostSparse && work.size() >= 4096 && !keep->chunks.empty()) {
                auto &last = *keep->chunks.back();
                if (rows <= last.rows.capacity - last.rowsUsed)
                    rowSlab = &last;
            }
            unsigned *jobRows = nullptr;
            if (needSparse) {
                if (rowSlab)
                    jobRows = rowSlab->rows.ptr + rowSlab->rowsUsed;
                else {
                    ws.rows.reserve(rows);
                    jobRows = ws.rows.ptr;
                }
                ws.used.reserve(1);
                checkCuda(cudaMemsetAsync(ws.used.ptr, 0, sizeof(unsigned)));
            }
            if (needPath)
                ws.paths.reserve(std::max(1u, pathBytes));
            gpu_pairs::DeviceBatch b{ws.model.ptr, dSeq, dEdges, expTable, ws.jobs.ptr,
                ws.matrix.ptr, jobRows, needSparse ? ws.used.ptr : nullptr,
                ws.results.ptr, nullptr, ws.boundary.ptr, needPath ? ws.paths.ptr : nullptr};
            const bool batchTrace = needPath && !fused && count >= 64;
            if (batchTrace) b.paths = nullptr;
            const double before = trace ? CudaClockSeconds() : 0.0;
            if (fused)
                gpu_pairs::launchBatchScores(b, count, maxY, wantSpan);
            else if (rolling)
                gpu_pairs::launchRollingPosterior(b, count, maxY, radius, needPath, needSparse);
            else
                gpu_pairs::launchPosterior(b, count, 32 * ((maxY + 32) / 32), maxX, guarded, needPath, needSparse);
            checkCuda(cudaGetLastError());
            if (batchTrace) {
                b.paths = ws.paths.ptr;
                gpu_pairs::launchTraceBatchPaths(b, count);
                checkCuda(cudaGetLastError());
            }
            if (wantSpan && !fused) {
                gpu_pairs::launchSpans(b, count);
                checkCuda(cudaGetLastError());
            }

            unsigned nnz = 0;
            // If the current CSR slab has room, queue packing on the HMM stream
            // before reading its result counts. A full slab is retried from the
            // same posterior tape. The kernel bounds every write to its suffix.
            SavedCsr *slab = nullptr;
            unsigned packCapacity = 0;
            if (rowSlab && rows <= rowSlab->entries.capacity - rowSlab->entriesUsed) {
                slab = rowSlab;
                packCapacity = unsigned(slab->entries.capacity - slab->entriesUsed);
                b.entries = slab->entries.ptr + slab->entriesUsed;
                gpu_pairs::launchPack(b, count, packCapacity);
                checkCuda(cudaGetLastError());
            }
            ws.results.download(ws.hResults.ptr, count);
            const double after = trace ? CudaClockSeconds() : 0.0;

            std::vector<unsigned> traceOffsets;
            if (needPath) {
                if (minPathEA >= 0.f && !verify) {
                    traceOffsets.assign(count, UINT_MAX);
                    unsigned used = 0;
                    for (unsigned k = 0; k < count; ++k) {
                        const auto &r = ws.hResults.ptr[k];
                        if (r.retry || r.score / std::min(jobs[k].nx,jobs[k].ny) < minPathEA) continue;
                        traceOffsets[k] = used;
                        used += r.pathLength;
                    }
                    if (used) {
                        ws.traceOffsets.upload(traceOffsets.data(), count);
                        ws.packedPaths.reserve(used);
                        gpu_pairs::launchPackPaths(b, count, ws.traceOffsets.ptr, ws.packedPaths.ptr);
                        checkCuda(cudaGetLastError());
                        ws.hPaths.reserve(used);
                        ws.packedPaths.download(ws.hPaths.ptr, used);
                    }
                } else {
                    ws.hPaths.reserve(std::max(1u, pathBytes));
                    ws.paths.download(ws.hPaths.ptr, pathBytes);
                }
            } else if (needSparse) {
                bool retry = false;
                for (unsigned k = 0; k < count; ++k) {
                    const auto &r = ws.hResults.ptr[k];
                    nnz = std::max(nnz, r.start+r.nnz);
                    retry |= r.retry != 0;
                }
                if (nnz > packCapacity) slab = nullptr;
                if (skipHostSparse && (keep->nnz + nnz > keep->edgeLimit || retry)) {
                    // Keep this batch's offsets alive when releasing the previous slabs.
                    if (rowSlab) {
                        ws.rows.reserve(rows);
                        checkCuda(cudaMemcpyAsync(ws.rows.ptr, b.rows, size_t(rows) * sizeof(unsigned),
                            cudaMemcpyDeviceToDevice));
                        b.rows = ws.rows.ptr;
                    }
                    materializeRetainedToHost(*const_cast<MPCFlat *>(keep->model), *keep);
                    keep->clear();
                    skipHostSparse = false;
                    slab = nullptr;
                }
                const bool packed = slab != nullptr;
                if (skipHostSparse && work.size() >= 4096) {
                    if (!slab) slab = &reserveRetainedCsr(*keep, rows, nnz, count, work.size()-begin);
                    b.entries = slab->entries.ptr + slab->entriesUsed;
                    unsigned *dstRows = slab->rows.ptr + slab->rowsUsed;
                    if (dstRows != b.rows)
                        checkCuda(cudaMemcpyAsync(dstRows, b.rows, size_t(rows) * sizeof(unsigned),
                            cudaMemcpyDeviceToDevice));
                } else {
                    ws.entries.reserve(std::max(1u,nnz));
                    b.entries = ws.entries.ptr;
                }
                if (nnz && !packed) {
                    gpu_pairs::launchPack(b,count);
                    checkCuda(cudaGetLastError());
                }
                if (!skipHostSparse && (!profileChunks || verify)) {
                    ws.hRows.reserve(std::max(1u, rows));
                    ws.hEntries.reserve(std::max(1u, nnz));
                    ws.rows.download(ws.hRows.ptr, rows);
                    if (nnz)
                        ws.entries.download(ws.hEntries.ptr, nnz);
                }
            }
            const double copied = trace ? CudaClockSeconds() : 0.0;
            const gpu_pairs::Result *res = ws.hResults.ptr;
            attempts += guarded;
            mixed += guarded && guarded < count;
            for (unsigned k = 0; k < count; ++k) {
                if (jobs[k].radius && res[k].bandRetry) {
                    // A long pair that accepted the second strip reports its
                    // first radius. Only escaping the last strip uses dense DP.
                    if (rolling && radius >= 96 && res[k].bandRetry == radius) ++widened;
                    else ++retries;
                }
                if (res[k].retry)
                    continue;
                const unsigned index = work[begin + k].index;
                const unsigned pathOffset = traceOffsets.empty() ? jobs[k].pathOffset : traceOffsets[k];
                const char *path = needPath && pathOffset != UINT_MAX ? ws.hPaths.ptr + pathOffset : nullptr;
                const bool hostSparse = needSparse && !skipHostSparse && (!profileChunks || verify);
                const unsigned *off = hostSparse ? ws.hRows.ptr + jobs[k].rows : nullptr;
                const gpu_pairs::Entry *ent = (hostSparse && res[k].nnz)
                    ? ws.hEntries.ptr + res[k].start : nullptr;
                if (verify && !fused) {
                    verifyPairHmmResult(seqs[pairs[index].a], seqs[pairs[index].b], res[k],
                        off, ent, path, jobs[k].radius != 0, needSparse, wantSpan);
                }
                store(index, jobs[k], res[k], off, ent, path);
            }
            auto *chunks = profileChunks;
            if (needSparse && keep && keep->model) {
                if (keep->nnz + nnz > keep->edgeLimit) {
                    if (keep->hostSkipped)
                        materializeRetainedToHost(*const_cast<MPCFlat *>(keep->model), *keep);
                    keep->clear();
                    skipHostSparse = false;
                } else {
                    chunks = &keep->chunks;
                }
            }
            if (chunks) {
                if (!slab) {
                    std::unique_ptr<SavedCsr> saved(new SavedCsr);
                    saved->entries.swap(ws.entries);
                    saved->rows.swap(ws.rows);
                    chunks->push_back(std::move(saved));
                    slab = chunks->back().get();
                }
                if (slab->sources.empty()) slab->sources.reserve(count);
                for (unsigned k = 0; k < count; ++k)
                    slab->sources.push_back({work[begin+k].index, slab->rowsUsed+jobs[k].rows,
                        slab->entriesUsed+res[k].start});
                slab->entriesUsed += nnz;
                slab->rowsUsed += rows;
                if (keep && chunks == &keep->chunks) {
                    keep->nnz += nnz;
                    keep->pairs += count;
                }
            }
            // A chunk becomes reusable only after its CSR storage has an owner.
            for (unsigned k = 0; k < count; ++k)
                if (!res[k].retry) done[work[begin+k].index] = 1;
            begin += count;
            if (trace) {
                kernel += after - before;
                transfer += copied - after;
                install += CudaClockSeconds() - copied;
            }
        }
        const unsigned nDone = unsigned(std::count(done.begin(), done.end(), 1));
        if (trace) {
            auto logTiming = CudaResidentWorker() ? Log : ProgressLog;
            logTiming("CUDA timing: pairs=%u total=%.4fs hmm_ea=%.4fs pack_copy=%.4fs install=%.4fs (band attempts=%u retries=%u)\n",
                nDone, CudaClockSeconds() - start, kernel, transfer, install, attempts, retries);
        }
        stats.attempts += attempts;
        stats.retries += retries;
        if (needSparse && attempts) {
            auto &stage = keep ? allStats.mpcBand :
                (mode == PairHmmMode::SmallCluster ? allStats.clusterBand : allStats.pprogBand);
            stage.attempts += attempts;
            stage.retries += retries;
            stage.wideAccepted += widened;
            stage.mixedBatches += mixed;
        }
    } catch (const std::runtime_error &e) {
        ReportCudaFallback("posterior batch", e.what());
        if (keep && keep->hostSkipped && keep->model)
            materializeRetainedToHost(*const_cast<MPCFlat *>(keep->model), *keep);
        if (keep)
            keep->clear();
    } catch (const std::bad_alloc &) {
        ReportCudaFallback("posterior batch", "host allocation failed");
        if (keep && keep->hostSkipped && keep->model)
            materializeRetainedToHost(*const_cast<MPCFlat *>(keep->model), *keep);
        if (keep)
            keep->clear();
    }
    stats.gpu += std::count(done.begin(), done.end(), byte(1));
}

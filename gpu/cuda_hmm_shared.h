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
#include <vector>

struct SeqTableCache {
    const Sequence * const *dataPtr = nullptr;
    std::size_t count = 0;
    const Sequence *firstSeq = nullptr;
    const Sequence *lastSeq = nullptr;
    std::vector<int> offsets;
    std::size_t totalLetters = 0;
    DeviceBuffer<byte> seq;
    DeviceBuffer<gpu_pairs::Edge> edges;

    void clear()
    {
        dataPtr = nullptr;
        count = 0;
        firstSeq = nullptr;
        lastSeq = nullptr;
        offsets.clear();
        totalLetters = 0;
        seq.clear();
        edges.clear();
    }
};

struct PairHmmWorkspace {
    DeviceBuffer<gpu_pairs::Model> model;
    DeviceBuffer<byte> seq;
    DeviceBuffer<gpu_pairs::Edge> edges;
    DeviceBuffer<float> expTable, matrix, boundary;
    DeviceBuffer<unsigned> rows, used;
    DeviceBuffer<gpu_pairs::Job> jobs;
    DeviceBuffer<gpu_pairs::Result> results;
    DeviceBuffer<gpu_pairs::Entry> entries;
    DeviceBuffer<char> paths;
    gpu_pairs::Model hostModel{};
    bool hasHostModel = false;
    SeqTableCache seqCache;

    CappedPinnedBuffer<gpu_pairs::Result> hResults;
    CappedPinnedBuffer<unsigned> hRows;
    CappedPinnedBuffer<gpu_pairs::Entry> hEntries;
    CappedPinnedBuffer<char> hPaths;

    void initExp()
    {
        if (expTable.ptr)
            return;
        std::vector<float> lut(5 * gpu_pairs::ExpScale + 1);
        float (*volatile hostExp)(float) = ::expf;
        for (unsigned k = 0; k < lut.size(); ++k)
            lut[k] = hostExp(-float(k) / gpu_pairs::ExpScale);
        expTable.upload(lut.data(), lut.size());
    }

    void releaseScratch()
    {
        model.clear();
        hasHostModel = false;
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
        seqCache.clear();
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
    DeviceBuffer<gpu_pairs::Entry> entries;
    DeviceBuffer<unsigned> rows;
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

struct ConsistencyWorkspace {
    DeviceBuffer<gpu_pairs::Link> links;
    DeviceBuffer<gpu_pairs::Neighbor> neighbors;
    DeviceBuffer<gpu_pairs::Term> terms;
    DeviceBuffer<float> a, b;
    DeviceBuffer<unsigned> ds, owner, weight, mate, active, bounds;
    DeviceBuffer<unsigned> termStarts[2];
    DeviceBuffer<unsigned> offsets, keys, ids, sortKeysOut, sortIdsOut;
    DeviceBuffer<byte> blocked, sortScratch;
    DeviceBuffer<gpu_pairs::CsrPair> descriptors;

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
        termStarts[0].clear();
        termStarts[1].clear();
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
void InitPairHmmExpTable();

const gpu_pairs::Model &syncPairHmmModel(PairHmmWorkspace &ws);
bool cudaGuardedPolicy();
void makePairHmmEdges(const ResidueSpan &s, const gpu_pairs::Model &p, gpu_pairs::Edge *out);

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
    if (nx <= 0 || ny <= 0 || nx > 8192 || ny > 8191)
        return false;
    if (std::uint64_t(nx) * std::uint64_t(ny) > 16ULL * 1024 * 1024)
        return false;
    return true;
}

inline bool usesCpuDiagonal(int nx, int ny)
{
    if (nx <= 256 && ny <= 256)
        return true;
    return nx >= 32 && ny >= 32 && nx <= 1024 && ny <= 1024;
}

inline unsigned rollingScratchFloats(int nx, int ny, bool band)
{
    const unsigned base = 8u * unsigned(ny + 1) + unsigned(nx);
    return band ? base + 10u * unsigned(nx + ny + 1) : base;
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
    bool allowBand, bool needSparse);

bool CudaPopulateBuildPostFromRetained(MPCFlat &m, const RetainedPosteriors &ret,
    const float *d_consProbs, const std::vector<unsigned> &edgeBase, bool hostAlreadyMaterialized);
const float *CudaGetCachedBuildPostDevicePtr();

struct NoopBatchStart {
    void operator()() const {}
};

template<class Store, class OnStart = NoopBatchStart>
void runPairHmmBatch(
    const std::vector<ResidueSpan> &seqs,
    const std::vector<IdPair> &pairs,
    std::vector<byte> &done,
    bool allowBand,
    bool needPath,
    bool needSparse,
    RetainedPosteriors *keep,
    Store store,
    unsigned minWorkPairs = 8,
    const SeqTableCache *preloaded = nullptr,
    const std::vector<const Sequence *> *preloadedInput = nullptr,
    OnStart onStart = NoopBatchStart{})
{
    if (!CudaDeviceEligible())
        return;
    const bool guarded = !needPath && allowBand;
    auto spanAt = [&](unsigned id) -> ResidueSpan {
        if (preloaded) {
            const Sequence *s = (*preloadedInput)[id];
            return {s->GetBytePtr(), s->GetLength()};
        }
        return seqs[id];
    };
    std::vector<int> offsets(preloaded ? 0 : seqs.size(), -1);
    std::vector<Prepared> work;
    work.reserve(pairs.size());
    std::size_t letters = 0;
    std::uint64_t workCells = 0;
    for (unsigned k = 0; k < pairs.size(); ++k) {
        const IdPair ids = pairs[k];
        const unsigned nx = spanAt(ids.a).len, ny = spanAt(ids.b).len;
        const bool fastDiag = fitsFastDiagonal(int(nx), int(ny));
        if (!fastDiag && !fitsRolling(int(nx), int(ny)))
            continue;
        int offA = 0, offB = 0;
        if (preloaded) {
            offA = preloaded->offsets[ids.a];
            offB = preloaded->offsets[ids.b];
        } else {
            for (unsigned i : {ids.a, ids.b}) {
                if (offsets[i] >= 0)
                    continue;
                if (letters + seqs[i].len > INT_MAX)
                    return;
                offsets[i] = int(letters);
                letters += seqs[i].len;
            }
            offA = offsets[ids.a];
            offB = offsets[ids.b];
        }
        const bool cpuDiag = usesCpuDiagonal(int(nx), int(ny));
        const bool band = guarded && cpuDiag && std::min(nx, ny) >= 160 && 5 * std::min(nx, ny) >= 3 * std::max(nx, ny);
        work.push_back({k, {offA, offB, int(nx), int(ny), 0, 0, 0, band, 0}, !fastDiag});
        workCells += std::uint64_t(nx + 1u) * (ny + 1u);
    }

    CudaRuntimeStats &allStats = CudaStats();
    CudaBatchStats &stats = needPath ? allStats.center : (needSparse ? allStats.post : allStats.score);
    stats.candidates += pairs.size();
    if (work.size() < minWorkPairs)
        return;
    if (!CudaForceGpuKernels()) {
        const unsigned effThreads = std::min(32u, std::max(1u, GetRequestedThreadCount()));
        const std::uint64_t minCells = std::uint64_t((keep && keep->model != nullptr) ? 2048u : 4096u) * effThreads;
        if (workCells < minCells)
            return;
    }

    onStart();

    const bool trace = getenv("MUSCLE_CUDA_TIMING") != nullptr;
    const double start = trace ? CudaClockSeconds() : 0.0;
    double kernel = 0.0, transfer = 0.0, install = 0.0;
    std::stable_sort(work.begin(), work.end(), [](const Prepared &a, const Prepared &b) {
        if (a.rolling != b.rolling) return !a.rolling;
        if (a.job.band != b.job.band) return !a.job.band;
        return a.job.ny / 32 < b.job.ny / 32;
    });

    try {
        PairHmmWorkspace &ws = pairHmmWorkspace();
        WaitCudaContextWarmup();
        ws.initExp();
        const gpu_pairs::Model &p = syncPairHmmModel(ws);
        if (!preloaded) {
            std::vector<byte> lettersHost(letters);
            std::vector<gpu_pairs::Edge> edges(letters);
            const int nSeqs = int(seqs.size());
            const int nThreads = int(std::max(1u, GetRequestedThreadCount()));
#pragma omp parallel for num_threads(nThreads) schedule(static) if(nSeqs >= 64 && nThreads > 1 && !omp_in_parallel())
            for (int i = 0; i < nSeqs; ++i) {
                if (offsets[i] >= 0) {
                    std::memcpy(lettersHost.data() + offsets[i], seqs[i].data, seqs[i].len);
                    makePairHmmEdges(seqs[i], p, edges.data() + offsets[i]);
                }
            }
            ws.seq.upload(lettersHost.data(), letters);
            ws.edges.upload(edges.data(), letters);
        }
        const byte *dSeq = preloaded ? preloaded->seq.ptr : ws.seq.ptr;
        const gpu_pairs::Edge *dEdges = preloaded ? preloaded->edges.ptr : ws.edges.ptr;
        done.assign(pairs.size(), 0);
        const bool verify = getenv("MUSCLE_CUDA_VERIFY") != nullptr;
        bool skipHostSparse = needSparse && !verify && keep && keep->model != nullptr && keep->skipHostDownload;
        if (skipHostSparse)
            keep->hostSkipped = true;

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
        std::size_t begin = 0;
        unsigned attempts = 0, retries = 0;
        while (begin < work.size()) {
            std::vector<gpu_pairs::Job> jobs;
            unsigned cells = 0, rows = 0, boundary = 0, pathBytes = 0;
            int maxX = 0, maxY = 0;
            const bool band = work[begin].job.band;
            const bool rolling = work[begin].rolling;
            while (begin + jobs.size() < work.size()) {
                const Prepared &cand = work[begin + jobs.size()];
                if (cand.rolling != rolling || cand.job.band != band)
                    break;
                gpu_pairs::Job j = cand.job;
                const std::uint64_t n = std::uint64_t(gpu_pairs::tiles(j.nx)) * gpu_pairs::tiles(j.ny) *
                    gpu_pairs::Tile * gpu_pairs::Tile;
                const std::uint64_t bNeed = rolling ? rollingScratchFloats(j.nx, j.ny, band)
                    : (band ? std::uint64_t(10 * (j.nx + j.ny + 1)) : 0ULL);
                if (!jobs.empty() && (std::uint64_t(cells) + n > maxCells ||
                    std::uint64_t(boundary) + bNeed > maxBoundaryFloats || jobs.size() == 8192))
                    break;
                j.cells = cells;
                j.rows = needSparse ? rows : 0;
                j.boundary = boundary;
                j.pathOffset = pathBytes;
                if (needPath)
                    pathBytes += j.nx + j.ny;
                boundary += unsigned(bNeed);
                jobs.push_back(j);
                cells += unsigned(n);
                if (needSparse)
                    rows += j.nx + 1;
                maxX = std::max(maxX, j.nx);
                maxY = std::max(maxY, j.ny);
            }
            const unsigned count = unsigned(jobs.size()), zero = 0;
            ws.jobs.upload(jobs.data(), count);
            ws.results.reserve(count);
            ws.matrix.reserve(cells);
            ws.boundary.reserve(std::max(1u, boundary));
            if (needSparse) {
                ws.rows.reserve(rows);
                ws.used.upload(&zero, 1);
            }
            if (needPath)
                ws.paths.reserve(std::max(1u, pathBytes));
            gpu_pairs::DeviceBatch b{ws.model.ptr, dSeq, dEdges, ws.expTable.ptr, ws.jobs.ptr,
                ws.matrix.ptr, needSparse ? ws.rows.ptr : nullptr, needSparse ? ws.used.ptr : nullptr,
                ws.results.ptr, nullptr, ws.boundary.ptr, needPath ? ws.paths.ptr : nullptr};
            const double before = trace ? CudaClockSeconds() : 0.0;
            if (rolling)
                gpu_pairs::launchRollingPosterior(b, count, maxY, band, needPath, needSparse);
            else
                gpu_pairs::launchPosterior(b, count, 32 * ((maxY + 32) / 32), maxX, band, needPath, needSparse);
            checkCuda(cudaGetLastError());

            unsigned nnz = 0;
            ws.hResults.reserve(count);
            if (!needSparse)
                ws.results.download(ws.hResults.ptr, count);
            else
                ws.used.download(&nnz, 1);
            const double after = trace ? CudaClockSeconds() : 0.0;

            if (needPath) {
                ws.hPaths.reserve(std::max(1u, pathBytes));
                if (pathBytes)
                    ws.paths.download(ws.hPaths.ptr, pathBytes);
            } else if (needSparse) {
                ws.entries.reserve(std::max(1u, nnz));
                b.entries = ws.entries.ptr;
                if (nnz) {
                    gpu_pairs::launchPack(b, count);
                    checkCuda(cudaGetLastError());
                }
                ws.results.download(ws.hResults.ptr, count);
                if (skipHostSparse && keep->nnz + nnz > keep->edgeLimit) {
                    materializeRetainedToHost(*const_cast<MPCFlat *>(keep->model), *keep);
                    keep->clear();
                    skipHostSparse = false;
                }
                for (unsigned k = 0; skipHostSparse && k < count; ++k) {
                    if (ws.hResults.ptr[k].retry) {
                        materializeRetainedToHost(*const_cast<MPCFlat *>(keep->model), *keep);
                        keep->clear();
                        skipHostSparse = false;
                    }
                }
                if (!skipHostSparse) {
                    ws.hRows.reserve(std::max(1u, rows));
                    ws.hEntries.reserve(std::max(1u, nnz));
                    ws.rows.download(ws.hRows.ptr, rows);
                    if (nnz)
                        ws.entries.download(ws.hEntries.ptr, nnz);
                }
            }
            const double copied = trace ? CudaClockSeconds() : 0.0;
            const gpu_pairs::Result *res = ws.hResults.ptr;
            for (unsigned k = 0; k < count; ++k) {
                if (band) {
                    ++attempts;
                    retries += res[k].bandRetry;
                }
                if (res[k].retry)
                    continue;
                const unsigned index = work[begin + k].index;
                const char *path = needPath ? ws.hPaths.ptr + jobs[k].pathOffset : nullptr;
                const unsigned *off = (needSparse && !skipHostSparse) ? ws.hRows.ptr + jobs[k].rows : nullptr;
                const gpu_pairs::Entry *ent = (needSparse && !skipHostSparse && res[k].nnz)
                    ? ws.hEntries.ptr + res[k].start : nullptr;
                if (verify) {
                    verifyPairHmmResult(spanAt(pairs[index].a), spanAt(pairs[index].b), res[k],
                        off, ent, path, allowBand, needSparse);
                }
                store(index, jobs[k], res[k], off, ent, path);
                done[index] = 1;
            }
            if (needSparse && keep && keep->model) {
                if (keep->nnz + nnz > keep->edgeLimit) {
                    if (keep->hostSkipped)
                        materializeRetainedToHost(*const_cast<MPCFlat *>(keep->model), *keep);
                    keep->clear();
                    skipHostSparse = false;
                } else {
                    std::unique_ptr<SavedCsr> saved(new SavedCsr);
                    for (unsigned k = 0; k < count; ++k)
                        saved->sources.push_back({work[begin + k].index, jobs[k].rows, res[k].start});
                    std::swap(saved->entries.ptr, ws.entries.ptr);
                    std::swap(saved->entries.capacity, ws.entries.capacity);
                    std::swap(saved->rows.ptr, ws.rows.ptr);
                    std::swap(saved->rows.capacity, ws.rows.capacity);
                    keep->chunks.push_back(std::move(saved));
                    keep->nnz += nnz;
                    keep->pairs += count;
                }
            }
            begin += count;
            if (trace) {
                kernel += after - before;
                transfer += copied - after;
                install += CudaClockSeconds() - copied;
            }
        }
        const unsigned nDone = unsigned(std::count(done.begin(), done.end(), 1));
        if (trace) {
            ProgressLog("CUDA timing: pairs=%u total=%.4fs hmm_ea=%.4fs pack_copy=%.4fs install=%.4fs (band attempts=%u retries=%u)\n",
                nDone, CudaClockSeconds() - start, kernel, transfer, install, attempts, retries);
        }
        stats.attempts += attempts;
        stats.retries += retries;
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

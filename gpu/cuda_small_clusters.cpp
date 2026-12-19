#include "cuda_hmm_shared.h"
#include "cuda_small_clusters.h"
#include "cuda_pprog.h"
#include "super4.h"
#include "sparseposttranspose.h"

thread_local CudaClusterPosts *g_CudaClusterPosts = nullptr;

namespace {
thread_local bool residentWorker = false;
thread_local size_t admittedClusterBytes = 0;
}
size_t CudaAdmittedClusterBytes()
{
    return admittedClusterBytes;
}
bool CudaResidentWorker()
{
    return residentWorker;
}
CudaClusterWorkerScope::CudaClusterWorkerScope(bool enabled, size_t admittedBytes) : active(enabled && !residentWorker)
{
    if (active) {
        EnsureCudaDeviceSelected();
        admittedClusterBytes = admittedBytes;
        residentWorker = true;
    }
}
CudaClusterWorkerScope::~CudaClusterWorkerScope()
{
    if (!active) return;
    CudaReleaseBuildPost(nullptr);
    ReleasePProgWorkspace();
    ReleasePairHmmWorkspace();
    residentWorker = false;
    admittedClusterBytes = 0;
}

unsigned CudaScoreWorkerLimit()
{
    // Budget independent score, traceback and posterior scratch for each stream.
    size_t freeBytes = 0, totalBytes = 0;
    if (CudaMemoryInfo(freeBytes, totalBytes) != cudaSuccess) return 0;
    const size_t slot = AdaptiveVramReserveBytes(totalBytes, 16, 1536, 5120);
    return unsigned(std::min<size_t>(GetCudaDeviceProfile().workerCap(true), freeBytes / slot));
}

// Retained buffers follow the high-water mark on each worker. Assign whole
// clusters to streams so the sum of these maxima fits the free-memory budget.
void CudaPlanClusterWorkers(Super4 &owner, const vector<uint> &order, const vector<uint64> &pairCounts,
    unsigned threads, vector<CudaClusterQueue> &queues)
{
    if (!CudaDeviceEligible() || threads < 2 || omp_get_dynamic() || order.size() < 2) return;
    size_t freeBytes = 0, totalBytes = 0;
    if (CudaMemoryInfo(freeBytes, totalBytes) != cudaSuccess) return;
    const uint64 budget = freeBytes-freeBytes/4;
    const uint64 base = GetCudaDeviceProfile().workerScratchBytes();
    struct Job { uint cluster; uint64 bytes, cost; };
    std::vector<Job> jobs;
    for (uint c : order) {
        const unsigned len = owner.m_ClusterMFAs[c]->GetMaxSeqLength();
        if (len > 1024 || pairCounts[c] > budget / 256 / (len+1ULL)) return;
        const uint64 rows = pairCounts[c]*(len+1ULL);
        jobs.push_back({c,base+rows*256,rows*(len+1)});
    }
    std::stable_sort(jobs.begin(),jobs.end(),[](const Job &a,const Job &b) { return a.bytes > b.bytes; });
    if (jobs.front().bytes >= budget) return;
    const uint64 floor = jobs.back().bytes;
    // Short queues benefit from another stream for their last few clusters.
    // Sustained teams leave more SMs per stream for the HMM and lookup kernels.
    const auto &profile = GetCudaDeviceProfile();
    const bool sustained = jobs.size() > 2 * profile.workerCap();
    const unsigned workers = std::min<uint64>({profile.workerCap(sustained),
        threads, jobs.size(), 1+(budget-jobs.front().bytes)/floor});
    if (workers < 2) return;
    queues.resize(workers);
    for (auto &queue : queues) queue.admittedBytes = floor;
    std::vector<uint64> load(workers,0);
    uint64 remaining = budget-workers*floor;
    for (const Job &job : jobs) {
        unsigned best = 0;
        for (unsigned w = 1; w < workers; ++w)
            if (load[w] < load[best] && job.bytes <= queues[w].admittedBytes+remaining) best = w;
        // The first worker already holds the largest cluster after the first assignment.
        const uint64 extra = std::max<uint64>(job.bytes,queues[best].admittedBytes)-queues[best].admittedBytes;
        remaining -= extra;
        queues[best].admittedBytes += extra;
        load[best] += job.cost;
        queues[best].clusters.push_back(job.cluster);
    }
    queues.erase(std::remove_if(queues.begin(),queues.end(),[](const auto &q) { return q.clusters.empty(); }),queues.end());
}

bool CudaHostClusterWorker()
{
    return g_CudaClusterPosts != nullptr;
}

size_t CudaAlignClusters(Super4 &owner, const vector<uint> &order,
    const vector<uint64> &pairCounts, size_t first, vector<CudaClusterPosts> &banks)
{
    const size_t maxPairs = GetCudaDeviceProfile().pairBatchSize()/2;
    size_t end = first;
    uint64 pairs = 0, rowBudget = 0;
    do {
        const uint c = order[end];
        const uint64 n = pairCounts[c], len = owner.m_ClusterMFAs[c]->GetMaxSeqLength();
        // Bound the resident host CSR window independently of the number of clusters.
        if (end > first && (pairs+n > maxPairs || rowBudget+n*len > maxPairs*512)) break;
        pairs += n;
        rowBudget += n*len;
        ++end;
    } while (end < order.size());
    if (pairs < 8 && !CudaForceGpuKernels()) return end;

    using namespace gpu_pairs;
    vector<ResidueSpan> seqs;
    vector<unsigned> residueStart(1, 0);
    vector<float> invSize;
    vector<IdPair> work;
    vector<pair<unsigned,unsigned>> locations;
    banks.resize(end-first);
    for (size_t k = first; k < end; ++k) {
        const uint c = order[k];
        MultiSequence &input = *owner.m_ClusterMFAs[c];
        auto &bank = banks[k-first];
        Derep derep;
        derep.m_Disable = owner.m_MPC.m_D.m_Disable;
        derep.Run(input,false);
        const unsigned base = unsigned(seqs.size());
        for (unsigned rep : derep.m_RepSeqIndexes) {
            const Sequence *s = input.GetSequence(rep);
            bank.reps.push_back(s);
            seqs.push_back(globalSeqSpan(s->GetLabel()));
            residueStart.push_back(residueStart.back() + s->GetLength());
            invSize.resize(residueStart.back(), 1.f / float(derep.m_RepSeqIndexes.size()));
        }
        bank.posts.resize(pairCounts[c]);
        bank.ea.resize(pairCounts[c]);
        unsigned local = 0;
        for (unsigned x = 0; x < bank.reps.size(); ++x)
            for (unsigned y = x+1; y < bank.reps.size(); ++y) {
                work.push_back({base+x,base+y});
                locations.emplace_back(unsigned(k-first),local++);
            }
        asserta(local == bank.posts.size());
    }
    const bool verify = CudaEnvFlag("MUSCLE_CUDA_VERIFY") || CudaEnvFlag("MUSCLE_CUDA_VERIFY_CONS");
    vector<byte> done;
    vector<Result> results(work.size());
    vector<std::unique_ptr<SavedCsr>> chunks;
    runPairHmmBatch(seqs,work,done,PairHmmMode::SmallCluster,false,true,nullptr,
        [&](unsigned k,const Job &job,const Result &result,
            const unsigned *rows,const Entry *entries,const char *) {
            const auto loc = locations[k];
            auto &bank = banks[loc.first];
            results[k] = result;
            bank.ea[loc.second] = result.score/std::min(job.nx,job.ny);
            if (rows) {
                bank.posts[loc.second].reset(new MySparseMx);
                assignSparsePost(*bank.posts[loc.second],job,result,rows,entries);
            }
        }, 8, NoopBatchStart{}, false, &chunks);
    if (chunks.empty()) return end;
    try {
        vector<unsigned> edgeBase(work.size()+1);
        uint64 totalEdges = 0;
        for (unsigned k = 0; k < work.size(); ++k) {
            totalEdges += results[k].nnz;
            edgeBase[k+1] = unsigned(totalEdges);
        }
        const unsigned edges = edgeBase.back(), residues = residueStart.back();
        const unsigned iterations = owner.m_MPC.m_ConsistencyIterCount;
        const bool consistent = totalEdges <= INT_MAX/2 && edges && (iterations == 2 || iterations == 3) &&
            done.size() == work.size() && std::find(done.begin(),done.end(),0) == done.end();
        auto &ws = consWorkspace();
        auto describe = [&](const SavedCsr &chunk) {
            vector<CsrPair> pairs;
            pairs.reserve(chunk.sources.size());
            for (const auto &src : chunk.sources) {
                const auto ids = work[src.pair];
                pairs.push_back({residueStart[ids.a],residueStart[ids.b],seqs[ids.a].len,
                    src.rows,src.entries,edgeBase[src.pair],seqs[ids.b].len});
            }
            ws.descriptors.upload(pairs.data(),pairs.size());
        };
        if (consistent) {
            ws.links.reserve(edges);
            ws.neighbors.reserve(2*edges);
            ws.ds.reserve(residues+1);
            ws.a.reserve(edges);
            ws.b.reserve(edges);
            ws.keys.reserve(2*edges);
            ws.ids.reserve(2*edges);
            ws.sortKeysOut.reserve(2*edges);
            ws.sortIdsOut.reserve(2*edges);
            Graph g{};
            g.links = ws.links.ptr;
            g.neighbors = ws.neighbors.ptr;
            g.offsets = ws.ds.ptr;
            g.residues = residues;
            for (const auto &chunk : chunks) {
                describe(*chunk);
                indexCsr(g,ws.descriptors.ptr,unsigned(chunk->sources.size()),chunk->rows.ptr,
                    chunk->entries.ptr,ws.a.ptr,ws.keys.ptr,ws.ids.ptr);
                checkCuda(cudaGetLastError());
            }
            ws.sortScratch.reserve(sortNeighborsTempBytes(edges,residues));
            sortNeighbors(g,edges,ws.keys.ptr,ws.ids.ptr,ws.sortKeysOut.ptr,ws.sortIdsOut.ptr,
                ws.sortScratch.ptr,ws.sortScratch.capacity,ws.ds.ptr);
            DeviceBuffer<float> inv;
            inv.upload(invSize.data(),residues);
            for (unsigned k = 0; k < iterations; ++k) {
                runClusterIteration(g,inv.ptr,ws.a.ptr,ws.b.ptr,edges);
                ws.a.swap(ws.b);
            }
            checkCuda(cudaGetLastError());
        }
        auto &host = pairHmmWorkspace();
        for (const auto &chunk : chunks) {
            if (consistent) {
                describe(*chunk);
                replaceCsrProbabilities(ws.descriptors.ptr,unsigned(chunk->sources.size()),
                    chunk->rows.ptr,chunk->entries.ptr,ws.a.ptr);
                checkCuda(cudaGetLastError());
            }
            unsigned rows = 0, nnz = 0;
            for (const auto &src : chunk->sources) {
                if (!done[src.pair]) continue;
                rows = std::max(rows,src.rows+seqs[work[src.pair].a].len+1);
                nnz = std::max(nnz,src.entries+results[src.pair].nnz);
            }
            host.hRows.reserve(std::max(1u,rows));
            host.hEntries.reserve(std::max(1u,nnz));
            chunk->rows.download(host.hRows.ptr,rows);
            chunk->entries.download(host.hEntries.ptr,nnz);
            for (const auto &src : chunk->sources) {
                const unsigned k = src.pair;
                if (!done[k]) continue;
                const auto loc = locations[k];
                auto &bank = banks[loc.first];
                const Entry *entries = results[k].nnz ? host.hEntries.ptr + src.entries : nullptr;
                if (verify && consistent) {
                    if (bank.expected.empty()) bank.expected.resize(bank.posts.size());
                    auto &values = bank.expected[loc.second];
                    values.reserve(results[k].nnz);
                    for (unsigned j = 0; j < results[k].nnz; ++j) values.push_back(entries[j].p);
                    // With CONS-only verification the normal CPU posterior loop
                    // supplies the original bank before comparing consistency.
                    continue;
                }
                Job job{};
                job.nx = seqs[work[k].a].len;
                job.ny = seqs[work[k].b].len;
                bank.posts[loc.second].reset(new MySparseMx);
                assignSparsePost(*bank.posts[loc.second],job,results[k],host.hRows.ptr+src.rows,entries);
            }
        }
        if (consistent) {
            for (auto &bank : banks) {
                bank.consistent = bank.reps.size() >= 3;
                if (bank.consistent) CudaStats().directConsPasses += iterations;
            }
        }
    } catch (const std::exception &e) {
        // Discard the whole window if a transfer fails between the two banks.
        banks.clear();
        ReportCudaFallback("cluster posteriors",e.what());
    }
    return end;
}

void CudaTakeClusterPosts(MPCFlat &m, vector<byte> &done, uint &completed)
{
    auto &bank = *g_CudaClusterPosts;
    asserta(bank.reps.size() == m.GetSeqCount() && bank.posts.size() == m.m_Pairs.size());
    for (unsigned i = 0; i < bank.reps.size(); ++i) asserta(bank.reps[i] == m.GetSequence(i));
    done.assign(bank.posts.size(),0);
    for (unsigned k = 0; k < bank.posts.size(); ++k) {
        if (!bank.posts[k]) continue;
        const auto ends = m.GetPair(k);
        auto *&dst = (*m.m_ptrSparsePosts)[k];
        delete dst;
        dst = bank.posts[k].release();
        dst->m_X = m.GetBytePtr(ends.first);
        dst->m_Y = m.GetBytePtr(ends.second);
        m.m_DistMx[ends.first][ends.second] = m.m_DistMx[ends.second][ends.first] = bank.ea[k];
        done[k] = 1;
        ++completed;
    }
}

bool CudaTakeClusterConsistency(MPCFlat &m)
{
    auto &bank = *g_CudaClusterPosts;
    if (!bank.consistent) return false;
    if (!bank.expected.empty()) {
        for (unsigned iter = 0; iter < m.m_ConsistencyIterCount; ++iter) m.ConsIter(iter);
        for (unsigned p = 0; p < bank.expected.size(); ++p) {
            const auto &mx = m.GetSparsePost(p);
            const auto &expected = bank.expected[p];
            if (mx.m_Offsets[mx.m_LX] != expected.size())
                Die("CUDA cluster consistency support mismatch on pair %u",p);
            for (unsigned j = 0; j < expected.size(); ++j)
                if (mx.GetProb_Offset(j) != expected[j])
                    Die("CUDA cluster consistency mismatch on pair %u entry %u",p,j);
        }
    } else if (m.m_RefineIterCount >= 8) {
        for (unsigned p = 0; p < bank.posts.size(); ++p) {
            const auto &mx = m.GetSparsePost(p);
            auto &spare = m.GetUpdatedSparsePost(p);
            ReserveSparseRows(spare,std::max(mx.m_LX,mx.m_LY));
            spare.AllocVec(mx.m_Offsets[mx.m_LX]);
        }
    }
    return true;
}

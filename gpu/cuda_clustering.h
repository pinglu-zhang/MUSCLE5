#pragma once
#include "hmmbatchavx2.h"
#include "cuda_pairs.h"

#if MUSCLE_HMM_SIMD && defined(__AVX2__)
struct CudaClusterResult {
    bool done = false;
    float ea = 0;
    AlnSpanStats span;
    string path;
};

// Output positions refer to the incoming task order. The caller owns policy,
// threshold tests, ranking, and commit order.
void CudaClusterScores(const BatchHmmTask *tasks, size_t n, bool batch8, bool spans,
    bool trace, vector<CudaClusterResult> &results, float minPathEA = -1.f, bool waitForDevice = false);

size_t CudaScoreBatchSize();

template<bool WantSpan, class Save>
void ScoreCudaBatchHmmTasks(BatchHmmTask *tasks, size_t count, uint threads, Save save)
{
    if (!CudaBatchDeviceEligible() || !count || (count < 8 && !CudaForceGpuKernels())) {
        ScoreBatchHmmTasks<WantSpan>(tasks, count, threads, save);
        return;
    }
    // A zero length makes BatchHmmScratch::Score decline its entire original
    // eight-lane packet. Preserve the host packetization in that case.
    for (size_t k = 0; k < count; ++k)
        if (!tasks[k].X->GetLength() || !tasks[k].Y->GetLength()) {
            ScoreBatchHmmTasks<WantSpan>(tasks, count, threads, save);
            return;
        }
    for (size_t first = 0; first < count; ) {
        const size_t n = std::min(CudaScoreBatchSize(), count-first);
        BatchHmmTask *chunk = tasks+first;
        vector<CudaClusterResult> results;
        CudaClusterScores(chunk, n, true, WantSpan, false, results);
        if (results.empty()) {
            ScoreBatchHmmTasks<WantSpan>(chunk, n, threads, save);
        } else {
            vector<BatchHmmTask> missed;
            for (size_t k = 0; k < n; ++k) {
                const auto &t = chunk[k];
                const auto &r = results[k];
                if (r.done) save(t.slot,r.ea,t.X->GetLength(),t.Y->GetLength(),r.span);
                else missed.push_back(t);
            }
            ScoreBatchHmmTasks<WantSpan>(missed.data(), missed.size(), threads, save);
        }
        first += n;
    }
}
#endif

class UClust;
class EACluster;
class USorter;
void CudaClusterFragments(UClust &u, const std::vector<unsigned> &queries,
    const std::vector<std::vector<unsigned>> &ranks, bool packets, float minEA);
void CudaRefineMemberPaths(UClust &u, const USorter &index, const std::vector<unsigned> &length);
bool CudaRunUClust(UClust &u, const std::vector<unsigned> &order, unsigned maxRejects);
bool CudaRunEACluster(EACluster &ec, float minEA);

struct CudaShardTrial {
    unsigned target = 0;
    float scalar = -1.f, batch = -1.f;
    std::string path;
};
void CudaShardWordOverlaps(const std::vector<std::vector<unsigned>> &words, unsigned dictSize,
    std::vector<unsigned> &overlaps, std::vector<unsigned> &packed);
void CudaPrefetchShard(const MultiSequence &input, const std::vector<unsigned> &queries,
    const std::vector<std::vector<unsigned>> &targets, const std::vector<float> &minEA,
    bool batchHmm, std::vector<std::vector<CudaShardTrial>> &out);

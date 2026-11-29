#pragma once
#include "muscle.h"
#include "cuda_pairs.h"
#include "cuda_usorter.h"

extern bool g_UseCudaBackend;
bool ActivateCudaRuntime();

bool DispatchCudaMpc(MPCFlat &model, vector<byte> &done, unsigned &completed);
bool DispatchCudaProfile(const string &progress, const MultiSequence &left,
    const MultiSequence &right, const vector<unsigned> &rows,
    const vector<unsigned> &columns, vector<MySparseMx *> &posts,
    vector<byte> &done, int &completed, float &sumEA);

// Ranking and hit selection stay in the original centroid loop. Each OpenMP
// worker consumes only the results for its own query, in the original order.
class CudaCentroidBatch {
public:
    template<class Trials>
    CudaCentroidBatch(const vector<const Sequence *> &sequences,
        const vector<unsigned> &order, unsigned first, unsigned count, const Trials &trials)
    {
        if (!CudaDeviceEligible())
            return;
        vector<pair<unsigned, unsigned>> ranked;
        offsets_.reserve(count);
        for (unsigned j = 0; j < count; ++j) {
            offsets_.push_back(unsigned(ranked.size()));
            for (unsigned target : trials[j].Tried)
                ranked.emplace_back(order[first + j], target);
        }
        CudaCentroidTrials(sequences, ranked, done_, scores_, paths_);
        needsCpuWorkers_ = done_.empty() || find(done_.begin(), done_.end(), 0) != done_.end();
    }

    bool needsCpuWorkers() const { return needsCpuWorkers_; }
    bool take(unsigned query, unsigned trial, float &score, string &path);

private:
    vector<unsigned> offsets_;
    vector<byte> done_;
    vector<float> scores_;
    vector<string> paths_;
    bool needsCpuWorkers_ = true;
};

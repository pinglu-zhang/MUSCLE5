#pragma once
#include "mpcflat.h"
#include <memory>

class Super4;

struct CudaClusterPosts {
    vector<const Sequence *> reps;
    vector<std::unique_ptr<MySparseMx>> posts;
    vector<float> ea;
    bool consistent = false;
    vector<vector<float>> expected;
};

// A worker consumes only the bank supplied for its current MPCFlat::Run.
extern thread_local CudaClusterPosts *g_CudaClusterPosts;
size_t CudaAlignClusters(Super4 &owner, const vector<uint> &order,
    const vector<uint64> &pairCounts, size_t first, vector<CudaClusterPosts> &banks);
void CudaTakeClusterPosts(MPCFlat &model, vector<byte> &done, uint &completed);
bool CudaTakeClusterConsistency(MPCFlat &model);

// A worker processes whole clusters in an OpenMP team with private device state.
struct CudaClusterWorkerScope {
    explicit CudaClusterWorkerScope(bool active = true, size_t admittedBytes = 0);
    CudaClusterWorkerScope(const CudaClusterWorkerScope &) = delete;
    CudaClusterWorkerScope &operator=(const CudaClusterWorkerScope &) = delete;
    ~CudaClusterWorkerScope();
private:
    bool active;
};
struct CudaClusterQueue {
    vector<uint> clusters;
    size_t admittedBytes = 0;
};
void CudaPlanClusterWorkers(Super4 &owner, const vector<uint> &order, const vector<uint64> &pairCounts,
    unsigned threads, vector<CudaClusterQueue> &queues);
unsigned CudaScoreWorkerLimit();

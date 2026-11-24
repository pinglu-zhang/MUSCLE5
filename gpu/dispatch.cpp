#include "dispatch.h"
#include "mpcflat.h"

extern bool opt_gpu, optused_gpu;
bool g_UseCudaBackend = false;

// The stock parser also handles --gpu and options read from a file.
void ParseBackendOptions(int argc, char **argv)
{
    MyCmdLine(argc, argv);
    if (opt_gpu && (optset_align || optset_super5)) {
        optused_gpu = true;
        if (!ActivateCudaRuntime())
            Die("Cannot register CUDA runtime cleanup");
        g_UseCudaBackend = true;
        WarmCudaInput();
    }
}

void FinishBackendOptions(bool all)
{
    if (g_UseCudaBackend)
        ReportCudaPairs();
    CheckUsedOpts(all);
}

void LoadBackendInput(MultiSequence &sequences)
{
    LoadInput(sequences);
    if (g_UseCudaBackend)
        WarmCudaPairs(sequences.GetSeqCount());
}

bool DispatchCudaMpc(MPCFlat &model, vector<byte> &done, unsigned &completed)
{
    const unsigned pairs = unsigned(model.m_Pairs.size());
    if (pairs < 64 || !CudaProfileEnabled())
        return false;
    ProgressStep(0, pairs, "Calc posteriors");
    CudaMpcPosteriors(model, done);
    completed = unsigned(count(done.begin(), done.end(), byte(1)));
    if (completed != pairs)
        return false;
    ProgressStep(pairs - 1, pairs, "Calc posteriors");
    return true;
}

bool DispatchCudaProfile(const string &progress, const MultiSequence &left,
    const MultiSequence &right, const vector<unsigned> &rows,
    const vector<unsigned> &columns, vector<MySparseMx *> &posts,
    vector<byte> &done, int &completed, float &sumEA)
{
    const unsigned pairs = unsigned(rows.size());
    if (pairs < 64 || !CudaProfileEnabled())
        return false;
    const unsigned lo = min(left.GetSeqCount(), right.GetSeqCount());
    const unsigned hi = max(left.GetSeqCount(), right.GetSeqCount());
    ProgressStep(0, pairs, "%s [%u x %u, %u pairs]", progress.c_str(), lo, hi, pairs);
    vector<float> scores;
    CudaProfilePosteriors(left, right, rows, columns, posts, scores, done);
    for (float score : scores)
        sumEA += score;
    completed = int(count(done.begin(), done.end(), byte(1)));
    if (unsigned(completed) != pairs)
        return false;
    ProgressStep(pairs - 1, pairs, "%s [%u x %u, %u pairs]", progress.c_str(), lo, hi, pairs);
    return true;
}

bool CudaCentroidBatch::take(unsigned query, unsigned trial, float &score, string &path)
{
    if (done_.empty())
        return false;
    const unsigned index = offsets_[query] + trial;
    if (!done_[index])
        return false;
    score = scores_[index];
    path.swap(paths_[index]);
    return true;
}

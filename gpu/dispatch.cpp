#include "dispatch.h"
#include "mpcflat.h"
#include <algorithm>
#include <cstdlib>

extern bool opt_gpu, optused_gpu;
extern uint opt_gpu_device;
extern bool optset_gpu_device, optused_gpu_device;
extern uint opt_replicates;
extern bool optset_replicates;
extern string opt_perm;
extern bool optset_perm;
bool g_UseCudaBackend = false;

namespace {

bool EnsureCudaRuntimeActivated()
{
    static bool activated = false;
    if (!activated) {
        if (!ActivateCudaRuntime())
            return false;
        activated = true;
    }
    return true;
}

bool HasForceCudaEnv()
{
    return getenv("MUSCLE_CUDA_VERIFY") != nullptr ||
        getenv("MUSCLE_CUDA_VERIFY_CONS") != nullptr ||
        getenv("MUSCLE_CUDA_FORCE_CLUST") != nullptr ||
        getenv("MUSCLE_CUDA_FORCE_BUILDPOST") != nullptr;
}

bool ShouldActivateCudaForInput(const MultiSequence &sequences)
{
    const unsigned n = sequences.GetSeqCount();
    if (n < 2)
        return false;
    if (HasForceCudaEnv())
        return true;

    std::uint64_t totalLetters = 0;
    unsigned maxLen = 0;
    for (unsigned i = 0; i < n; ++i) {
        const unsigned len = sequences.GetSeqLength(i);
        totalLetters += len;
        if (len > maxLen)
            maxLen = len;
    }
    const std::uint64_t avgLen = totalLetters / n;
    const unsigned effThreads = std::min(32u, std::max(1u, GetRequestedThreadCount()));
    std::uint64_t repMult = 1ULL;
    if (optset_replicates && opt_replicates > 0)
        repMult = opt_replicates;
    else if (optset_stratified)
        repMult = 16ULL;
    else if (optset_diversified)
        repMult = 100ULL;
    else if (optset_perm && opt_perm == "all")
        repMult = 4ULL;

    const std::uint64_t cellUnit = (avgLen + 1ULL) * (avgLen + 1ULL);
    if (optset_super5) {
        const std::uint64_t estCells = 32ULL * std::uint64_t(n) * cellUnit * repMult;
        return n >= 32u && (estCells >= 100000000ULL * effThreads || maxLen >= 200u);
    }
    const std::uint64_t pairs = (std::uint64_t(n) * (n - 1ULL)) / 2ULL;
    const std::uint64_t estCells = pairs * cellUnit * repMult;
    return (n >= 12u && estCells >= 4500000ULL * effThreads) || (n >= 8u && maxLen >= 512u);
}

} // namespace

// The stock parser also handles --gpu and options read from a file.
void ParseBackendOptions(int argc, char **argv)
{
    MyCmdLine(argc, argv);
    if (optset_gpu_device)
        optused_gpu_device = true;
    if (opt_gpu && (optset_align || optset_super5))
        optused_gpu = true;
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
    if (!opt_gpu || (!optset_align && !optset_super5))
        return;

    const bool useGpu = ShouldActivateCudaForInput(sequences);
    if (!useGpu && !optset_gpu_device)
        return;

    if (!EnsureCudaRuntimeActivated())
        Die("Cannot register CUDA runtime cleanup");
    if (optset_gpu_device)
        SetCudaDeviceId(int(opt_gpu_device));
    ConfigureCudaWorkload(sequences);
    if (useGpu)
        g_UseCudaBackend = true;
}

bool DispatchCudaMpc(MPCFlat &model, vector<byte> &done, unsigned &completed)
{
    const unsigned pairs = unsigned(model.m_Pairs.size());
    if (pairs < 16 || !CudaProfileEnabled())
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
    if (pairs < 16 || !CudaProfileEnabled())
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

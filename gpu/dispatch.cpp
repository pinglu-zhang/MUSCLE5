#include "dispatch.h"
#include "mega.h"
#include "mpcflat.h"
#include <algorithm>
#include <cstdlib>
#include <cstdint>
#include <limits>

extern bool opt_gpu, optused_gpu;
extern uint opt_gpu_device;
extern bool optset_gpu_device, optused_gpu_device;
extern uint opt_replicates;
extern bool optset_replicates;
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

std::uint64_t mulSat64(std::uint64_t a, std::uint64_t b)
{
    constexpr auto limit = std::numeric_limits<std::uint64_t>::max();
    return b && a > limit / b ? limit : a * b;
}

bool ShouldActivateCudaForInput(const MultiSequence &sequences)
{
    const unsigned n = sequences.GetSeqCount();
    if (n < 2)
        return false;
    if (HasForceCudaEnv())
        return true;

    constexpr auto limit = std::numeric_limits<std::uint64_t>::max();
    std::uint64_t totalLength = 0, pairCells = 0, shortLength = 0, shortCells = 0;
    for (unsigned i = 0; i < n; ++i) {
        const std::uint64_t length = std::uint64_t(sequences.GetSeqLength(i)) + 1;
        pairCells += std::min(mulSat64(totalLength, length), limit - pairCells);
        totalLength += length;
        if (length <= 1024) {
            shortCells += std::min(mulSat64(shortLength, length), limit - shortCells);
            shortLength += length;
        }
    }
    const unsigned threads = std::min(32u, std::max(1u, GetRequestedThreadCount()));
    if (optset_super5) {
        // Most pairs in a large Super5 job are scored in local subclusters.
        // Count distinct partners; a single long outlier does not pair with itself.
        const unsigned partners = std::min(std::max(1u, n / 16), 255u);
        return n >= 32 && mulSat64(pairCells / (n - 1), partners) >= 65000000ULL * threads;
    }

    std::uint64_t replicates = optset_replicates ? opt_replicates :
        (optset_stratified ? 4u : (optset_diversified ? 100u : 1u));
    if (optset_stratified && replicates != 1)
        replicates *= 4;
    const std::uint64_t pairs = std::uint64_t(n) * (n - 1) / 2;
    // A short queue of long rolling pairs underfills the A100. The CPU's
    // long-sequence SIMD path amortizes its scratch within each worker.
    if (pairs < 16u * threads && shortCells < pairCells / 2)
        return false;
    const auto workers = std::min<std::uint64_t>(threads, std::max<std::uint64_t>(1, pairs / 2));
    const std::uint64_t cellsPerWorker = n < 96 ? 14000000ULL : 4500000ULL;
    return n >= 8 && mulSat64(pairCells, replicates) >= cellsPerWorker * workers;
}

} // namespace

// The stock parser also handles --gpu and options read from a file.
void ParseBackendOptions(int argc, char **argv)
{
    MyCmdLine(argc, argv);
    if (optset_align || optset_super5) {
        if (opt_gpu)
            optused_gpu = true;
        if (optset_gpu_device)
            optused_gpu_device = true;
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
    // When -minsuper delegates from cmd_align() to cmd_super5(), wait for the super5 load.
    if (optset_minsuper && !optset_super5 && sequences.GetSeqCount() >= opt(minsuper))
        return;
    if (!opt_gpu || (!optset_align && !optset_super5))
        return;

    const int devId = optset_gpu_device ? int(opt_gpu_device) : 0;
    if (Mega::m_Loaded) {
        ProgressLog("GPU: skipped (-mega profile inputs use CPU)\n");
        if (optset_gpu_device) {
            if (!EnsureCudaRuntimeActivated())
                Die("Cannot register CUDA runtime cleanup");
            ConfigureCudaBackend(devId, true, false);
        }
        return;
    }

    const bool useGpu = ShouldActivateCudaForInput(sequences);
    if (!useGpu) {
        ProgressLog("GPU: skipped (workload below GPU threshold, using CPU)\n");
        if (!optset_gpu_device)
            return;
        if (!EnsureCudaRuntimeActivated())
            Die("Cannot register CUDA runtime cleanup");
        ConfigureCudaBackend(devId, true, false);
        return;
    }

    if (!EnsureCudaRuntimeActivated())
        Die("Cannot register CUDA runtime cleanup");
    if (ConfigureCudaBackend(devId, optset_gpu_device, true))
        g_UseCudaBackend = true;
}

bool DispatchCudaMpc(MPCFlat &model, vector<byte> &done, unsigned &completed)
{
    const unsigned pairs = unsigned(model.m_Pairs.size());
    if (!pairs || !CudaProfileEnabled() || (pairs < 16 && !CudaForceGpuKernels()))
        return false;
    CudaMpcPosteriors(model, done, !CudaResidentWorker());
    completed = unsigned(count(done.begin(), done.end(), byte(1)));
    if (completed != pairs)
        return false;
    if (!CudaResidentWorker()) ProgressStep(pairs - 1, pairs, "Calc posteriors");
    return true;
}

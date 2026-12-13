#include "cuda_core.h"
#include "muscle.h"
#include "mega.h"
#include "cuda_pairs.h"
#include "cuda_hmm_shared.h"
#include "cuda_usorter.h"
#include "cuda_transaln.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <future>
#include <unistd.h>
#include <mutex>
#include <system_error>
#include <unordered_set>

extern bool opt_gpu, optused_gpu;

#if !defined(__GNUC__) || defined(__clang__) || !defined(__AVX2__) || !defined(__FMA__) || !defined(__FAST_MATH__)
#error "The CUDA protein backend requires the GCC AVX2/FMA fast-math CPU reference build"
#endif

namespace {

int g_CudaDeviceId = 0;
thread_local int selectedCudaDevice = -1;
bool g_CudaDeviceEligible = false;
std::atomic<bool> g_CudaContextStarted{false};
std::atomic<bool> g_CudaDeviceValidated{false};

std::shared_future<cudaError_t> &contextWarmup()
{
    static std::shared_future<cudaError_t> ready;
    return ready;
}

std::mutex &fallbackMutex()
{
    static std::mutex m;
    return m;
}

std::unordered_set<std::string> &warnedFallbackStages()
{
    static std::unordered_set<std::string> stages;
    return stages;
}

void startCudaContextWarmup()
{
    if (!opt(gpu) || contextWarmup().valid())
        return;
    const int devId = g_CudaDeviceId;
    try {
        contextWarmup() = std::async(std::launch::async, [devId] {
            int devCount = 0;
            const auto cntStatus = cudaGetDeviceCount(&devCount);
            if (cntStatus != cudaSuccess)
                return cntStatus;
            if (devId < 0 || devId >= devCount)
                return cudaErrorInvalidDevice;
            g_CudaDeviceValidated.store(true, std::memory_order_relaxed);
            const auto status = cudaSetDevice(devId);
            if (status != cudaSuccess)
                return status;
            selectedCudaDevice = devId;
            g_CudaContextStarted.store(true, std::memory_order_relaxed);
            return cudaSuccess;
        }).share();
    } catch (const std::system_error &) {
    }
}

} // namespace

double CudaClockSeconds()
{
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool CudaForceGpuKernels()
{
    static const int cached = [] {
        return (getenv("MUSCLE_CUDA_VERIFY") != nullptr ||
            getenv("MUSCLE_CUDA_VERIFY_CONS") != nullptr ||
            getenv("MUSCLE_CUDA_FORCE_CLUST") != nullptr ||
            getenv("MUSCLE_CUDA_FORCE_BUILDPOST") != nullptr) ? 1 : 0;
    }();
    return cached != 0;
}

int GetCudaDeviceId()
{
    return g_CudaDeviceId;
}

void SetCudaDeviceId(int deviceId)
{
    g_CudaDeviceId = deviceId;
    g_CudaDeviceValidated.store(false, std::memory_order_relaxed);
}

void EnsureCudaDeviceSelected()
{
    if (selectedCudaDevice == g_CudaDeviceId &&
        g_CudaDeviceValidated.load(std::memory_order_relaxed))
        return;
    if (!g_CudaDeviceValidated.load(std::memory_order_relaxed)) {
        int devCount = 0;
        checkCuda(cudaGetDeviceCount(&devCount));
        if (g_CudaDeviceId < 0 || g_CudaDeviceId >= devCount)
            Die("Invalid -gpu_device %d (available CUDA devices: %d)", g_CudaDeviceId, devCount);
        g_CudaDeviceValidated.store(true, std::memory_order_relaxed);
    }
    checkCuda(cudaSetDevice(g_CudaDeviceId));
    selectedCudaDevice = g_CudaDeviceId;
    g_CudaContextStarted.store(true, std::memory_order_relaxed);
}

const CudaDeviceProfile &GetCudaDeviceProfile()
{
    // ConfigureCudaBackend is entered after ActivateCudaRuntime and selects
    // one device for the command, including all subsequent worker threads.
    static const CudaDeviceProfile profile = [] {
        CudaDeviceProfile p;
        checkCuda(cudaGetDeviceProperties(&p.hardware, GetCudaDeviceId()));
        p.budgetBytes = p.hardware.totalGlobalMem;
        const char *cap = std::getenv("MUSCLE_CUDA_VRAM_CAP_MIB");
        if (cap && *cap && cap[std::strspn(cap, "0123456789")] == '\0') {
            const auto mib = std::strtoull(cap, nullptr, 10);
            if (mib && mib <= (p.budgetBytes >> 20))
                p.budgetBytes = std::size_t(mib) << 20;
        }
        return p;
    }();
    return profile;
}

cudaError_t CudaMemoryInfo(std::size_t &freeBytes, std::size_t &totalBytes)
{
    EnsureCudaDeviceSelected();
    const cudaError_t status = cudaMemGetInfo(&freeBytes, &totalBytes);
    if (status == cudaSuccess) {
        const std::size_t used = totalBytes - std::min(freeBytes, totalBytes);
        totalBytes = std::min(totalBytes, GetCudaDeviceProfile().budgetBytes);
        freeBytes = totalBytes - std::min(totalBytes, used);
    }
    return status;
}

std::size_t CudaHostPageSize()
{
    static const long bytes = sysconf(_SC_PAGESIZE);
    return bytes > 0 ? size_t(bytes) : 4096u;
}

bool CudaHasStreamOrderedAllocator()
{
#if CUDART_VERSION >= 11020
    // The command selects a single device before any workspace is allocated.
    static const bool supported = [] {
        int pools = 0;
        if (cudaDeviceGetAttribute(&pools,cudaDevAttrMemoryPoolsSupported,GetCudaDeviceId()) != cudaSuccess || !pools) {
            cudaGetLastError();
            return false;
        }
        // Traceback synchronizes between joins. Keep enough pool backing for
        // the next HMM batch, scaled to the selected device's capacity.
        cudaMemPool_t pool;
        size_t freeBytes = 0, totalBytes = 0;
        if (cudaDeviceGetDefaultMemPool(&pool, GetCudaDeviceId()) == cudaSuccess &&
            CudaMemoryInfo(freeBytes, totalBytes) == cudaSuccess) {
            std::uint64_t threshold = totalBytes <= (16ULL << 30)
                ? std::min<std::uint64_t>(2ULL << 30, freeBytes / 4)
                : freeBytes * 2 / 3;
            if (cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold) != cudaSuccess)
                cudaGetLastError();
        }
        return true;
    }();
    return supported;
#else
    return false;
#endif
}

void NoteCudaContextActive()
{
    g_CudaContextStarted.store(true, std::memory_order_relaxed);
}

bool CudaContextActive()
{
    return g_CudaContextStarted.load(std::memory_order_relaxed);
}

bool HasCudaContextWarmup()
{
    return contextWarmup().valid();
}

bool PollCudaContextWarmupOk()
{
    if (!contextWarmup().valid())
        return true;
    return contextWarmup().get() == cudaSuccess;
}

void WaitCudaContextWarmup()
{
    if (contextWarmup().valid())
        checkCuda(contextWarmup().get());
}

bool CudaProfileEnabled()
{
    return (!omp_in_parallel() || CudaResidentWorker()) && !CudaHostClusterWorker() && opt_gpu && (optset_align || optset_super5) &&
        (g_Alpha == ALPHA_Amino || g_Alpha == ALPHA_Nucleo) && !Mega::m_Loaded;
}

// Batch scorers can run on one OpenMP worker while its peers use AVX2.
bool CudaBatchDeviceEligible()
{
    return g_UseCudaBackend && g_CudaDeviceEligible && !Mega::m_Loaded &&
        (g_Alpha == ALPHA_Amino || g_Alpha == ALPHA_Nucleo);
}

bool CudaDeviceEligible()
{
    return CudaProfileEnabled() && g_CudaDeviceEligible;
}

bool ConfigureCudaBackend(int deviceId, bool explicitDevice)
{
    SetCudaDeviceId(deviceId);
    if (!opt(gpu) || (!optset_align && !optset_super5)) {
        g_CudaDeviceEligible = false;
        return false;
    }

    int devCount = 0;
    const cudaError_t st = cudaGetDeviceCount(&devCount);
    if (st != cudaSuccess) {
        if (explicitDevice)
            Die("CUDA device query failed: %s", cudaGetErrorString(st));
        ReportCudaFallback("device initialization", cudaGetErrorString(st));
        return false;
    }
    if (deviceId < 0 || deviceId >= devCount) {
        if (explicitDevice)
            Die("Invalid -gpu_device %d (available CUDA devices: %d)", deviceId, devCount);
        ReportCudaFallback("device initialization", "no CUDA devices available");
        return false;
    }
    g_CudaDeviceValidated.store(true, std::memory_order_relaxed);
    try {
        const auto &prop = GetCudaDeviceProfile().hardware;
        const double gib = double(prop.totalGlobalMem) / double(1ULL << 30);
        ProgressLog("GPU: CUDA device %d (%s, %.1f GiB)\n", deviceId, prop.name, gib);
    } catch (const std::runtime_error &e) {
        cudaGetLastError();
        ReportCudaFallback("device properties", e.what());
        return false;
    }
    g_CudaDeviceEligible = true;
    // Dereplication and pair enumeration can overlap primary context creation.
    startCudaContextWarmup();
    return true;
}

CudaRuntimeStats &CudaStats()
{
    static CudaRuntimeStats stats;
    return stats;
}

std::string FormatCudaBytes(std::size_t bytes)
{
    char buf[48];
    if (bytes >= (1ULL << 30))
        std::snprintf(buf, sizeof(buf), "%.2f GiB", double(bytes) / double(1ULL << 30));
    else if (bytes >= (1ULL << 20))
        std::snprintf(buf, sizeof(buf), "%.1f MiB", double(bytes) / double(1ULL << 20));
    else if (bytes >= (1ULL << 10))
        std::snprintf(buf, sizeof(buf), "%.1f KiB", double(bytes) / double(1ULL << 10));
    else
        std::snprintf(buf, sizeof(buf), "%zu B", bytes);
    return std::string(buf);
}

void ReportCudaFallback(const char *stage, const char *reason)
{
    const char *msg = (reason && reason[0]) ? reason : "unknown error";
    Log("CUDA %s fallback: %s\n", stage, msg);
    bool shouldWarn = false;
    {
        std::lock_guard<std::mutex> lock(fallbackMutex());
        shouldWarn = warnedFallbackStages().emplace(stage ? stage : "runtime").second;
    }
    if (getenv("MUSCLE_CUDA_VERIFY")) Die("CUDA verification interrupted in %s: %s", stage, msg);
    if (shouldWarn)
        ProgressLog("GPU warning: %s fell back to CPU (%s)\n", stage, msg);
}

void ReportCudaPairs()
{
    if (!opt(gpu))
        return;
    if (contextWarmup().valid())
        contextWarmup().wait();

    CudaReleaseBuildPost(nullptr);
    ReleasePairHmmWorkspace();
    ReleasePProgWorkspace();
    CudaReleaseTransAln();
    CudaUSorterReleaseAll();

    const CudaRuntimeStats &st = CudaStats();
    if (st.usorterBatches.load())
        Log("CUDA USorter word-count batches: %zu\n", st.usorterBatches.load());
    if (st.score.candidates.load())
        Log("CUDA score batch: %zu/%zu pairs on GPU; band attempts=%zu, full retries=%zu\n",
            st.score.gpu.load(), st.score.candidates.load(), st.score.attempts.load(), st.score.retries.load());
    if (st.post.attempts.load()) {
        Log("CUDA posterior band attempts=%zu, full retries=%zu\n", st.post.attempts.load(), st.post.retries.load());
        auto stage = [](const char *name, const CudaBandStats &s) {
            if (s.attempts.load())
                Log("CUDA %s band attempts=%zu, full retries=%zu, wide accepted=%zu, mixed batches=%zu\n",
                    name, s.attempts.load(), s.retries.load(), s.wideAccepted.load(), s.mixedBatches.load());
        };
        stage("MPC", st.mpcBand);
        stage("small cluster", st.clusterBand);
        stage("PProg", st.pprogBand);
    }
    if (st.buildPostCandidates.load())
        Log("CUDA profile buildpost: %zu/%zu joins on GPU\n", st.buildPostCalls.load(), st.buildPostCandidates.load());
    if (st.pprogJoins.load())
        Log("CUDA progressive profile joins: %zu\n", st.pprogJoins.load());
    if (st.profileBatches.load())
        Log("CUDA batched profile joins: %zu in %zu batches\n",
            st.batchedProfileJoins.load(), st.profileBatches.load());
    if (st.sparseProfileJoins.load())
        Log("CUDA sparse profile traces on host: %zu\n", st.sparseProfileJoins.load());
    if (st.eaDistBatches.load())
        Log("CUDA consensus distance batches: %zu\n", st.eaDistBatches.load());
    if (st.transAlnCalls.load())
        Log("CUDA transitive expansions: %zu\n", st.transAlnCalls.load());

    const unsigned totalConsPasses = st.directConsPasses.load() + st.blockedConsPasses.load() + st.largeConsPasses.load();
    Log("CUDA posterior batch: %zu/%zu pairs on GPU\n"
        "CUDA center trials: %zu/%zu; band attempts=%zu, full retries=%zu\n"
        "CUDA consistency passes: %u (direct=%u, blocked=%u, large=%u)\n"
        "CUDA transfer bytes: H2D %zu (%s), D2H %zu (%s)\n",
        st.post.gpu.load(), st.post.candidates.load(),
        st.center.gpu.load(), st.center.candidates.load(), st.center.attempts.load(), st.center.retries.load(),
        totalConsPasses, st.directConsPasses.load(), st.blockedConsPasses.load(), st.largeConsPasses.load(),
        st.bytesToDevice.load(), FormatCudaBytes(st.bytesToDevice.load()).c_str(),
        st.bytesToHost.load(), FormatCudaBytes(st.bytesToHost.load()).c_str());
}

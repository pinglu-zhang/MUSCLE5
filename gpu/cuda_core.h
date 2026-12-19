#pragma once
#include <cuda_runtime_api.h>
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>

class MPCFlat;
extern bool g_UseCudaBackend;

#ifndef MUSCLE_CUDA_ENV_FLAG_DEFINED
#define MUSCLE_CUDA_ENV_FLAG_DEFINED
inline bool CudaEnvFlag(const char *name)
{
    const char *v = std::getenv(name);
    return v && *v && !(v[0] == '0' && v[1] == '\0');
}
#endif

#ifdef __CUDACC__
// Target half the resident threads for these 128-thread latency-hiding kernels.
#if __CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1000
#define MUSCLE_LAUNCH_BOUNDS_128 __launch_bounds__(128, 8)
#elif __CUDA_ARCH__ >= 860
#define MUSCLE_LAUNCH_BOUNDS_128 __launch_bounds__(128, 6)
#else
#define MUSCLE_LAUNCH_BOUNDS_128 __launch_bounds__(128, 4)
#endif
#endif

inline std::size_t ClampCudaSize(std::size_t value, std::size_t lo, std::size_t hi)
{
    return std::max(lo, std::min(hi, value));
}

inline std::size_t AdaptiveVramReserveBytes(std::size_t totalBytes, std::size_t divisor,
    std::size_t minMiB, std::size_t maxMiB)
{
    return ClampCudaSize(totalBytes / divisor, minMiB << 20, maxMiB << 20);
}

// Immutable for the lifetime of the command's selected device. The optional
// planning cap is kept separate from the properties actually reported by CUDA.
struct CudaDeviceProfile {
    cudaDeviceProp hardware{};
    std::size_t budgetBytes = 0;

    std::size_t l2SliceBytes() const
    {
        return AdaptiveVramReserveBytes(std::size_t(hardware.l2CacheSize) * 3, 4, 2, 112);
    }
    std::size_t pairBatchSize() const
    {
        // Keep multiple waves of short jobs ready without increasing the DP
        // footprint on smaller devices. Individual launches also obey cell limits.
        return ClampCudaSize(budgetBytes >> 20, 4096, 131072);
    }
    std::size_t workerScratchBytes() const
    {
        return AdaptiveVramReserveBytes(budgetBytes, 32, 512, 3072);
    }
    unsigned workerCap(bool sustained = false) const
    {
        return unsigned(std::max(2, std::min(24, hardware.multiProcessorCount / (sustained ? 10 : 9))));
    }
};

const CudaDeviceProfile &GetCudaDeviceProfile();
cudaError_t CudaMemoryInfo(std::size_t &freeBytes, std::size_t &totalBytes);

inline void checkCuda(cudaError_t status)
{
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

inline void safeCudaFree(void *p) noexcept
{
    if (!p)
        return;
    if (cudaFree(p) != cudaSuccess)
        cudaGetLastError();
}

inline void safeCudaFreeHost(void *p) noexcept
{
    if (!p)
        return;
    if (cudaFreeHost(p) != cudaSuccess)
        cudaGetLastError();
}

inline void safeCudaStreamDestroy(cudaStream_t stream) noexcept
{
    if (!stream)
        return;
    if (cudaStreamDestroy(stream) != cudaSuccess)
        cudaGetLastError();
}

inline void safeCudaEventDestroy(cudaEvent_t event) noexcept
{
    if (!event)
        return;
    if (cudaEventDestroy(event) != cudaSuccess)
        cudaGetLastError();
}

double CudaClockSeconds();

int GetCudaDeviceId();
void SetCudaDeviceId(int deviceId);
void EnsureCudaDeviceSelected();
void NoteCudaContextActive();
bool CudaContextActive();
bool HasCudaContextWarmup();
bool PollCudaContextWarmupOk();
void WaitCudaContextWarmup();

bool CudaHostClusterWorker();
bool CudaResidentWorker();
std::size_t CudaAdmittedClusterBytes();
bool CudaProfileEnabled();
bool CudaDeviceEligible();
bool CudaForceGpuKernels();
bool ConfigureCudaBackend(int deviceId, bool explicitDevice);

struct CudaBatchStats {
    std::atomic<std::size_t> gpu{0};
    std::atomic<std::size_t> candidates{0};
    std::atomic<std::size_t> attempts{0};
    std::atomic<std::size_t> retries{0};
};

struct CudaBandStats {
    std::atomic<std::size_t> attempts{0}, retries{0};
    std::atomic<std::size_t> wideAccepted{0}, mixedBatches{0};
};

struct CudaRuntimeStats {
    CudaBatchStats post;
    CudaBatchStats center;
    CudaBatchStats score;
    CudaBandStats mpcBand, clusterBand, pprogBand;
    std::atomic<unsigned> directConsPasses{0};
    std::atomic<unsigned> blockedConsPasses{0};
    std::atomic<unsigned> largeConsPasses{0};
    std::atomic<std::size_t> buildPostCalls{0};
    std::atomic<std::size_t> buildPostCandidates{0};
    std::atomic<std::size_t> pprogJoins{0};
    std::atomic<std::size_t> sparseProfileJoins{0};
    std::atomic<std::size_t> batchedProfileJoins{0};
    std::atomic<std::size_t> profileBatches{0};
    std::atomic<std::size_t> eaDistBatches{0};
    std::atomic<std::size_t> usorterBatches{0};
    std::atomic<std::size_t> transAlnCalls{0};
    std::atomic<std::size_t> bytesToDevice{0};
    std::atomic<std::size_t> bytesToHost{0};
};

CudaRuntimeStats &CudaStats();
std::string FormatCudaBytes(std::size_t bytes);
void ReportCudaFallback(const char *stage, const char *reason);
void ReportCudaPairs();

void ReleasePairHmmWorkspace();
void ReleasePProgWorkspace();

bool CudaHasStreamOrderedAllocator();
std::size_t CudaHostPageSize();

template<class T, bool DefaultStreamOnly = false>
struct DeviceBuffer {
    T *ptr = nullptr;
    std::size_t capacity = 0;

    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
    ~DeviceBuffer() { clear(); }

    void swap(DeviceBuffer &other)
    {
        std::swap(ptr, other.ptr);
        std::swap(capacity, other.capacity);
    }

    void clear()
    {
        if (ptr) {
#if CUDART_VERSION >= 11020
            if (DefaultStreamOnly && CudaHasStreamOrderedAllocator()) {
                if (cudaFreeAsync(ptr, nullptr) != cudaSuccess) cudaGetLastError();
            } else
#endif
                safeCudaFree(ptr);
            ptr = nullptr;
            capacity = 0;
        }
    }

    void reserve(std::size_t n, std::size_t limit = std::numeric_limits<std::size_t>::max() / sizeof(T))
    {
        if (n <= capacity)
            return;
        if (n > limit)
            throw std::length_error("CUDA buffer exceeds capacity");
        EnsureCudaDeviceSelected();
        const std::size_t step = std::min(capacity / 2, std::size_t(256 * 1024 * 1024) / sizeof(T));
        n = std::max(n, capacity + std::min(step, limit - capacity));
        const std::size_t quantum = std::max(std::size_t(1), std::size_t(2 * 1024 * 1024) / sizeof(T));
        if (n >= quantum)
            n += std::min((quantum - n % quantum) % quantum, limit - n);
#if CUDART_VERSION >= 11020
        if (DefaultStreamOnly && CudaHasStreamOrderedAllocator()) {
            clear();
            checkCuda(cudaMallocAsync(reinterpret_cast<void **>(&ptr), n * sizeof(T), nullptr));
            capacity = n;
            return;
        }
#endif
        if (ptr) {
            checkCuda(cudaFree(ptr));
            ptr = nullptr;
            capacity = 0;
        }
        checkCuda(cudaMalloc(reinterpret_cast<void **>(&ptr), n * sizeof(T)));
        capacity = n;
    }

    void upload(const T *host, std::size_t n)
    {
        reserve(n);
        if (n) {
            checkCuda(cudaMemcpy(ptr, host, n * sizeof(T), cudaMemcpyHostToDevice));
            CudaStats().bytesToDevice += n * sizeof(T);
        }
    }

    void download(T *host, std::size_t n) const
    {
        if (n) {
            checkCuda(cudaMemcpy(host, ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
            CudaStats().bytesToHost += n * sizeof(T);
        }
    }
};

// Allocations used exclusively on the calling thread's default CUDA stream.
template<class T> using StreamBuffer = DeviceBuffer<T, true>;

template<class T, std::size_t MaxPinnedBytes = ~std::size_t(0), unsigned MinPinnedPages = 0>
struct PinnedHostBuffer {
    T *ptr = nullptr;
    std::size_t capacity = 0;
    bool pinned = false;

    PinnedHostBuffer() = default;
    PinnedHostBuffer(const PinnedHostBuffer &) = delete;
    PinnedHostBuffer &operator=(const PinnedHostBuffer &) = delete;
    ~PinnedHostBuffer() { clear(); }

    void clear()
    {
        if (!ptr)
            return;
        if (pinned)
            safeCudaFreeHost(ptr);
        else
            std::free(ptr);
        ptr = nullptr;
        capacity = 0;
        pinned = false;
    }

    void reserve(std::size_t n, bool geometricGrowth = true,
        std::size_t workloadBytes = std::numeric_limits<std::size_t>::max())
    {
        if (n <= capacity)
            return;
        const size_t pageBytes = CudaHostPageSize();
        std::size_t grow = geometricGrowth ? std::max(n, capacity + capacity / 2) : n;
        // CUDA pins whole host pages. Reuse their tails as small joins grow.
        if (geometricGrowth && grow <= MaxPinnedBytes / sizeof(T)) {
            const size_t page = std::max<size_t>(1, pageBytes / sizeof(T));
            grow += std::min((page - grow % page) % page, MaxPinnedBytes / sizeof(T) - grow);
        }
        clear();
        const std::size_t bytes = grow * sizeof(T);
        void *p = nullptr;
        // Small serial result and join tables do too few transfers to amortize
        // page registration. Concurrent workers retain pinned staging.
        const size_t smallTableBytes = std::min<size_t>(128 * pageBytes, 512u << 10);
        if (bytes <= MaxPinnedBytes && (MinPinnedPages == 0 || CudaResidentWorker() ||
                (bytes > MinPinnedPages * pageBytes && std::max(bytes, workloadBytes) > smallTableBytes))) {
            EnsureCudaDeviceSelected();
            if (cudaHostAlloc(&p, bytes, cudaHostAllocDefault) == cudaSuccess) {
                ptr = static_cast<T *>(p);
                capacity = grow;
                pinned = true;
                return;
            }
            cudaGetLastError();
        }
        p = std::malloc(bytes);
        if (!p)
            throw std::bad_alloc();
        ptr = static_cast<T *>(p);
        capacity = grow;
        pinned = false;
    }
};

template<class T>
using CappedPinnedBuffer = PinnedHostBuffer<T, 32ULL * 1024 * 1024, 8>;

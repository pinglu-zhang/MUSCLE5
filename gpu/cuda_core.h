#pragma once
#include <cuda_runtime_api.h>
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <stdexcept>
#include <string>

class MPCFlat;
extern bool g_UseCudaBackend;

inline std::size_t AdaptiveVramReserveBytes(std::size_t totalBytes, std::size_t divisor,
    std::size_t minMiB, std::size_t maxMiB)
{
    return std::max(minMiB << 20, std::min(maxMiB << 20, totalBytes / divisor));
}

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
bool CudaProfileEnabled();
bool CudaDeviceEligible();
bool CudaForceGpuKernels();
bool ConfigureCudaBackend(int deviceId, bool explicitDevice, bool workloadEligible);

struct CudaBatchStats {
    std::atomic<std::size_t> gpu{0};
    std::atomic<std::size_t> candidates{0};
    std::atomic<std::size_t> attempts{0};
    std::atomic<std::size_t> retries{0};
};

struct CudaRuntimeStats {
    CudaBatchStats post;
    CudaBatchStats center;
    CudaBatchStats score;
    std::atomic<unsigned> directConsPasses{0};
    std::atomic<unsigned> blockedConsPasses{0};
    std::atomic<unsigned> largeConsPasses{0};
    std::atomic<std::size_t> buildPostCalls{0};
    std::atomic<std::size_t> buildPostCandidates{0};
    std::atomic<std::size_t> pprogJoins{0};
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

    void reserve(std::size_t n)
    {
        if (n <= capacity)
            return;
        EnsureCudaDeviceSelected();
        const std::size_t step = std::min(capacity / 2, std::size_t(256 * 1024 * 1024) / sizeof(T));
        n = std::max(n, capacity + step);
        const std::size_t quantum = std::max(std::size_t(1), std::size_t(2 * 1024 * 1024) / sizeof(T));
        if (n >= quantum)
            n = ((n + quantum - 1) / quantum) * quantum;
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

template<class T, std::size_t MaxPinnedBytes = ~std::size_t(0)>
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

    void reserve(std::size_t n, bool geometricGrowth = true)
    {
        if (n <= capacity)
            return;
        const std::size_t grow = geometricGrowth ? std::max(n, capacity + capacity / 2) : n;
        clear();
        const std::size_t bytes = grow * sizeof(T);
        void *p = nullptr;
        if (bytes <= MaxPinnedBytes) {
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
using CappedPinnedBuffer = PinnedHostBuffer<T, 32ULL * 1024 * 1024>;

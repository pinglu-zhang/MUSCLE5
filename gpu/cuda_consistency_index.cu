#include "cuda_consistency.h"
#include "cuda_pair_types.h"
#include <cuda_runtime.h>
#include <cub/device/device_scan.cuh>
#include <stdexcept>

namespace gpu_pairs {
namespace {
// Each sequence pair owns two disjoint stripes in the (residue, sequence)
// table. Its row counts can be written without global atomics.
__global__ void countRows(Graph graph, const CsrPair *pairs, const unsigned *rows,
    const Entry *entries, unsigned *offsets)
{
    const CsrPair pair = pairs[blockIdx.x];
    const unsigned seqX = graph.owner[pair.x], seqY = graph.owner[pair.y];
    __shared__ unsigned byColumn[1024];
    for (unsigned y = threadIdx.x; y < pair.ny; y += blockDim.x)
        byColumn[y] = 0;
    __syncthreads();
    for (unsigned x = threadIdx.x; x < pair.nx; x += blockDim.x) {
        const unsigned begin = rows[pair.row + x], end = rows[pair.row + x + 1];
        offsets[size_t(pair.x + x) * graph.n + seqY] = end - begin;
    }
    const unsigned nnz = rows[pair.row + pair.nx];
    for (unsigned k = threadIdx.x; k < nnz; k += blockDim.x)
        atomicAdd(&byColumn[entries[pair.entries + k].col], 1u);
    __syncthreads();
    for (unsigned y = threadIdx.x; y < pair.ny; y += blockDim.x)
        offsets[size_t(pair.y + y) * graph.n + seqX] = byColumn[y];
}

__global__ void copyStarts(const unsigned *offsets, unsigned *rowStarts,
    unsigned sequences, unsigned residues)
{
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row <= residues)
        rowStarts[row] = offsets[size_t(row) * sequences];
}

__global__ void countActive(const unsigned *offsets, unsigned *starts, unsigned n,
    unsigned residues, const unsigned *active, unsigned activeCount)
{
    const unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= residues) return;
    const unsigned lane = threadIdx.x & 31;
    const unsigned *bySequence = offsets + size_t(row) * n;
    unsigned count = 0;
    for (unsigned i = lane; i < activeCount; i += 32) {
        const unsigned z = active[i];
        count += bySequence[z+1] - bySequence[z];
    }
    for (unsigned delta = 16; delta; delta /= 2)
        count += __shfl_down_sync(0xffffffff, count, delta);
    if (lane == 0) {
        starts[row] = count;
        if (row == 0) starts[residues] = 0;
    }
}

// One warp walks the original rows in order. Columns within each sparse row
// are unique. The transposed list for a column therefore receives ascending
// X residues, exactly the order consumed by the CPU consistency recurrence.
__global__ void scatterRows(Graph graph, const CsrPair *pairs, const unsigned *rows,
    const Entry *entries, const unsigned *offsets, float *prob)
{
    const CsrPair pair = pairs[blockIdx.x];
    const unsigned seqX = graph.owner[pair.x], seqY = graph.owner[pair.y];
    const unsigned lane = threadIdx.x;
    __shared__ unsigned cursor[1024];
    for (unsigned y = lane; y < pair.ny; y += 32)
        cursor[y] = offsets[size_t(pair.y + y) * graph.n + seqX];
    __syncwarp();
    for (unsigned x = 0; x < pair.nx; ++x) {
        const unsigned begin = rows[pair.row + x], end = rows[pair.row + x + 1];
        const unsigned rowStart = offsets[size_t(pair.x + x) * graph.n + seqY];
        for (unsigned k = begin + lane; k < end; k += 32) {
            const Entry entry = entries[pair.entries + k];
            const unsigned edge = pair.first + k, ax = pair.x + x, by = pair.y + entry.col;
            graph.links[edge] = {ax, by};
            prob[edge] = entry.p;
            graph.neighbors[rowStart + k - begin] = {by, edge};
            graph.neighbors[cursor[entry.col]++] = {ax, edge};
        }
        __syncwarp();
    }
}
void checked(cudaError_t status)
{
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}
}
std::size_t csrScanBytes(unsigned count)
{
    size_t bytes = 0;
    unsigned *array = nullptr;
    checked(cub::DeviceScan::ExclusiveSum(nullptr, bytes, array, array, int(count)));
    return bytes;
}
void countCsrRows(Graph graph, const CsrPair *pairs, unsigned count, const unsigned *rows,
    const Entry *entries, unsigned *offsets)
{
    countRows<<<count,128>>>(graph, pairs, rows, entries, offsets);
    checked(cudaGetLastError());
}

void prefixCsrRows(unsigned *offsets, unsigned *rowStarts, unsigned n, unsigned residues,
    void *scratch, std::size_t bytes)
{
    checked(cub::DeviceScan::ExclusiveSum(scratch, bytes, offsets, offsets, int(size_t(n) * residues + 1)));
    copyStarts<<<(residues + 256) / 256,256>>>(offsets, rowStarts, n, residues);
    checked(cudaGetLastError());
}

unsigned activeTermStarts(const unsigned *offsets, unsigned *starts, unsigned n,
    unsigned residues, const unsigned *active, unsigned activeCount, void *scratch, std::size_t bytes)
{
    countActive<<<(residues + 3) / 4,128>>>(offsets, starts, n, residues, active, activeCount);
    checked(cudaGetLastError());
    checked(cub::DeviceScan::ExclusiveSum(scratch, bytes, starts, starts, int(residues + 1)));
    unsigned total;
    checked(cudaMemcpy(&total, starts + residues, sizeof(total), cudaMemcpyDeviceToHost));
    return total;
}

void scatterCsrRows(Graph graph, const CsrPair *pairs, unsigned count, const unsigned *rows,
    const Entry *entries, const unsigned *offsets, float *prob)
{
    scatterRows<<<count,32>>>(graph, pairs, rows, entries, offsets, prob);
    checked(cudaGetLastError());
}
}

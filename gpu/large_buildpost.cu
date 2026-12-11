#include "large_buildpost.h"
#include "cuda_core.h"
#include "cuda_pair_types.h"
#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <stdexcept>

namespace gpu_pairs {
namespace {

constexpr unsigned TileCols = 256;
constexpr unsigned WarpsPerBlock = 4;

inline void checkBpCuda(cudaError_t status)
{
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

__global__ void populateBuildPostChunkKernel(
    const BpRetainedPair * __restrict__ pairs,
    const unsigned * __restrict__ srcRows,
    const Entry * __restrict__ srcEntries,
    const float * __restrict__ consProbs,
    std::uint32_t * __restrict__ dstRowOffsets,
    std::uint16_t * __restrict__ dstCols,
    float * __restrict__ dstProbs)
{
    const BpRetainedPair p = pairs[blockIdx.x];
    const unsigned * __restrict__ sRows = srcRows + p.srcRowBase;
    std::uint32_t * __restrict__ dRows = dstRowOffsets + p.dstRowBase;
    for (unsigned r = threadIdx.x; r <= p.lx; r += blockDim.x)
        dRows[r] = sRows[r];

    const unsigned nnz = sRows[p.lx];
    const Entry * __restrict__ sEnt = srcEntries + p.srcEntryBase;
    std::uint16_t * __restrict__ dCols = dstCols + p.dstValBase;
    float * __restrict__ dProbs = dstProbs + p.dstValBase;

    if (consProbs) {
        const float * __restrict__ cProbs = consProbs + p.consEdgeBase;
        for (unsigned k = threadIdx.x; k < nnz; k += blockDim.x) {
            dCols[k] = std::uint16_t(sEnt[k].col);
            dProbs[k] = cProbs[k];
        }
    } else {
        for (unsigned k = threadIdx.x; k < nnz; k += blockDim.x) {
            const Entry e = sEnt[k];
            dCols[k] = std::uint16_t(e.col);
            dProbs[k] = e.p;
        }
    }
}

// One warp transposes one (v, u) sparse posterior matrix (v < u) from rows of v
// into rows of u in shared memory. Columns within each source row rv are strictly
// increasing, so every active lane in a warp step increments a distinct counts[ru],
// and each transposed row receives rv in strictly ascending order.
template<bool SharedCounts>
__global__ void transposePairsKernel(
    const BpTransJob * __restrict__ jobs,
    const std::uint32_t * __restrict__ residentRowOffsets,
    const std::uint16_t * __restrict__ residentCols,
    const float * __restrict__ residentProbs,
    std::uint32_t * __restrict__ transRowOffsets,
    std::uint16_t * __restrict__ transCols,
    float * __restrict__ transProbs)
{
    const BpTransJob job = jobs[blockIdx.x];
    const unsigned lane = threadIdx.x;
    extern __shared__ unsigned scratch[];
    auto *dstRows = transRowOffsets + job.dstRowBase;
    unsigned *counts = SharedCounts ? scratch : dstRows;

    for (unsigned u = lane; u <= job.lu; u += 32)
        counts[u] = 0;
    __syncwarp();

    const std::uint32_t * __restrict__ srcRows = residentRowOffsets + job.srcRowBase;
    const std::uint16_t * __restrict__ srcCols = residentCols + job.srcValBase;
    const float * __restrict__ srcProbs = residentProbs + job.srcValBase;

    const unsigned totalNnz = srcRows[job.lv];
    for (unsigned k = lane; k < totalNnz; k += 32)
        atomicAdd(&counts[srcCols[k] + 1], 1u);
    __syncwarp();

    unsigned carry = 0;
    for (unsigned first = 0; first <= job.lu; first += 32) {
        const unsigned u = first + lane;
        unsigned sum = u <= job.lu ? counts[u] : 0;
#pragma unroll
        for (unsigned d = 1; d < 32; d *= 2) {
            const unsigned prev = __shfl_up_sync(0xffffffff, sum, d);
            if (lane >= d) sum += prev;
        }
        if (u <= job.lu) {
            counts[u] = carry + sum;
            if (SharedCounts) dstRows[u] = carry + sum;
        }
        carry += __shfl_sync(0xffffffff, sum, 31);
    }
    __syncwarp();

    std::uint16_t * __restrict__ dstCols = transCols + job.dstValBase;
    float * __restrict__ dstProbs = transProbs + job.dstValBase;

    for (unsigned rv = 0; rv < job.lv; ++rv) {
        const unsigned beg = srcRows[rv];
        const unsigned end = srcRows[rv + 1];
        for (unsigned kBase = beg; kBase < end; kBase += 32) {
            const unsigned k = kBase + lane;
            if (k < end) {
                const std::uint16_t ru = srcCols[k];
                const float p = srcProbs[k];
                const unsigned pos = counts[ru]++;
                dstCols[pos] = std::uint16_t(rv);
                dstProbs[pos] = p;
            }
            __syncwarp();
        }
    }
    // With global cursors each row now holds its end. Restore its start.
    if (!SharedCounts && !lane) {
        for (unsigned u = job.lu; u > 0; --u) dstRows[u] = dstRows[u-1];
        dstRows[0] = 0;
    }
}

// 2D-tiled row/column accumulation: each warp owns one (c1, [tileLo, tileHi))
// slice in 1 KiB of shared memory. All 32 lanes prefetch 32 s2 endpoints in
// parallel (32-way MLP) and prune non-overlapping column tiles before accumulating
// overlapping pairs in exact (s1, s2) order, matching CPU BuildPost bit-for-bit.
__global__ MUSCLE_LAUNCH_BOUNDS_128
void accumulateBuildPostKernel(
    unsigned cols1, unsigned cols2,
    unsigned s1Start, unsigned batchN1, unsigned totalN1, unsigned n2,
    unsigned stridePos2, bool firstBatch,
    const std::int16_t * __restrict__ col1ToPos1,
    const std::uint32_t * __restrict__ posToCol2,
    const BpPairDesc * __restrict__ pairDescs,
    const std::uint32_t * __restrict__ residentRowOffsets,
    const std::uint16_t * __restrict__ residentCols,
    const float * __restrict__ residentProbs,
    const std::uint32_t * __restrict__ transRowOffsets,
    const std::uint16_t * __restrict__ transCols,
    const float * __restrict__ transProbs,
    float * __restrict__ post)
{
    __shared__ float shTile[WarpsPerBlock][TileCols];
    const unsigned warpInBlock = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31;
    const unsigned c1 = blockIdx.x * WarpsPerBlock + warpInBlock;
    if (c1 >= cols1)
        return;

    const unsigned tileLo = blockIdx.y * TileCols;
    const unsigned tileWidth = min(TileCols, cols2 - tileLo);
    const unsigned tileHi = tileLo + tileWidth;
    float * __restrict__ shRow = shTile[warpInBlock];
    float * __restrict__ postTile = post + std::size_t(c1) * cols2 + tileLo;

    if (firstBatch) {
        for (unsigned c = lane; c < tileWidth; c += 32)
            shRow[c] = 0.0f;
    } else {
        for (unsigned c = lane; c < tileWidth; c += 32)
            shRow[c] = postTile[c];
    }
    __syncwarp();

    const std::int16_t * __restrict__ c1Positions = col1ToPos1 + std::size_t(c1) * totalN1 + s1Start;

    for (unsigned localS1 = 0; localS1 < batchN1; ++localS1) {
        const std::int16_t r1 = c1Positions[localS1];
        if (r1 < 0)
            continue;
        const BpPairDesc * __restrict__ rowDescs = pairDescs + std::size_t(localS1) * n2;
        for (unsigned s2Base = 0; s2Base < n2; s2Base += 32) {
            const unsigned s2 = s2Base + lane;
            std::uint64_t valBase = 0;
            unsigned beg = 0, end = 0;
            unsigned isTrans = 0;
            bool overlapsTile = false;
            if (s2 < n2) {
                const BpPairDesc d = rowDescs[s2];
                valBase = d.valBase;
                isTrans = unsigned(d.rowBaseAndFlag >> 63);
                const std::uint64_t rb = d.rowBaseAndFlag & ((1ULL << 63) - 1);
                if (isTrans) {
                    beg = transRowOffsets[rb + unsigned(r1)];
                    end = transRowOffsets[rb + unsigned(r1) + 1];
                } else {
                    beg = residentRowOffsets[rb + unsigned(r1)];
                    end = residentRowOffsets[rb + unsigned(r1) + 1];
                }
                if (beg < end) {
                    const std::uint16_t * __restrict__ cPtr = isTrans ? transCols : residentCols;
                    const std::uint32_t * __restrict__ p2c = posToCol2 + std::size_t(s2) * stridePos2;
                    const unsigned minC2 = p2c[cPtr[valBase + beg]];
                    const unsigned maxC2 = (end - beg == 1) ? minC2 : p2c[cPtr[valBase + end - 1]];
                    overlapsTile = (minC2 < tileHi) && (maxC2 >= tileLo);
                }
            }
            unsigned mask = __ballot_sync(0xffffffff, overlapsTile);
            while (mask) {
                const int bit = __ffs(mask) - 1;
                mask &= mask - 1;
                const unsigned s2_b = s2Base + unsigned(bit);
                const unsigned beg_b = __shfl_sync(0xffffffff, beg, bit);
                const unsigned end_b = __shfl_sync(0xffffffff, end, bit);
                const unsigned vbLo = __shfl_sync(0xffffffff, unsigned(valBase), bit);
                const unsigned vbHi = __shfl_sync(0xffffffff, unsigned(valBase >> 32), bit);
                const std::uint64_t valBase_b = (std::uint64_t(vbHi) << 32) | vbLo;
                const unsigned trans_b = __shfl_sync(0xffffffff, isTrans, bit);

                const std::uint16_t * __restrict__ colsPtr = trans_b ? transCols : residentCols;
                const float * __restrict__ probsPtr = trans_b ? transProbs : residentProbs;
                const std::uint32_t * __restrict__ p2c = posToCol2 + std::size_t(s2_b) * stridePos2;

                for (unsigned kBase = beg_b; kBase < end_b; kBase += 32) {
                    const unsigned k = kBase + lane;
                    if (k < end_b) {
                        const std::uint16_t r2 = colsPtr[valBase_b + k];
                        const std::uint32_t c2 = p2c[r2];
                        if (c2 >= tileLo && c2 < tileHi) {
                            const float p = probsPtr[valBase_b + k];
                            shRow[c2 - tileLo] = __fadd_rn(shRow[c2 - tileLo], p);
                        }
                    }
                    __syncwarp();
                }
            }
        }
    }

    for (unsigned c = lane; c < tileWidth; c += 32)
        postTile[c] = shRow[c];
}

// Zero-host-pair-loop, zero-per-join-transpose accumulation kernel:
// Both orientations (u < v and v < u) are permanently resident in VRAM.
__global__ MUSCLE_LAUNCH_BOUNDS_128
void accumulateBuildPostFullKernel(
    unsigned seqCount,
    unsigned cols1, unsigned cols2,
    unsigned n1, unsigned n2,
    unsigned stridePos2,
    const unsigned * __restrict__ d_smi1,
    const unsigned * __restrict__ d_smi2,
    const std::int16_t * __restrict__ col1ToPos1,
    const std::uint32_t * __restrict__ posToCol2,
    const std::uint64_t * __restrict__ d_pairValBase,
    const std::uint64_t * __restrict__ d_pairRowBase,
    const std::uint64_t * __restrict__ d_pairTransRowBase,
    const std::uint32_t * __restrict__ residentRowOffsets,
    const std::uint16_t * __restrict__ residentCols,
    const float * __restrict__ residentProbs,
    const std::uint32_t * __restrict__ fullTransRowOffsets,
    const std::uint16_t * __restrict__ fullTransCols,
    const float * __restrict__ fullTransProbs,
    float * __restrict__ post)
{
    __shared__ float shTile[WarpsPerBlock][TileCols];
    const unsigned warpInBlock = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31;
    const unsigned c1 = blockIdx.x * WarpsPerBlock + warpInBlock;
    if (c1 >= cols1)
        return;

    const unsigned tileLo = blockIdx.y * TileCols;
    const unsigned tileWidth = min(TileCols, cols2 - tileLo);
    const unsigned tileHi = tileLo + tileWidth;
    float * __restrict__ shRow = shTile[warpInBlock];

    for (unsigned c = lane; c < tileWidth; c += 32)
        shRow[c] = 0.0f;
    __syncwarp();

    const std::int16_t * __restrict__ c1Positions = col1ToPos1 + std::size_t(c1) * n1;
    const std::uint64_t twoNMinus1 = 2ULL * std::uint64_t(seqCount) - 1ULL;

    for (unsigned s1 = 0; s1 < n1; ++s1) {
        const std::int16_t r1 = c1Positions[s1];
        if (r1 < 0)
            continue;
        const unsigned u = d_smi1[s1];
        for (unsigned s2Base = 0; s2Base < n2; s2Base += 32) {
            const unsigned s2 = s2Base + lane;
            std::uint64_t valBase = 0;
            unsigned beg = 0, end = 0;
            unsigned isTrans = 0;
            bool overlapsTile = false;
            if (s2 < n2) {
                const unsigned v = d_smi2[s2];
                const unsigned lo = (u < v) ? u : v;
                const unsigned hi = (u < v) ? v : u;
                const std::uint64_t pairIdx =
                    (std::uint64_t(lo) * (twoNMinus1 - std::uint64_t(lo))) / 2ULL
                    + std::uint64_t(hi - lo - 1u);
                valBase = d_pairValBase[pairIdx];
                isTrans = unsigned(v < u);
                if (isTrans) {
                    const std::uint64_t rb = d_pairTransRowBase[pairIdx];
                    beg = fullTransRowOffsets[rb + unsigned(r1)];
                    end = fullTransRowOffsets[rb + unsigned(r1) + 1u];
                } else {
                    const std::uint64_t rb = d_pairRowBase[pairIdx];
                    beg = residentRowOffsets[rb + unsigned(r1)];
                    end = residentRowOffsets[rb + unsigned(r1) + 1u];
                }
                if (beg < end) {
                    const std::uint16_t * __restrict__ cPtr = isTrans ? fullTransCols : residentCols;
                    const std::uint32_t * __restrict__ p2c = posToCol2 + std::size_t(s2) * stridePos2;
                    const unsigned minC2 = p2c[cPtr[valBase + beg]];
                    const unsigned maxC2 = (end - beg == 1u) ? minC2 : p2c[cPtr[valBase + end - 1u]];
                    overlapsTile = (minC2 < tileHi) && (maxC2 >= tileLo);
                }
            }
            unsigned mask = __ballot_sync(0xffffffff, overlapsTile);
            while (mask) {
                const int bit = __ffs(mask) - 1;
                mask &= mask - 1;
                const unsigned s2_b = s2Base + unsigned(bit);
                const unsigned beg_b = __shfl_sync(0xffffffff, beg, bit);
                const unsigned end_b = __shfl_sync(0xffffffff, end, bit);
                const unsigned vbLo = __shfl_sync(0xffffffff, unsigned(valBase), bit);
                const unsigned vbHi = __shfl_sync(0xffffffff, unsigned(valBase >> 32), bit);
                const std::uint64_t valBase_b = (std::uint64_t(vbHi) << 32) | vbLo;
                const unsigned trans_b = __shfl_sync(0xffffffff, isTrans, bit);

                const std::uint16_t * __restrict__ colsPtr = trans_b ? fullTransCols : residentCols;
                const float * __restrict__ probsPtr = trans_b ? fullTransProbs : residentProbs;
                const std::uint32_t * __restrict__ p2c = posToCol2 + std::size_t(s2_b) * stridePos2;

                for (unsigned kBase = beg_b; kBase < end_b; kBase += 32) {
                    const unsigned k = kBase + lane;
                    if (k < end_b) {
                        const std::uint16_t r2 = colsPtr[valBase_b + k];
                        const std::uint32_t c2 = p2c[r2];
                        if (c2 >= tileLo && c2 < tileHi) {
                            const float p = probsPtr[valBase_b + k];
                            shRow[c2 - tileLo] = __fadd_rn(shRow[c2 - tileLo], p);
                        }
                    }
                    __syncwarp();
                }
            }
        }
    }

    float * __restrict__ postTile = post + std::size_t(c1) * cols2 + tileLo;
    for (unsigned c = lane; c < tileWidth; c += 32)
        postTile[c] = shRow[c];
}

} // namespace

void launchPopulateBuildPostChunk(
    const BpRetainedPair *pairs, unsigned pairCount,
    const unsigned *srcRows, const Entry *srcEntries,
    const float *consProbs,
    std::uint32_t *dstRowOffsets,
    std::uint16_t *dstCols,
    float *dstProbs)
{
    if (pairCount) {
        populateBuildPostChunkKernel<<<pairCount, 128>>>(
            pairs, srcRows, srcEntries, consProbs,
            dstRowOffsets, dstCols, dstProbs);
        checkBpCuda(cudaGetLastError());
    }
}

void launchBuildPostTranspose(
    const BpTransJob *jobs, unsigned jobCount,
    unsigned maxSeqLen,
    const std::uint32_t *residentRowOffsets,
    const std::uint16_t *residentCols,
    const float *residentProbs,
    std::uint32_t *transRowOffsets,
    std::uint16_t *transCols,
    float *transProbs)
{
    if (jobCount) {
        const auto &hw = GetCudaDeviceProfile().hardware;
        const size_t bytes = (maxSeqLen + 1u) * sizeof(unsigned);
        bool shared = bytes <= hw.sharedMemPerBlock;
        if (!shared && bytes <= hw.sharedMemPerBlockOptin) {
            static const size_t optin = [] {
                const size_t limit = std::min<size_t>(
                    GetCudaDeviceProfile().hardware.sharedMemPerBlockOptin, 16385 * sizeof(unsigned));
                if (cudaFuncSetAttribute(transposePairsKernel<true>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize, int(limit)) == cudaSuccess)
                    return limit;
                cudaGetLastError();
                return size_t(0);
            }();
            shared = bytes <= optin;
        }
        auto kernel = shared ? transposePairsKernel<true> : transposePairsKernel<false>;
        kernel<<<jobCount, 32, shared ? bytes : 0>>>(
            jobs, residentRowOffsets, residentCols, residentProbs,
            transRowOffsets, transCols, transProbs);
        checkBpCuda(cudaGetLastError());
    }
}

bool launchBuildPostAccumulate(
    unsigned cols1, unsigned cols2,
    unsigned s1Start, unsigned batchN1, unsigned totalN1, unsigned n2,
    unsigned stridePos2, bool firstBatch,
    const std::int16_t *col1ToPos1,
    const std::uint32_t *posToCol2,
    const BpPairDesc *pairDescs,
    const std::uint32_t *residentRowOffsets,
    const std::uint16_t *residentCols,
    const float *residentProbs,
    const std::uint32_t *transRowOffsets,
    const std::uint16_t *transCols,
    const float *transProbs,
    float *post)
{
    if (!cols1 || !cols2)
        return true;
    const dim3 grid((cols1 + WarpsPerBlock - 1) / WarpsPerBlock,
                    (cols2 + TileCols - 1) / TileCols);
    accumulateBuildPostKernel<<<grid, WarpsPerBlock * 32>>>(
        cols1, cols2, s1Start, batchN1, totalN1, n2, stridePos2, firstBatch,
        col1ToPos1, posToCol2, pairDescs,
        residentRowOffsets, residentCols, residentProbs,
        transRowOffsets, transCols, transProbs, post);
    checkBpCuda(cudaGetLastError());
    return true;
}

// A leaf-to-leaf join uses one final CSR directly. The row's sparse
// coordinates are unique, including in the retained transposed bank.
__global__ void expandLeaf(unsigned ly, const std::uint32_t *rows,
    const std::uint16_t *cols, const float *probs, float *post)
{
    const unsigned x = blockIdx.x;
    float *row = post + size_t(x)*ly;
    for (unsigned j = threadIdx.x; j < ly; j += blockDim.x)
        row[j] = 0.f;
    __syncthreads();
    for (unsigned k = rows[x] + threadIdx.x; k < rows[x+1]; k += blockDim.x)
        row[cols[k]] = probs[k];
}

// Each pair writes a distinct interval in the original (s1,s2) order.
__global__ void mapSparseCells(BpScatterInput input, size_t firstPair, const unsigned *starts,
    unsigned *keys, float *values)
{
    const size_t index = firstPair + blockIdx.x;
    const unsigned s1 = unsigned(index / input.n2), s2 = unsigned(index % input.n2);
    const unsigned u = input.sequenceIds1[s1], v = input.sequenceIds2[s2];
    const unsigned lo = min(u, v), hi = max(u, v);
    const size_t pair = size_t(lo) * (2ULL * input.seqCount - lo - 1) / 2 + (hi - lo - 1);
    const bool transposed = u > v;
    const auto *rows = transposed ? input.transRows + input.transRowsBase[pair] :
        input.rows + input.rowsBase[pair];
    const auto *cols = (transposed ? input.transCols : input.cols) + input.valuesBase[pair];
    const float *probs = (transposed ? input.transProbs : input.probs) + input.valuesBase[pair];
    const unsigned *left = input.map1 + size_t(s1) * input.stride;
    const unsigned *right = input.map2 + size_t(s2) * input.stride;
    const unsigned first = starts[blockIdx.x];
    for (unsigned x = threadIdx.x; x < input.lengths[u]; x += blockDim.x) {
        const unsigned row = left[x] * input.cols2;
        for (unsigned k = rows[x]; k < rows[x + 1]; ++k) {
            keys[first + k] = row + right[cols[k]];
            values[first + k] = probs[k];
        }
    }
}

// Stable radix sorting retains the CPU pair order for every output cell.
// One thread performs each cell's ordered additions, continuing across batches.
__global__ void addSortedCells(const unsigned *keys, const float *values, unsigned count, float *post)
{
    const unsigned k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= count || (k && keys[k - 1] == keys[k])) return;
    const unsigned cell = keys[k];
    float sum = post[cell];
    unsigned i = k;
    // Equal cell IDs are contiguous. One boundary check covers each full
    // vector of inputs, with the eight additions still rounded in CPU order.
    for (; count-i >= 8 && keys[i+7] == cell; i += 8) {
#pragma unroll
        for (unsigned j = 0; j < 8; ++j)
            sum = __fadd_rn(sum,values[i+j]);
    }
    for (; i < count && keys[i] == cell; ++i) sum = __fadd_rn(sum,values[i]);
    post[cell] = sum;
}

// One CTA owns a profile row. Prefix offsets put each pair's entries in
// the same order as BuildPost. Integer masks identify all contributors to
// a cell; its first lane performs the floating-point additions in order.
__global__ void orderedProfileRows(BpScatterInput in, const std::int16_t *positions,
    unsigned n1, float *post)
{
    constexpr unsigned Threads = 128, Warps = Threads/32;
    using Scan = cub::BlockScan<unsigned, Threads>;
    __shared__ typename Scan::TempStorage scan;
    __shared__ unsigned columns[Threads];
    __shared__ float values[Threads];
    extern __shared__ unsigned masks[];
    float *row = reinterpret_cast<float *>(masks+Warps*in.cols2);
    const unsigned tid = threadIdx.x, lane = tid&31, warp = tid/32;
    for (unsigned i = tid; i < Warps*in.cols2; i += Threads) masks[i] = 0;
    for (unsigned i = tid; i < in.cols2; i += Threads) row[i] = 0.f;
    __syncthreads();
    for (unsigned first = 0; first < n1*in.n2; first += Threads) {
        const unsigned order = first+tid, a = order/in.n2, b = order%in.n2;
        unsigned begin = 0, end = 0;
        const std::uint16_t *cols = nullptr;
        const float *probs = nullptr;
        if (a < n1) {
            const int x = positions[size_t(blockIdx.x)*n1+a];
            if (x >= 0) {
                const unsigned u = in.sequenceIds1[a], v = in.sequenceIds2[b];
                const unsigned lo = min(u,v), hi = max(u,v);
                const size_t pair = size_t(lo)*(2*in.seqCount-1-lo)/2 + hi-lo-1;
                const auto *offsets = u < v ? in.rows+in.rowsBase[pair] :
                    in.transRows+in.transRowsBase[pair];
                const auto base = in.valuesBase[pair];
                cols = (u < v ? in.cols : in.transCols)+base;
                probs = (u < v ? in.probs : in.transProbs)+base;
                begin = offsets[x]; end = offsets[x+1];
            }
        }
        unsigned offset, total;
        Scan(scan).ExclusiveSum(end-begin,offset,total);
        const unsigned *map = in.map2+size_t(b)*in.stride;
        for (unsigned block = 0; block < total; block += Threads) {
            const unsigned lo = max(offset,block), hi = min(offset+(end-begin),block+Threads);
            for (unsigned j = lo; j < hi; ++j) {
                const unsigned k = begin+(j-offset);
                columns[j-block] = map[cols[k]];
                values[j-block] = probs[k];
            }
            __syncthreads();
            const bool valid = block+tid < total;
            const unsigned c = valid ? columns[tid] : 0;
            unsigned *hits = masks+c*Warps;
            if (valid) atomicOr(hits+warp,1u<<lane);
            __syncthreads();
            bool leader = valid && !(hits[warp]&((1u<<lane)-1));
            for (unsigned w = 0; w < warp && leader; ++w) leader = !hits[w];
            if (leader) {
                float sum = row[c];
                for (unsigned w = warp; w < Warps; ++w) {
                    unsigned bits = hits[w];
                    while (bits) {
                        sum = __fadd_rn(sum,values[32*w+__ffs(bits)-1]);
                        bits &= bits-1;
                    }
                }
                row[c] = sum;
            }
            __syncthreads();
            if (leader) {
#pragma unroll
                for (unsigned w = 0; w < Warps; ++w) hits[w] = 0;
            }
            __syncthreads();
        }
        __syncthreads();
    }
    for (unsigned j = tid; j < in.cols2; j += Threads)
        post[size_t(blockIdx.x)*in.cols2+j] = row[j];
}

void launchOrderedProfileRows(BpScatterInput in, const std::int16_t *positions,
    unsigned n1, unsigned rows, float *post)
{
    orderedProfileRows<<<rows,128,5*in.cols2*sizeof(unsigned)>>>(in,positions,n1,post);
    checkBpCuda(cudaGetLastError());
}

std::size_t buildPostSortBytes(unsigned count, int bits)
{
    size_t bytes = 0;
    checkBpCuda(cub::DeviceRadixSort::SortPairs(nullptr, bytes,
        static_cast<const unsigned *>(nullptr), static_cast<unsigned *>(nullptr),
        static_cast<const float *>(nullptr), static_cast<float *>(nullptr), int(count), 0, bits));
    return bytes;
}

void scatterBuildPost(const BpScatterInput &input, size_t firstPair, unsigned pairCount,
    const unsigned *starts, unsigned *keys, float *values, unsigned *sortedKeys, float *sortedValues,
    unsigned count, int bits, void *scratch, size_t scratchBytes, float *post)
{
    mapSparseCells<<<pairCount, 128>>>(input, firstPair, starts, keys, values);
    checkBpCuda(cudaGetLastError());
    checkBpCuda(cub::DeviceRadixSort::SortPairs(scratch, scratchBytes, keys, sortedKeys,
        values, sortedValues, int(count), 0, bits));
    addSortedCells<<<(count + 255) / 256, 256>>>(sortedKeys, sortedValues, count, post);
    checkBpCuda(cudaGetLastError());
}

void launchBuildPostLeaf(unsigned lx, unsigned ly, const std::uint32_t *rows,
    const std::uint16_t *cols, const float *probs, float *post)
{
    expandLeaf<<<lx,128>>>(ly,rows,cols,probs,post);
    checkBpCuda(cudaGetLastError());
}

bool launchBuildPostAccumulateFull(
    unsigned seqCount,
    unsigned cols1, unsigned cols2,
    unsigned n1, unsigned n2,
    unsigned stridePos2,
    const unsigned *d_smi1,
    const unsigned *d_smi2,
    const std::int16_t *col1ToPos1,
    const std::uint32_t *posToCol2,
    const std::uint64_t *d_pairValBase,
    const std::uint64_t *d_pairRowBase,
    const std::uint64_t *d_pairTransRowBase,
    const std::uint32_t *residentRowOffsets,
    const std::uint16_t *residentCols,
    const float *residentProbs,
    const std::uint32_t *fullTransRowOffsets,
    const std::uint16_t *fullTransCols,
    const float *fullTransProbs,
    float *post)
{
    if (!cols1 || !cols2)
        return true;
    const dim3 grid((cols1 + WarpsPerBlock - 1) / WarpsPerBlock,
                    (cols2 + TileCols - 1) / TileCols);
    accumulateBuildPostFullKernel<<<grid, WarpsPerBlock * 32>>>(
        seqCount, cols1, cols2, n1, n2, stridePos2,
        d_smi1, d_smi2, col1ToPos1, posToCol2,
        d_pairValBase, d_pairRowBase, d_pairTransRowBase,
        residentRowOffsets, residentCols, residentProbs,
        fullTransRowOffsets, fullTransCols, fullTransProbs, post);
    checkBpCuda(cudaGetLastError());
    return true;
}

} // namespace gpu_pairs

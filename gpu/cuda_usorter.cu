#include "cuda_usorter.h"
#include <cuda_runtime.h>
#include <climits>
#include <stdexcept>

namespace gpu_pairs {
namespace {

inline void checkKernel(cudaError_t status)
{
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

// A block computes one query against one postings tile. Eight lanes share
// each query word; integer additions commute even for repeated words.
__global__ void countWordsBatchKernel(const WordTile *tiles, unsigned indexSize,
    const unsigned *offsets, const std::uint16_t *words, const std::uint16_t *mults, unsigned *out)
{
    __shared__ unsigned counts[WordTileSize];
    const unsigned tid = threadIdx.x, q = blockIdx.y;
    for (unsigned i = tid; i < WordTileSize; i += blockDim.x) counts[i] = 0;
    __syncthreads();
    const WordTile tile = tiles[blockIdx.x];
    for (unsigned k = offsets[q]+tid/8; k < offsets[q+1]; k += blockDim.x/8) {
        const unsigned word = words[k], mult = mults[k];
        const unsigned end = tile.offsets[word+1];
        for (unsigned j = tile.offsets[word]+(tid&7); j < end; j += 8) {
            const unsigned hit = tile.postings[j];
            atomicAdd(&counts[hit & (WordTileSize-1)], mult*(hit >> 16));
        }
    }
    __syncthreads();
    const unsigned base = blockIdx.x*WordTileSize;
    for (unsigned i = tid; i < min(WordTileSize,indexSize-base); i += blockDim.x)
        out[size_t(q)*indexSize+base+i] = counts[i];
}

// Mirror the stock middle-pivot Hoare sort. Each lane exchanges one pair
// from the two disjoint ends of the partition. Even excluded lower counts
// participate because their positions determine the order of tied hits.
__global__ void rankQueries(const unsigned *counts, unsigned baseSize, unsigned limit,
    USorterGpuCand *work, USorterGpuCand *ranked, const unsigned *overlaps,
    const unsigned *added, const unsigned *prefixes, unsigned addedCount)
{
    __shared__ int2 pending[32];
    const unsigned lane = threadIdx.x;
    const unsigned size = baseSize + (prefixes ? prefixes[blockIdx.x] : 0);
    auto *row = work+size_t(blockIdx.x)*(baseSize+addedCount);
    const auto *values = counts+size_t(blockIdx.x)*baseSize;
    for (unsigned i = lane; i < size; i += 32) {
        const unsigned value = i < baseSize ? values[i] : overlaps[size_t(blockIdx.x)*gridDim.x+added[i-baseSize]];
        row[i] = {value,i};
    }
    __syncwarp();
    int left = 0, right = int(size)-1, depth = 0;
    while (true) {
        if (left < right) {
            const unsigned pivot = row[left+(right-left)/2].count;
            int i = left, j = right;
            while (j-i >= 63) {
                const auto a = row[i+lane], b = row[j-lane];
                const unsigned low = __ballot_sync(~0u,a.count <= pivot);
                const unsigned high = __ballot_sync(~0u,b.count >= pivot);
                const unsigned swaps = min(__popc(low),__popc(high));
                const int ai = __fns(low,0,lane+1), bi = __fns(high,0,lane+1);
                USorterGpuCand av{__shfl_sync(~0u,a.count,ai&31),__shfl_sync(~0u,a.targetIdx,ai&31)};
                USorterGpuCand bv{__shfl_sync(~0u,b.count,bi&31),__shfl_sync(~0u,b.targetIdx,bi&31)};
                if (lane < swaps) { row[i+ai] = bv; row[j-bi] = av; }
                __syncwarp();
                i += __popc(low) == swaps ? 32 : __fns(low,0,swaps+1);
                j -= __popc(high) == swaps ? 32 : __fns(high,0,swaps+1);
            }
            if (!lane) {
                while (i <= j) {
                    while (row[i].count > pivot) ++i;
                    while (row[j].count < pivot) --j;
                    if (i <= j) {
                        const auto a = row[i]; row[i++] = row[j]; row[j--] = a;
                    }
                }
            }
            i = __shfl_sync(~0u,i,0);
            j = __shfl_sync(~0u,j,0);
            __syncwarp();
            const bool needRight = i < right && unsigned(i) < limit;
            if (left < j && needRight) {
                // Process the smaller interval first to bound stack depth.
                const bool smallLeft = j-left < right-i;
                if (!lane) pending[depth] = smallLeft ? make_int2(i,right) : make_int2(left,j);
                ++depth;
                if (smallLeft) right = j; else left = i;
            } else if (left < j) right = j;
            else if (needRight) left = i;
            else left = right;
        } else if (depth) {
            __syncwarp();
            const int2 next = pending[--depth]; left = next.x; right = next.y;
        } else break;
    }
    const unsigned top = row[0].count;
    const unsigned cutoff = top < 2 ? ~0u : max(1u,top/2-1);
    for (unsigned k = lane; k < limit; k += 32) {
        USorterGpuCand hit{0,0};
        if (k < size && row[k].count >= cutoff) hit = row[k];
        ranked[size_t(blockIdx.x)*limit+k] = hit;
    }
}

// Per-query block (256 threads): finds maxU across [0, indexSize), computes
// baseMinU = max(1, maxU/2 - 1), and extracts all (count, targetIdx) >= baseMinU.
__global__ void extractQueryCandidatesKernel(
    const std::uint32_t * __restrict__ outU,
    unsigned indexSize,
    unsigned * __restrict__ outMaxU,
    unsigned * __restrict__ outCandCount,
    USorterGpuCand * __restrict__ outCands)
{
    __shared__ unsigned warpMax[8];
    __shared__ unsigned sMaxU;
    __shared__ unsigned sCount;

    const unsigned q = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const std::uint32_t * __restrict__ row = outU + std::size_t(q) * indexSize;

    unsigned localMax = 0u;
    for (unsigned t = tid; t < indexSize; t += 256u) {
        const unsigned v = row[t];
        if (v > localMax)
            localMax = v;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        const unsigned other = __shfl_down_sync(0xffffffffu, localMax, offset);
        if (other > localMax)
            localMax = other;
    }
    if ((tid & 31u) == 0u)
        warpMax[tid >> 5] = localMax;
    __syncthreads();

    if (tid == 0u) {
        unsigned m = warpMax[0];
        for (unsigned w = 1u; w < 8u; ++w)
            if (warpMax[w] > m)
                m = warpMax[w];
        sMaxU = m;
        sCount = 0u;
        outMaxU[q] = m;
    }
    __syncthreads();

    const unsigned maxU = sMaxU;
    if (maxU == 0u) {
        if (tid == 0u)
            outCandCount[q] = 0u;
        return;
    }

    const unsigned minU = (maxU / 2u > 1u) ? (maxU / 2u - 1u) : 1u;
    USorterGpuCand * __restrict__ dst = outCands + std::size_t(q) * kMaxUSorterGpuCands;

    for (unsigned t = tid; t < indexSize; t += 256u) {
        const unsigned v = row[t];
        if (v >= minU) {
            const unsigned pos = atomicAdd(&sCount, 1u);
            if (pos < kMaxUSorterGpuCands)
                dst[pos] = {v, t};
        }
    }
    __syncthreads();

    if (tid == 0u)
        outCandCount[q] = (sCount <= kMaxUSorterGpuCands) ? sCount : UINT_MAX;
}

} // namespace

void launchUSorterCountWordsBatch(const WordTile *tiles, unsigned indexSize, unsigned queryCount,
    const unsigned *offsets, const std::uint16_t *words, const std::uint16_t *mults, unsigned *counts)
{
    const dim3 grid((indexSize+WordTileSize-1)/WordTileSize,queryCount);
    countWordsBatchKernel<<<grid,128>>>(tiles,indexSize,offsets,words,mults,counts);
    checkKernel(cudaGetLastError());
}

void launchUSorterRank(const unsigned *counts, unsigned size, unsigned queries, unsigned limit,
    USorterGpuCand *scratch, USorterGpuCand *ranked, const unsigned *overlaps,
    const unsigned *added, const unsigned *prefixes, unsigned addedCount)
{
    rankQueries<<<queries,32>>>(counts,size,limit,scratch,ranked,overlaps,added,prefixes,addedCount);
    checkKernel(cudaGetLastError());
}

void launchUSorterExtractCandidates(
    const std::uint32_t *outU,
    unsigned indexSize,
    unsigned queryCount,
    unsigned *outMaxU,
    unsigned *outCandCount,
    USorterGpuCand *outCands)
{
    if (!queryCount)
        return;
    extractQueryCandidatesKernel<<<queryCount, 256u>>>(
        outU, indexSize, outMaxU, outCandCount, outCands);
    checkKernel(cudaGetLastError());
}

} // namespace gpu_pairs

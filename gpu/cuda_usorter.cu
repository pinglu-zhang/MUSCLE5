#include "cuda_usorter.h"
#include <cuda_runtime.h>
#include <cub/block/block_merge_sort.cuh>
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
    const unsigned *queries, unsigned *out)
{
    __shared__ unsigned counts[WordTileSize];
    const unsigned tid = threadIdx.x, q = blockIdx.y;
    for (unsigned i = tid; i < WordTileSize; i += blockDim.x) counts[i] = 0;
    __syncthreads();
    const WordTile tile = tiles[blockIdx.x];
    for (unsigned k = queries[q]+tid/8; k < queries[q+1]; k += blockDim.x/8) {
        const unsigned term = queries[k], word = term & 65535u, mult = term >> 16;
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
    auto *out = ranked+size_t(blockIdx.x)*limit;
    unsigned best = 0, second = 0, index = 0;
    for (unsigned i = lane; i < size; i += 32) {
        const unsigned value = i < baseSize ? values[i] : overlaps[size_t(blockIdx.x)*gridDim.x+added[i-baseSize]];
        row[i] = {value,i};
        second = max(second,min(best,value));
        if (value > best) { best = value; index = i; }
    }
    unsigned top = best;
    for (int d = 16; d; d >>= 1) top = max(top,__shfl_xor_sync(~0u,top,d));
    const unsigned cutoff = top < 2 ? ~0u : max(1u,top/2-1);
    unsigned keep = limit;
    // When every lane holds at most one qualifying hit, the whole candidate
    // set is in registers. Only ties in the returned prefix require Hoare order.
    if (__all_sync(~0u,second < cutoff)) {
        const unsigned hits = __ballot_sync(~0u,best >= cutoff);
        keep = min(limit,unsigned(__popc(hits)));
        unsigned rank = 0;
        bool tied = false;
        for (unsigned mask = hits; mask; mask &= mask-1) {
            const unsigned other = __ffs(mask)-1;
            const unsigned score = __shfl_sync(~0u,best,other);
            rank += score > best;
            tied |= score == best && other != lane;
        }
        if (!__any_sync(~0u,tied && rank < keep)) {
            if (rank < keep) out[rank] = {best,index};
            for (unsigned k = keep+lane; k < limit; k += 32) out[k] = {0,0};
            return;
        }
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
            // In the tail the two scans overlap. Pair stops in scan order
            // until they cross. The last exchanged pair supplies the
            // sentinels for the remaining scans, exactly as in the CPU loop.
            while (i <= j) {
                const unsigned n = unsigned(j-i+1), width = min(n,32u);
                const auto a = lane < width ? row[i+lane] : USorterGpuCand{};
                const auto b = lane < width ? row[j-lane] : USorterGpuCand{};
                const unsigned low = __ballot_sync(~0u,lane < width && a.count <= pivot);
                const unsigned high = __ballot_sync(~0u,lane < width && b.count >= pivot);
                const unsigned ai = __fns(low,0,lane+1), bi = __fns(high,0,lane+1);
                const unsigned swaps = __popc(__ballot_sync(~0u,ai < width && bi < width && ai+bi < n));
                USorterGpuCand av{__shfl_sync(~0u,a.count,ai&31),__shfl_sync(~0u,a.targetIdx,ai&31)};
                USorterGpuCand bv{__shfl_sync(~0u,b.count,bi&31),__shfl_sync(~0u,b.targetIdx,bi&31)};
                if (lane < swaps) { row[i+ai] = bv; row[j-bi] = av; }
                __syncwarp();
                unsigned dl = min(width,__fns(low,0,swaps+1));
                unsigned dr = min(width,__fns(high,0,swaps+1));
                if (swaps) {
                    const unsigned x = __shfl_sync(~0u,ai,swaps-1);
                    const unsigned y = __shfl_sync(~0u,bi,swaps-1);
                    if (x+y+2 >= n) { dl = x+1; dr = y+1; }
                    else { dl = min(dl,n-1-y); dr = min(dr,n-1-x); }
                }
                i += int(dl);
                j -= int(dr);
            }
            const bool needRight = i < right && unsigned(i) < keep && pivot >= cutoff;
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
    for (unsigned k = lane; k < limit; k += 32) {
        USorterGpuCand hit{0,0};
        if (k < size && row[k].count >= cutoff) hit = row[k];
        out[k] = hit;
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
    const unsigned *queries, unsigned *counts)
{
    const dim3 grid((indexSize+WordTileSize-1)/WordTileSize,queryCount);
    countWordsBatchKernel<<<grid,128>>>(tiles,indexSize,queries,counts);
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

namespace gpu_pairs {
namespace {
struct RankedWord {
    unsigned long long count;
    float score;
    unsigned id;
};

struct BetterWord {
    __device__ bool operator()(const RankedWord &a, const RankedWord &b) const
    {
        if (a.score != b.score) return a.score > b.score;
        if (a.count != b.count) return a.count > b.count;
        return a.id < b.id;
    }
};

// Each block owns one reusable row. Only the first occurrence of a target
// appends its index. Clearing just those entries keeps 5-mer searches sparse.
template<unsigned Threads, unsigned Items>
__global__ void normalizedRanks(const size_t *offsets, const unsigned *postings,
    const WordTarget *targets, unsigned n, const float *scales, unsigned stride,
    const unsigned *words, const WordQuery *queries, unsigned count, unsigned limit,
    unsigned long long *counts, unsigned *touched, unsigned *out)
{
    using Sort = cub::BlockMergeSort<RankedWord, Threads, Items>;
    __shared__ typename Sort::TempStorage temp;
    __shared__ unsigned hits;
    const unsigned tid = threadIdx.x;
    counts += size_t(blockIdx.x)*n;
    touched += size_t(blockIdx.x)*n;
    constexpr unsigned capacity = Threads*Items;
    for (unsigned k = blockIdx.x; k < count; k += gridDim.x) {
        const WordQuery q = queries[k];
        if (!tid) hits = 0;
        __syncthreads();
        for (unsigned w = q.first+tid/32; w < q.end; w += Threads/32) {
            const unsigned word = words[w];
            const size_t end = offsets[word+1];
            for (size_t p = offsets[word]+tid%32; p < end; p += 32) {
                const unsigned i = postings[p];
                if (targets[i].id != q.id && !atomicAdd(counts+i,1ULL))
                    touched[atomicAdd(&hits,1u)] = i;
            }
        }
        __syncthreads();
        const unsigned size = hits;
        const float *scale = scales+size_t(q.lengthIndex)*stride;
        RankedWord best[Items];
        for (unsigned base = 0; base < size; ) {
            const unsigned keep = base ? limit : 0;
            #pragma unroll
            for (unsigned j = 0; j < Items; ++j) {
                const unsigned r = tid*Items+j;
                if (r < keep) continue;
                const unsigned pos = base+r-keep;
                RankedWord hit{0,0.f,UINT_MAX};
                if (pos < size) {
                    const unsigned i = touched[pos];
                    const WordTarget t = targets[i];
                    const auto v = counts[i];
                    counts[i] = 0;
                    hit = {v,__fmul_rn(__ull2float_rn(v),scale[t.lengthIndex]),t.id};
                }
                best[j] = hit;
            }
            Sort(temp).Sort(best,BetterWord{});
            __syncthreads();
            base += capacity-keep;
        }
        #pragma unroll
        for (unsigned j = 0; j < Items; ++j) {
            const unsigned r = tid*Items+j;
            if (r < limit) out[size_t(k)*limit+r] = r < size ? best[j].id : UINT_MAX;
        }
        __syncthreads();
    }
}
}

void launchNormalizedRanks(const size_t *offsets, const unsigned *postings,
    const WordTarget *targets, unsigned n, const float *scales, unsigned stride,
    const unsigned *words, const WordQuery *queries, unsigned count, unsigned limit,
    unsigned blocks, unsigned long long *counts, unsigned *touched, unsigned *out)
{
    if (limit <= 3)
        normalizedRanks<128,2><<<blocks,128>>>(offsets,postings,targets,n,scales,stride,
            words,queries,count,limit,counts,touched,out);
    else
        normalizedRanks<256,4><<<blocks,256>>>(offsets,postings,targets,n,scales,stride,
            words,queries,count,limit,counts,touched,out);
    checkKernel(cudaGetLastError());
}
}

namespace gpu_pairs {
namespace {
// Each lane owns a contiguous strip of the Y row. Its right boundary
// advances to the next lane one step later. At most 1024 substitutions fit
// in the shorter row, so all BLOSUM62 scores fit exactly in signed int.
template<int Width>
__global__ void proteinGuide(const unsigned char *letters, const size_t *offsets,
    const int *score, const GuidePair *pairs, unsigned n, int *out)
{
    const unsigned k = (blockIdx.x*blockDim.x+threadIdx.x)/32;
    if (k >= n) return;
    const auto pair = pairs[k];
    const unsigned lane = threadIdx.x%32;
    const unsigned char *x = letters+offsets[pair.x], *y = letters+offsets[pair.y];
    const unsigned nx = unsigned(offsets[pair.x+1]-offsets[pair.x]);
    const unsigned ny = unsigned(offsets[pair.y+1]-offsets[pair.y]);
    int h[Width] = {}, v[Width] = {}, code[Width];
    #pragma unroll
    for (int j = 0; j < Width; ++j)
        code[j] = lane*Width+j < ny ? y[lane*Width+j] : 20;
    int right = 0, gap = 0, corner = 0, best = 0;
    for (unsigned t = 0; t < nx+31; ++t) {
        const unsigned i = t-lane;
        const int fromLeft = __shfl_up_sync(~0u,right,1);
        const int fromGap = __shfl_up_sync(~0u,gap,1);
        if (i >= nx || lane*Width >= ny) continue;
        int left = lane ? fromLeft : 0, diag = corner;
        corner = left;
        gap = lane ? fromGap : 0;
        const int *row = score+21*x[i];
        #pragma unroll
        for (int j = 0; j < Width; ++j) {
            gap = max(gap-50,left-550);
            v[j] = max(v[j]-50,h[j]-550);
            left = max(max(0,diag+row[code[j]]),max(v[j],gap));
            diag = h[j];
            h[j] = left;
            best = max(best,left);
        }
        right = left;
    }
    for (int d = 16; d; d /= 2) best = max(best,__shfl_down_sync(~0u,best,d));
    if (!lane) out[pair.index] = best;
}
}

void launchProteinGuide(const unsigned char *letters, const size_t *offsets,
    const int *score, const GuidePair *pairs, unsigned count, unsigned columns, int *best)
{
    const unsigned blocks = (count+3)/4;
    switch (columns) {
    case 128: proteinGuide<4><<<blocks,128>>>(letters,offsets,score,pairs,count,best); break;
    case 256: proteinGuide<8><<<blocks,128>>>(letters,offsets,score,pairs,count,best); break;
    case 512: proteinGuide<16><<<blocks,128>>>(letters,offsets,score,pairs,count,best); break;
    default: proteinGuide<32><<<blocks,128>>>(letters,offsets,score,pairs,count,best); break;
    }
    checkKernel(cudaGetLastError());
}
}

namespace gpu_pairs {
namespace {
__device__ long long extendDiagonal(const unsigned char *x, unsigned nx,
    const unsigned char *y, unsigned ny, unsigned p, unsigned q, unsigned span, const int *score)
{
    long long seed = 0, sum = 0, left = 0, right = 0;
    for (unsigned k = 0; k < span; ++k)
        seed += score[21*x[p+k]+y[q+k]];
    for (unsigned k = 1; k <= min(p,q); ++k) {
        sum += score[21*x[p-k]+y[q-k]];
        left = max(left,sum);
        if (sum < left-700) break;
    }
    sum = 0;
    for (unsigned k = span; k < min(nx-p,ny-q); ++k) {
        sum += score[21*x[p+k]+y[q+k]];
        right = max(right,sum);
        if (sum < right-700) break;
    }
    return seed+left+right;
}

struct SeedRank { long long cost; unsigned id; };
struct BetterSeed {
    __device__ bool operator()(const SeedRank &a, const SeedRank &b) const
    {
        return a.cost == b.cost ? a.id < b.id : a.cost < b.cost;
    }
};

// One warp extends all postings of a seed. Only integer maxima are shared.
// Sort after all extensions have finished, using the CPU (penalty-best,id) key.
__global__ void seedRanks(const unsigned char *letters, const size_t *offsets, const int *matrix,
    const int *penalty, const SeedHit *index, const SeedWord *words, const unsigned *starts,
    unsigned n, unsigned limit, unsigned long long *best, unsigned *touched, unsigned *ranks)
{
    constexpr unsigned threads = 256, items = 4;
    using Sort = cub::BlockMergeSort<SeedRank,threads,items>;
    __shared__ typename Sort::TempStorage temp;
    __shared__ int score[21*21];
    __shared__ unsigned hits;
    const unsigned tid = threadIdx.x;
    for (unsigned i = tid; i < 21*21; i += threads) score[i] = matrix[i];
    best += size_t(blockIdx.x)*n;
    touched += size_t(blockIdx.x)*n;
    for (unsigned i = blockIdx.x; i < n; i += gridDim.x) {
        if (!tid) hits = 0;
        __syncthreads();
        const auto *x = letters+offsets[i];
        const unsigned nx = unsigned(offsets[i+1]-offsets[i]);
        for (unsigned w = starts[i]+tid/32; w < starts[i+1]; w += threads/32) {
            const auto word = words[w];
            for (unsigned k = tid%32; k < word.count; k += 32) {
                const auto hit = index[word.first+k];
                const unsigned j = hit.Seq;
                if (i == j) continue;
                const auto *y = letters+offsets[j];
                const unsigned ny = unsigned(offsets[j+1]-offsets[j]);
                const long long v = extendDiagonal(x,nx,y,ny,word.pos,hit.Pos,word.span,score);
                if (v > 0 && !atomicMax(best+j,static_cast<unsigned long long>(v)))
                    touched[atomicAdd(&hits,1u)] = j;
            }
        }
        __syncthreads();
        const unsigned size = hits;
        SeedRank top[items];
        for (unsigned base = 0; base < size; ) {
            const unsigned keep = base ? limit : 0;
            #pragma unroll
            for (unsigned k = 0; k < items; ++k) {
                const unsigned r = tid*items+k;
                if (r < keep) continue;
                const unsigned pos = base+r-keep;
                SeedRank candidate{LLONG_MAX,UINT_MAX};
                if (pos < size) {
                    const unsigned j = touched[pos];
                    candidate = {penalty[j]-static_cast<long long>(best[j]),j};
                    best[j] = 0;
                }
                top[k] = candidate;
            }
            Sort(temp).Sort(top,BetterSeed{});
            __syncthreads();
            base += threads*items-keep;
        }
        #pragma unroll
        for (unsigned k = 0; k < items; ++k) {
            const unsigned r = tid*items+k;
            if (r < limit) ranks[size_t(i)*limit+r] = r < size ? top[k].id : UINT_MAX;
        }
        __syncthreads();
    }
}
}

void launchSeedRanks(const unsigned char *letters, const size_t *offsets, const int *score,
    const int *penalty, const SeedHit *index, const SeedWord *words, const unsigned *starts,
    unsigned n, unsigned limit, unsigned blocks, unsigned long long *best, unsigned *touched, unsigned *ranks)
{
    seedRanks<<<blocks,256>>>(letters,offsets,score,penalty,index,words,starts,n,limit,best,touched,ranks);
    checkKernel(cudaGetLastError());
}
}

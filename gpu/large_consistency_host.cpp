#include "cuda_hmm_shared.h"
#include "large_consistency.h"
#include "sparseposttranspose.h"

namespace {
using namespace gpu_pairs;

// Lay out both orientations in the same (bridge sequence, bridge residue)
// order as ConsPair, including the transposed half of the pair triangle.
void fillSequenceRows(MPCFlat &m, unsigned y, const std::vector<unsigned> &start,
    RowOffset *outOffsets, RowOffset baseOffset, BridgeValue *outValues)
{
    const unsigned length = m.GetSeqLength(y), n = m.GetSeqCount();
    std::vector<RowOffset> localOff(length + 1, 0);
    for (unsigned z = 0; z < n; ++z) {
        if (z == y)
            continue;
        const auto &a = m.GetSparsePost(m.GetPairIndex(std::min(y, z), std::max(y, z)));
        if (y < z) {
            for (unsigned i = 0; i < length; ++i)
                localOff[i + 1] += a.m_Offsets[i + 1] - a.m_Offsets[i];
        } else {
            const unsigned end = a.m_Offsets[a.m_LX];
            for (unsigned k = 0; k < end; ++k)
                ++localOff[a.GetCol_Offset(k) + 1];
        }
    }
    for (unsigned i = 0; i < length; ++i)
        localOff[i + 1] += localOff[i];
    for (unsigned i = 0; i < length; ++i)
        outOffsets[i] = baseOffset + localOff[i];

    std::vector<RowOffset> cursor = localOff;
    for (unsigned z = 0; z < n; ++z) {
        if (z == y)
            continue;
        const auto &a = m.GetSparsePost(m.GetPairIndex(std::min(y, z), std::max(y, z)));
        const unsigned sz = start[z];
        if (y < z) {
            for (unsigned i = 0; i < length; ++i) {
                RowOffset dstIdx = cursor[i];
                const unsigned kEnd = a.m_Offsets[i + 1];
                for (unsigned k = a.m_Offsets[i]; k < kEnd; ++k)
                    outValues[dstIdx++] = {sz + a.GetCol_Offset(k), a.GetProb_Offset(k)};
                cursor[i] = dstIdx;
            }
        } else {
            for (unsigned i = 0; i < a.m_LX; ++i) {
                const unsigned res = sz + i;
                const unsigned kEnd = a.m_Offsets[i + 1];
                for (unsigned k = a.m_Offsets[i]; k < kEnd; ++k) {
                    const unsigned col = a.GetCol_Offset(k);
                    outValues[cursor[col]++] = {res, a.GetProb_Offset(k)};
                }
            }
        }
    }
}

struct LargeConsistencyStreams {
    cudaStream_t streams[2] = {nullptr, nullptr};
    cudaEvent_t denseReady = nullptr;

    LargeConsistencyStreams()
    {
        EnsureCudaDeviceSelected();
        checkCuda(cudaStreamCreateWithFlags(&streams[0], cudaStreamNonBlocking));
        checkCuda(cudaStreamCreateWithFlags(&streams[1], cudaStreamNonBlocking));
        checkCuda(cudaEventCreateWithFlags(&denseReady, cudaEventDisableTiming));
    }

    ~LargeConsistencyStreams()
    {
        safeCudaEventDestroy(denseReady);
        safeCudaStreamDestroy(streams[0]);
        safeCudaStreamDestroy(streams[1]);
    }
};

struct LargeConsistencyScratch {
    DeviceBuffer<float> dense;
    DeviceBuffer<BridgeValue> values, outsideValues;
    DeviceBuffer<RowOffset> rows, outsideRows;

    // Double-buffered across 2 CUDA streams to overlap H2D, compute, and D2H.
    DeviceBuffer<std::uint32_t> ryIn[2], origIn[2], rySorted[2], origSorted[2], ryOffsets[2];
    DeviceBuffer<std::uint16_t> gxIn[2], gxSorted[2];
    DeviceBuffer<float> pInOut[2], pSorted[2];
    DeviceBuffer<byte> sortScratch[2];

    PinnedHostBuffer<BridgeValue> hostBridge;
    PinnedHostBuffer<std::uint32_t> hostRy[2];
    PinnedHostBuffer<std::uint16_t> hostGx[2];
    PinnedHostBuffer<float> hostP[2];
};

struct BatchPairItem {
    unsigned pair;
    unsigned x;
    unsigned y;
    unsigned base;
    unsigned count;
    std::uint16_t colBase;
};

void uploadSequenceRangeRows(MPCFlat &m, unsigned seqLo, unsigned seqHi,
    const std::vector<unsigned> &start, const std::vector<RowOffset> &sizes,
    unsigned threads, PinnedHostBuffer<BridgeValue> &hostBridge,
    BridgeValue *devValues, DeviceBuffer<RowOffset> &devRows, cudaStream_t stream)
{
    const unsigned totalResidues = start[seqHi] - start[seqLo];
    std::vector<RowOffset> offsets(totalResidues + 1, 0);
    RowOffset devCursor = 0;
    for (unsigned cLo = seqLo; cLo < seqHi; ) {
        unsigned cHi = cLo + 1;
        RowOffset chunkEntries = sizes[cLo];
        while (cHi < seqHi && chunkEntries + sizes[cHi] <= hostBridge.capacity)
            chunkEntries += sizes[cHi++];

        std::vector<RowOffset> seqOffsetInChunk(cHi - cLo + 1, 0);
        for (unsigned y = cLo; y < cHi; ++y)
            seqOffsetInChunk[y - cLo + 1] = seqOffsetInChunk[y - cLo] + sizes[y];

#pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
        for (int idx = 0; idx < int(cHi - cLo); ++idx) {
            const unsigned y = cLo + unsigned(idx);
            const RowOffset localBase = seqOffsetInChunk[idx];
            fillSequenceRows(
                m, y, start,
                offsets.data() + (start[y] - start[seqLo]),
                devCursor + localBase,
                hostBridge.ptr + localBase);
        }

        if (chunkEntries) {
            checkCuda(cudaMemcpyAsync(devValues + devCursor, hostBridge.ptr,
                chunkEntries * sizeof(BridgeValue), cudaMemcpyHostToDevice, stream));
            checkCuda(cudaStreamSynchronize(stream));
            CudaStats().bytesToDevice += chunkEntries * sizeof(BridgeValue);
        }
        devCursor += chunkEntries;
        cLo = cHi;
    }
    offsets[totalResidues] = devCursor;
    devRows.reserve(offsets.size());
    checkCuda(cudaMemcpyAsync(devRows.ptr, offsets.data(),
        offsets.size() * sizeof(RowOffset), cudaMemcpyHostToDevice, stream));
    checkCuda(cudaStreamSynchronize(stream));
    CudaStats().bytesToDevice += offsets.size() * sizeof(RowOffset);
}

void unpackCompletedSlot(MPCFlat &m, unsigned lo, unsigned hi, unsigned iter,
    unsigned threads, const std::vector<BatchPairItem> &items, const float *hostP, bool verify)
{
    const int nPairs = int(items.size());
    if (verify) {
        for (int idx = 0; idx < nPairs; ++idx) {
            const BatchPairItem item = items[idx];
            const unsigned beginY = std::max(item.x + 1, lo);
            const bool sample = (item.x == 0 || item.x == hi / 2) &&
                (item.y == beginY || item.y + 1 == hi);
            if (!sample)
                continue;
            m.ConsPair(item.pair);
            const auto &dst = m.GetUpdatedSparsePost(item.pair);
            const float *got = hostP + item.base;
            for (unsigned k = 0; k < item.count; ++k) {
                const float expected = dst.GetProb_Offset(k);
                if (std::memcmp(&expected, got + k, sizeof(float)))
                    Die("Large CUDA consistency mismatch: iter %u pair %u entry %u",
                        iter, item.pair, k);
            }
        }
    }

#pragma omp parallel for num_threads(threads) schedule(dynamic, 32)
    for (int idx = 0; idx < nPairs; ++idx) {
        const BatchPairItem item = items[idx];
        const auto &a = m.GetSparsePost(item.pair);
        auto &dst = m.GetUpdatedSparsePost(item.pair);
        const unsigned lx = a.m_LX;
        if (iter == 0) {
            std::memcpy(dst.m_Offsets, a.m_Offsets, (lx + 1) * sizeof(unsigned));
            const float *probs = hostP + item.base;
            for (unsigned k = 0; k < item.count; ++k) {
                dst.SetCol_Offset(k, a.GetCol_Offset(k));
                dst.SetProb_Offset(k, probs[k]);
            }
        } else {
            const float *probs = hostP + item.base;
            for (unsigned k = 0; k < item.count; ++k)
                dst.SetProb_Offset(k, probs[k]);
        }
    }
}

void updateLargeSlab(MPCFlat &m, unsigned lo, unsigned hi, unsigned iter,
    const std::vector<unsigned> &start, const std::vector<RowOffset> &sizes,
    unsigned maxBatchCols, unsigned slotMaxEdges, unsigned threads,
    LargeConsistencyScratch &sc, LargeConsistencyStreams &st, bool verify)
{
    RowOffset slabTotal = 0;
    for (unsigned y = lo; y < hi; ++y)
        slabTotal += sizes[y];
    sc.values.reserve(slabTotal);
    uploadSequenceRangeRows(m, lo, hi, start, sizes, threads,
        sc.hostBridge, sc.values.ptr, sc.rows, st.streams[0]);

    const unsigned slabResidues = start[hi] - start[lo];
    unsigned endBit = 1;
    while ((1u << endBit) < slabResidues)
        ++endBit;
    const std::size_t sortBytes = largeSortScratchBytes(slotMaxEdges, endBit);
    for (int s = 0; s < 2; ++s) {
        sc.sortScratch[s].reserve(sortBytes);
        sc.ryOffsets[s].reserve(std::size_t(slabResidues) + 2);
    }

    const unsigned totalResidues = start.back();
    const float scale = 1.0f / float(m.GetSeqCount());
    std::vector<BatchPairItem> slotPairs[2];
    bool slotPending[2] = {false, false};

    for (unsigned x0 = 0; x0 + 1 < hi; ) {
        const unsigned xLimit = (x0 < lo) ? lo : (hi - 1);
        unsigned x1 = x0 + 1;
        unsigned batchCols = m.GetSeqLength(x0);
        RowOffset outsideCount = (x0 < lo) ? sizes[x0] : 0;
        while (x1 < xLimit) {
            const unsigned nextLen = m.GetSeqLength(x1);
            if (batchCols + nextLen > maxBatchCols)
                break;
            if (x0 < lo && outsideCount + sizes[x1] > sc.outsideValues.capacity)
                break;
            batchCols += nextLen;
            if (x0 < lo)
                outsideCount += sizes[x1];
            ++x1;
        }

        const RowOffset *leftRows = nullptr;
        const BridgeValue *leftValues = nullptr;
        if (x0 >= lo) {
            leftRows = sc.rows.ptr + (start[x0] - start[lo]);
            leftValues = sc.values.ptr;
        } else {
            uploadSequenceRangeRows(m, x0, x1, start, sizes, threads,
                sc.hostBridge, sc.outsideValues.ptr, sc.outsideRows, st.streams[0]);
            leftRows = sc.outsideRows.ptr;
            leftValues = sc.outsideValues.ptr;
        }

        checkCuda(cudaMemsetAsync(sc.dense.ptr, 0,
            std::size_t(totalResidues) * batchCols * sizeof(float), st.streams[0]));
        expandLargeRows(leftRows, leftValues, sc.dense.ptr, batchCols, batchCols, st.streams[0]);
        checkCuda(cudaGetLastError());
        checkCuda(cudaEventRecord(st.denseReady, st.streams[0]));
        checkCuda(cudaStreamWaitEvent(st.streams[1], st.denseReady, 0));

        unsigned curX = x0;
        unsigned curY = std::max(curX + 1, lo);
        unsigned subBatchIdx = 0;
        while (curX < x1) {
            const unsigned slot = subBatchIdx & 1u;
            if (slotPending[slot]) {
                checkCuda(cudaStreamSynchronize(st.streams[slot]));
                unpackCompletedSlot(m, lo, hi, iter, threads,
                    slotPairs[slot], sc.hostP[slot].ptr, verify);
                slotPending[slot] = false;
            }

            auto &batchPairs = slotPairs[slot];
            batchPairs.clear();
            unsigned edgeCount = 0;
            while (curX < x1) {
                if (curY >= hi) {
                    ++curX;
                    curY = std::max(curX + 1, lo);
                    continue;
                }
                const unsigned pair = m.GetPairIndex(curX, curY);
                const auto &a = m.GetSparsePost(pair);
                const unsigned cnt = a.m_Offsets[a.m_LX];
                if (!batchPairs.empty() && std::uint64_t(edgeCount) + cnt > slotMaxEdges)
                    break;
                if (cnt > slotMaxEdges)
                    throw std::runtime_error("Single pair exceeds consistency batch edge limit");
                const auto colBase = std::uint16_t(start[curX] - start[x0]);
                batchPairs.push_back({pair, curX, curY, edgeCount, cnt, colBase});
                edgeCount += cnt;
                ++curY;
            }

            if (edgeCount > 0) {
                const int nPairs = int(batchPairs.size());
#pragma omp parallel for num_threads(threads) schedule(dynamic, 32)
                for (int idx = 0; idx < nPairs; ++idx) {
                    const BatchPairItem item = batchPairs[idx];
                    if (!item.count)
                        continue;
                    const auto &a = m.GetSparsePost(item.pair);
                    const unsigned lx = a.m_LX;
                    const unsigned yBase = start[item.y] - start[lo];
                    std::uint32_t *ryOut = sc.hostRy[slot].ptr + item.base;
                    std::uint16_t *gxOut = sc.hostGx[slot].ptr + item.base;
                    float *pOut = sc.hostP[slot].ptr + item.base;
                    for (unsigned i = 0; i < lx; ++i) {
                        const auto gx = std::uint16_t(item.colBase + i);
                        const unsigned kEnd = a.m_Offsets[i + 1];
                        for (unsigned k = a.m_Offsets[i]; k < kEnd; ++k) {
                            ryOut[k] = yBase + a.GetCol_Offset(k);
                            gxOut[k] = gx;
                            pOut[k] = a.GetProb_Offset(k);
                        }
                    }
                }

                cudaStream_t stream = st.streams[slot];
                checkCuda(cudaMemcpyAsync(sc.ryIn[slot].ptr, sc.hostRy[slot].ptr,
                    std::size_t(edgeCount) * sizeof(std::uint32_t), cudaMemcpyHostToDevice, stream));
                checkCuda(cudaMemcpyAsync(sc.gxIn[slot].ptr, sc.hostGx[slot].ptr,
                    std::size_t(edgeCount) * sizeof(std::uint16_t), cudaMemcpyHostToDevice, stream));
                checkCuda(cudaMemcpyAsync(sc.pInOut[slot].ptr, sc.hostP[slot].ptr,
                    std::size_t(edgeCount) * sizeof(float), cudaMemcpyHostToDevice, stream));
                CudaStats().bytesToDevice += std::size_t(edgeCount) *
                    (sizeof(std::uint32_t) + sizeof(std::uint16_t) + sizeof(float));

                runLargeEdgeBatch(
                    sc.rows.ptr, sc.values.ptr,
                    sc.dense.ptr, batchCols, slabResidues,
                    edgeCount, endBit,
                    sc.sortScratch[slot].ptr, sortBytes,
                    sc.ryIn[slot].ptr, sc.origIn[slot].ptr,
                    sc.rySorted[slot].ptr, sc.origSorted[slot].ptr,
                    sc.gxIn[slot].ptr, sc.gxSorted[slot].ptr,
                    sc.pInOut[slot].ptr, sc.pSorted[slot].ptr,
                    sc.ryOffsets[slot].ptr, scale, stream);

                checkCuda(cudaMemcpyAsync(sc.hostP[slot].ptr, sc.pInOut[slot].ptr,
                    std::size_t(edgeCount) * sizeof(float), cudaMemcpyDeviceToHost, stream));
                CudaStats().bytesToHost += std::size_t(edgeCount) * sizeof(float);
                slotPending[slot] = true;
                ++subBatchIdx;
            }
        }

        for (unsigned slot = 0; slot < 2u; ++slot) {
            if (slotPending[slot]) {
                checkCuda(cudaStreamSynchronize(st.streams[slot]));
                unpackCompletedSlot(m, lo, hi, iter, threads,
                    slotPairs[slot], sc.hostP[slot].ptr, verify);
                slotPending[slot] = false;
            }
        }
        x0 = x1;
    }
}

} // namespace

bool CudaLargeConsistency(MPCFlat &m)
{
    const unsigned n = m.GetSeqCount();
    if (m.m_ConsistencyIterCount != 2)
        return false;
    if (m.m_Weights.size() == n) {
        for (float w : m.m_Weights)
            if (w != 1.0f)
                return false;
    }

    std::vector<unsigned> start(n + 1, 0);
    std::vector<RowOffset> sizes(n, 0);
    unsigned longest = 0;
    for (unsigned x = 0; x < n; ++x) {
        const unsigned len = m.GetSeqLength(x);
        if (!len || len > 65535u || len > UINT_MAX - start[x])
            return false;
        start[x + 1] = start[x] + len;
        longest = std::max(longest, len);
    }
    const unsigned totalResidues = start.back();
    RowOffset totalNnz = 0;
    unsigned maxPairNnz = 0;
    for (unsigned p = 0; p < m.m_Pairs.size(); ++p) {
        const auto &a = m.GetSparsePost(p);
        const auto ends = m.GetPair(p);
        const unsigned cnt = a.m_Offsets[a.m_LX];
        sizes[ends.first] += cnt;
        sizes[ends.second] += cnt;
        totalNnz += cnt;
        maxPairNnz = std::max(maxPairNnz, cnt);
    }
    const RowOffset maxSize = *std::max_element(sizes.begin(), sizes.end());
    if (!maxSize || !totalNnz)
        return false;
    const RowOffset totalBridgeEntries = 2 * totalNnz;

    unsigned finished = 0;
    try {
        pairHmmWorkspace().releaseScratch();
        retainedPosteriors().clear();
        CudaReleaseBuildPost(&m);

        std::size_t freeBytes = 0, totalBytes = 0;
        checkCuda(cudaMemGetInfo(&freeBytes, &totalBytes));
        // Keep the free-memory fraction when it exceeds the device-scaled minimum.
        const std::size_t safetyMargin = std::max(freeBytes / 16,
            AdaptiveVramReserveBytes(totalBytes, 16, 256, 1536));
        if (freeBytes <= safetyMargin)
            return false;
        const std::size_t budget = freeBytes - safetyMargin;

        const unsigned slotMaxEdges = std::max(maxPairNnz,
            unsigned(std::min<RowOffset>(32ULL * 1024 * 1024, totalNnz)));
        unsigned endBitMax = 1;
        while ((1u << endBitMax) < totalResidues)
            ++endBitMax;
        const std::size_t sortBytesMax = largeSortScratchBytes(slotMaxEdges, endBitMax);
        const std::size_t singleSlotBytes = std::size_t(slotMaxEdges) *
            (4 * sizeof(std::uint32_t) + 2 * sizeof(std::uint16_t) + 2 * sizeof(float))
            + sortBytesMax + (std::size_t(totalResidues) + 4) * sizeof(std::uint32_t);
        const std::size_t edgeBufBytes = 2 * singleSlotBytes
            + (std::size_t(totalResidues) + 4) * sizeof(RowOffset);
        if (edgeBufBytes >= budget)
            return false;

        const std::size_t perColBytes = std::size_t(totalResidues) * sizeof(float);
        unsigned maxBatchCols = 0;
        RowOffset slabEntries = 0;
        RowOffset outsideCapEntries = 0;

        const std::size_t singleSlabBytes = std::size_t(totalBridgeEntries) * sizeof(BridgeValue);
        const unsigned targetColsSingle = std::min(8192u, std::min(65535u, totalResidues));
        const unsigned minColsPreferred = std::max(longest, std::min(4096u, std::min(65535u, totalResidues)));

        if (singleSlabBytes + edgeBufBytes + std::size_t(minColsPreferred) * perColBytes <= budget) {
            slabEntries = totalBridgeEntries;
            const std::size_t remForDense = budget - singleSlabBytes - edgeBufBytes;
            maxBatchCols = unsigned(std::min<std::size_t>(targetColsSingle, remForDense / perColBytes));
            maxBatchCols = std::max(maxBatchCols, longest);
        } else {
            outsideCapEntries = std::max(maxSize, std::min<RowOffset>(totalBridgeEntries, 64ULL * 1024 * 1024));
            const std::size_t outsideBytes = std::size_t(outsideCapEntries) * sizeof(BridgeValue)
                + (std::size_t(minColsPreferred) + 4) * sizeof(RowOffset);
            unsigned chosenCols = minColsPreferred;
            if (edgeBufBytes + outsideBytes + std::size_t(chosenCols) * perColBytes + maxSize * sizeof(BridgeValue) > budget)
                chosenCols = longest;
            const std::size_t fixedMulti = edgeBufBytes + outsideBytes + std::size_t(chosenCols) * perColBytes;
            if (fixedMulti >= budget)
                return false;
            slabEntries = (budget - fixedMulti) / sizeof(BridgeValue);
            if (slabEntries < maxSize)
                return false;
            maxBatchCols = chosenCols;
        }
        maxBatchCols = std::min(65535u, maxBatchCols);
        if (const char *forceSlabs = getenv("MUSCLE_CUDA_FORCE_SLABS")) {
            const int target = std::atoi(forceSlabs);
            if (target > 1) {
                slabEntries = std::max(maxSize, (totalBridgeEntries + unsigned(target) - 1) / unsigned(target));
                if (!outsideCapEntries)
                    outsideCapEntries = std::max(maxSize, std::min<RowOffset>(totalBridgeEntries, 64ULL * 1024 * 1024));
            }
        }
        if (const char *forceCols = getenv("MUSCLE_CUDA_FORCE_BATCH_COLS")) {
            const int cols = std::atoi(forceCols);
            if (cols > 0)
                maxBatchCols = std::max(longest, std::min(maxBatchCols, unsigned(cols)));
        }
        if (maxBatchCols < longest)
            return false;

        LargeConsistencyStreams st;
        LargeConsistencyScratch sc;
        sc.dense.reserve(std::size_t(totalResidues) * maxBatchCols);
        if (outsideCapEntries)
            sc.outsideValues.reserve(outsideCapEntries);
        for (int s = 0; s < 2; ++s) {
            sc.ryIn[s].reserve(slotMaxEdges);
            sc.origIn[s].reserve(slotMaxEdges);
            sc.rySorted[s].reserve(slotMaxEdges);
            sc.origSorted[s].reserve(slotMaxEdges);
            sc.gxIn[s].reserve(slotMaxEdges);
            sc.gxSorted[s].reserve(slotMaxEdges);
            sc.pInOut[s].reserve(slotMaxEdges);
            sc.pSorted[s].reserve(slotMaxEdges);
            sc.hostRy[s].reserve(slotMaxEdges, false);
            sc.hostGx[s].reserve(slotMaxEdges, false);
            sc.hostP[s].reserve(slotMaxEdges, false);
        }

        const RowOffset hostChunkEntries = std::max(maxSize, std::min<RowOffset>(slabEntries, 128ULL * 1024 * 1024));
        sc.hostBridge.reserve(hostChunkEntries, false);

        const unsigned numPairs = unsigned(m.m_Pairs.size());
        for (unsigned p = 0; p < numPairs; ++p) {
            const auto &a = m.GetSparsePost(p);
            auto &dst = m.GetUpdatedSparsePost(p);
            const unsigned lx = a.m_LX, cnt = a.m_Offsets[lx];
            ReserveSparseRows(dst, std::max(lx, a.m_LY));
            dst.AllocVec(cnt);
            dst.m_LX = lx;
            dst.m_LY = a.m_LY;
            dst.m_VecSize = cnt;
            dst.m_X = a.m_X;
            dst.m_Y = a.m_Y;
        }

        const unsigned threads = std::max(1u, GetRequestedThreadCount());
        const bool verify = getenv("MUSCLE_CUDA_VERIFY") != nullptr ||
            getenv("MUSCLE_CUDA_VERIFY_CONS") != nullptr;

        for (unsigned iter = 0; iter < m.m_ConsistencyIterCount; ++iter) {
            if (!verify)
                ProgressStep(0, numPairs, "Consistency (%u/%u)", iter + 1, m.m_ConsistencyIterCount);
            unsigned slabs = 0;
            for (unsigned lo = 0; lo < n; ) {
                unsigned hi = lo + 1;
                RowOffset count = sizes[lo];
                while (hi < n && count + sizes[hi] <= slabEntries)
                    count += sizes[hi++];
                updateLargeSlab(m, lo, hi, iter, start, sizes,
                    maxBatchCols, slotMaxEdges, threads, sc, st, verify);
                lo = hi;
                ++slabs;
            }
            if (!verify)
                ProgressStep(numPairs - 1, numPairs, "Consistency (%u/%u)", iter + 1, m.m_ConsistencyIterCount);
            std::swap(m.m_ptrSparsePosts, m.m_ptrUpdatedSparsePosts);
            ++finished;
            ++CudaStats().largeConsPasses;
            Log("CUDA large consistency: %u sequences, pass %u, %u slabs\n", n, finished, slabs);
        }
        return true;
    } catch (const std::exception &e) {
        ReportCudaFallback("large consistency", e.what());
        if (!finished)
            return false;
        for (unsigned iter = finished; iter < m.m_ConsistencyIterCount; ++iter)
            m.ConsIter(iter);
        return true;
    }
}

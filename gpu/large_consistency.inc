// Included by the opt-in CUDA adapter to share its checked device buffers.
namespace {
using namespace gpu_pairs;

// Use pinned host memory for full PCIe Gen4 DMA bandwidth when allowed by
// container rlimits, falling back transparently to ordinary heap memory.
template<class T>
struct HostStagingBuffer {
    T *ptr = nullptr;
    size_t capacity = 0;
    bool pinned = false;

    HostStagingBuffer() = default;
    HostStagingBuffer(const HostStagingBuffer &) = delete;
    HostStagingBuffer &operator=(const HostStagingBuffer &) = delete;

    ~HostStagingBuffer() { release(); }

    void release()
    {
        if (!ptr)
            return;
        if (pinned) {
            if (cudaFreeHost(ptr) != cudaSuccess)
                cudaGetLastError();
        } else {
            std::free(ptr);
        }
        ptr = nullptr;
        capacity = 0;
        pinned = false;
    }

    void reserve(size_t n)
    {
        if (n <= capacity)
            return;
        release();
        const size_t bytes = n * sizeof(T);
        void *p = nullptr;
        if (cudaHostAlloc(&p, bytes, cudaHostAllocDefault) == cudaSuccess) {
            ptr = static_cast<T *>(p);
            capacity = n;
            pinned = true;
            return;
        }
        cudaGetLastError();
        p = std::malloc(bytes);
        if (!p)
            throw std::bad_alloc();
        ptr = static_cast<T *>(p);
        capacity = n;
        pinned = false;
    }
};

// Lay out both orientations in the same (bridge sequence, bridge residue)
// order as ConsPair, including the transposed half of the pair triangle.
static void fillSequenceRows(MPCFlat &m, unsigned y, const vector<unsigned> &start,
    RowOffset *outOffsets, RowOffset baseOffset, BridgeValue *outValues)
{
    const unsigned length = m.GetSeqLength(y), n = m.GetSeqCount();
    vector<RowOffset> localOff(length + 1, 0);
    for (unsigned z = 0; z < n; ++z) {
        if (z == y)
            continue;
        const auto &a = m.GetSparsePost(m.GetPairIndex(min(y, z), max(y, z)));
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

    vector<RowOffset> cursor = localOff;
    for (unsigned z = 0; z < n; ++z) {
        if (z == y)
            continue;
        const auto &a = m.GetSparsePost(m.GetPairIndex(min(y, z), max(y, z)));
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
        check(cudaStreamCreateWithFlags(&streams[0], cudaStreamNonBlocking));
        check(cudaStreamCreateWithFlags(&streams[1], cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&denseReady, cudaEventDisableTiming));
    }

    ~LargeConsistencyStreams()
    {
        if (denseReady && cudaEventDestroy(denseReady) != cudaSuccess) cudaGetLastError();
        if (streams[0] && cudaStreamDestroy(streams[0]) != cudaSuccess) cudaGetLastError();
        if (streams[1] && cudaStreamDestroy(streams[1]) != cudaSuccess) cudaGetLastError();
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

    HostStagingBuffer<BridgeValue> hostBridge;
    HostStagingBuffer<std::uint32_t> hostRy[2];
    HostStagingBuffer<std::uint16_t> hostGx[2];
    HostStagingBuffer<float> hostP[2];
};

struct BatchPairItem {
    unsigned pair;
    unsigned x;
    unsigned y;
    unsigned base;
    unsigned count;
    std::uint16_t colBase;
};

static void uploadSequenceRangeRows(MPCFlat &m, unsigned seqLo, unsigned seqHi,
    const vector<unsigned> &start, const vector<RowOffset> &sizes,
    unsigned threads, HostStagingBuffer<BridgeValue> &hostBridge,
    BridgeValue *devValues, DeviceBuffer<RowOffset> &devRows, cudaStream_t stream)
{
    const unsigned totalResidues = start[seqHi] - start[seqLo];
    vector<RowOffset> offsets(totalResidues + 1, 0);
    RowOffset devCursor = 0;
    for (unsigned cLo = seqLo; cLo < seqHi; ) {
        unsigned cHi = cLo + 1;
        RowOffset chunkEntries = sizes[cLo];
        while (cHi < seqHi && chunkEntries + sizes[cHi] <= hostBridge.capacity)
            chunkEntries += sizes[cHi++];

        vector<RowOffset> seqOffsetInChunk(cHi - cLo + 1, 0);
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
            check(cudaMemcpyAsync(devValues + devCursor, hostBridge.ptr,
                chunkEntries * sizeof(BridgeValue), cudaMemcpyHostToDevice, stream));
            check(cudaStreamSynchronize(stream));
            bytesToDevice += chunkEntries * sizeof(BridgeValue);
        }
        devCursor += chunkEntries;
        cLo = cHi;
    }
    offsets[totalResidues] = devCursor;
    devRows.reserve(offsets.size());
    check(cudaMemcpyAsync(devRows.ptr, offsets.data(),
        offsets.size() * sizeof(RowOffset), cudaMemcpyHostToDevice, stream));
    check(cudaStreamSynchronize(stream));
    bytesToDevice += offsets.size() * sizeof(RowOffset);
}

static void unpackCompletedSlot(MPCFlat &m, unsigned lo, unsigned hi, unsigned iter,
    unsigned threads, const vector<BatchPairItem> &items, const float *hostP, bool verify)
{
    const int nPairs = int(items.size());
    if (verify) {
        for (int idx = 0; idx < nPairs; ++idx) {
            const BatchPairItem item = items[idx];
            const unsigned beginY = max(item.x + 1, lo);
            const bool sample = (item.x == 0 || item.x == hi / 2) &&
                (item.y == beginY || item.y + 1 == hi);
            if (!sample)
                continue;
            m.ConsPair(item.pair);
            const auto &dst = m.GetUpdatedSparsePost(item.pair);
            const float *got = hostP + item.base;
            for (unsigned k = 0; k < item.count; ++k) {
                const float expected = dst.GetProb_Offset(k);
                if (memcmp(&expected, got + k, sizeof(float)))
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
            memcpy(dst.m_Offsets, a.m_Offsets, (lx + 1) * sizeof(unsigned));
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

static void updateLargeSlab(MPCFlat &m, unsigned lo, unsigned hi, unsigned iter,
    const vector<unsigned> &start, const vector<RowOffset> &sizes,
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
    const size_t sortBytes = largeSortScratchBytes(slotMaxEdges, endBit);
    for (int s = 0; s < 2; ++s) {
        sc.sortScratch[s].reserve(sortBytes);
        sc.ryOffsets[s].reserve(size_t(slabResidues) + 2);
    }

    const unsigned totalResidues = start.back();
    const float scale = 1.0f / float(m.GetSeqCount());
    vector<BatchPairItem> slotPairs[2];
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

        check(cudaMemsetAsync(sc.dense.ptr, 0,
            size_t(totalResidues) * batchCols * sizeof(float), st.streams[0]));
        expandLargeRows(leftRows, leftValues, sc.dense.ptr, batchCols, batchCols, st.streams[0]);
        check(cudaGetLastError());
        check(cudaEventRecord(st.denseReady, st.streams[0]));
        check(cudaStreamWaitEvent(st.streams[1], st.denseReady, 0));

        unsigned curX = x0;
        unsigned curY = max(curX + 1, lo);
        unsigned subBatchIdx = 0;
        while (curX < x1) {
            const unsigned slot = subBatchIdx & 1u;
            if (slotPending[slot]) {
                check(cudaStreamSynchronize(st.streams[slot]));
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
                    curY = max(curX + 1, lo);
                    continue;
                }
                const unsigned pair = m.GetPairIndex(curX, curY);
                const auto &a = m.GetSparsePost(pair);
                const unsigned cnt = a.m_Offsets[a.m_LX];
                if (!batchPairs.empty() && uint64_t(edgeCount) + cnt > slotMaxEdges)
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
                check(cudaMemcpyAsync(sc.ryIn[slot].ptr, sc.hostRy[slot].ptr,
                    size_t(edgeCount) * sizeof(std::uint32_t), cudaMemcpyHostToDevice, stream));
                check(cudaMemcpyAsync(sc.gxIn[slot].ptr, sc.hostGx[slot].ptr,
                    size_t(edgeCount) * sizeof(std::uint16_t), cudaMemcpyHostToDevice, stream));
                check(cudaMemcpyAsync(sc.pInOut[slot].ptr, sc.hostP[slot].ptr,
                    size_t(edgeCount) * sizeof(float), cudaMemcpyHostToDevice, stream));
                bytesToDevice += size_t(edgeCount) *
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

                check(cudaMemcpyAsync(sc.hostP[slot].ptr, sc.pInOut[slot].ptr,
                    size_t(edgeCount) * sizeof(float), cudaMemcpyDeviceToHost, stream));
                bytesToHost += size_t(edgeCount) * sizeof(float);
                slotPending[slot] = true;
                ++subBatchIdx;
            }
        }

        for (unsigned slot = 0; slot < 2u; ++slot) {
            if (slotPending[slot]) {
                check(cudaStreamSynchronize(st.streams[slot]));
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

    vector<unsigned> start(n + 1, 0);
    vector<RowOffset> sizes(n, 0);
    unsigned longest = 0;
    for (unsigned x = 0; x < n; ++x) {
        const unsigned len = m.GetSeqLength(x);
        if (!len || len > 65535u || len > UINT_MAX - start[x])
            return false;
        start[x + 1] = start[x] + len;
        longest = max(longest, len);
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
        maxPairNnz = max(maxPairNnz, cnt);
    }
    const RowOffset maxSize = *max_element(sizes.begin(), sizes.end());
    if (!maxSize || !totalNnz)
        return false;
    const RowOffset totalBridgeEntries = 2 * totalNnz;

    unsigned finished = 0;
    try {
        workspace().releaseScratch();
        retained.clear();
        CudaReleaseBuildPost(&m);

        size_t freeBytes = 0, totalBytes = 0;
        check(cudaMemGetInfo(&freeBytes, &totalBytes));
        const size_t safetyMargin = max(size_t(1536ULL << 20), freeBytes / 16);
        if (freeBytes <= safetyMargin)
            return false;
        const size_t budget = freeBytes - safetyMargin;

        const unsigned slotMaxEdges = max(maxPairNnz,
            unsigned(min<RowOffset>(32ULL * 1024 * 1024, totalNnz)));
        unsigned endBitMax = 1;
        while ((1u << endBitMax) < totalResidues)
            ++endBitMax;
        const size_t sortBytesMax = largeSortScratchBytes(slotMaxEdges, endBitMax);
        const size_t singleSlotBytes = size_t(slotMaxEdges) *
            (4 * sizeof(std::uint32_t) + 2 * sizeof(std::uint16_t) + 2 * sizeof(float))
            + sortBytesMax + (size_t(totalResidues) + 4) * sizeof(std::uint32_t);
        const size_t edgeBufBytes = 2 * singleSlotBytes
            + (size_t(totalResidues) + 4) * sizeof(RowOffset);
        if (edgeBufBytes >= budget)
            return false;

        const size_t perColBytes = size_t(totalResidues) * sizeof(float);
        unsigned maxBatchCols = 0;
        RowOffset slabEntries = 0;
        RowOffset outsideCapEntries = 0;

        const size_t singleSlabBytes = size_t(totalBridgeEntries) * sizeof(BridgeValue);
        const unsigned targetColsSingle = min(8192u, min(65535u, totalResidues));
        const unsigned minColsPreferred = max(longest, min(4096u, min(65535u, totalResidues)));

        if (singleSlabBytes + edgeBufBytes + size_t(minColsPreferred) * perColBytes <= budget) {
            slabEntries = totalBridgeEntries;
            const size_t remForDense = budget - singleSlabBytes - edgeBufBytes;
            maxBatchCols = unsigned(min<size_t>(targetColsSingle, remForDense / perColBytes));
            maxBatchCols = max(maxBatchCols, longest);
        } else {
            outsideCapEntries = max(maxSize, min<RowOffset>(totalBridgeEntries, 64ULL * 1024 * 1024));
            const size_t outsideBytes = size_t(outsideCapEntries) * sizeof(BridgeValue)
                + (size_t(minColsPreferred) + 4) * sizeof(RowOffset);
            unsigned chosenCols = minColsPreferred;
            if (edgeBufBytes + outsideBytes + size_t(chosenCols) * perColBytes + maxSize * sizeof(BridgeValue) > budget)
                chosenCols = longest;
            const size_t fixedMulti = edgeBufBytes + outsideBytes + size_t(chosenCols) * perColBytes;
            if (fixedMulti >= budget)
                return false;
            slabEntries = (budget - fixedMulti) / sizeof(BridgeValue);
            if (slabEntries < maxSize)
                return false;
            maxBatchCols = chosenCols;
        }
        maxBatchCols = min(65535u, maxBatchCols);
        if (const char *forceSlabs = getenv("MUSCLE_CUDA_FORCE_SLABS")) {
            const int target = atoi(forceSlabs);
            if (target > 1) {
                slabEntries = max(maxSize, (totalBridgeEntries + unsigned(target) - 1) / unsigned(target));
                if (!outsideCapEntries)
                    outsideCapEntries = max(maxSize, min<RowOffset>(totalBridgeEntries, 64ULL * 1024 * 1024));
            }
        }
        if (const char *forceCols = getenv("MUSCLE_CUDA_FORCE_BATCH_COLS")) {
            const int cols = atoi(forceCols);
            if (cols > 0)
                maxBatchCols = max(longest, min(maxBatchCols, unsigned(cols)));
        }
        if (maxBatchCols < longest)
            return false;

        LargeConsistencyStreams st;
        LargeConsistencyScratch sc;
        sc.dense.reserve(size_t(totalResidues) * maxBatchCols);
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
            sc.hostRy[s].reserve(slotMaxEdges);
            sc.hostGx[s].reserve(slotMaxEdges);
            sc.hostP[s].reserve(slotMaxEdges);
        }

        const RowOffset hostChunkEntries = max(maxSize, min<RowOffset>(slabEntries, 128ULL * 1024 * 1024));
        sc.hostBridge.reserve(hostChunkEntries);

        const unsigned numPairs = unsigned(m.m_Pairs.size());
        for (unsigned p = 0; p < numPairs; ++p) {
            const auto &a = m.GetSparsePost(p);
            auto &dst = m.GetUpdatedSparsePost(p);
            const unsigned lx = a.m_LX, cnt = a.m_Offsets[lx];
            dst.AllocLX(lx);
            dst.AllocVec(cnt);
            dst.m_LX = lx;
            dst.m_LY = a.m_LY;
            dst.m_VecSize = cnt;
            dst.m_X = a.m_X;
            dst.m_Y = a.m_Y;
        }

        const unsigned threads = max(1u, GetRequestedThreadCount());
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
            swap(m.m_ptrSparsePosts, m.m_ptrUpdatedSparsePosts);
            ++finished;
            Log("CUDA large consistency: %u sequences, pass %u, %u slabs\n", n, finished, slabs);
        }
        return true;
    } catch (const std::exception &e) {
        Log("CUDA large consistency fallback after %u passes: %s\n", finished, e.what());
        if (!finished)
            return false;
        for (unsigned iter = finished; iter < m.m_ConsistencyIterCount; ++iter)
            m.ConsIter(iter);
        return true;
    }
}

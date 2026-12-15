#include "muscle.h"
#include "transaln.h"
#include "super5.h"
#include "cuda_core.h"
#include "cuda_transaln.h"
#include "cuda_transaln_kernels.h"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cctype>
#include <sys/stat.h>
#ifdef __linux__
#include <sys/vfs.h>
#endif
#include <unistd.h>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

struct TransAlnGpuWorkspace {
    char *d_msaChars = nullptr; std::size_t capMsaChars = 0;
    unsigned *d_freshToMsa = nullptr; std::size_t capFresh = 0;
    unsigned *d_freshLens = nullptr;
    std::size_t *d_pwOffsets = nullptr; std::size_t capOffsets = 0;
    std::size_t *d_fOffsets = nullptr;
    char *d_pwChars = nullptr; std::size_t capPwChars = 0;
    char *d_fChars = nullptr; std::size_t capFChars = 0;
    unsigned *d_maxInserts = nullptr; std::size_t capCols1 = 0;
    unsigned *d_insSlotStart = nullptr;
    unsigned *d_backboneExtCol = nullptr;
    unsigned *d_err = nullptr;
    char *d_slab[2] = {nullptr, nullptr}; std::size_t capSlab = 0;
    char *h_pinned[2] = {nullptr, nullptr}; std::size_t capPinned = 0;
    cudaStream_t streams[2] = {nullptr, nullptr};

    ~TransAlnGpuWorkspace() { clear(); }

    void ensureStreams()
    {
        for (int s = 0; s < 2; ++s) {
            if (!streams[s])
                checkCuda(cudaStreamCreateWithFlags(&streams[s], cudaStreamNonBlocking));
        }
    }

    void clear()
    {
        if (d_msaChars) { safeCudaFree(d_msaChars); d_msaChars = nullptr; capMsaChars = 0; }
        if (d_freshToMsa) { safeCudaFree(d_freshToMsa); d_freshToMsa = nullptr; capFresh = 0; }
        if (d_freshLens) { safeCudaFree(d_freshLens); d_freshLens = nullptr; }
        if (d_pwOffsets) { safeCudaFree(d_pwOffsets); d_pwOffsets = nullptr; capOffsets = 0; }
        if (d_fOffsets) { safeCudaFree(d_fOffsets); d_fOffsets = nullptr; }
        if (d_pwChars) { safeCudaFree(d_pwChars); d_pwChars = nullptr; capPwChars = 0; }
        if (d_fChars) { safeCudaFree(d_fChars); d_fChars = nullptr; capFChars = 0; }
        if (d_maxInserts) { safeCudaFree(d_maxInserts); d_maxInserts = nullptr; capCols1 = 0; }
        if (d_insSlotStart) { safeCudaFree(d_insSlotStart); d_insSlotStart = nullptr; }
        if (d_backboneExtCol) { safeCudaFree(d_backboneExtCol); d_backboneExtCol = nullptr; }
        if (d_err) { safeCudaFree(d_err); d_err = nullptr; }
        for (int s = 0; s < 2; ++s) {
            if (d_slab[s]) { safeCudaFree(d_slab[s]); d_slab[s] = nullptr; }
            if (h_pinned[s]) { safeCudaFreeHost(h_pinned[s]); h_pinned[s] = nullptr; }
            if (streams[s]) { safeCudaStreamDestroy(streams[s]); streams[s] = nullptr; }
        }
        capSlab = 0;
        capPinned = 0;
    }
};

TransAlnGpuWorkspace &taWorkspace()
{
    static TransAlnGpuWorkspace ws;
    return ws;
}

template<typename PathGetter, typename SeqGetter>
bool runGpuTransAlnImpl(
    const MultiSequence &msa,
    unsigned freshCount,
    const unsigned *freshToMsaHost,
    SeqGetter getFreshSeq,
    PathGetter getPwPath,
    unsigned &outExtCols,
    std::vector<unsigned> &outMaxInserts,
    MultiSequence *&outExtendedMSA)
{
    const unsigned msaCount = msa.GetSeqCount();
    if (msaCount == 0)
        return false;
    const unsigned msaCols = msa.GetColCount();
    if (msaCols == 0)
        return false;

    const unsigned threads = std::max(1u, GetRequestedThreadCount());

    if (freshCount == 0) {
        outMaxInserts.assign(msaCols + 1u, 0u);
        outExtCols = msaCols;
        MultiSequence *ext = new MultiSequence;
        for (unsigned i = 0; i < msaCount; ++i) {
            Sequence *s = msa.GetSequence(i)->Clone();
            ext->AddSequence(s, true);
        }
        outExtendedMSA = ext;
        return true;
    }

    try {
        EnsureCudaDeviceSelected();
        auto &ws = taWorkspace();

        const std::size_t msaBytes = std::size_t(msaCount) * msaCols;
        std::vector<char> hMsa(msaBytes);
#pragma omp parallel for num_threads(threads) schedule(static) if(msaCount >= 64 && threads > 1)
        for (int i = 0; i < int(msaCount); ++i) {
            const Sequence *s = msa.GetSequence(i);
            asserta(s->GetLength() == msaCols);
            std::memcpy(hMsa.data() + std::size_t(i) * msaCols, s->GetCharPtr(), msaCols);
        }

        std::vector<unsigned> hFreshLens(freshCount);
        std::vector<std::size_t> hPwOffsets(freshCount + 1u, 0);
        std::vector<std::size_t> hFOffsets(freshCount + 1u, 0);
        for (unsigned f = 0; f < freshCount; ++f) {
            const Sequence *fs = getFreshSeq(f);
            const std::string &pw = getPwPath(f);
            const unsigned fl = fs->GetLength();
            hFreshLens[f] = fl;
            hFOffsets[f + 1u] = hFOffsets[f] + fl;
            hPwOffsets[f + 1u] = hPwOffsets[f] + pw.size();
        }

        const std::size_t totalFBytes = hFOffsets[freshCount];
        const std::size_t totalPwBytes = hPwOffsets[freshCount];
        std::vector<char> hFChars(std::max<std::size_t>(1, totalFBytes));
        std::vector<char> hPwChars(std::max<std::size_t>(1, totalPwBytes));

#pragma omp parallel for num_threads(threads) schedule(static) if(freshCount >= 128 && threads > 1)
        for (int f = 0; f < int(freshCount); ++f) {
            const Sequence *fs = getFreshSeq(unsigned(f));
            const std::string &pw = getPwPath(unsigned(f));
            if (hFreshLens[f])
                std::memcpy(hFChars.data() + hFOffsets[f], fs->GetCharPtr(), hFreshLens[f]);
            if (!pw.empty())
                std::memcpy(hPwChars.data() + hPwOffsets[f], pw.data(), pw.size());
        }

        if (msaBytes > ws.capMsaChars) {
            if (ws.d_msaChars) safeCudaFree(ws.d_msaChars);
            ws.capMsaChars = msaBytes;
            checkCuda(cudaMalloc(reinterpret_cast<void **>(&ws.d_msaChars), ws.capMsaChars));
        }
        if (freshCount > ws.capFresh) {
            if (ws.d_freshToMsa) safeCudaFree(ws.d_freshToMsa);
            if (ws.d_freshLens) safeCudaFree(ws.d_freshLens);
            ws.capFresh = freshCount;
            checkCuda(cudaMalloc(reinterpret_cast<void **>(&ws.d_freshToMsa), ws.capFresh * sizeof(unsigned)));
            checkCuda(cudaMalloc(reinterpret_cast<void **>(&ws.d_freshLens), ws.capFresh * sizeof(unsigned)));
        }
        if (freshCount + 1u > ws.capOffsets) {
            if (ws.d_pwOffsets) safeCudaFree(ws.d_pwOffsets);
            if (ws.d_fOffsets) safeCudaFree(ws.d_fOffsets);
            ws.capOffsets = freshCount + 1u;
            checkCuda(cudaMalloc(reinterpret_cast<void **>(&ws.d_pwOffsets), ws.capOffsets * sizeof(std::size_t)));
            checkCuda(cudaMalloc(reinterpret_cast<void **>(&ws.d_fOffsets), ws.capOffsets * sizeof(std::size_t)));
        }
        if (hPwChars.size() > ws.capPwChars) {
            if (ws.d_pwChars) safeCudaFree(ws.d_pwChars);
            ws.capPwChars = hPwChars.size();
            checkCuda(cudaMalloc(reinterpret_cast<void **>(&ws.d_pwChars), ws.capPwChars));
        }
        if (hFChars.size() > ws.capFChars) {
            if (ws.d_fChars) safeCudaFree(ws.d_fChars);
            ws.capFChars = hFChars.size();
            checkCuda(cudaMalloc(reinterpret_cast<void **>(&ws.d_fChars), ws.capFChars));
        }
        if (msaCols + 1u > ws.capCols1) {
            if (ws.d_maxInserts) safeCudaFree(ws.d_maxInserts);
            if (ws.d_insSlotStart) safeCudaFree(ws.d_insSlotStart);
            if (ws.d_backboneExtCol) safeCudaFree(ws.d_backboneExtCol);
            ws.capCols1 = msaCols + 1u;
            checkCuda(cudaMalloc(reinterpret_cast<void **>(&ws.d_maxInserts), ws.capCols1 * sizeof(unsigned)));
            checkCuda(cudaMalloc(reinterpret_cast<void **>(&ws.d_insSlotStart), ws.capCols1 * sizeof(unsigned)));
            checkCuda(cudaMalloc(reinterpret_cast<void **>(&ws.d_backboneExtCol), ws.capCols1 * sizeof(unsigned)));
        }
        if (!ws.d_err)
            checkCuda(cudaMalloc(reinterpret_cast<void **>(&ws.d_err), sizeof(unsigned)));

        checkCuda(cudaMemcpy(ws.d_msaChars, hMsa.data(), msaBytes, cudaMemcpyHostToDevice));
        checkCuda(cudaMemcpy(ws.d_freshToMsa, freshToMsaHost, freshCount * sizeof(unsigned), cudaMemcpyHostToDevice));
        checkCuda(cudaMemcpy(ws.d_freshLens, hFreshLens.data(), freshCount * sizeof(unsigned), cudaMemcpyHostToDevice));
        checkCuda(cudaMemcpy(ws.d_pwOffsets, hPwOffsets.data(), (freshCount + 1u) * sizeof(std::size_t), cudaMemcpyHostToDevice));
        checkCuda(cudaMemcpy(ws.d_fOffsets, hFOffsets.data(), (freshCount + 1u) * sizeof(std::size_t), cudaMemcpyHostToDevice));
        if (totalPwBytes)
            checkCuda(cudaMemcpy(ws.d_pwChars, hPwChars.data(), totalPwBytes, cudaMemcpyHostToDevice));
        if (totalFBytes)
            checkCuda(cudaMemcpy(ws.d_fChars, hFChars.data(), totalFBytes, cudaMemcpyHostToDevice));
        CudaStats().bytesToDevice += msaBytes + 2 * std::size_t(freshCount) * sizeof(unsigned)
            + 2 * std::size_t(freshCount + 1u) * sizeof(std::size_t) + totalPwBytes + totalFBytes;

        checkCuda(cudaMemset(ws.d_maxInserts, 0, (msaCols + 1u) * sizeof(unsigned)));
        checkCuda(cudaMemset(ws.d_err, 0, sizeof(unsigned)));

        gpu_pairs::launchTransAlnComputeMaxInserts(
            ws.d_msaChars, msaCols, freshCount, ws.d_freshToMsa, ws.d_freshLens,
            ws.d_pwOffsets, ws.d_pwChars, ws.d_maxInserts, ws.d_err);

        unsigned errVal = 0u;
        outMaxInserts.resize(msaCols + 1u);
        checkCuda(cudaMemcpy(&errVal, ws.d_err, sizeof(unsigned), cudaMemcpyDeviceToHost));
        CudaStats().bytesToHost += sizeof(unsigned);
        if (errVal != 0u)
            return false;
        const std::size_t maxInsBytes = (msaCols + 1u) * sizeof(unsigned);
        checkCuda(cudaMemcpy(outMaxInserts.data(), ws.d_maxInserts, maxInsBytes, cudaMemcpyDeviceToHost));
        CudaStats().bytesToHost += maxInsBytes;

        std::vector<unsigned> hInsSlotStart(msaCols + 1u, 0u);
        std::vector<unsigned> hBackboneExtCol(msaCols, 0u);
        std::uint64_t extCols64 = 0;
        for (unsigned c = 0; c <= msaCols; ++c) {
            hInsSlotStart[c] = unsigned(extCols64);
            extCols64 += outMaxInserts[c];
            if (c < msaCols) {
                hBackboneExtCol[c] = unsigned(extCols64);
                ++extCols64;
            }
        }
        if (extCols64 == 0 || extCols64 > UINT_MAX)
            return false;
        const unsigned extCols = unsigned(extCols64);
        outExtCols = extCols;

        checkCuda(cudaMemcpy(ws.d_insSlotStart, hInsSlotStart.data(), maxInsBytes, cudaMemcpyHostToDevice));
        checkCuda(cudaMemcpy(ws.d_backboneExtCol, hBackboneExtCol.data(),
            msaCols * sizeof(unsigned), cudaMemcpyHostToDevice));
        CudaStats().bytesToDevice += maxInsBytes + std::size_t(msaCols) * sizeof(unsigned);

        const std::size_t maxSlabBytes = 16ULL * 1024 * 1024;
        const unsigned maxNeededRows = std::max(1u, std::max(msaCount, freshCount));
        const unsigned maxSlabRows = std::min(maxNeededRows, std::max(1u, unsigned(maxSlabBytes / extCols)));
        const std::size_t allocSlabBytes = std::size_t(maxSlabRows) * extCols;
        const bool useAsyncPipeline = (std::size_t(msaCount + freshCount) * extCols >= 32ULL * 1024 * 1024);

        if (useAsyncPipeline) {
            ws.ensureStreams();
            if (allocSlabBytes > ws.capSlab) {
                for (int s = 0; s < 2; ++s) {
                    if (ws.d_slab[s]) safeCudaFree(ws.d_slab[s]);
                    ws.d_slab[s] = nullptr;
                }
                ws.capSlab = allocSlabBytes;
                for (int s = 0; s < 2; ++s)
                    checkCuda(cudaMalloc(reinterpret_cast<void **>(&ws.d_slab[s]), ws.capSlab));
            }
            if (allocSlabBytes > ws.capPinned) {
                for (int s = 0; s < 2; ++s) {
                    if (ws.h_pinned[s]) safeCudaFreeHost(ws.h_pinned[s]);
                    ws.h_pinned[s] = nullptr;
                }
                ws.capPinned = allocSlabBytes;
                for (int s = 0; s < 2; ++s)
                    checkCuda(cudaMallocHost(reinterpret_cast<void **>(&ws.h_pinned[s]), ws.capPinned));
            }
        } else {
            if (allocSlabBytes > ws.capSlab) {
                for (int s = 0; s < 2; ++s) {
                    if (ws.d_slab[s]) safeCudaFree(ws.d_slab[s]);
                    ws.d_slab[s] = nullptr;
                }
                ws.capSlab = allocSlabBytes;
                checkCuda(cudaMalloc(reinterpret_cast<void **>(&ws.d_slab[0]), ws.capSlab));
            } else if (!ws.d_slab[0]) {
                checkCuda(cudaMalloc(reinterpret_cast<void **>(&ws.d_slab[0]), ws.capSlab));
            }
        }

        // Pre-allocate Sequence objects serially in exact order to preserve allocator invariants.
        const unsigned totalOutSeqs = msaCount + freshCount;
        MultiSequence *extMSA = new MultiSequence;
        std::vector<Sequence *> outSeqPtrs(totalOutSeqs);
        for (unsigned i = 0; i < msaCount; ++i) {
            Sequence *s = Sequence::NewSequence();
            s->m_Label = msa.GetSequence(i)->m_Label;
            outSeqPtrs[i] = s;
            extMSA->AddSequence(s, true);
        }
        for (unsigned f = 0; f < freshCount; ++f) {
            Sequence *s = Sequence::NewSequence();
            s->m_Label = getFreshSeq(f)->m_Label;
            outSeqPtrs[msaCount + f] = s;
            extMSA->AddSequence(s, true);
        }

        auto scatterSlot = [&](unsigned outBase, unsigned batch, const char *hostBuf) {
#pragma omp parallel for num_threads(threads) schedule(static) if(batch >= 16 && threads > 1)
            for (int r = 0; r < int(batch); ++r) {
                Sequence *dst = outSeqPtrs[outBase + unsigned(r)];
                dst->m_CharVec.resize(extCols);
                std::memcpy(dst->m_CharVec.data(), hostBuf + std::size_t(r) * extCols, extCols);
            }
        };

        if (!useAsyncPipeline) {
            std::vector<char> hSlab(allocSlabBytes);
            for (unsigned r0 = 0; r0 < msaCount; ) {
                const unsigned batch = std::min(maxSlabRows, msaCount - r0);
                const std::size_t bytes = std::size_t(batch) * extCols;
                checkCuda(cudaMemset(ws.d_slab[0], '-', bytes));
                gpu_pairs::launchTransAlnExpandMsaSlab(
                    ws.d_msaChars, msaCols, extCols, r0, batch, ws.d_backboneExtCol, ws.d_slab[0]);
                checkCuda(cudaMemcpy(hSlab.data(), ws.d_slab[0], bytes, cudaMemcpyDeviceToHost));
                CudaStats().bytesToHost += bytes;
                scatterSlot(r0, batch, hSlab.data());
                r0 += batch;
            }
            for (unsigned f0 = 0; f0 < freshCount; ) {
                const unsigned batch = std::min(maxSlabRows, freshCount - f0);
                const std::size_t bytes = std::size_t(batch) * extCols;
                checkCuda(cudaMemset(ws.d_slab[0], '-', bytes));
                gpu_pairs::launchTransAlnExpandFreshSlab(
                    ws.d_msaChars, msaCols, extCols, f0, batch,
                    ws.d_freshToMsa, ws.d_fOffsets, ws.d_fChars,
                    ws.d_pwOffsets, ws.d_pwChars,
                    ws.d_insSlotStart, ws.d_backboneExtCol, ws.d_slab[0]);
                checkCuda(cudaMemcpy(hSlab.data(), ws.d_slab[0], bytes, cudaMemcpyDeviceToHost));
                CudaStats().bytesToHost += bytes;
                scatterSlot(msaCount + f0, batch, hSlab.data());
                f0 += batch;
            }
            outExtendedMSA = extMSA;
            ++CudaStats().transAlnCalls;
            return true;
        }

        // Expand MSA sequences in 2-stream double-buffered slabs.
        unsigned pendingOutBase[2] = {0, 0};
        unsigned pendingBatch[2] = {0, 0};
        unsigned slabIdx = 0;
        for (unsigned r0 = 0; r0 < msaCount; ) {
            const unsigned slot = slabIdx & 1u;
            if (pendingBatch[slot]) {
                checkCuda(cudaStreamSynchronize(ws.streams[slot]));
                scatterSlot(pendingOutBase[slot], pendingBatch[slot], ws.h_pinned[slot]);
                pendingBatch[slot] = 0;
            }
            const unsigned batch = std::min(maxSlabRows, msaCount - r0);
            const std::size_t bytes = std::size_t(batch) * extCols;
            cudaStream_t st = ws.streams[slot];
            checkCuda(cudaMemsetAsync(ws.d_slab[slot], '-', bytes, st));
            gpu_pairs::launchTransAlnExpandMsaSlab(
                ws.d_msaChars, msaCols, extCols, r0, batch, ws.d_backboneExtCol, ws.d_slab[slot], st);
            checkCuda(cudaMemcpyAsync(ws.h_pinned[slot], ws.d_slab[slot], bytes, cudaMemcpyDeviceToHost, st));
            CudaStats().bytesToHost += bytes;
            pendingOutBase[slot] = r0;
            pendingBatch[slot] = batch;
            r0 += batch;
            ++slabIdx;
        }
        for (unsigned slot = 0; slot < 2u; ++slot) {
            if (pendingBatch[slot]) {
                checkCuda(cudaStreamSynchronize(ws.streams[slot]));
                scatterSlot(pendingOutBase[slot], pendingBatch[slot], ws.h_pinned[slot]);
                pendingBatch[slot] = 0;
            }
        }

        // Expand Fresh member sequences in 2-stream double-buffered slabs.
        slabIdx = 0;
        for (unsigned f0 = 0; f0 < freshCount; ) {
            const unsigned slot = slabIdx & 1u;
            if (pendingBatch[slot]) {
                checkCuda(cudaStreamSynchronize(ws.streams[slot]));
                scatterSlot(pendingOutBase[slot], pendingBatch[slot], ws.h_pinned[slot]);
                pendingBatch[slot] = 0;
            }
            const unsigned batch = std::min(maxSlabRows, freshCount - f0);
            const std::size_t bytes = std::size_t(batch) * extCols;
            cudaStream_t st = ws.streams[slot];
            checkCuda(cudaMemsetAsync(ws.d_slab[slot], '-', bytes, st));
            gpu_pairs::launchTransAlnExpandFreshSlab(
                ws.d_msaChars, msaCols, extCols, f0, batch,
                ws.d_freshToMsa, ws.d_fOffsets, ws.d_fChars,
                ws.d_pwOffsets, ws.d_pwChars,
                ws.d_insSlotStart, ws.d_backboneExtCol, ws.d_slab[slot], st);
            checkCuda(cudaMemcpyAsync(ws.h_pinned[slot], ws.d_slab[slot], bytes, cudaMemcpyDeviceToHost, st));
            CudaStats().bytesToHost += bytes;
            pendingOutBase[slot] = msaCount + f0;
            pendingBatch[slot] = batch;
            f0 += batch;
            ++slabIdx;
        }
        for (unsigned slot = 0; slot < 2u; ++slot) {
            if (pendingBatch[slot]) {
                checkCuda(cudaStreamSynchronize(ws.streams[slot]));
                scatterSlot(pendingOutBase[slot], pendingBatch[slot], ws.h_pinned[slot]);
                pendingBatch[slot] = 0;
            }
        }

        outExtendedMSA = extMSA;
        ++CudaStats().transAlnCalls;
        return true;
    } catch (const std::exception &e) {
        ReportCudaFallback("TransAln", e.what());
        return false;
    }
}

} // namespace

void CudaReleaseTransAln()
{
    taWorkspace().clear();
}

bool CudaTransAlnMakeExtendedMSA(TransAln &ta,
    const MultiSequence &msa,
    const MultiSequence &freshSeqs,
    const std::vector<unsigned> &freshIndexToMSAIndex,
    const std::vector<std::string> &pwPaths)
{
    static thread_local bool inTaVerify = false;
    if (inTaVerify || !CudaDeviceEligible())
        return false;

    const unsigned freshCount = freshSeqs.GetSeqCount();
    const unsigned totalRows = freshCount + msa.GetSeqCount();
    if (!CudaForceGpuKernels()) {
        const std::uint64_t approxCells = std::uint64_t(totalRows) * msa.GetColCount();
        const std::uint64_t minCells = CudaContextActive() ? (256ULL * 1024) : (32ULL * 1024 * 1024);
        if (totalRows < 64 || approxCells < minCells)
            return false;
    }

    unsigned extCols = 0;
    std::vector<unsigned> maxIns;
    MultiSequence *extMSA = nullptr;
    if (!runGpuTransAlnImpl(
            msa, freshCount, freshIndexToMSAIndex.data(),
            [&](unsigned f) { return freshSeqs.GetSequence(f); },
            [&](unsigned f) -> const std::string & { return pwPaths[f]; },
            extCols, maxIns, extMSA)) {
        return false;
    }

    ta.m_MSA = &msa;
    ta.m_FreshSeqs = &freshSeqs;
    ta.m_FreshIndexToMSAIndex = &freshIndexToMSAIndex;
    ta.m_PWPaths = &pwPaths;
    ta.m_MSAColCount = msa.GetColCount();
    ta.m_ExtendedMSAColCount = extCols;
    ta.m_MSAColToMaxInserts.swap(maxIns);
    ta.m_ExtendedMSA = extMSA;

    if (getenv("MUSCLE_CUDA_VERIFY") != nullptr) {
        inTaVerify = true;
        TransAln refTA;
        refTA.Init(msa, freshSeqs, freshIndexToMSAIndex, pwPaths);
        refTA.MakeExtendedMSA();
        inTaVerify = false;
        if (refTA.m_ExtendedMSAColCount != extCols ||
            refTA.m_ExtendedMSA->GetSeqCount() != extMSA->GetSeqCount())
            Die("CUDA TransAln verify: dimension mismatch");
        for (unsigned i = 0; i < extMSA->GetSeqCount(); ++i) {
            const Sequence *a = extMSA->GetSequence(i);
            const Sequence *b = refTA.m_ExtendedMSA->GetSequence(i);
            if (a->m_Label != b->m_Label || a->m_CharVec != b->m_CharVec)
                Die("CUDA TransAln verify: row %u mismatch", i);
        }
        delete refTA.m_ExtendedMSA;
    }
    return true;
}

bool CudaSuper5AlignMembers(Super5 &s5)
{
    if (!CudaDeviceEligible())
        return false;
    const unsigned memberCount = unsigned(s5.m_MemberGSIs.size());
    const unsigned gsiCount = GetGSICount();
    asserta(s5.m_MemberCentroidGSIs.size() == memberCount);
    asserta(s5.m_CentroidMSA != nullptr);
    const unsigned centroidCount = s5.m_CentroidMSA->GetSeqCount();
    asserta(s5.m_GSIToCentroidMSASeqIndex.size() == gsiCount);
    asserta(s5.m_GSIToMemberCentroidPath.size() == gsiCount);

    const unsigned totalRows = memberCount + centroidCount;
    if (!CudaForceGpuKernels()) {
        const std::uint64_t approxCells = std::uint64_t(totalRows) * s5.m_CentroidMSA->GetColCount();
        const std::uint64_t minCells = CudaContextActive() ? (256ULL * 1024) : (32ULL * 1024 * 1024);
        if (totalRows < 64 || approxCells < minCells)
            return false;
    }

    std::vector<unsigned> memberToCentroid(memberCount);
    for (unsigned m = 0; m < memberCount; ++m) {
        const unsigned memberGSI = s5.m_MemberGSIs[m];
        const unsigned centroidGSI = s5.m_MemberCentroidGSIs[m];
        asserta(centroidGSI < gsiCount);
        const unsigned centroidMSAIdx = s5.m_GSIToCentroidMSASeqIndex[centroidGSI];
        asserta(centroidMSAIdx < centroidCount);
        memberToCentroid[m] = centroidMSAIdx;
        asserta(!s5.m_GSIToMemberCentroidPath[memberGSI].empty());
    }

    unsigned extCols = 0;
    std::vector<unsigned> maxIns;
    MultiSequence *extMSA = nullptr;
    if (!runGpuTransAlnImpl(
            *s5.m_CentroidMSA, memberCount, memberToCentroid.data(),
            [&](unsigned m) { return &GetGlobalInputSeqByIndex(s5.m_MemberGSIs[m]); },
            [&](unsigned m) -> const std::string & { return s5.m_GSIToMemberCentroidPath[s5.m_MemberGSIs[m]]; },
            extCols, maxIns, extMSA)) {
        return false;
    }

    if (getenv("MUSCLE_CUDA_VERIFY") != nullptr) {
        MultiSequence memberSeqs;
        std::vector<std::string> memberPaths(memberCount);
        for (unsigned m = 0; m < memberCount; ++m) {
            const unsigned gsi = s5.m_MemberGSIs[m];
            memberSeqs.AddSequence(const_cast<Sequence *>(&GetGlobalInputSeqByIndex(gsi)), false);
            memberPaths[m] = s5.m_GSIToMemberCentroidPath[gsi];
        }
        TransAln refTA;
        refTA.Init(*s5.m_CentroidMSA, memberSeqs, memberToCentroid, memberPaths);
        refTA.MakeExtendedMSA();
        if (refTA.m_ExtendedMSA->GetSeqCount() != extMSA->GetSeqCount())
            Die("CUDA Super5 AlignMembers verify: seq count mismatch");
        for (unsigned i = 0; i < extMSA->GetSeqCount(); ++i) {
            const Sequence *a = extMSA->GetSequence(i);
            const Sequence *b = refTA.m_ExtendedMSA->GetSequence(i);
            if (a->m_Label != b->m_Label || a->m_CharVec != b->m_CharVec)
                Die("CUDA Super5 AlignMembers verify: row %u mismatch", i);
        }
        delete refTA.m_ExtendedMSA;
    }

    s5.m_TA.m_MSAColCount = s5.m_CentroidMSA->GetColCount();
    s5.m_TA.m_ExtendedMSAColCount = extCols;
    s5.m_TA.m_MSAColToMaxInserts.swap(maxIns);
    s5.m_TA.m_ExtendedMSA = extMSA;
    s5.m_ExtendedMSA = extMSA;
    CudaAssertSeqsEqInput(__FILE__, __LINE__, *s5.m_ExtendedMSA);
    return true;
}

void CudaAssertSeqsEqInput(const char *file, unsigned line, const MultiSequence &ms)
{
    const unsigned seqCount = ms.GetSeqCount();
    const unsigned threads = std::max(1u, GetRequestedThreadCount());
    int badIdx = -1;

#pragma omp parallel for num_threads(threads) schedule(static) if(seqCount >= 64 && threads > 1)
    for (int i = 0; i < int(seqCount); ++i) {
        const Sequence *seq = ms.GetSequence(i);
        const std::string &label = seq->m_Label;
        const Sequence &inputSeq = GetGlobalInputSeqByLabel(label);
        if (inputSeq.m_Label != label) {
#pragma omp critical
            if (badIdx < 0 || i < badIdx) badIdx = i;
            continue;
        }
        const char *inChars = inputSeq.GetCharPtr();
        const unsigned inLen = inputSeq.GetLength();
        const char *msChars = seq->GetCharPtr();
        const unsigned msLen = seq->GetLength();

        unsigned inPos = 0u, msPos = 0u;
        bool ok = true;
        for (;;) {
            while (inPos < inLen && inChars[inPos] == '-') ++inPos;
            while (msPos < msLen && msChars[msPos] == '-') ++msPos;
            if (inPos == inLen || msPos == msLen) {
                if (inPos != inLen || msPos != msLen)
                    ok = false;
                break;
            }
            if (std::toupper(static_cast<unsigned char>(inChars[inPos])) !=
                std::toupper(static_cast<unsigned char>(msChars[msPos]))) {
                ok = false;
                break;
            }
            ++inPos;
            ++msPos;
        }
        if (!ok) {
#pragma omp critical
            if (badIdx < 0 || i < badIdx) badIdx = i;
        }
    }

    if (badIdx >= 0)
        _AssertSeqsEqInput(file, line, ms);
}

void CudaWriteMFAFast(const MultiSequence &ms, FILE *f)
{
    if (!f)
        return;
    const unsigned seqCount = ms.GetSeqCount();
    if (seqCount == 0)
        return;

    constexpr unsigned kRowLen = 80u;
    constexpr unsigned kSlabSeqs = 2048u;
    const unsigned threads = std::max(1u, GetRequestedThreadCount());
    std::vector<std::size_t> recOffsets;
    std::vector<char> outBuf;

    for (unsigned s0 = 0; s0 < seqCount; s0 += kSlabSeqs) {
        const unsigned count = std::min(kSlabSeqs, seqCount - s0);
        recOffsets.assign(count + 1u, 0);
        for (unsigned i = 0; i < count; ++i) {
            const Sequence *seq = ms.GetSequence(s0 + i);
            const unsigned L = seq->GetLength();
            std::size_t recBytes = 0;
            if (L > 0) {
                const unsigned lines = (L + kRowLen - 1u) / kRowLen;
                recBytes = 1u + seq->m_Label.size() + 1u + std::size_t(L) + lines;
            }
            recOffsets[i + 1u] = recOffsets[i] + recBytes;
        }
        const std::size_t slabBytes = recOffsets[count];
        if (!slabBytes)
            continue;
        outBuf.resize(slabBytes);

#pragma omp parallel for num_threads(threads) schedule(static) if(count >= 32 && threads > 1)
        for (int i = 0; i < int(count); ++i) {
            const Sequence *seq = ms.GetSequence(s0 + unsigned(i));
            const unsigned L = seq->GetLength();
            if (L == 0)
                continue;
            char *dst = outBuf.data() + recOffsets[i];
            *dst++ = '>';
            const std::size_t labLen = seq->m_Label.size();
            if (labLen) {
                std::memcpy(dst, seq->m_Label.data(), labLen);
                dst += labLen;
            }
            *dst++ = '\n';
            const char *src = seq->GetCharPtr();
            for (unsigned pos = 0; pos < L; pos += kRowLen) {
                const unsigned take = std::min(kRowLen, L - pos);
                std::memcpy(dst, src + pos, take);
                dst += take;
                *dst++ = '\n';
            }
        }
        WriteStdioFile64(f, outBuf.data(), slabBytes);
    }
}

void CudaWriteMFAFileFast(const MultiSequence &ms, const std::string &fileName)
{
    if (fileName.empty())
        return;
    FILE *f = CreateStdioFile(fileName);
    CudaWriteMFAFast(ms, f);
    CloseStdioFile(f);
}

// InitProjection already provides sparse backbone columns and member paths
// on the host. Only the letters change between copies of the wrapped gap row.
bool CudaWriteProjectedMFA(FILE *file, const Super5 &s5, const TransAln &projection,
    const std::vector<unsigned> &order, const std::vector<unsigned> &rows, std::size_t batchBytes)
{
    const double start = CudaClockSeconds();
    const unsigned cols = projection.m_ExtendedMSAColCount;
    const size_t body = size_t(cols) + (size_t(cols)+79)/80;
    const size_t capacity = batchBytes/2;
    if (!cols || body > capacity || order.empty()) return false;
    const int fd = fileno(file);
    struct stat info;
    if (fstat(fd, &info)) return false;
    bool parallelPwrite = S_ISREG(info.st_mode);
#ifdef __linux__
    if (parallelPwrite) {
        struct statfs fs;
        // FUSE object-storage mounts (e.g. bosfs2/s3fs, FUSE_SUPER_MAGIC) reject
        // concurrent random-offset pwrite() with EINVAL; use ordered streaming writes.
        if (fstatfs(fd, &fs) == 0 && static_cast<unsigned long>(fs.f_type) == 0x65735546UL)
            parallelPwrite = false;
    }
#endif
    const unsigned threads = std::min(8u, GetRequestedThreadCount());
    std::vector<size_t> offsets;
    offsets.reserve(order.size()+1);
    offsets.push_back(0);
    for (unsigned id : order) {
        const size_t bytes = 2 + strlen(s5.m_InputSeqs->GetLabel(id)) + body;
        // The caller slices oversized records on 80-column boundaries.
        if (bytes > capacity) return false;
        offsets.push_back(offsets.back()+bytes);
    }
    const size_t bytes = offsets.back();
    std::vector<char> gaps(body, '-');
    for (size_t i = 80; i < body; i += 81) gaps[i] = '\n';
    gaps.back() = '\n';
    const bool verify = getenv("MUSCLE_CUDA_VERIFY");
    auto render = [&](size_t i, char *dest, std::vector<char> &check) {
        const unsigned id = order[i];
        const unsigned rep = s5.m_IsDupe[id] ? s5.m_GSIToDupeRepGSI[id] : id;
        const size_t label = offsets[i+1]-offsets[i]-body-2;
        *dest++ = '>';
        std::memcpy(dest, s5.m_InputSeqs->GetLabel(id), label);
        dest[label] = '\n';
        dest += label+1;
        std::memcpy(dest, gaps.data(), body);
        projection.PlaceResidues(rows[rep], 0, cols, dest, true);
        if (verify) {
            check.resize(body);
            projection.RenderRow(rows[rep], 0, cols, check.data(), true);
            if (std::memcmp(check.data(), dest, body))
                Die("CUDA projected FASTA mismatch at row %zu", i);
        }
    };

    // Form whole-record batches. Their absolute byte ranges are disjoint.
    const size_t chunk = parallelPwrite ? std::max(body, batchBytes/threads) : capacity;
    std::vector<size_t> ends;
    for (size_t i = 0; i < order.size(); ) {
        const size_t limit = offsets[i]+chunk;
        do { ++i; } while (i < order.size() && offsets[i+1] <= limit);
        ends.push_back(i);
    }
    double writeSeconds = 0;
    if (parallelPwrite) {
        if (bytes > size_t(INT64_MAX) || ftruncate(fd, off_t(bytes))) return false;
        std::atomic<int> error{0};
#pragma omp parallel num_threads(threads) if(ends.size() > 1)
        {
            std::vector<char> buffer, check;
#pragma omp for schedule(dynamic,1)
            for (size_t b = 0; b < ends.size(); ++b) {
                if (error.load(std::memory_order_relaxed)) continue;
                const size_t first = b ? ends[b-1] : 0;
                const size_t base = offsets[first], size = offsets[ends[b]]-base;
                buffer.resize(size);
                for (size_t i = first; i < ends[b]; ++i)
                    render(i, buffer.data()+(offsets[i]-base), check);
                for (size_t done = 0; done < size; ) {
                    const ssize_t n = pwrite(fd, buffer.data()+done, size-done, off_t(base+done));
                    if (n > 0) done += size_t(n);
                    else if (n == 0 || errno != EINTR) {
                        error.store(n == 0 ? EIO : errno, std::memory_order_relaxed);
                        break;
                    }
                }
            }
        }
        if (error.load()) Die("Error writing projected FASTA: %s", strerror(error.load()));
    } else {
        // One ordered writer overlaps the previous slab with the next render.
        // The barrier at the end of omp for protects both slots, even at one thread.
        std::vector<char> buffers[2];
        buffers[0].resize(std::min(bytes,capacity));
        if (ends.size() > 1) buffers[1].resize(capacity);
        auto writeBatch = [&](size_t b) {
            const size_t base = b ? offsets[ends[b-1]] : 0;
            const double t = CudaClockSeconds();
            WriteStdioFile64(file, buffers[b&1].data(), offsets[ends[b]]-base);
            writeSeconds += CudaClockSeconds()-t;
        };
#pragma omp parallel num_threads(threads) if(bytes >= 262144)
        {
            std::vector<char> check;
            for (size_t b = 0; b < ends.size(); ++b) {
                const size_t first = b ? ends[b-1] : 0;
#pragma omp single nowait
                {
                    if (b) writeBatch(b-1);
                }
#pragma omp for schedule(dynamic,1)
                for (size_t i = first; i < ends[b]; ++i)
                    render(i, buffers[b&1].data()+(offsets[i]-offsets[first]), check);
            }
        }
        writeBatch(ends.size()-1);
        Log("CUDA FASTA stream writes: %.4fs (overlaps rendering)\n", writeSeconds);
    }
    ++CudaStats().transAlnCalls;
    Log("CUDA %s FASTA: %zu rows, %u columns, %zu bytes, %.4fs\n",
        parallelPwrite ? "file" : "streamed", order.size(), cols, bytes, CudaClockSeconds()-start);
    return true;
}

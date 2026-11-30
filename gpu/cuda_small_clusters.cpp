#include "cuda_hmm_shared.h"
#include "super4.h"
#include "cuda_small_clusters.h"
#include <cfloat>
#include <unordered_map>

namespace {
using namespace gpu_pairs;

struct PreparedSmallCluster {
    bool active = false;
    bool consistencyDone = false;
    Derep derep;
    MultiSequence *uniqueSeqs = nullptr;
    unsigned seqBase = 0;
    unsigned pairBase = 0;
    unsigned pairCount = 0;
    std::vector<MySparseMx *> posts;
    std::vector<std::vector<float>> distMx;

    ~PreparedSmallCluster()
    {
        for (MySparseMx *mx : posts)
            delete mx;
        delete uniqueSeqs;
    }
};

} // namespace

bool CudaAlignClusters(Super4 &s4)
{
    const unsigned clusterCount = unsigned(s4.m_ClusterMFAs.size());
    if (clusterCount < 2 || !CudaDeviceEligible())
        return false;

    std::vector<std::unique_ptr<PreparedSmallCluster>> small(clusterCount);
    std::vector<ResidueSpan> megaSeqs;
    std::vector<IdPair> megaPairs;
    std::vector<std::pair<unsigned, unsigned>> megaPairOwner;

    unsigned smallClusterCount = 0;
    for (unsigned c = 0; c < clusterCount; ++c) {
        MultiSequence *mfa = s4.m_ClusterMFAs[c];
        AssertSameLabels(*mfa);
        const unsigned rawCount = mfa->GetSeqCount();
        if (rawCount < 2 || rawCount >= 64)
            continue;

        std::unique_ptr<PreparedSmallCluster> pc(new PreparedSmallCluster);
        pc->derep.Run(*mfa, false);
        pc->derep.Validate();
        pc->uniqueSeqs = new MultiSequence;
        pc->derep.GetUniqueSeqs(*pc->uniqueSeqs);
        const unsigned n = pc->uniqueSeqs->GetSeqCount();
        if (n < 2 || n >= 48)
            continue;

        pc->active = true;
        pc->seqBase = unsigned(megaSeqs.size());
        pc->pairBase = unsigned(megaPairs.size());
        pc->pairCount = (n * (n - 1u)) / 2u;
        pc->posts.assign(pc->pairCount, nullptr);
        pc->distMx.assign(n, std::vector<float>(n, FLT_MAX));
        for (unsigned i = 0; i < n; ++i) {
            pc->distMx[i][i] = 0.0f;
            megaSeqs.push_back(globalSeqSpan(pc->uniqueSeqs->GetSequence(i)->m_Label));
        }
        unsigned pIdx = 0;
        for (unsigned i = 0; i < n; ++i) {
            for (unsigned j = i + 1u; j < n; ++j, ++pIdx) {
                megaPairs.push_back({pc->seqBase + i, pc->seqBase + j});
                megaPairOwner.emplace_back(c, pIdx);
            }
        }
        small[c] = std::move(pc);
        ++smallClusterCount;
    }

    if (smallClusterCount < 2 || megaPairs.empty())
        return false;

    // 1. Fused mega-batch pair-HMM posteriors across all small clusters.
    const bool allowBand = cudaGuardedPolicy();
    std::vector<byte> megaDone;
    runPairHmmBatch(
        megaSeqs, megaPairs, megaDone, allowBand, false, true, nullptr,
        [&](unsigned idx, const Job &j, const Result &r, const unsigned *offsets, const Entry *entries, const char *) {
            const unsigned c = megaPairOwner[idx].first;
            const unsigned localP = megaPairOwner[idx].second;
            PreparedSmallCluster &pc = *small[c];
            MySparseMx *mx = new MySparseMx;
            assignSparsePost(*mx, j, r, offsets, entries);
            const IdPair ends = megaPairs[idx];
            const unsigned a = ends.a - pc.seqBase;
            const unsigned b = ends.b - pc.seqBase;
            mx->m_X = pc.uniqueSeqs->GetBytePtr(a);
            mx->m_Y = pc.uniqueSeqs->GetBytePtr(b);
            pc.posts[localP] = mx;
            pc.distMx[a][b] = pc.distMx[b][a] = r.score / std::min(j.nx, j.ny);
        },
        1u);

    // Parallel CPU fallback for any rare pairs not completed on GPU.
    std::vector<unsigned> missedIdx;
    for (unsigned g = 0; g < megaPairs.size(); ++g) {
        if (g >= megaDone.size() || !megaDone[g])
            missedIdx.push_back(g);
    }
    if (!missedIdx.empty()) {
        const unsigned threads = std::max(1u, GetRequestedThreadCount());
        std::vector<MySparseMx *> tmpMxs(missedIdx.size(), nullptr);
        for (std::size_t m = 0; m < missedIdx.size(); ++m)
            tmpMxs[m] = new MySparseMx;
        std::vector<float> tmpScores(missedIdx.size(), 0.0f);
#pragma omp parallel for num_threads(threads) schedule(dynamic) if(missedIdx.size() > 1 && threads > 1)
        for (int m = 0; m < int(missedIdx.size()); ++m) {
            const unsigned g = missedIdx[m];
            const ResidueSpan &x = megaSeqs[megaPairs[g].a];
            const ResidueSpan &y = megaSeqs[megaPairs[g].b];
            std::vector<float> work((std::size_t(x.len) + 1u + FWD_INSERT_FLOATS_PER_COLUMN) * (y.len + 1u));
            CalcCudaReferencePost(x.data, x.len, y.data, y.len, work.data(), allowBand);
            std::vector<float> dp(2u * (y.len + 1u));
            const float sc = CalcAlnScoreFlat(work.data(), x.len, y.len, dp.data());
            tmpScores[m] = sc / std::min(x.len, y.len);
            tmpMxs[m]->FromPost(work.data(), x.len, y.len);
        }
        for (std::size_t m = 0; m < missedIdx.size(); ++m) {
            const unsigned g = missedIdx[m];
            const unsigned c = megaPairOwner[g].first;
            const unsigned localP = megaPairOwner[g].second;
            PreparedSmallCluster &pc = *small[c];
            const unsigned a = megaPairs[g].a - pc.seqBase;
            const unsigned b = megaPairs[g].b - pc.seqBase;
            tmpMxs[m]->m_X = pc.uniqueSeqs->GetBytePtr(a);
            tmpMxs[m]->m_Y = pc.uniqueSeqs->GetBytePtr(b);
            pc.posts[localP] = tmpMxs[m];
            pc.distMx[a][b] = pc.distMx[b][a] = tmpScores[m];
        }
    }

    // 2. Fused multi-cluster direct consistency across all 3 <= n < 48 clusters.
    const unsigned consIters = s4.m_MPC.m_ConsistencyIterCount;
    const bool verify = getenv("MUSCLE_CUDA_VERIFY") != nullptr || getenv("MUSCLE_CUDA_VERIFY_CONS") != nullptr;
    if (consIters == 2 && !verify) {
        std::vector<unsigned> consClusters;
        std::vector<unsigned> clusterRes(clusterCount, 0);
        std::vector<std::size_t> clusterNnz(clusterCount, 0);
        for (unsigned c = 0; c < clusterCount; ++c) {
            if (!small[c] || !small[c]->active)
                continue;
            const unsigned n = small[c]->uniqueSeqs->GetSeqCount();
            if (n < 3)
                continue;
            std::size_t res = 0;
            for (unsigned i = 0; i < n; ++i)
                res += small[c]->uniqueSeqs->GetSeqLength(i);
            if (res == 0 || res > 10000)
                continue;
            std::size_t nnz = 0;
            for (const MySparseMx *mx : small[c]->posts)
                nnz += mx->m_Offsets[mx->m_LX];
            if (nnz == 0 || nnz > 2u * 1024u * 1024u)
                continue;
            clusterRes[c] = unsigned(res);
            clusterNnz[c] = nnz;
            consClusters.push_back(c);
        }

        if (!consClusters.empty()) {
            try {
                DeviceBuffer<BatchLink> dLinks;
                DeviceBuffer<Neighbor> dNeighbors;
                DeviceBuffer<unsigned> dOffsets;
                DeviceBuffer<float> dProbA, dProbB;
                auto &ws = pairHmmWorkspace();

                const std::size_t maxDenseCells = 128ULL * 1024 * 1024;
                const std::size_t maxBatchEdges = 16ULL * 1024 * 1024;

                for (std::size_t idx0 = 0; idx0 < consClusters.size(); ) {
                    std::size_t idx1 = idx0;
                    std::size_t totalDense = 0, totalEdges = 0, totalResidues = 0;
                    while (idx1 < consClusters.size()) {
                        const unsigned c = consClusters[idx1];
                        const std::size_t dCells = std::size_t(clusterRes[c]) * clusterRes[c];
                        const std::size_t eCnt = clusterNnz[c];
                        if (idx1 > idx0 && (totalDense + dCells > maxDenseCells || totalEdges + eCnt > maxBatchEdges))
                            break;
                        totalDense += dCells;
                        totalEdges += eCnt;
                        totalResidues += clusterRes[c];
                        ++idx1;
                    }

                    const unsigned batchClusters = unsigned(idx1 - idx0);
                    std::vector<unsigned> cDenseBase(batchClusters), cResBase(batchClusters), cEdgeBase(batchClusters);
                    unsigned curD = 0, curR = 0, curE = 0;
                    for (unsigned b = 0; b < batchClusters; ++b) {
                        const unsigned c = consClusters[idx0 + b];
                        cDenseBase[b] = curD;
                        cResBase[b] = curR;
                        cEdgeBase[b] = curE;
                        curD += clusterRes[c] * clusterRes[c];
                        curR += clusterRes[c];
                        curE += unsigned(clusterNnz[c]);
                    }

                    std::vector<BatchLink> hLinks(curE);
                    std::vector<Neighbor> hNeighbors(2u * curE);
                    std::vector<unsigned> hOffsets(curR + 1u, 0u);
                    std::vector<float> hProb(curE);

                    const unsigned threads = std::max(1u, GetRequestedThreadCount());
#pragma omp parallel for num_threads(threads) schedule(dynamic, 4) if(batchClusters >= 8 && threads > 1)
                    for (int b = 0; b < int(batchClusters); ++b) {
                        const unsigned c = consClusters[idx0 + unsigned(b)];
                        PreparedSmallCluster &pc = *small[c];
                        const unsigned n = pc.uniqueSeqs->GetSeqCount();
                        const unsigned resCnt = clusterRes[c];
                        const unsigned dBase = cDenseBase[b];
                        const unsigned rBase = cResBase[b];
                        const unsigned eBase = cEdgeBase[b];
                        const float invN = 1.0f / float(n);

                        std::vector<unsigned> starts(n + 1u, 0u);
                        for (unsigned i = 0; i < n; ++i)
                            starts[i + 1u] = starts[i] + pc.uniqueSeqs->GetSeqLength(i);

                        std::vector<unsigned> localDeg(resCnt + 1u, 0u);
                        std::vector<Link> localLinks(clusterNnz[c]);
                        unsigned e = 0;
                        unsigned p = 0;
                        for (unsigned s1 = 0; s1 < n; ++s1) {
                            for (unsigned s2 = s1 + 1u; s2 < n; ++s2, ++p) {
                                const MySparseMx &xy = *pc.posts[p];
                                for (unsigned i = 0; i < xy.m_LX; ++i) {
                                    const unsigned lx = starts[s1] + i;
                                    for (unsigned k = xy.m_Offsets[i]; k < xy.m_Offsets[i + 1u]; ++k) {
                                        const unsigned ly = starts[s2] + xy.GetCol_Offset(k);
                                        localLinks[e] = {lx, ly};
                                        hLinks[eBase + e] = {
                                            dBase + lx * resCnt,
                                            dBase + ly * resCnt,
                                            lx,
                                            ly,
                                            rBase + ly,
                                            invN
                                        };
                                        hProb[eBase + e] = xy.GetProb_Offset(k);
                                        ++localDeg[lx + 1u];
                                        ++localDeg[ly + 1u];
                                        ++e;
                                    }
                                }
                            }
                        }

                        unsigned baseNbr = 2u * eBase;
                        for (unsigned r = 0; r < resCnt; ++r)
                            localDeg[r + 1u] += localDeg[r];
                        for (unsigned r = 0; r < resCnt; ++r)
                            hOffsets[rBase + r] = baseNbr + localDeg[r];
                        std::vector<unsigned> cursor = localDeg;
                        for (unsigned k = 0; k < e; ++k) {
                            const Link l = localLinks[k];
                            hNeighbors[baseNbr + cursor[l.x]++] = {l.y, eBase + k};
                            hNeighbors[baseNbr + cursor[l.y]++] = {l.x, eBase + k};
                        }
                    }
                    hOffsets[curR] = 2u * curE;

                    ws.matrix.reserve(std::max<std::size_t>(1, curD));
                    checkCuda(cudaMemset(ws.matrix.ptr, 0, std::size_t(curD) * sizeof(float)));
                    dLinks.upload(hLinks.data(), curE);
                    dNeighbors.upload(hNeighbors.data(), hNeighbors.size());
                    dOffsets.upload(hOffsets.data(), hOffsets.size());
                    dProbA.upload(hProb.data(), curE);
                    dProbB.reserve(curE);

                    runBatchedDirectIteration(dLinks.ptr, dNeighbors.ptr, dOffsets.ptr,
                        dProbA.ptr, dProbB.ptr, ws.matrix.ptr, curE);
                    checkCuda(cudaGetLastError());
                    runBatchedDirectIteration(dLinks.ptr, dNeighbors.ptr, dOffsets.ptr,
                        dProbB.ptr, dProbA.ptr, ws.matrix.ptr, curE);
                    checkCuda(cudaGetLastError());

                    dProbA.download(hProb.data(), curE);
                    CudaStats().directConsPasses += 2u * batchClusters;

#pragma omp parallel for num_threads(threads) schedule(dynamic, 4) if(batchClusters >= 8 && threads > 1)
                    for (int b = 0; b < int(batchClusters); ++b) {
                        const unsigned c = consClusters[idx0 + unsigned(b)];
                        PreparedSmallCluster &pc = *small[c];
                        unsigned e = cEdgeBase[b];
                        for (MySparseMx *mx : pc.posts) {
                            const unsigned cnt = mx->m_Offsets[mx->m_LX];
                            for (unsigned k = 0; k < cnt; ++k)
                                mx->SetProb_Offset(k, hProb[e++]);
                        }
                        pc.consistencyDone = true;
                    }

                    idx0 = idx1;
                }
            } catch (const std::exception &e) {
                ReportCudaFallback("small-cluster consistency", e.what());
            }
        }
    }

    // 3. Replay exact cluster order 0..clusterCount-1 so Progress logs and Refine rand() calls match CPU 100%.
    s4.m_ClusterMSAs.clear();
    s4.m_ClusterMSAs.reserve(clusterCount);
    MPCFlat &m = s4.m_MPC;

    for (unsigned c = 0; c < clusterCount; ++c) {
        MultiSequence *clusterMFA = s4.m_ClusterMFAs[c];
        const unsigned rawSeqCount = clusterMFA->GetSeqCount();
        if (rawSeqCount == 1) {
            Progress("Align cluster %u / %u (1 seq)\n", c + 1u, clusterCount);
        } else {
            Progress("\n");
            Progress("Align cluster %u / %u (%u seqs)\n", c + 1u, clusterCount, rawSeqCount);
            Progress("\n");
        }

        m.m_TreePerm = TP_None;
        if (!small[c] || !small[c]->active) {
            m.Run(clusterMFA);
        } else {
            PreparedSmallCluster &pc = *small[c];
            m.Clear();
            const unsigned n = pc.uniqueSeqs->GetSeqCount();
            std::unordered_map<std::string, std::vector<std::string>> repToDupes;
            pc.derep.GetRepLabelToDupeLabels(repToDupes);
            const unsigned dupeCount = unsigned(repToDupes.size());

            m.AllocPairCount(pc.pairCount);
            m.InitSeqs(pc.uniqueSeqs);
            m.InitPairs();
            m.m_DistMx.swap(pc.distMx);
            for (unsigned p = 0; p < pc.pairCount; ++p) {
                (*m.m_ptrSparsePosts)[p] = pc.posts[p];
                pc.posts[p] = nullptr;
            }

            m.CalcGuideTree();
            m.m_CW.Run(*m.m_MyInputSeqs, m.m_GuideTree, m.m_Weights);
            double wSum = 0.0;
            for (unsigned i = 0; i < n; ++i) {
                const float w = m.m_Weights[i] * n;
                wSum += w;
                m.m_Weights[i] = 1.0f;
            }
            asserta(feq(wSum, n));

            if (!pc.consistencyDone)
                m.Consistency();

            m.CalcJoinOrder();
            m.ProgressiveAlign();
            m.Refine();
            asserta(m.m_MSA != nullptr);
            m.SortMSA();
            if (dupeCount > 0)
                m.InsertDupes(repToDupes);
        }

        MultiSequence *clusterMSA = new MultiSequence;
        clusterMSA->Copy(*m.m_MSA);
        AssertSameLabels(*clusterMSA);
        s4.m_ClusterMSAs.push_back(clusterMSA);
        if (small[c]) {
            m.Clear();
            small[c].reset();
        }
    }

    return true;
}

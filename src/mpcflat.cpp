#include <limits>
#include "muscle.h"
#include "mpcflat.h"
#include "pprog.h"
#include "tree.h"
#include "locallock.h"
#include "hmmrolling.h"

void MPCFlat::Clear()
	{
	m_MyInputSeqs = 0;
	m_UniqueInputSeqs.Clear();
	m_PrecomputedRefineBits.clear();
	m_RefineBitPos = 0;
	// Keep the worker's alignment storage, including each stripe bucket.
	m_AlnPost.clear();
	m_AlnDPRows.clear();
	m_AlnTB.clear();
	for (auto &bucket : m_AlnBuckets)
		bucket.clear();
	if (m_MSA != 0)
		delete m_MSA;
	m_MSA = 0;
	m_Labels.clear();
	m_LabelToIndex.clear();
	m_Upgma5.Clear();
	m_GuideTree.Clear();
	m_DistMx.clear();
	m_Pairs.clear();
	m_JoinIndexes1.clear();
	m_JoinIndexes2.clear();
	m_Weights.clear();
	FreeSparsePosts();
	m_ptrSparsePosts = &m_SparsePosts1;
	m_ptrUpdatedSparsePosts = &m_SparsePosts2;
	FreeProgMSAs();
	}

uint MPCFlat::GetMyInputSeqIndex(const string &Label) const
	{
	unordered_map<string, uint>::const_iterator iter =
	  m_LabelToIndex.find(Label);
	asserta(iter != m_LabelToIndex.end());
	uint Index = iter->second;
	return Index;
	}

const char *MPCFlat::GetLabel(uint SeqIndex) const
	{
	const char *Label = m_MyInputSeqs->GetLabel(SeqIndex);
	return Label;
	}

uint MPCFlat::GetSeqLength(uint SeqIndex) const
	{
	uint L = m_MyInputSeqs->GetSeqLength(SeqIndex);
	return L;
	}

const Sequence *MPCFlat::GetSequence(uint SeqIndex) const
	{
	const Sequence *s = m_MyInputSeqs->GetSequence(SeqIndex);
	return s;
	}

const byte *MPCFlat::GetBytePtr(uint SeqIndex) const
	{
	const byte *Ptr = m_MyInputSeqs->GetBytePtr(SeqIndex);
	return Ptr;
	}

uint MPCFlat::GetPairIndex(uint SMI1, uint SMI2) const
	{
	const uint N = GetSeqCount();
	asserta(SMI1 < SMI2 && SMI2 < N);
	// InitPairs enumerates rows i, then j=i+1..N-1. Widen before
	// multiplication; the pair order and the public uint result are unchanged.
	const uint64 Index = uint64(SMI1)*(2*uint64(N) - SMI1 - 1)/2
	  + uint64(SMI2 - SMI1 - 1);
	asserta(Index <= UINT_MAX);
	asserta(Index < m_Pairs.size());
	return uint(Index);
	}

const pair<uint, uint> &MPCFlat::GetPair(uint PairIndex) const
	{
	assert(PairIndex < SIZE(m_Pairs));
	return m_Pairs[PairIndex];
	}

void MPCFlat::AllocPairCount(uint PairCount)
	{
	asserta(PairCount > 0);

	if (PairCount < SIZE(*m_ptrSparsePosts))
		return;

	m_SparsePosts1.resize(PairCount);
	m_SparsePosts2.resize(PairCount);
	}

MySparseMx &MPCFlat::GetSparsePost(uint PairIndex)
	{
	asserta(PairIndex < SIZE(*m_ptrSparsePosts));
	MySparseMx *Mx = (*m_ptrSparsePosts)[PairIndex];
	if (Mx == 0)
		{
		Mx = new MySparseMx;
		(*m_ptrSparsePosts)[PairIndex] = Mx;
		}
	return *Mx;
	}

MySparseMx &MPCFlat::GetUpdatedSparsePost(uint PairIndex)
	{
	asserta(PairIndex < SIZE(*m_ptrUpdatedSparsePosts));
	MySparseMx *Mx = (*m_ptrUpdatedSparsePosts)[PairIndex];
	if (Mx == 0)
		{
		Mx = new MySparseMx;
		(*m_ptrUpdatedSparsePosts)[PairIndex] = Mx;
		}
	return *Mx;
	}

uint MPCFlat::GetSeqCount() const
	{
	asserta(m_MyInputSeqs != 0);
	uint SeqCount = m_MyInputSeqs->GetSeqCount();
	return SeqCount;
	}

void MPCFlat::InitSeqs(MultiSequence *InputSeqs)
	{
	m_MyInputSeqs = InputSeqs;
	const uint SeqCount = GetSeqCount();

	m_Labels.clear();
	m_LabelToIndex.clear();
	for (uint i = 0; i < SeqCount; ++i)
		{
		const Sequence *Seq = InputSeqs->GetSequence(i);

		const string &Label = Seq->GetLabel();
		m_Labels.push_back(Label);

		if (m_LabelToIndex.find(Label) != m_LabelToIndex.end())
			Die("Duplicate label >%s", Label.c_str());
		m_LabelToIndex[Label] = i;
		}
	}

void MPCFlat::InitPairs()
	{
	const uint SeqCount = GetSeqCount();
	m_Pairs.clear();
	uint PairIndex = 0;
	for (uint SeqIndex1 = 0; SeqIndex1 < SeqCount; ++SeqIndex1)
		for (uint SeqIndex2 = SeqIndex1 + 1; SeqIndex2 < SeqCount; ++SeqIndex2)
			{
			const pair<uint, uint> Pair(SeqIndex1, SeqIndex2);
			m_Pairs.push_back(Pair);
			uint PairIndex2 = GetPairIndex(SeqIndex1, SeqIndex2);
			asserta(PairIndex2 == PairIndex);
			++PairIndex;
			}
	uint64 PairCount = (uint64(SeqCount) * (SeqCount - 1)) / 2;
	uint PairCount2 = SIZE(m_Pairs);
	asserta(PairCount == uint64(PairCount2));
	}

void MPCFlat::InitDistMx()
	{
	const uint SeqCount = GetSeqCount();
	m_DistMx.clear();
	m_DistMx.resize(SeqCount);
	for (uint i = 0; i < SeqCount; ++i)
		{
		m_DistMx[i].resize(SeqCount, FLT_MAX);
		m_DistMx[i][i] = 0;
		}
	}

void MPCFlat::Consistency()
	{
	const uint SeqCount = GetSeqCount();
	if (SeqCount < 3)
		return;

	for (uint Iter = 0; Iter < m_ConsistencyIterCount; ++Iter)
		ConsIter(Iter);
	}

void MPCFlat::CalcGuideTree()
	{
	if (omp_in_parallel() ? opt_randomchaintree : opt(randomchaintree))
		{
		CalcGuideTree_RandomChain();
		return;
		}

	m_Upgma5.Init(m_Labels, m_DistMx);
	m_Upgma5.FixEADistMx();

	m_Upgma5.Run(LINKAGE_Biased, m_GuideTree);
	PermTree(m_GuideTree, m_TreePerm);
	if (optset_guidetreeout)
		{
		const string &FN = opt(guidetreeout);
		Progress("Saving guide tree [%s] to %s\n",
		  TREEPERMToStr(m_TreePerm), FN.c_str());
		m_GuideTree.ToFile(FN);
		Progress("Quitting.\n");
		exit(0);
		}
	}

void MPCFlat::CalcJoinOrder()
	{
	GetGuideTreeJoinOrder(m_GuideTree, m_LabelToIndex,
	  m_JoinIndexes1, m_JoinIndexes2);
	ValidateJoinOrder(m_JoinIndexes1, m_JoinIndexes2);
	}

void MPCFlat::CalcPosteriors()
	{
#if 0//TRACE
	{
	Log("MPCFlat::CalcPosteriors SIZE(m_SparsePosts1)=%u SIZE(m_SparsePosts2)=%u\n",
	  SIZE(m_SparsePosts1), SIZE(m_SparsePosts2));
	for (uint i = 0; i < SIZE(m_SparsePosts1); ++i)
		{
		const MySparseMx *M = m_SparsePosts1[i];
		Log("m_SparsePosts1[%u]=[%p]", i, M);
		if (M != 0)
			Log(" maxlx %u\n", M->m_MaxLX);
		Log("\n");
		}
	for (uint i = 0; i < SIZE(m_SparsePosts2); ++i)
		{
		const MySparseMx *M = m_SparsePosts2[i];
		Log("m_SparsePosts2[%u]=[%p]", i, M);
		if (M != 0)
			Log(" maxlx %u\n", M->m_MaxLX);
		Log("\n");
		}
	}
#endif

	uint PairCount = SIZE(m_Pairs);
	asserta(PairCount > 0);
	const bool ShowProgress = !omp_in_parallel();
	const uint ThreadCount = ShowProgress ? GetRequestedThreadCount() : 1u;
#if MUSCLE_HMM_SIMD
	vector<ClusteringHmmScratch> WorkerScratch(Mega::m_Loaded ? 0 : ThreadCount);
#endif
	uint PairCounter = 0;
#pragma omp parallel for num_threads(ThreadCount) if(ThreadCount > 1) schedule(dynamic, 4)
	for (int PairIndex = 0; PairIndex < (int) PairCount; ++PairIndex)
		{
		if (ShowProgress)
			{
			Lock();
			ProgressStep(PairCounter++, PairCount, "Calc posteriors");
			Unlock();
			}

		ClusteringHmmScratch *Scratch = nullptr;
#if MUSCLE_HMM_SIMD
		if (!WorkerScratch.empty()) Scratch = &WorkerScratch[omp_get_thread_num()];
#endif
		CalcPosterior(PairIndex,Scratch);
		}
	}

void MPCFlat::Refine()
	{
	const uint SeqCount = GetSeqCount();
	if (SeqCount < 3)
		return;
	const bool UseRowPosts = PrepareRefinementPosts();
	const bool ShowProgress = !omp_in_parallel();
	const bool watch=ShowProgress && optset_align && !optset_super5 &&
	  m_RefineIterCount==DEFAULT_REFINE_ITERS_FLAT && !optset_hmmin &&
	  g_Alpha==ALPHA_Amino && (!optset_perturb || opt_perturb==0) && !opt(stratified) &&
	  !opt(diversified) && !optset_replicates && SeqCount>=128 && UseRowPosts;
	unsigned quiet=0;
	for (uint Iter = 0; Iter < m_RefineIterCount; ++Iter)
		{
		if (ShowProgress) ProgressStep(Iter, m_RefineIterCount, "Refining");
		if (m_AllowFastConvergence && UseRowPosts && SeqCount >= 8)
			{
			bool didSplit;
			const double gain = RunMeasuredRefinement(*this, UseRowPosts, true, &didSplit);
			if (didSplit)
				{
				quiet = gain <= 8.0 * std::numeric_limits<float>::epsilon() ? quiet + 1 : 0;
				if (Iter + 1 >= 16 && quiet >= 6)
					{
					if (ShowProgress) ProgressLog("Sub-cluster refinement converged after %u iterations\n", Iter + 1);
					break;
					}
				}
			}
		else if (!watch)
			RefineIter(UseRowPosts);
		else
			{
			const double gain=RunMeasuredRefinement(*this,UseRowPosts,true);
			// Require successive random bipartitions to agree to within
			// eight single-precision epsilons in the cross-profile objective.
			quiet = gain<=8.0*std::numeric_limits<float>::epsilon() ? quiet+1 : 0;

			if (Iter+1>=16 && quiet>=8)
				{
				ProgressLog("Refinement converged after %u splits\n",Iter+1);
				break;
				}
			}
		}
	}

void MPCFlat::Run_Super4(MultiSequence *ConsensusSeqs)
	{
	assert(ConsensusSeqs != 0);
	Clear();

	const uint SeqCount = ConsensusSeqs->GetSeqCount();
	asserta(SeqCount > 1);

	const uint64 PairCount64 = (uint64(SeqCount)*(SeqCount-1))/2;
	asserta(PairCount64 <= UINT_MAX);
	uint PairCount = uint(PairCount64);
	AllocPairCount(PairCount);

	InitSeqs(ConsensusSeqs);
	InitPairs();
	InitDistMx();
	CalcPosteriors();
	Consistency();
	CalcGuideTree();
	}

// Use the original input size so shards of a large run keep their budget.
static bool SmallProteinEligible()
	{
	return (optset_align || optset_super5) && GetGlobalMSSeqCount() <= DEFAULT_MAX_COARSE_SEQS &&
	  g_Alpha == ALPHA_Amino && !Mega::m_Loaded && !optset_hmmin;
	}

bool UseSmallProteinModel()
	{
	return SmallProteinEligible() &&
	  (!optset_consiters || opt(consiters) == DEFAULT_CONSISTENCY_ITERS_FLAT + 1);
	}

void MPCFlat::SetIterationCounts()
	{
	// Set this before preparing any posteriors or starting cluster workers.
	const uint DefaultIters = DEFAULT_CONSISTENCY_ITERS_FLAT + (SmallProteinEligible() ? 1 : 0);
	m_ConsistencyIterCount = optd(consiters, DefaultIters);
	m_RefineIterCount = optd(refineiters, DEFAULT_REFINE_ITERS_FLAT);
	}

void MPCFlat::Run(MultiSequence *OriginalInputSeqs, const vector<byte> *RefineBits)
	{
	assert(OriginalInputSeqs != 0);
	Clear();

	m_D.Run(*OriginalInputSeqs,!omp_in_parallel());
	m_D.Validate();
	
	m_D.GetUniqueSeqs(m_UniqueInputSeqs);

	const uint SeqCount = m_UniqueInputSeqs.GetSeqCount();
	if (RefineBits)
		{
		asserta(RefineBits->size() == (SeqCount < 3 ? 0 : size_t(m_RefineIterCount)*SeqCount));
		m_PrecomputedRefineBits = *RefineBits;
		}
	if (SeqCount == 1)
		{
		m_MSA = new MultiSequence;
		m_MSA->Copy(*OriginalInputSeqs);
		return;
		}
	unordered_map<string, vector<string> > RepSeqLabelToDupeLabels;
	const uint DupeCount = OriginalInputSeqs->GetSeqCount() - SeqCount;
	if (DupeCount > 0 && !opt_input_order)
		m_D.GetRepLabelToDupeLabels(RepSeqLabelToDupeLabels);

	const uint64 PairCount64 = (uint64(SeqCount)*(SeqCount-1))/2;
	asserta(PairCount64 <= UINT_MAX);
	const uint PairCount = uint(PairCount64);
	AllocPairCount(PairCount);

	InitSeqs(&m_UniqueInputSeqs);
	InitPairs();
	InitDistMx();
	CalcPosteriors();
	CalcGuideTree();

	// Flat posterior scoring uses uniform sequence weights.
	m_Weights.assign(SeqCount, 1.0f);

	Consistency();

	// Convert posterior probabilities to alignment scores only after the
	// last consistency pass. A square root gives moderate matches more
	// weight relative to near-certain ones without adding sparse entries.
	if (UseSmallProteinModel())
		{
		const uint Threads = omp_in_parallel() ? 1u : GetRequestedThreadCount();
#pragma omp parallel for num_threads(Threads) if(Threads > 1 && PairCount >= 256) schedule(static)
		for (int64_t p = 0; p < PairCount; ++p)
			{
			MySparseMx &Mx = GetSparsePost(uint(p));
			const uint Entries = Mx.m_Offsets[Mx.m_LX];
			for (uint k = 0; k < Entries; ++k)
				Mx.SetProb_Offset(k, sqrtf(Mx.GetProb_Offset(k)));
			}
		}
	CalcJoinOrder();
	ProgressiveAlign();
	Refine();
	asserta(m_MSA != 0);
	SortMSA();

	if (DupeCount > 0)
		InsertDupes(RepSeqLabelToDupeLabels);
	}

void MPCFlat::SortMSA()
	{
	if (omp_in_parallel() ? opt_input_order : opt(input_order))
		SortMSA_ByInputOrder();
	else
		{
		if (!omp_in_parallel()) opt(tree_order);
		SortMSA_ByGuideTree();
		}
	}

void MPCFlat::GetLabelToMSASeqIndex(unordered_map<string, uint> &LabelToMSASeqIndex) const
	{
	LabelToMSASeqIndex.clear();
	const uint SeqCount = GetSeqCount();
	asserta(m_MSA->GetSeqCount() == SeqCount);
	for (uint i = 0; i < SeqCount; ++i)
		{
		const string &Label = m_MSA->GetLabelStr(i);
		if (LabelToMSASeqIndex.find(Label) != LabelToMSASeqIndex.end())
			Die("Duplicate label >%s", Label.c_str());
		LabelToMSASeqIndex[Label] = i;
		}
	}

void MPCFlat::SortMSA_ByGuideTree()
	{
	const uint SeqCount = GetSeqCount();
	unordered_map<string, uint> LabelToMSASeqIndex;
	GetLabelToMSASeqIndex(LabelToMSASeqIndex);

	const uint LeafCount = m_GuideTree.GetLeafCount();
	asserta(LeafCount == SeqCount);
	const Tree &T = m_GuideTree;
	uint Node = T.FirstDepthFirstNode();
	vector<const Sequence *> SortedSeqs;
	for (;;)
		{
		if (T.IsLeaf(Node))
			{
			string Label;
			T.GetLabel(Node, Label);
			unordered_map<string, uint>::const_iterator p =
			  LabelToMSASeqIndex.find(Label);
			if (p == LabelToMSASeqIndex.end())
				Die("MPCFlat::SortMSA_ByGuideTree not found >%s", Label.c_str());
			uint MSASeqIndex = p->second;
			const Sequence *Seq = m_MSA->GetSequence(MSASeqIndex);
			SortedSeqs.push_back(Seq);
			}

		Node = T.NextDepthFirstNode(Node);
		if (Node == NULL_NEIGHBOR)
			break;
		}

	for (uint i = 0; i < SeqCount; ++i)
		m_MSA->m_Seqs[i] = SortedSeqs[i];
	}

void MPCFlat::SortMSA_ByInputOrder()
	{
	const uint SeqCount = GetSeqCount();
	unordered_map<string, uint> LabelToMSASeqIndex;
	GetLabelToMSASeqIndex(LabelToMSASeqIndex);

	vector<const Sequence *> SortedSeqs;
	for (uint i = 0; i < SeqCount; ++i)
		{
		const string &Label = m_MyInputSeqs->GetLabelStr(i);
		unordered_map<string, uint>::const_iterator p =
		  LabelToMSASeqIndex.find(Label);
		if (p == LabelToMSASeqIndex.end())
			Die("MPCFlat::SortMSA_ByInputOrder(), missing >%s", Label.c_str());
		uint MSASeqIndex = p->second;
		const Sequence *Seq = m_MSA->GetSequence(MSASeqIndex);
		SortedSeqs.push_back(Seq);
		}
	for (uint i = 0; i < SeqCount; ++i)
		m_MSA->m_Seqs[i] = SortedSeqs[i];
	}

void MPCFlat::InsertDupes(
  const unordered_map<string, vector<string> > &RepSeqLabelToDupeLabels)
	{
	MultiSequence *UpdatedMSA = new MultiSequence;
	const uint SeqCount = m_MSA->GetSeqCount();
	if (opt_input_order)
		{
		// Representatives are already in first-occurrence order. Expand a
		// duplicate at its original position, using the earlier aligned row.
		uint NextRep = 0;
		for (uint i = 0; i < SIZE(m_D.m_SeqIndexToRepSeqIndex); ++i)
			{
			const uint Rep = m_D.m_SeqIndexToRepSeqIndex[i];
			asserta(Rep <= i);
			const Sequence *Src = Rep == i ? m_MSA->GetSequence(NextRep++) :
			  UpdatedMSA->GetSequence(Rep);
			Sequence *Row = Src->Clone();
			if (Rep != i)
				Row->OverwriteLabel(m_D.m_InputSeqs->GetLabelStr(i));
			UpdatedMSA->AddSequence(Row, true);
			}
		asserta(NextRep == SeqCount);
		delete m_MSA;
		m_MSA = UpdatedMSA;
		return;
		}
	for (uint SeqIndex = 0; SeqIndex < SeqCount; ++SeqIndex)
		{
		const Sequence *OldSeq = m_MSA->GetSequence(SeqIndex);
		const string &Label = OldSeq->m_Label;
		UpdatedMSA->AddSequence(OldSeq->Clone(), true);
		unordered_map<string, vector<string> >::const_iterator iter =
		  RepSeqLabelToDupeLabels.find(Label);
		if (iter != RepSeqLabelToDupeLabels.end())
			{
			const vector<string> &DupeLabels = iter->second;
			for (uint i = 0; i < SIZE(DupeLabels); ++i)
				{
				Sequence *DupeSeq = OldSeq->Clone();
				DupeSeq->OverwriteLabel(DupeLabels[i]);
				UpdatedMSA->AddSequence(DupeSeq, true);
				}
			}
		}
	delete m_MSA;
	m_MSA = UpdatedMSA;
	}

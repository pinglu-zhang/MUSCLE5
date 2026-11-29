#include "muscle.h"
#include "super4.h"
#include "sequence.h"
#include "multisequence.h"
#include "usorter.h"
#include "upgma5.h"
#include "pprog.h"
#include "treeperm.h"
#include <algorithm>

void LogDistMx(const string &Msg, const vector<vector<float> > &Mx);
void GetConsensusSequence(const MultiSequence &MSA, string &Seq);

static uint GetMedianSeqLength(const MultiSequence &MS)
	{
	const uint N = MS.GetSeqCount();
	if (N == 0)
		return 0;
	vector<uint> Ls(N);
	for (uint i = 0; i < N; ++i)
		Ls[i] = MS.GetSeqLength(i);
	std::nth_element(Ls.begin(), Ls.begin() + N / 2, Ls.end());
	return Ls[N / 2];
	}

static void GetMedianRepSeq(const MultiSequence &MSA, string &Seq)
	{
	Seq.clear();
	const uint SeqCount = MSA.GetSeqCount();
	const uint ColCount = MSA.GetColCount();
	if (SeqCount == 0 || ColCount == 0)
		return;
	vector<uint> Lens(SeqCount, 0);
	for (uint s = 0; s < SeqCount; ++s)
		{
		const char *p = MSA.GetCharPtr(s);
		uint u = 0;
		for (uint c = 0; c < ColCount; ++c)
			if (!isgap(p[c]))
				++u;
		Lens[s] = u;
		}
	vector<uint> Sorted = Lens;
	std::nth_element(Sorted.begin(), Sorted.begin() + SeqCount / 2, Sorted.end());
	const uint MedLen = Sorted[SeqCount / 2];
	uint BestSeq = 0;
	uint BestDiff = UINT_MAX;
	for (uint s = 0; s < SeqCount; ++s)
		{
		uint d = (Lens[s] > MedLen) ? (Lens[s] - MedLen) : (MedLen - Lens[s]);
		if (Lens[s] > 0 && d < BestDiff)
			{
			BestDiff = d;
			BestSeq = s;
			}
		}
	const char *p = MSA.GetCharPtr(BestSeq);
	for (uint c = 0; c < ColCount; ++c)
		if (!isgap(p[c]))
			Seq += p[c];
	}

void Super4::ClearTreesAndMSAs()
	{
	m_FinalMSA.Clear();

	m_GuideTree_None.Clear();
	m_GuideTree_ABC.Clear();
	m_GuideTree_ACB.Clear();
	m_GuideTree_BCA.Clear();

	m_FinalMSA_None.Clear();
	m_FinalMSA_ABC.Clear();
	m_FinalMSA_ACB.Clear();
	m_FinalMSA_BCA.Clear();
	}

void Super4::MakeGuideTree()
	{
	UPGMA5 U;
	U.Init(m_ClusterLabels, m_DistMx);
	U.FixEADistMx();
	U.Run(LINKAGE_Biased, m_GuideTree_None);
	}

void Super4::SplitBigMFA_Random(MultiSequence &InputMFA, uint MaxSize,
  vector<MultiSequence *> &SplitMFAs)
	{
	SplitMFAs.clear();
	const uint InputSeqCount = InputMFA.GetSeqCount();
	asserta(InputSeqCount > MaxSize);
	bool UseInterleaved = m_MultiDomNorm;
	if (UseInterleaved && m_TightMultiDom)
		{
		const uint ClustMed = GetMedianSeqLength(InputMFA);
		UseInterleaved = IsMultiDomPairIncomp(m_MedSeqLen, ClustMed, m_MedSeqLen, m_TightMultiDom);
		}
	if (UseInterleaved)
		{
		const uint BucketCount = (InputSeqCount + MaxSize - 1) / MaxSize;
		asserta(BucketCount > 1);
		SplitMFAs.resize(BucketCount, 0);
		for (uint b = 0; b < BucketCount; ++b)
			{
			SplitMFAs[b] = new MultiSequence;
			asserta(SplitMFAs[b] != 0);
			}
		for (uint i = 0; i < InputSeqCount; ++i)
			{
			const Sequence *seq = InputMFA.GetSequence(i);
			SplitMFAs[i % BucketCount]->AddSequence(seq, false);
			}
		AssertSameSeqsVec(InputMFA, SplitMFAs);
		return;
		}

	if (m_SuperfamMode && !m_MultiDomNorm && !optset_super4_minea2)
		{
		const uint BucketCount = (InputSeqCount + MaxSize - 1) / MaxSize;
		asserta(BucketCount > 1);
		uint Offset = 0;
		for (uint b = 0; b < BucketCount; ++b)
			{
			const uint RemSeqs = InputSeqCount - Offset;
			const uint RemBuckets = BucketCount - b;
			const uint N = (RemSeqs + RemBuckets - 1) / RemBuckets;
			asserta(N > 0 && N <= MaxSize);
			MultiSequence *SplitMFA = new MultiSequence;
			asserta(SplitMFA != 0);
			for (uint i = 0; i < N; ++i)
				SplitMFA->AddSequence(InputMFA.GetSequence(Offset + i), false);
			SplitMFAs.push_back(SplitMFA);
			Offset += N;
			}
		asserta(Offset == InputSeqCount);
		AssertSameSeqsVec(InputMFA, SplitMFAs);
		return;
		}

	uint OutputSeqCount = 0;
	for (;;)
		{
		asserta(OutputSeqCount <= InputSeqCount);
		uint RemainingSeqCount = InputSeqCount - OutputSeqCount;
		if (RemainingSeqCount == 0)
			break;
		
		uint N = RemainingSeqCount;
		if (N > MaxSize)
			N = MaxSize;

		MultiSequence *SplitMFA = new MultiSequence;
		asserta(SplitMFA != 0);
		for (uint i = 0; i < N; ++i)
			{
			const Sequence *seq = InputMFA.GetSequence(OutputSeqCount + i);
			SplitMFA->AddSequence(seq, false);
			}
		SplitMFAs.push_back(SplitMFA);

		OutputSeqCount += N;
		}
	AssertSameSeqsVec(InputMFA, SplitMFAs);
	}

void Super4::CoalesceVecMFAs(vector<MultiSequence *> &MFAs, uint MaxOrphanSize, float OrphanMinEA)
	{
	const uint K = SIZE(MFAs);
	if (K < 2)
		return;

	vector<uint> CurSize(K, 0);
	vector<uint> RepLen(K, 0);
	vector<string> RepLabel(K);
	vector<uint> Parent(K, 0);
	vector<pair<uint, uint> > Orphans;
	USorter US;
	US.Init();
	vector<vector<uint> > WordRows(US.m_DictSize);

	for (uint c = 0; c < K; ++c)
		{
		Parent[c] = c;
		const MultiSequence &MFA = *MFAs[c];
		const uint sz = MFA.GetSeqCount();
		CurSize[c] = sz;
		uint L = 0;
		const byte *ByteSeq = MFA.GetByteSeq(0, L);
		RepLen[c] = L;
		RepLabel[c] = MFA.GetLabelStr(0);
		if (L >= US.m_WordLength)
			{
			const uint WC = L + 1 - US.m_WordLength;
			for (uint pos = 0; pos < WC; ++pos)
				{
				uint w = US.CharsToWord(ByteSeq + pos);
				if (w < US.m_DictSize)
					WordRows[w].push_back(c);
				}
			}
		if (sz <= MaxOrphanSize)
			Orphans.push_back(make_pair(sz, K - 1 - c));
		}
	if (Orphans.empty())
		return;

	auto FindRoot = [&](uint x) -> uint
		{
		while (Parent[x] != x)
			{
			Parent[x] = Parent[Parent[x]];
			x = Parent[x];
			}
		return x;
		};

	std::sort(Orphans.begin(), Orphans.end());
	const uint ThreadCount = GetRequestedThreadCount();

	for (uint idx = 0; idx < SIZE(Orphans); ++idx)
		{
		const uint o = K - 1 - Orphans[idx].second;
		if (Parent[o] != o || CurSize[o] > MaxOrphanSize)
			continue;
		const uint LO = RepLen[o];
		if (LO == 0)
			continue;

		uint DummyL = 0;
		const byte *ByteO = MFAs[o]->GetByteSeq(0, DummyL);
		vector<uint> RootHits(K, 0);
		if (LO >= US.m_WordLength)
			{
			const uint WC = LO + 1 - US.m_WordLength;
			for (uint pos = 0; pos < WC; ++pos)
				{
				uint w = US.CharsToWord(ByteO + pos);
				if (w < US.m_DictSize)
					{
					const vector<uint> &Row = WordRows[w];
					const uint rn = SIZE(Row);
					for (uint j = 0; j < rn; ++j)
						{
						const uint r = FindRoot(Row[j]);
						if (r != o)
							RootHits[r] += 1;
						}
					}
				}
			}

		vector<pair<uint64, uint> > Ranked;
		for (uint t = 0; t < K; ++t)
			{
			if (Parent[t] != t || t == o)
				continue;
			if (RootHits[t] == 0 && K > 32)
				continue;
			if (CurSize[t] + CurSize[o] > m_MaxClusterSize)
				continue;
			const uint LT = RepLen[t];
			if (LT == 0)
				continue;
			const uint MinL = min(LO, LT);
			const uint MaxL = max(LO, LT);
			if (uint64(MinL) * 6 < uint64(MaxL) * 5)
				continue;
			const uint64 Key = (uint64(RootHits[t]) << 32) | uint64(CurSize[t]);
			Ranked.push_back(make_pair(Key, t));
			}
		if (Ranked.empty())
			continue;
		std::sort(Ranked.begin(), Ranked.end(),
		  [](const pair<uint64, uint> &a, const pair<uint64, uint> &b)
			{
			if (a.first != b.first)
				return a.first > b.first;
			return a.second < b.second;
			});

		vector<uint> Cands;
		for (uint i = 0; i < SIZE(Ranked) && i < 24; ++i)
			Cands.push_back(Ranked[i].second);

		const int NC = (int) SIZE(Cands);
		vector<float> Scores(NC, 0.0f);
#pragma omp parallel for num_threads(min(ThreadCount, (uint) NC)) if(NC > 1) schedule(static)
		for (int i = 0; i < NC; ++i)
			{
			string Path;
			Scores[i] = AlignPairFlat(RepLabel[o], RepLabel[Cands[i]], Path);
			}

		uint BestT = UINT_MAX;
		float BestEA = OrphanMinEA;
		for (int i = 0; i < NC; ++i)
			{
			if (Scores[i] >= OrphanMinEA && (BestT == UINT_MAX || Scores[i] > BestEA))
				{
				BestEA = Scores[i];
				BestT = Cands[i];
				}
			}
		if (BestT != UINT_MAX)
			{
			MultiSequence *Src = MFAs[o];
			MultiSequence *Dst = MFAs[BestT];
			const uint n = Src->GetSeqCount();
			for (uint s = 0; s < n; ++s)
				Dst->AddSequence(Src->GetSequence(s), false);
			CurSize[BestT] += n;
			Parent[o] = BestT;
			}
		}

	vector<MultiSequence *> NewMFAs;
	NewMFAs.reserve(K);
	for (uint c = 0; c < K; ++c)
		if (Parent[c] == c)
			NewMFAs.push_back(MFAs[c]);
	MFAs.swap(NewMFAs);
	}

void Super4::SplitBigMFA(MultiSequence &BigMFA, uint MaxSize, float MinEA,
  vector<MultiSequence *> &SplitMFAs)
	{
	SplitMFAs.clear();

	const uint InputSeqCount = BigMFA.GetSeqCount();
	asserta(InputSeqCount > MaxSize);

	m_EC.m_MultiDomNorm = m_MultiDomNorm;
	m_EC.m_TightMultiDom = m_TightMultiDom;
	m_EC.m_MedSeqLen = m_MedSeqLen;
	m_EC.Run(BigMFA, MinEA);
	m_EC.GetClusterMFAs(SplitMFAs);
	uint ClusterCount = SIZE(SplitMFAs);
	asserta(ClusterCount > 0);
	AssertSameSeqsVec(BigMFA, SplitMFAs);

	for (uint ClusterIndex = 0; ClusterIndex < ClusterCount; ++ClusterIndex)
		{
		MultiSequence *MFA = SplitMFAs[ClusterIndex];
		uint SeqCount = MFA->GetSeqCount();
		if (SeqCount > MaxSize)
			{
			vector<MultiSequence *> *SubMFAs = new vector<MultiSequence *>;
			SplitBigMFA_Random(*MFA, MaxSize, *SubMFAs);
			AssertSameSeqsVec(*MFA, *SubMFAs);

			const uint N = SIZE(*SubMFAs);
			asserta(N > 1);
			SplitMFAs[ClusterIndex] = (*SubMFAs)[0];
			for (uint i = 1; i < N; ++i)
				{
				MultiSequence *SubMFA = (*SubMFAs)[i];
				SplitMFAs.push_back(SubMFA);
				}
			}
		}

	if (m_SuperfamMode && !m_MultiDomNorm && !optset_super4_minea2)
		CoalesceVecMFAs(SplitMFAs, 16, 0.55f);

	AssertSameSeqsVec(BigMFA, SplitMFAs);
	}

void Super4::ClusterInput()
	{
	m_EC.m_MultiDomNorm = m_MultiDomNorm;
	m_EC.m_TightMultiDom = m_TightMultiDom;
	m_EC.m_MedSeqLen = m_MedSeqLen;
	m_EC.Run(*m_InputSeqs, m_MinEAPass1);
	m_EC.GetClusterMFAs(m_ClusterMFAs);
	AssertSameSeqsVec(*m_InputSeqs, m_ClusterMFAs);

	uint ClusterCount = SIZE(m_ClusterMFAs);
	ProgressLog("%u clusters pass 1\n", ClusterCount);
	for (uint ClusterIndex = 0; ClusterIndex < ClusterCount; ++ClusterIndex)
		{
		MultiSequence *MFA = m_ClusterMFAs[ClusterIndex];
		AssertSameLabels(*MFA);
		uint SeqCount = MFA->GetSeqCount();
		asserta(SeqCount > 0);
		if (SeqCount > m_MaxClusterSize)
			{
			vector<MultiSequence *> *SplitMFAs = new vector<MultiSequence *>;
			SplitBigMFA(*MFA, m_MaxClusterSize, m_MinEAPass2, *SplitMFAs);

			const uint N = SIZE(*SplitMFAs);
			asserta(N > 1);

			m_ClusterMFAs[ClusterIndex] = (*SplitMFAs)[0];
			for (uint i = 1; i < N; ++i)
				{
				MultiSequence *SplitMFA = (*SplitMFAs)[i];
				m_ClusterMFAs.push_back(SplitMFA);
				AssertSameLabels(*SplitMFA);
				}
			}
		}

	ClusterCount = SIZE(m_ClusterMFAs);
	ProgressLog("%u clusters pass 2\n", ClusterCount);

	AssertSameSeqsVec(*m_InputSeqs, m_ClusterMFAs);

	m_ClusterLabels.clear();
	for (uint ClusterIndex = 0; ClusterIndex < ClusterCount; ++ClusterIndex)
		{
		MultiSequence *MFA = m_ClusterMFAs[ClusterIndex];
		uint SeqCount = MFA->GetSeqCount();
		asserta(SeqCount <= m_MaxClusterSize);

		string ClusterLabel;
		Ps(ClusterLabel, "Cluster%u", ClusterIndex);
		m_ClusterLabels.push_back(ClusterLabel);
		}
	}

void Super4::AlignClusters()
	{
	m_ClusterMSAs.clear();

	uint ClusterCount = SIZE(m_ClusterMFAs);
	for (uint ClusterIndex = 0; ClusterIndex < ClusterCount; ++ClusterIndex)
		{
		MultiSequence *ClusterMFA = m_ClusterMFAs[ClusterIndex];
		AssertSameLabels(*ClusterMFA);
		const uint SeqCount = ClusterMFA->GetSeqCount();

		if (SeqCount == 1)
			Progress("Align cluster %u / %u (1 seq)\n",
			  ClusterIndex + 1, ClusterCount);
		else
			{
			Progress("\n");
			Progress("Align cluster %u / %u (%u seqs)\n",
			  ClusterIndex + 1, ClusterCount, SeqCount);
			Progress("\n");
			}

		m_MPC.m_TreePerm = TP_None;
		m_MPC.Run(ClusterMFA);
		MultiSequence *ClusterMSA = new MultiSequence;
		asserta(ClusterMSA != 0);
		ClusterMSA->Copy(*m_MPC.m_MSA);
		AssertSameLabels(*ClusterMSA);
		m_ClusterMSAs.push_back(ClusterMSA);
		}
	}

void Super4::DeleteClusterMSAs()
	{
	const uint N = SIZE(m_ClusterMSAs);
	for (uint i = 0; i < N; ++i)
		{
		MultiSequence *MSA = m_ClusterMSAs[i];
		if (MSA != 0)
			MSA->Clear();
		}
	m_ClusterMSAs.clear();
	}

void Super4::GetConsensusSeqs()
	{
	m_ConsensusSeqs.Clear();
	uint ClusterCount = SIZE(m_ClusterMSAs);
	for (uint ClusterIndex = 0; ClusterIndex < ClusterCount; ++ClusterIndex)
		{
		ProgressStep(ClusterIndex, ClusterCount, "Consensus sequences");
		MultiSequence *ClusterMSA = m_ClusterMSAs[ClusterIndex];

		string Label;
		Ps(Label, "Cluster%u", ClusterIndex);

		string ConsSeq;
		GetConsensusSequence(*ClusterMSA, ConsSeq);
		if (m_MultiDomNorm && ConsSeq.empty())
			GetMedianRepSeq(*ClusterMSA, ConsSeq);

		Sequence *seq = NewSequence();
		seq->FromString(Label, ConsSeq);
		
		AddGlobalTmpSeq(seq);
		m_ConsensusSeqs.AddSequence(seq, true);

		asserta(ClusterIndex < SIZE(m_ClusterLabels));
		const string &ClusterLabel = m_ClusterLabels[ClusterIndex];
		}
	if (optset_calnout)
		{
		m_MPC.Run(&m_ConsensusSeqs);
		m_MPC.m_MSA->WriteMFA(opt(calnout));
		}
	}

void Super4::InitPP()
	{
	vector<const MultiSequence *> MSAs;
	const uint n = SIZE(m_ClusterMSAs);
	for (uint i = 0; i < n; ++i)
		{
		const MultiSequence *MSA = m_ClusterMSAs[i];
		MSAs.push_back(MSA);
		}

	m_PP.m_TargetPairCount = m_TargetPairCount;
	m_PP.SetMSAs(MSAs, m_ClusterLabels);
	}

void Super4::SetOpts()
	{
	m_TargetPairCount = optd(paircount, DEFAULT_TARGET_PAIR_COUNT);
	m_MaxClusterSize = optd(paircount, DEFAULT_MAX_COARSE_SEQS);
	m_MinEAPass1 = (float) optd(super4_minea1, DEFAULT_MIN_EA_SUPER4_PASS1);
	m_MinEAPass2 = (float) optd(super4_minea2, DEFAULT_MIN_EA_SUPER4_PASS2);
	m_MPC.m_ConsistencyIterCount = optd(consiters, 2);
	m_MPC.m_RefineIterCount = optd(refineiters, 100);
	}

void Super4::CalcConsensusSeqsDistMx()
	{
	FILE *f = 0;
	bool UseMultiDom = m_MultiDomNorm;
	if (UseMultiDom)
		{
		uint LongClusters = 0;
		const uint K = m_ConsensusSeqs.GetSeqCount();
		for (uint i = 0; i < K; ++i)
			{
			const uint L = m_ConsensusSeqs.GetSeqLength(i);
			if (L > 0 && IsMultiDomPairIncomp(m_MedSeqLen, L, m_MedSeqLen, m_TightMultiDom))
				++LongClusters;
			}
		if (LongClusters < 2)
			UseMultiDom = false;
		}
	CalcEADistMx(f, &m_ConsensusSeqs, m_DistMx, 0, UseMultiDom, m_MedSeqLen, m_TightMultiDom);
	}

void Super4::CoarseAlign()
	{
	AssertSameLabels(*m_InputSeqs);
	ClusterInput();
	AlignClusters();
	if (SIZE(m_ClusterMSAs) <= 1)
		return;
	GetConsensusSeqs();
	CalcConsensusSeqsDistMx();
	MakeGuideTree();
	InitPP();
	}

void Super4::Run(MultiSequence &InputSeqs, TREEPERM TreePerm)
	{
	m_InputSeqs = &InputSeqs;
	SetOpts();
	CoarseAlign();

	if (SIZE(m_ClusterMSAs) == 1)
		{
		if (TreePerm == TP_None)
			{
			m_FinalMSA.Copy(*m_ClusterMSAs[0]);
			DeleteClusterMSAs();
			return;
			}
		if (TreePerm == TP_All)
			{
			m_FinalMSA_None.Copy(*m_ClusterMSAs[0]);
			m_MPC.m_TreePerm = TP_ABC; m_MPC.Run(m_ClusterMFAs[0]); m_FinalMSA_ABC.Copy(*m_MPC.m_MSA);
			m_MPC.m_TreePerm = TP_ACB; m_MPC.Run(m_ClusterMFAs[0]); m_FinalMSA_ACB.Copy(*m_MPC.m_MSA);
			m_MPC.m_TreePerm = TP_BCA; m_MPC.Run(m_ClusterMFAs[0]); m_FinalMSA_BCA.Copy(*m_MPC.m_MSA);
			DeleteClusterMSAs();
			return;
			}
		m_MPC.m_TreePerm = TreePerm;
		m_MPC.Run(m_ClusterMFAs[0]);
		m_FinalMSA.Copy(*m_MPC.m_MSA);
		DeleteClusterMSAs();
		return;
		}

	if (TreePerm == TP_None)
		{
		m_PP.RunGuideTree(m_GuideTree_None);
		const MultiSequence &FinalMSA = m_PP.GetFinalMSA();
		m_FinalMSA.Copy(FinalMSA);
		DeleteClusterMSAs();
		return;
		}

	vector<string> LabelsA;
	vector<string> LabelsB;
	vector<string> LabelsC;
	PermuteTree(m_GuideTree_None,
	  m_GuideTree_ABC, m_GuideTree_ACB, m_GuideTree_BCA,
	  LabelsA, LabelsB, LabelsC);

	switch (TreePerm)
		{
	case TP_ABC:
		ProgressLog("Guide tree ABC\n");
		m_PP.RunGuideTree(m_GuideTree_ABC);
		m_FinalMSA.Copy(m_PP.GetFinalMSA());
		break;

	case TP_ACB:
		ProgressLog("Guide tree ACB\n");
		m_PP.RunGuideTree(m_GuideTree_ACB);
		m_FinalMSA.Copy(m_PP.GetFinalMSA());
		break;

	case TP_BCA:
		ProgressLog("Guide tree BCA\n");
		m_PP.RunGuideTree(m_GuideTree_BCA);
		m_FinalMSA.Copy(m_PP.GetFinalMSA());
		break;

	case TP_All:
		ProgressLog("Guide tree (default)\n");
		m_PP.RunGuideTree(m_GuideTree_None);
		m_FinalMSA_None.Copy(m_PP.GetFinalMSA());

		ProgressLog("Guide tree ABC\n");
		m_PP.RunGuideTree(m_GuideTree_ABC);
		m_FinalMSA_ABC.Copy(m_PP.GetFinalMSA());

		ProgressLog("Guide tree ACB\n");
		m_PP.RunGuideTree(m_GuideTree_ACB);
		m_FinalMSA_ACB.Copy(m_PP.GetFinalMSA());

		ProgressLog("Guide tree BCA\n");
		m_PP.RunGuideTree(m_GuideTree_BCA);
		m_FinalMSA_BCA.Copy(m_PP.GetFinalMSA());
		break;

	default:
		asserta(false);
		}
	DeleteClusterMSAs();
	}

void cmd_super4()
	{
	if (optset_mega)
		Die("-super4 does not support -mega, use -super7");

	MultiSequence InputSeqs;
	LoadInput(InputSeqs);

	const string &OutputFileName = opt(output);
	bool Nucleo = false;
	if (opt(nt))
		Nucleo = true;
	else if (opt(amino))
		Nucleo = false;
	else
		Nucleo = InputSeqs.GuessIsNucleo();

	TREEPERM TP = TP_None;
	if (optset_perm)
		TP = StrToTREEPERM(opt(perm));

	SetAlpha(Nucleo ? ALPHA_Nucleo : ALPHA_Amino);
	InitProbcons();

	Super4 S4;
	S4.Run(InputSeqs, TP);
	S4.m_FinalMSA.WriteMFA(OutputFileName);
	}

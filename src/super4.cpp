#include "muscle.h"
#include "super4.h"
#include <cmath>
#include "sequence.h"
#include "multisequence.h"
#include "usorter.h"
#include "upgma5.h"
#include "pprog.h"
#include "treeperm.h"
#include "hmmrolling.h"
#include "hmmbatchavx2.h"
#include <algorithm>

void LogDistMx(const string &Msg, const vector<vector<float> > &Mx);
void GetConsensusSequence(const MultiSequence &MSA, string &Seq);

namespace
{
constexpr uint kCoalesceMaxShardSeqs = 16;
constexpr float kCoalesceMinEA = 0.55f;
constexpr uint kCoalesceMaxPairTrials = 24;
constexpr uint kCoalesceRequireKmerHitMinClusters = 32;
constexpr uint kMaxStarSize = 16;
constexpr uint kSparseTreeMinClusters = 1024;

enum class BucketSplitMode { Interleaved, BalancedContiguous, FixedChunks };

BucketSplitMode SelectBucketSplitMode(const MultiSequence &Input, const DomainLengthPolicy &Policy,
  bool SuperfamMode, bool DefaultPass2)
	{
	if (Policy.IsActive())
		{
		if (!Policy.IsTight() || Policy.IsCrossDomainPair(Policy.MedLen(), DomainLengthPolicy::MedianLength(Input)))
			return BucketSplitMode::Interleaved;
		}
	else if (SuperfamMode && DefaultPass2)
		return BucketSplitMode::BalancedContiguous;
	return BucketSplitMode::FixedChunks;
	}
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

static void GetLargeScaleClusterRep(const MultiSequence &MSA, const DomainLengthPolicy &Policy, string &RepSeq)
	{
	RepSeq.clear();
	const uint n = MSA.GetSeqCount();
	if (!n) return;
	const uint cols = MSA.GetColCount();
	vector<uint> lens(n, 0);
	vector<byte> modal(cols);
	asserta(g_AlphaSize == 4 || g_AlphaSize == 20);
	for (uint c = 0; c < cols; ++c)
		{
		uint counts[20] = {}, occupied = 0;
		for (uint s = 0; s < n; ++s)
			{
			const char ch = MSA.GetChar(s, c);
			if (isgap(ch)) continue;
			++occupied;
			++lens[s];
			const uint a = CharToLetter(ch);
			if (a < g_AlphaSize) ++counts[a];
			}
		const uint a = uint(std::max_element(counts, counts + g_AlphaSize) - counts);
		modal[c] = byte(a);
		if (uint64(occupied)*2 >= n)
			RepSeq += char(LetterToChar(a));
		}

	vector<uint> sorted = lens;
	std::sort(sorted.begin(), sorted.end());
	const uint med = sorted[n/2], p75 = sorted[uint64(n)*75/100];
	const uint maxLen = sorted.back();
	const bool keepLongest = Policy.IsActive() && ExceedsRatioStrict(maxLen, p75, 5, 4) &&
	  maxLen >= uint64(p75) + 25;
	const uint targetLen = keepLongest ? maxLen : p75;
	const uint64 scaledLen = uint64(RepSeq.size())*10;
	if (!RepSeq.empty() && !ExceedsRatioStrict(targetLen, med, 6, 5) &&
	  scaledLen >= uint64(targetLen)*85/10 && scaledLen <= uint64(targetLen)*115/10)
		return;

	uint best = UINT_MAX, bestDiff = UINT_MAX, bestMatches = 0;
	for (uint s = 0; s < n; ++s)
		{
		const uint len = lens[s];
		if (!len) continue;
		const uint distance = len > targetLen ? len-targetLen : targetLen-len;
		const uint diff = !keepLongest && uint64(distance)*10 <= targetLen ? 0 : distance;
		if (diff > bestDiff) continue;
		uint matches = 0;
		const char *row = MSA.GetCharPtr(s);
		for (uint c = 0; c < cols; ++c)
			if (!isgap(row[c]) && CharToLetter(row[c]) == modal[c])
				++matches;
		// Compare matches/length exactly. Equal fractions retain the earlier row.
		if (best == UINT_MAX || diff < bestDiff || uint64(matches)*lens[best] > uint64(bestMatches)*len)
			{
			best = s;
			bestDiff = diff;
			bestMatches = matches;
			}
		}
	RepSeq.clear();
	if (best != UINT_MAX)
		{
		const char *row = MSA.GetCharPtr(best);
		for (uint c = 0; c < cols; ++c)
			if (!isgap(row[c])) RepSeq += row[c];
		}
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
	const BucketSplitMode Mode = m_LargeScale ? BucketSplitMode::BalancedContiguous :
	  SelectBucketSplitMode(InputMFA, m_DomainPolicy, m_SuperfamMode,
	    m_MinEAPass2 == DEFAULT_MIN_EA_SUPER4_PASS2);
	const uint BucketCount = (InputSeqCount - 1) / MaxSize + 1;
	asserta(BucketCount > 1);
	SplitMFAs.resize(BucketCount);
	for (auto &Bucket : SplitMFAs)
		Bucket = new MultiSequence;

	if (Mode == BucketSplitMode::Interleaved)
		{
		for (uint i = 0; i < InputSeqCount; ++i)
			SplitMFAs[i % BucketCount]->AddSequence(InputMFA.GetSequence(i), false);
		}
	else
		{
		vector<const Sequence *> Sorted;
		if (m_LargeScale)
			{
			// InputMFA contains the ungapped input sequences. A stable sort
			// preserves original index order within each equal-length group.
			Sorted = InputMFA.m_Seqs;
			std::stable_sort(Sorted.begin(), Sorted.end(), [](const Sequence *a, const Sequence *b)
				{ return a->GetLength() > b->GetLength(); });
			}
		const auto &Seqs = m_LargeScale ? Sorted : InputMFA.m_Seqs;
		uint Offset = 0;
		for (uint b = 0; b < BucketCount; ++b)
			{
			// Balanced contiguous buckets give one extra sequence to each leading bucket.
			const uint Count = Mode == BucketSplitMode::BalancedContiguous
			  ? InputSeqCount / BucketCount + uint(b < InputSeqCount % BucketCount)
			  : min(MaxSize, InputSeqCount - Offset);
			for (uint i = 0; i < Count; ++i)
				SplitMFAs[b]->AddSequence(Seqs[Offset + i], false);
			Offset += Count;
			}
		asserta(Offset == InputSeqCount);
		}
	AssertSameSeqsVec(InputMFA, SplitMFAs);
	}

void Super4::CoalesceVecMFAs(vector<MultiSequence *> &MFAs, uint MaxOrphanSize, float OrphanMinEA, uint MaxTargetSize)
	{
	const uint K = SIZE(MFAs);
	if (K < 2)
		return;

	vector<uint> CurSize(K, 0);
	vector<uint> RepLen(K, 0);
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
	const uint ThreadCount = GetRequestedThreadCount(), parentMxcsr = CaptureMxcsr();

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
			if (RootHits[t] == 0 && K > kCoalesceRequireKmerHitMinClusters)
				continue;
			if (CurSize[t] + CurSize[o] > min(m_MaxClusterSize, MaxTargetSize))
				continue;
			const uint LT = RepLen[t];
			if (!DomainLengthPolicy::AllowSubfamilyCoalesce(LO, LT) ||
			  (m_LargeScale && m_DomainPolicy.IsCrossDomainPair(LO, LT)))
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
		for (uint i = 0; i < SIZE(Ranked) && i < kCoalesceMaxPairTrials; ++i)
			Cands.push_back(Ranked[i].second);

		const int NC = (int) SIZE(Cands);
		vector<float> Scores(NC, 0.0f);
		const Sequence &X = m_LargeScale ? *MFAs[o]->GetSequence(0) : GetGlobalInputSeqByLabel(MFAs[o]->GetLabelStr(0));
		auto save = [&](size_t i, float ea, uint lx, uint ly, const AlnSpanStats &span)
			{
			Scores[i] = m_DomainPolicy.RescalePairEAWithSpan(ea, lx, ly, &span);
			// These members enter one all-pairs MSA. Exclude known partial overlaps.
			if (span.hasMatch && (span.OpposingOverhang(lx, ly) >= 35 ||
			  m_DomainPolicy.HasExtraDomain(lx, ly, span)))
				Scores[i] = -1.0f;
			};
#if MUSCLE_HMM_SIMD && defined(__AVX2__)
		if (BatchHmmEnabled(m_LargeScale) && NC >= 8)
			{
			BatchHmmTask tasks[kCoalesceMaxPairTrials];
			for (int i = 0; i < NC; ++i)
				tasks[i] = {&X, MFAs[Cands[i]]->GetSequence(0), size_t(i)};
			ScoreBatchHmmTasks<true>(tasks, NC, ThreadCount, save);
			}
		else
#endif
#pragma omp parallel for num_threads(min(ThreadCount, (uint) NC)) if(NC > 1) schedule(static)
		for (int i = 0; i < NC; ++i)
			{
			const uint Target = Cands[i];
			const Sequence &Y = m_LargeScale ? *MFAs[Target]->GetSequence(0) :
			  GetGlobalInputSeqByLabel(MFAs[Target]->GetLabelStr(0));
			const uint LT = RepLen[Target];
			if (m_LargeScale) SyncMxcsr(parentMxcsr);
			AlnSpanStats Span;
			Scores[i] = CalcClusteringEA(X,Y,ClusteringGuardedHmmPolicy(LO,LT), nullptr,
			  m_LargeScale ? &Span : nullptr);
			if (m_LargeScale)
				save(i, Scores[i], LO, LT, Span);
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

	m_EC.m_LargeScale = m_LargeScale;
	m_EC.m_DomainPolicy = m_DomainPolicy;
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
			vector<MultiSequence *> SubMFAs;
			SplitBigMFA_Random(*MFA, MaxSize, SubMFAs);
			AssertSameSeqsVec(*MFA, SubMFAs);

			const uint N = SIZE(SubMFAs);
			asserta(N > 1);
			SplitMFAs[ClusterIndex] = SubMFAs[0];
			for (uint i = 1; i < N; ++i)
				{
				MultiSequence *SubMFA = SubMFAs[i];
				SplitMFAs.push_back(SubMFA);
				}
			}
		}

	if (m_SuperfamMode && (m_MillionScale || !m_DomainPolicy.IsActive()) &&
	  m_MinEAPass2 == DEFAULT_MIN_EA_SUPER4_PASS2)
		CoalesceVecMFAs(SplitMFAs, kCoalesceMaxShardSeqs, kCoalesceMinEA);

	AssertSameSeqsVec(BigMFA, SplitMFAs);
	}

void Super4::ClusterTwoPass()
	{
	m_EC.m_LargeScale = m_LargeScale;
	m_EC.m_DomainPolicy = m_DomainPolicy;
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
			vector<MultiSequence *> SplitMFAs;
			SplitBigMFA(*MFA, m_MaxClusterSize, m_MinEAPass2, SplitMFAs);

			const uint N = SIZE(SplitMFAs);
			asserta(N > 1);

			m_ClusterMFAs[ClusterIndex] = SplitMFAs[0];
			for (uint i = 1; i < N; ++i)
				{
				MultiSequence *SplitMFA = SplitMFAs[i];
				m_ClusterMFAs.push_back(SplitMFA);
				AssertSameLabels(*SplitMFA);
				}
			}
		}

	if (m_MillionScale && !m_OverlapClusters && m_SuperfamMode &&
	  m_MinEAPass1 == DEFAULT_MIN_EA_SUPER4_PASS1 &&
	  m_MinEAPass2 == DEFAULT_MIN_EA_SUPER4_PASS2 &&
	  m_ClusterMFAs.size() >= 512)
		CoalesceVecMFAs(m_ClusterMFAs, kCoalesceMaxShardSeqs, 0.50f, 64);
	ClusterCount = SIZE(m_ClusterMFAs);
	ProgressLog("%u clusters pass 2\n", ClusterCount);
	}

bool Super4::UseSparseStars() const
	{
	// Keep small inputs unchanged even with a lowered scale threshold. The
	// star size bound guarantees enough leaves for the sparse guide tree.
	return m_MillionScale && !m_OverlapClusters && m_UniqueSeqCount >= DEFAULT_MILLION_SCALE_MIN_SEQS &&
	  GetInputSeqCount() >= kMaxStarSize * kSparseTreeMinClusters &&
	  g_Alpha == ALPHA_Amino && !Mega::m_Loaded && !optset_calnout &&
	  m_TargetPairCount == DEFAULT_TARGET_PAIR_COUNT &&
	  m_MaxClusterSize == DEFAULT_MAX_COARSE_SEQS &&
	  m_MinEAPass1 == DEFAULT_MIN_EA_SUPER4_PASS1 &&
	  m_MinEAPass2 == DEFAULT_MIN_EA_SUPER4_PASS2;
	}

// Keep all centroid pairs available to consistency when both the number
// of pairs and the aggregate pairwise DP work fit a small CPU budget.
static bool FitsJointAlignment(const MultiSequence &Seqs, uint PairBudget)
	{
	const uint64 N = Seqs.GetSeqCount();
	if (N*(N-1)/2 > PairBudget)
		return false;
	uint64 Length = 0, Cells = 0;
	for (uint i = 0; i < N; ++i)
		{
		const uint L = Seqs.GetSeqLength(i);
		Cells += Length*L;
		if (Cells > 16*1024*1024)
			return false;
		Length += L;
		}
	return true;
	}

void Super4::ClusterInput()
	{
	const bool DefaultSuper5Pass1 = !optset_super5_minea1 ||
	  float(opt(super5_minea1)) == DEFAULT_MIN_EA_SUPER5_PASS1;
	if (!m_SuperfamMode && !m_LargeScale && g_Alpha == ALPHA_Amino && !Mega::m_Loaded &&
	  !optset_calnout && m_TargetPairCount == DEFAULT_TARGET_PAIR_COUNT &&
	  m_MaxClusterSize == DEFAULT_MAX_COARSE_SEQS &&
	  m_MinEAPass1 == DEFAULT_MIN_EA_SUPER4_PASS1 &&
	  m_MinEAPass2 == DEFAULT_MIN_EA_SUPER4_PASS2 &&
	  DefaultSuper5Pass1 && FitsJointAlignment(*m_InputSeqs, m_TargetPairCount))
		m_ClusterMFAs.assign(1, m_InputSeqs);
	else if (UseSparseStars())
		ClusterSparseStars();
	else
		ClusterTwoPass();
	AssertSameSeqsVec(*m_InputSeqs, m_ClusterMFAs);

	const uint ClusterCount = SIZE(m_ClusterMFAs);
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
	const bool fastConv = m_MillionScale &&
	  m_MPC.m_RefineIterCount == DEFAULT_REFINE_ITERS_FLAT && !optset_hmmin &&
	  (!optset_perturb || opt_perturb == 0);
	m_MPC.m_AllowFastConvergence = fastConv;
	const uint ClusterCount = SIZE(m_ClusterMFAs);
	const uint Threads = GetRequestedThreadCount();
	// Random chain trees draw from shared state. Guide-tree output exits
	// during the first eligible cluster, and monitored -align can stop refining early.
	// Early stopping consumes a variable number of random splits. Pre-sample the
	// same full stream in cluster order on a single worker as on a parallel team.
	if ((Threads < 2 && !fastConv) || ClusterCount < 2 || opt_randomchaintree || optset_guidetreeout ||
	  (optset_align && !optset_super5))
		{
		m_ClusterMSAs.clear();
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
		return;
		}

	m_ClusterMSAs.assign(ClusterCount,nullptr);
	m_MPC.m_TreePerm = TP_None;
	auto align = [&](uint c, MPCFlat &model, const vector<byte> *bits)
		{
		MultiSequence &input = *m_ClusterMFAs[c];
		AssertSameLabels(input);
		model.Run(&input,bits);
		m_ClusterMSAs[c] = new MultiSequence;
		m_ClusterMSAs[c]->Copy(*model.m_MSA);
		AssertSameLabels(*m_ClusterMSAs[c]);
		};
	vector<uint> small;
	vector<uint64> pairs(ClusterCount), cost(ClusterCount);
	vector<vector<byte>> refineBits(ClusterCount);
	vector<uint> uniques(ClusterCount);
	vector<bool> outerParallel(ClusterCount,false);
	uint candSmall = 0, bigCount = 0;
	uint64 totalPairs = 0;
	for (uint c = 0; c < ClusterCount; ++c)
		{
		Derep d;
		d.m_Disable = m_MPC.m_D.m_Disable;
		d.Run(*m_ClusterMFAs[c],false);
		const uint n = uniques[c] = SIZE(d.m_RepSeqIndexes);
		if (n >= 3)
			{
			auto &bits = refineBits[c];
			bits.resize(size_t(n)*m_MPC.m_RefineIterCount);
			for (byte &bit : bits) bit = byte(rand()%2);
			}
		pairs[c] = uint64(n)*(n > 0 ? n-1 : 0)/2;
		totalPairs += pairs[c];
		if (n >= 32) ++bigCount;
		else if (n > 1) ++candSmall;
		}
	const uint64 maxOuterPairs = candSmall <= 3
	  ? uint64(Threads) : UINT64_MAX;
	for (uint c = 0; c < ClusterCount; ++c)
		{
		const uint n = uniques[c];
		// Division keeps the outlier test exact without overflowing 4*pairs.
		const uint maxOuterSeqs = m_LargeScale ? 96u : UINT_MAX;
		const bool outer = n <= maxOuterSeqs && (bigCount >= 8 ? (n < 32 || pairs[c] <= totalPairs/4) :
		  (n < 32 && pairs[c] < maxOuterPairs));
		if (n > 1 && outer)
			{
			small.push_back(c);
			cost[c] = pairs[c]*m_ClusterMFAs[c]->GetMaxSeqLength();
			}
		}
	std::stable_sort(small.begin(),small.end(),[&](uint a,uint b) { return cost[a] > cost[b]; });
	size_t firstSmall = 0;
	while (bigCount < 8 && small.size()-firstSmall > 0 && small.size()-firstSmall <= 2 &&
	  pairs[small[firstSmall]] >= 6)
		++firstSmall;
	for (size_t k = firstSmall; k < small.size(); ++k)
		outerParallel[small[k]] = true;

	uint completed = 0;
	for (uint c = 0; c < ClusterCount; ++c)
		{
		if (uniques[c] == 1)
			{
			AssertSameLabels(*m_ClusterMFAs[c]);
			m_ClusterMSAs[c] = new MultiSequence;
			m_ClusterMSAs[c]->Copy(*m_ClusterMFAs[c]);
			}
		else if (!outerParallel[c]) align(c,m_MPC,&refineBits[c]);
		else continue;
		ProgressStep(completed++,ClusterCount,"Align clusters");
		}
	if (firstSmall == small.size()) return;
	// opt() records usage in process-wide flags. Workers read the values.
	opt(randomchaintree);
	opt(input_order);
	if (!opt_input_order) opt(tree_order);
	const uint remSmall = uint(small.size()-firstSmall);
	const uint team = min(Threads,remSmall);
	const uint parentMxcsr = CaptureMxcsr();
#pragma omp parallel num_threads(team) if(team > 1)
		{
		SyncMxcsr(parentMxcsr);
		MPCFlat model;
		model.m_AllowFastConvergence = fastConv;
		model.m_ConsistencyIterCount = m_MPC.m_ConsistencyIterCount;
		model.m_RefineIterCount = m_MPC.m_RefineIterCount;
		model.m_D.m_Disable = m_MPC.m_D.m_Disable;
#pragma omp for schedule(dynamic,1)
		for (int k = 0; k < int(remSmall); ++k)
			{
			const uint c = small[firstSmall+size_t(k)];
			align(c,model,&refineBits[c]);
#pragma omp critical(super4_cluster_progress)
			ProgressStep(completed++,ClusterCount,"Align clusters");
			}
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
		if (m_LargeScale)
			GetLargeScaleClusterRep(*ClusterMSA, m_DomainPolicy, ConsSeq);
		else
			{
			GetConsensusSequence(*ClusterMSA, ConsSeq);
			if (m_DomainPolicy.IsActive() && ConsSeq.empty())
				GetMedianRepSeq(*ClusterMSA, ConsSeq);
			}

		Sequence *seq = NewSequence();
		seq->FromString(Label, ConsSeq);
		
		AddGlobalTmpSeq(seq);
		m_ConsensusSeqs.AddSequence(seq, true);

		asserta(ClusterIndex < SIZE(m_ClusterLabels));
		const string &ClusterLabel = m_ClusterLabels[ClusterIndex];
		}
	if (optset_calnout)
		{
		m_MPC.m_AllowFastConvergence = false;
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
	m_PP.m_ScaleSpinePairs = m_MillionScale && !m_OverlapClusters &&
	  m_TargetPairCount == DEFAULT_TARGET_PAIR_COUNT;
	m_PP.m_LargeScale = m_LargeScale;
	m_PP.m_DomainPolicy = m_DomainPolicy;
	m_PP.SetMSAs(MSAs, m_ClusterLabels);
	}

void Super4::SetOpts()
	{
	m_TargetPairCount = optd(paircount, DEFAULT_TARGET_PAIR_COUNT);
	m_MaxClusterSize = optd(paircount, DEFAULT_MAX_COARSE_SEQS);
	if (m_MaxClusterSize == 0)
		Die("Invalid -paircount 0");
	m_MinEAPass1 = (float) optd(super4_minea1, DEFAULT_MIN_EA_SUPER4_PASS1);
	m_MinEAPass2 = (float) optd(super4_minea2, DEFAULT_MIN_EA_SUPER4_PASS2);
	m_MPC.SetIterationCounts();
	}

void Super4::CalcConsensusSeqsDistMx()
	{
	FILE *f = 0;
	auto Policy = m_DomainPolicy;
	if (!m_LargeScale && Policy.IsActive())
		{
		uint LongClusters = 0;
		const uint K = m_ConsensusSeqs.GetSeqCount();
		for (uint i = 0; i < K; ++i)
			{
			const uint L = m_ConsensusSeqs.GetSeqLength(i);
			if (L > 0 && Policy.IsCrossDomainPair(Policy.MedLen(), L))
				++LongClusters;
			}
		if (LongClusters < 2)
			Policy = Policy.Disabled();
		}
	CalcEADistMx(f, &m_ConsensusSeqs, m_DistMx, 0, Policy);
	}

static vector<SparseDistEdge> MakeUndirectedEdges(vector<vector<uint>> &Rows);

// Select neighbors while the normalized word ranking is in worker scratch.
template<class SelectNeighbors>
static vector<SparseDistEdge> GetSparseEdges(const MultiSequence &Seqs,
  uint CandidateLimit, SelectNeighbors Select)
	{
	const uint K = Seqs.GetSeqCount();
	asserta(K >= 2 && K <= UINT_MAX/2);
	vector<uint> Length(K);
	USorter US;
	US.Init();
	for (uint i = 0; i < K; ++i)
		{
		const Sequence &seq = *Seqs.GetSequence(i);
		Length[i] = seq.GetLength();
		US.AddSeq(seq.GetBytePtr(), Length[i], i);
		}

	vector<vector<uint>> Rows(K);
	const uint Threads = min(K, GetRequestedThreadCount()), ParentMxcsr = CaptureMxcsr();
#pragma omp parallel num_threads(Threads)
		{
		SyncMxcsr(ParentMxcsr);
		USorter::NormalizedSearchScratch Scratch(US);
#pragma omp for schedule(dynamic, 1)
		for (int i = 0; i < int(K); ++i)
			{
			const auto &Ranked = US.SearchSeqTopKNormalizedExcludeSelf(
			  Seqs.GetSequence(i)->GetBytePtr(), uint(i), Length, CandidateLimit, Scratch);
			Select(i, Length, Ranked, Rows[i]);
			}
		}
	return MakeUndirectedEdges(Rows);
	}

static vector<SparseDistEdge> MakeUndirectedEdges(vector<vector<uint>> &Rows)
	{
	const uint K = SIZE(Rows);
	// Move backward edges to the earlier row, then sort and deduplicate locally.
	for (uint i = 0; i < K; ++i)
		{
		auto &row = Rows[i];
		for (uint j : row) if (j < i) Rows[j].push_back(i);
		row.erase(std::remove_if(row.begin(), row.end(), [&](uint j) { return j < i; }), row.end());
		}
	size_t count = 0;
	for (auto &row : Rows)
		{
		std::sort(row.begin(), row.end());
		row.erase(std::unique(row.begin(), row.end()), row.end());
		count += row.size();
		}
	vector<SparseDistEdge> Edges;
	Edges.reserve(count);
	for (uint i = 0; i < K; ++i)
		for (uint j : Rows[i]) Edges.push_back({i, j, 1.0f});
	return Edges;
	}

// The EA scorer uses the domain policy computed on Super5's core sequences.
// The unified build's patch matches the names at the batch call site.
static void ScoreSparseEdges(const MultiSequence &m_ConsensusSeqs,
  const DomainLengthPolicy &m_DomainPolicy, vector<SparseDistEdge> &Edges)
	{
	const uint Threads = GetRequestedThreadCount(), ParentMxcsr = CaptureMxcsr();
#if MUSCLE_HMM_SIMD && defined(__AVX2__)
	if (BatchHmmEnabled(m_DomainPolicy.m_LargeScale))
		{
		vector<BatchHmmTask> tasks;
		tasks.reserve(Edges.size());
		for (size_t i = 0; i < Edges.size(); ++i)
			{
			const auto &edge = Edges[i];
			const Sequence *x = m_ConsensusSeqs.GetSequence(edge.Lo), *y = m_ConsensusSeqs.GetSequence(edge.Hi);
			if (x->GetLength() && y->GetLength()) tasks.push_back({x,y,i});
			}
		ScoreBatchHmmTasks<true>(tasks.data(), tasks.size(), Threads,
		  [&](size_t i, float ea, uint lx, uint ly, const AlnSpanStats &span)
			{
			ea = m_DomainPolicy.RescalePairEAWithSpan(ea, lx, ly, &span);
			Edges[i].Dist = max(0.0f, min(1.0f, 1.0f-ea));
			});
		}
	else
#endif
#pragma omp parallel num_threads(Threads)
		{
		SyncMxcsr(ParentMxcsr);
		ClusteringHmmScratch *scratch = nullptr;
#if MUSCLE_HMM_SIMD
		ClusteringHmmScratch work;
		scratch = &work;
#endif
#pragma omp for schedule(dynamic, 8)
		for (int64_t k = 0; k < int64_t(Edges.size()); ++k)
			{
			SparseDistEdge &edge = Edges[k];
			const Sequence &X = *m_ConsensusSeqs.GetSequence(edge.Lo);
			const Sequence &Y = *m_ConsensusSeqs.GetSequence(edge.Hi);
			const uint LX = X.GetLength(), LY = Y.GetLength();
			if (LX == 0 || LY == 0) continue;
			AlnSpanStats Span;
			AlnSpanStats *SpanOut = m_DomainPolicy.m_LargeScale ? &Span : nullptr;
			float EA = CalcClusteringEA(X, Y, ClusteringGuardedHmmPolicy(LX, LY), scratch, SpanOut);
			EA = m_DomainPolicy.RescalePairEAWithSpan(EA, LX, LY, SpanOut);
			edge.Dist = max(0.0f, min(1.0f, 1.0f - EA));
#if MUSCLE_HMM_SIMD
			work.Trim();
#endif
			}
		}
	}

void Super4::ClusterSparseStars()
	{
	const uint n = GetInputSeqCount();
	ProgressLog("Sparse clustering: indexing %u centroids\n", n);
	auto edges = GetSparseEdges(*m_InputSeqs, 64,
	  [&](uint i, const vector<uint> &Length, const vector<uint> &Ranked, vector<uint> &row)
		{
		// Leave partial overlaps for the subsequent profile guide tree.
		constexpr uint NeighborLimit = 24;
		row.reserve(min(NeighborLimit, SIZE(Ranked)));
		for (uint j : Ranked)
			if (DomainLengthPolicy::AllowSubfamilyCoalesce(Length[i], Length[j]) &&
			  !m_DomainPolicy.IsCrossDomainPair(Length[i], Length[j]))
				{
				row.push_back(j);
				if (row.size() == NeighborLimit) break;
				}
		});
	ProgressLog("Sparse clustering: scoring %zu candidate pairs\n", edges.size());
	ScoreSparseEdges(*m_InputSeqs, m_DomainPolicy, edges);

	// Only direct, high-EA neighbors may join a center. No transitive bridges.
	using Neighbor = pair<float, uint>;
	vector<vector<Neighbor>> adj(n);
	for (const auto &e : edges)
		if (e.Dist < 1.0f - m_MinEAPass1)
			{
			adj[e.Lo].emplace_back(e.Dist, e.Hi);
			adj[e.Hi].emplace_back(e.Dist, e.Lo);
			}
	const uint cap = min(kMaxStarSize, m_MaxClusterSize);
	vector<uint> order(n);
	vector<double> support(n, 0);
	for (uint i = 0; i < n; ++i)
		{
		order[i] = i;
		auto &row = adj[i];
		std::sort(row.begin(), row.end());
		// Bound hub influence to the number of neighbors that can actually fit.
		for (uint j = 0; j < min(cap-1, SIZE(row)); ++j)
			support[i] += 1.0 - m_MinEAPass1 - row[j].first;
		}
	std::sort(order.begin(), order.end(), [&](uint a, uint b)
		{ return support[a] == support[b] ? a < b : support[a] > support[b]; });
	vector<byte> taken(n, 0);
	m_ClusterMFAs.clear();
	uint singletons = 0;
	for (uint i : order)
		{
		if (taken[i]) continue;
		MultiSequence *star = new MultiSequence;
		star->AddSequence(m_InputSeqs->GetSequence(i), false);
		taken[i] = 1;
		for (const auto &neighbor : adj[i])
			{
			if (star->GetSeqCount() >= cap) break;
			const uint j = neighbor.second;
			if (taken[j]) continue;
			star->AddSequence(m_InputSeqs->GetSequence(j), false);
			taken[j] = 1;
			}
		if (star->GetSeqCount() == 1) ++singletons;
		m_ClusterMFAs.push_back(star);
		}
	ProgressLog("Sparse clustering: %u stars (%u singletons), min EA %.2f, cap %u\n",
	  SIZE(m_ClusterMFAs), singletons, m_MinEAPass1, cap);
	}

static vector<uint> GetGuideAnchors(const MultiSequence &Seqs)
	{
	const uint K = Seqs.GetSeqCount();
	asserta(K >= 2);
	vector<pair<uint, uint>> Order;
	Order.reserve(K);
	for (uint i = 0; i < K; ++i)
		Order.emplace_back(Seqs.GetSeqLength(i), i);
	std::sort(Order.begin(), Order.end());
	const uint AnchorCount = min(32u, K);
	vector<uint> Anchors(AnchorCount);
	for (uint a = 0; a < AnchorCount; ++a)
		Anchors[a] = Order[uint64(a)*(K-1)/(AnchorCount-1)].second;
	return Anchors;
	}

// Score a seed and extend its diagonal in both directions, stopping after
// a drop of seven bits. This cheap filter does not fix the final alignment.
static int64_t ExtendSeed(const vector<byte> &X, const vector<byte> &Y,
  uint p, uint q, uint span, const int Score[][21])
	{
	int64_t seed = 0, sum = 0, left = 0, right = 0;
	for (uint k = 0; k < span; ++k)
		seed += Score[X[p+k]][Y[q+k]];
	for (uint k = 1; k <= min(p,q); ++k)
		{
		sum += Score[X[p-k]][Y[q-k]];
		left = max(left, sum);
		if (sum < left - 700) break;
		}
	sum = 0;
	const uint end = min(SIZE(X)-p, SIZE(Y)-q);
	for (uint k = span; k < end; ++k)
		{
		sum += Score[X[p+k]][Y[q+k]];
		right = max(right, sum);
		if (sum < right - 700) break;
		}
	return seed + left + right;
	}

static vector<SparseDistEdge> FindProteinGuideEdges(const vector<vector<byte>> &Letters,
  const int Score[][21], const vector<uint> &Anchors, uint NeighborLimit)
	{
	// Reduced alphabet: A C DE FYW G H ILMV KR NQ P ST. Unknowns cannot seed.
	constexpr byte Group[] = {0,1,2,2,3,4,5,6,7,6,6,8,9,8,7,10,10,6,3,3,11};
	constexpr uint Offsets[2][5] = {{0,1,2,3,4}, {0,1,3,5,6}};
	constexpr uint Dict = 11*11*11*11*11, MaxHits = 512;
	struct Hit { uint Seq, Pos; };
	vector<vector<Hit>> Index(2*Dict);
	auto visit = [&](const vector<byte> &seq, auto emit)
		{
		for (uint s = 0; s < 2; ++s)
			{
			const uint span = Offsets[s][4]+1;
			if (seq.size() < span) continue;
			for (uint p = 0; p <= SIZE(seq)-span; ++p)
				{
				uint word = s;
				for (uint k : Offsets[s])
					{
					const byte a = Group[seq[p+k]];
					if (a == 11) { word = UINT_MAX; break; }
					word = word*11 + a;
					}
				if (word != UINT_MAX) emit(word, p, span);
				}
			}
		};
	const uint K = SIZE(Letters);
	vector<int> Penalty(K);
	for (uint i = 0; i < K; ++i)
		{
		Penalty[i] = int(std::lround(100*std::log2(float(max(1u, SIZE(Letters[i]))))));
		visit(Letters[i], [&](uint w, uint p, uint)
			{
			// Keep one overflow marker. A common word contributes no hits.
			if (Index[w].size() <= MaxHits) Index[w].push_back({i,p});
			});
		}
	vector<vector<uint>> Rows(K);
	const uint Threads = GetRequestedThreadCount(), ParentMxcsr = CaptureMxcsr();
#pragma omp parallel num_threads(Threads)
		{
		SyncMxcsr(ParentMxcsr);
		vector<int64_t> Best(K);
		vector<pair<int64_t, uint>> Ranked;
#pragma omp for schedule(dynamic, 4)
		for (int i = 0; i < int(K); ++i)
			{
			Ranked.clear();
			visit(Letters[i], [&](uint w, uint p, uint span)
				{
				if (Index[w].size() > MaxHits) return;
				for (const Hit &hit : Index[w])
					{
					const uint j = hit.Seq;
					if (j == uint(i)) continue;
					const int64_t score = ExtendSeed(Letters[i], Letters[j], p, hit.Pos, span, Score);
					if (score <= Best[j]) continue;
					if (!Best[j]) Ranked.emplace_back(0, j);
					Best[j] = score;
					}
				});
			for (auto &entry : Ranked)
				{
				const uint j = entry.second;
				entry.first = Penalty[j] - Best[j];
				Best[j] = 0;
				}
			const uint keep = min(NeighborLimit, SIZE(Ranked));
			std::partial_sort(Ranked.begin(), Ranked.begin()+keep, Ranked.end());
			for (uint k = 0; k < keep; ++k) Rows[i].push_back(Ranked[k].second);
			// Very short or repetitive representatives may have no usable word.
			if (!keep)
				for (uint a : Anchors) if (a != uint(i)) Rows[i].push_back(a);
			}
		}
	return MakeUndirectedEdges(Rows);
	}

// A short, confident match can be incidental among thousands of unrelated
// representatives. Rank these guide edges by accumulated substitution evidence.
// Use the existing BLOSUM62 log odds in hundredths of a bit and affine gaps.
static void ScoreProteinGuideEdges(const MultiSequence &Seqs, uint NeighborLimit, vector<SparseDistEdge> &Edges)
	{
	extern float Blosum62_sij[20][20];
	constexpr int Open = 550, Extend = 50;
	int Score[21][21];
	for (uint a = 0; a <= 20; ++a)
		for (uint b = 0; b <= 20; ++b)
			Score[a][b] = a == 20 || b == 20 ? -100 : int(std::lround(100*Blosum62_sij[a][b]));

	vector<vector<byte>> Letters(Seqs.GetSeqCount());
	for (uint i = 0; i < SIZE(Letters); ++i)
		{
		const Sequence &S = *Seqs.GetSequence(i);
		auto &v = Letters[i];
		v.resize(S.GetLength());
		for (uint j = 0; j < SIZE(v); ++j)
			v[j] = byte(min(20u, uint(CharToLetter(S.GetChar(j)))));
		}
	Edges = FindProteinGuideEdges(Letters, Score, GetGuideAnchors(Seqs), NeighborLimit);
	ProgressLog("Scoring %zu sparse consensus pairs for %u clusters\n", Edges.size(), SIZE(Letters));
	const uint Threads = GetRequestedThreadCount(), ParentMxcsr = CaptureMxcsr();
#pragma omp parallel num_threads(Threads)
		{
		SyncMxcsr(ParentMxcsr);
		vector<int64_t> H, V;
#pragma omp for schedule(dynamic, 32)
		for (int64_t k = 0; k < int64_t(Edges.size()); ++k)
			{
			auto &edge = Edges[k];
			const auto &X = Letters[edge.Lo], &Y = Letters[edge.Hi];
			H.assign(Y.size() + 1, 0);
			V.assign(Y.size() + 1, 0);
			int64_t best = 0;
			for (byte a : X)
				{
				const int *row = Score[a];
				int64_t diag = 0, gap = 0;
				for (uint j = 1; j <= SIZE(Y); ++j)
					{
					gap = max(gap - Extend, H[j-1] - Open);
					V[j] = max(V[j] - Extend, H[j] - Open);
					const int64_t h = max(max(int64_t(0), diag + row[Y[j-1]]), max(V[j], gap));
					diag = H[j];
					H[j] = h;
					best = max(best, h);
					}
				}
			// Longer pairs offer more opportunities for a chance hit. Subtract
			// log2(search area), smoothing the floor near zero. This is a ranking
			// heuristic. Squaring the evidence attenuates weak matches.
			if (best == 0)
				continue;
			const float area = float(X.size())*float(Y.size());
			const float excess = float(best)*0.01f - std::log2(area);
			const float s = excess > 20 ? excess : std::log2(1.0f + std::exp2(excess));
			constexpr float HalfWeight = 100.0f;
			edge.Dist = 1.0f - s*s/(HalfWeight*HalfWeight + s*s);
			}
		}
	}

static vector<SparseDistEdge> GetConsensusEdges(const MultiSequence &Seqs,
  const DomainLengthPolicy &Policy, uint NeighborLimit)
	{
	const uint K = Seqs.GetSeqCount();
	const auto Anchors = GetGuideAnchors(Seqs);
	constexpr uint CandidateLimit = 256;
	return GetSparseEdges(Seqs, CandidateLimit,
	  [&](uint i, const vector<uint> &Length, const vector<uint> &Ranked, vector<uint> &row)
		{
		row.reserve(min(NeighborLimit, K-1) + Anchors.size());
		if (Ranked.size() > NeighborLimit)
			{
			uint SameDomain[CandidateLimit], CrossDomain[CandidateLimit];
			const auto Ends = std::partition_copy(Ranked.begin(), Ranked.end(), SameDomain, CrossDomain,
			  [&](uint j) { return !Policy.IsCrossDomainPair(Length[i], Length[j]); });
			const uint SameCount = min(NeighborLimit, uint(Ends.first - SameDomain));
			row.assign(SameDomain, SameDomain + SameCount);
			row.insert(row.end(), CrossDomain, CrossDomain + (NeighborLimit - SameCount));
			}
		else
			row.assign(Ranked.begin(), Ranked.end());
		for (uint a : Anchors) if (a != i) row.push_back(a);
		});
	}

void Super4::MakeSparseGuideTree()
	{
	m_DistMx.clear();
	const uint K = m_ConsensusSeqs.GetSeqCount();
	vector<SparseDistEdge> Edges;
	// Distant proteins can share a high-scoring diagonal without sharing
	// many exact words. Use the same seed extension for every protein guide.
	const bool Protein = g_Alpha == ALPHA_Amino && !Mega::m_Loaded;
	const bool LargeProtein = Protein && m_LargeScale;
	const bool TwoPassProtein = LargeProtein && !UseSparseStars();
	// The two-pass guide uses a wider neighborhood than a star guide.
	const bool ShortList = Protein && !TwoPassProtein;
	const uint NeighborLimit = ShortList ? 32u : 128u;
	if (Protein)
		ScoreProteinGuideEdges(m_ConsensusSeqs, NeighborLimit, Edges);
	else
		{
		Edges = GetConsensusEdges(m_ConsensusSeqs, m_DomainPolicy, NeighborLimit);
		ProgressLog("Scoring %zu sparse consensus pairs for %u clusters\n", Edges.size(), K);
		ScoreSparseEdges(m_ConsensusSeqs, m_DomainPolicy, Edges);
		}

	// In a two-pass guide, add links between comparable core domains.
	// Overlap forests already use local evidence for grouping and projection.
	const bool AddLinks = TwoPassProtein && !m_OverlapClusters &&
	  !m_DomainPolicy.HasWideCore() && m_TargetPairCount == DEFAULT_TARGET_PAIR_COUNT;
	if (ShortList || AddLinks)
		{
		auto &neighbors = m_PP.m_GuideNeighbors;
		neighbors.resize(K);
		for (const auto &edge : Edges)
			if (edge.Dist < 1.0f)
				{
				neighbors[edge.Lo].emplace_back(edge.Dist, edge.Hi);
				neighbors[edge.Hi].emplace_back(edge.Dist, edge.Lo);
				}
		}
	// Attenuate weak protein hits before pooling sparse links.
	// Keep the original distances for ordering cross-profile samples.
	if (LargeProtein)
		for (auto &Edge : Edges)
			{
			const float Similarity = 1.0f - Edge.Dist;
			Edge.Dist = 1.0f - Similarity*Similarity;
			}
	// Count each consensus leaf once, including missing links at distance one.
	// A single domain match then loses influence as either profile grows.
	const LINKAGE Link = LargeProtein ? LINKAGE_Avg : LINKAGE_Biased;
	RunSparseUPGMA(m_ClusterLabels, Edges, Link, m_GuideTree_None);
	}

void Super4::CoarseAlign()
	{
	m_PP.m_GuideNeighbors.clear();
	AssertSameLabels(*m_InputSeqs);
	ClusterInput();
	AlignClusters();
	if (SIZE(m_ClusterMSAs) <= 1)
		return;
	GetConsensusSeqs();
	const uint ConsCount = m_ConsensusSeqs.GetSeqCount();
	// High-diversity protein inputs can have almost one consensus per row.
	// Use local substitution evidence for the guide across all scales when
	// consensus clusters average fewer than four unique rows, or once the
	// all-pairs consensus problem reaches 4096 clusters.
	const bool DefaultCoarseOpts = m_TargetPairCount == DEFAULT_TARGET_PAIR_COUNT &&
	  m_MaxClusterSize == DEFAULT_MAX_COARSE_SEQS &&
	  m_MinEAPass1 == DEFAULT_MIN_EA_SUPER4_PASS1 &&
	  m_MinEAPass2 == DEFAULT_MIN_EA_SUPER4_PASS2;
	const bool ProteinSparseEligible = optset_super5 && !optset_savedir &&
	  g_Alpha == ALPHA_Amino && !Mega::m_Loaded && DefaultCoarseOpts;
	const bool HighDiversityGuide = ProteinSparseEligible &&
	  uint64(ConsCount)*4 > m_UniqueSeqCount;
	const bool UseSparseGuideTree = !optset_calnout &&
	  (((m_MillionScale || HighDiversityGuide) && ConsCount >= kSparseTreeMinClusters) ||
	   ((m_LargeScale || ProteinSparseEligible) && ConsCount >= 4096));
	if (UseSparseGuideTree)
		MakeSparseGuideTree();
	else
		{
		CalcConsensusSeqsDistMx();
		MakeGuideTree();
		}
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
		m_PP.TakeFinalMSA(m_FinalMSA);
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
		m_PP.TakeFinalMSA(m_FinalMSA);
		break;

	case TP_ACB:
		ProgressLog("Guide tree ACB\n");
		m_PP.RunGuideTree(m_GuideTree_ACB);
		m_PP.TakeFinalMSA(m_FinalMSA);
		break;

	case TP_BCA:
		ProgressLog("Guide tree BCA\n");
		m_PP.RunGuideTree(m_GuideTree_BCA);
		m_PP.TakeFinalMSA(m_FinalMSA);
		break;

	case TP_All:
		ProgressLog("Guide tree (default)\n");
		m_PP.RunGuideTree(m_GuideTree_None);
		m_PP.TakeFinalMSA(m_FinalMSA_None);

		ProgressLog("Guide tree ABC\n");
		m_PP.RunGuideTree(m_GuideTree_ABC);
		m_PP.TakeFinalMSA(m_FinalMSA_ABC);

		ProgressLog("Guide tree ACB\n");
		m_PP.RunGuideTree(m_GuideTree_ACB);
		m_PP.TakeFinalMSA(m_FinalMSA_ACB);

		ProgressLog("Guide tree BCA\n");
		m_PP.RunGuideTree(m_GuideTree_BCA);
		m_PP.TakeFinalMSA(m_FinalMSA_BCA);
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

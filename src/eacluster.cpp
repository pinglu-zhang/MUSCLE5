#include "muscle.h"
#include "eacluster.h"
#include "domain_policy.h"
#include "hmmrolling.h"
#include "hmmsimd.h"
#include <queue>
#include <memory>
#include "hmmbatchavx2.h"

void MakeReplicateFileName_N(const string &Pattern, uint N, string &FileName)
	{
	FileName.clear();
	bool Found = false;
	for (uint i = 0; i < SIZE(Pattern); ++i)
		{
		char c = Pattern[i];
		if (c == '@')
			{
			string s;
			Ps(s, "%u", N);
			FileName += s;
			Found = true;
			}
		else
			FileName += c;
		}
	if (!Found)
		{
		string s;
		Ps(s, "%u", N);
		FileName += s;
		}
	}

void EACluster::Clear()
	{
	m_CentroidSeqIndexes.clear();
	m_CentroidIndexToSeqIndexes.clear();
	m_SeqIndexToCentroidIndex.clear();
	m_ClusterMFAs.clear();
	}

namespace
{
// The search can stop after a high-scoring trial. Keep the logical rank
// partitions independent of the OpenMP team, including cached prefixes.
constexpr uint kCentroidSearchWidth = 8;

void FilterEACentroids(const EACluster &EC, uint L, float MinEA, vector<uint> &TopSeqIndexes)
	{
	if ((EC.m_DomainPolicy.IsActive() || EC.m_LargeScale) &&
	  SIZE(TopSeqIndexes) >= DomainLengthPolicy::kIncompProbeCount)
		{
		auto IsIncomp = [&](uint TargetIdx)
			{
			const uint LY = EC.m_InputSeqs->GetSequence(TargetIdx)->GetLength();
			return EC.m_DomainPolicy.FailsPairEAFilter(L, LY, MinEA);
			};
		uint IncompTop = 0;
		for (uint i = 0; i < DomainLengthPolicy::kIncompProbeCount; ++i)
			if (IsIncomp(TopSeqIndexes[i]))
				++IncompTop;
		if (IncompTop >= DomainLengthPolicy::kIncompFilterMinHits)
			{
			uint OutCount = 0;
			const uint RawCount = SIZE(TopSeqIndexes);
			for (uint i = 0; i < RawCount; ++i)
				{
				if (IsIncomp(TopSeqIndexes[i]))
					continue;
				TopSeqIndexes[OutCount] = TopSeqIndexes[i];
				++OutCount;
				}
			TopSeqIndexes.resize(OutCount);
			}
		}
	}

void RankEACentroids(EACluster &EC, uint SeqIndex, float MinEA, vector<uint> &TopSeqIndexes)
	{
	uint L;
	const byte *ByteSeq = EC.m_InputSeqs->GetByteSeq(SeqIndex, L);
	vector<uint> TopWordCounts;
	EC.m_US.SearchSeq(ByteSeq, L, TopSeqIndexes, TopWordCounts);
	FilterEACentroids(EC, L, MinEA, TopSeqIndexes);
	}

// Rankings depend on the current centroid index. A pair's EA depends only on its
// two sequences and the domain policy, so it survives insertions and re-ranking.
class EAClusterQueryBatch
	{
	struct Query
		{
		vector<uint> Ranked, Words, Counts;
		unordered_map<uint,float> Scores;
		};
	struct Task { uint SeqIndex, Target; float EA; };

	EACluster &EC;
	const float MinEA;
	const uint ThreadCount;
	uint First = 0, End = 0, RankedCentroids = 0;
	vector<Query> Queries;
#if MUSCLE_HMM_SIMD
	vector<ClusteringHmmScratch> WorkerScratch;
#endif

	uint IndexedCount = 0;
	vector<uint> Multiplicity;

	void RankLargeScaleQueries(uint first, bool newBatch)
		{
		const auto &US = EC.m_US;
		const uint indexed = SIZE(US.m_IndexSeqIndexes);
		vector<uint> addedWords;
		if (!newBatch)
			{
			if (indexed == IndexedCount) return; // A short centroid added no postings.
			asserta(indexed == IndexedCount+1);
			uint len;
			const byte *added = EC.m_InputSeqs->GetByteSeq(US.m_IndexSeqIndexes.back(), len);
			US.EncodeWords(added, len, addedWords);
			Multiplicity.resize(US.m_DictSize);
			for (uint w : addedWords) ++Multiplicity[w];
			}
		IndexedCount = indexed;
		const uint team = min(ThreadCount, End-first);
#pragma omp parallel for num_threads(team) if(team > 1) schedule(static)
		for (int j = 0; j < int(End-first); ++j)
			{
			const uint i = first+j;
			Query &q = Queries[i-First];
			uint len;
			const byte *seq = EC.m_InputSeqs->GetByteSeq(i, len);
			if (newBatch)
				{
				US.EncodeWords(seq, len, q.Words);
				US.CountWords(q.Words, q.Counts);
				}
			else
				{
				uint hits = 0;
				for (uint w : q.Words) hits += Multiplicity[w];
				q.Counts.push_back(hits);
				}
			US.RankFromCounts(q.Counts, UINT_MAX, q.Ranked);
			FilterEACentroids(EC, len, MinEA, q.Ranked);
			}
		for (uint w : addedWords) Multiplicity[w] = 0;
		}

	void RefreshFrom(uint SeqIndex)
		{
		RankedCentroids = SIZE(EC.m_CentroidSeqIndexes);
		if (EC.m_LargeScale)
			RankLargeScaleQueries(SeqIndex, SeqIndex == First);
		// The batch already supplies query-level parallelism. Bound speculative
		// work per prefix even when a large server requests hundreds of threads.
		const bool batchHmm = BatchHmmEnabled(EC.m_LargeScale);
		const uint trialLimit = batchHmm || !EC.m_LargeScale ?
		  kCentroidSearchWidth : min(kCentroidSearchWidth, ThreadCount);
		vector<Task> Tasks;
		for (uint i = SeqIndex; i < End; ++i)
			{
			Query &Q = Queries[i-First];
			if (!EC.m_LargeScale)
				{
				RankEACentroids(EC,i,MinEA,Q.Ranked);
				if (Q.Ranked.size() > kCentroidSearchWidth) continue;
				}
			const uint trials = min(SIZE(Q.Ranked), trialLimit);
			for (uint rank = 0; rank < trials; ++rank)
				{
				const uint target = Q.Ranked[rank];
				if (Q.Scores.find(target) == Q.Scores.end())
					Tasks.push_back({i, target, 0});
				}
			}
		if (Tasks.empty()) return;
#if MUSCLE_HMM_SIMD && defined(__AVX2__)
		if (batchHmm && Tasks.size() >= 8)
			{
			vector<BatchHmmTask> pairs;
			pairs.reserve(Tasks.size());
			for (size_t i = 0; i < Tasks.size(); ++i)
				{
				const Task &t = Tasks[i];
				pairs.push_back({&GetGlobalInputSeqByLabel(EC.m_InputSeqs->GetLabelStr(t.SeqIndex)),
				  &GetGlobalInputSeqByLabel(EC.m_InputSeqs->GetLabelStr(t.Target)), i});
				}
			ScoreBatchHmmTasks<true>(pairs.data(), pairs.size(), ThreadCount,
			  [&](size_t i, float ea, uint lx, uint ly, const AlnSpanStats &span)
				{ Tasks[i].EA = EC.m_DomainPolicy.RescalePairEAWithSpan(ea, lx, ly, &span); });
			}
		else
#endif
			{
			const uint parentMxcsr = CaptureMxcsr();
#pragma omp parallel for num_threads(ThreadCount) if(Tasks.size() > 1) schedule(dynamic, 1)
			for (int i = 0; i < (int) Tasks.size(); ++i)
				{
				if (batchHmm) SyncMxcsr(parentMxcsr);
				Task &T = Tasks[i];
				ClusteringHmmScratch *Scratch = nullptr;
#if MUSCLE_HMM_SIMD
				Scratch = &WorkerScratch[omp_get_thread_num()];
#endif
				T.EA = EC.AlignSeqPair(EC.m_InputSeqs->GetLabelStr(T.SeqIndex),
				  EC.m_InputSeqs->GetLabelStr(T.Target),Scratch);
				}
			}
		for (const Task &T : Tasks)
			Queries[T.SeqIndex-First].Scores.emplace(T.Target,T.EA);
		}

public:
	EAClusterQueryBatch(EACluster &Owner, float Threshold, uint Threads)
	  : EC(Owner), MinEA(Threshold), ThreadCount(Threads)
#if MUSCLE_HMM_SIMD
	  , WorkerScratch(Threads)
#endif
		{}

	uint BestCentroid(uint SeqIndex, float &BestEA)
		{
		const uint Centroids = SIZE(EC.m_CentroidSeqIndexes);
		if (SeqIndex == End)
			{
			First = SeqIndex;
			const uint Cap = min(32u,max(4u,2*min(16u,Centroids)));
			End = First + min(Cap,EC.m_InputSeqs->GetSeqCount()-First);
			Queries.clear();
			Queries.resize(End-First);
			RefreshFrom(First);
			}
		else if (Centroids != RankedCentroids)
			RefreshFrom(SeqIndex);

		const Query &Q = Queries[SeqIndex-First];
		return EC.BestRankedCentroid(SeqIndex,MinEA,BestEA,Q.Ranked,&Q.Scores);
		}
	};
}

void EACluster::Run(MultiSequence &InputSeqs, float MinEA)
	{
	AssertSameLabels(InputSeqs);

	Clear();

	if (m_LargeScale) m_US.m_IndexSeqIndexes.clear();
	m_US.Init();

	m_InputSeqs = &InputSeqs;
	const uint InputSeqCount = InputSeqs.GetSeqCount();
	asserta(InputSeqCount > 0);
	m_SeqIndexToCentroidIndex.clear();
	m_SeqIndexToCentroidIndex.resize(InputSeqCount, UINT_MAX);
	const float MinEE = (1 - MinEA);
	uint ClusterCount = 0;
	uint MemberCount = 0;
	const uint Threads = GetRequestedThreadCount();
	std::unique_ptr<EAClusterQueryBatch> Batch;
	if ((Threads >= 2 || BatchHmmEnabled(m_LargeScale)) && InputSeqCount >= 16 && !Mega::m_Loaded &&
	  (InputSeqs.GetMaxSeqLength() > 1024 || (m_LargeScale && InputSeqCount >= 128)))
		Batch.reset(new EAClusterQueryBatch(*this,MinEA,Threads));
	for (uint SeqIndex = 0; SeqIndex < InputSeqCount; ++SeqIndex)
		{
		ProgressStep(SeqIndex, InputSeqCount,
		  "UCLUST %u seqs EE<%.2f, %u centroids, %u members",
		  InputSeqCount, MinEE, ClusterCount, MemberCount);

		const char *Label = m_InputSeqs->GetSequence(SeqIndex)->m_Label.c_str();
		float BestEA;
		uint CentroidIndex = Batch ? Batch->BestCentroid(SeqIndex,BestEA) : GetBestCentroid(SeqIndex,MinEA,BestEA);
		m_SeqIndexToCentroidIndex[SeqIndex] = CentroidIndex;
		if (CentroidIndex == UINT_MAX)
			{
			uint ClusterIndex = ClusterCount;
			++ClusterCount;
			m_SeqIndexToCentroidIndex[SeqIndex] = ClusterIndex;
			m_CentroidSeqIndexes.push_back(SeqIndex);
			vector<uint> v;
			v.push_back(SeqIndex);
			m_CentroidIndexToSeqIndexes.push_back(v);

			uint L;
			const byte *ByteSeq = m_InputSeqs->GetByteSeq(SeqIndex, L);
			m_US.AddSeq(ByteSeq, L, SeqIndex);
			}
		else
			{
			++MemberCount;
			asserta(CentroidIndex < SIZE(m_CentroidIndexToSeqIndexes));
			asserta(CentroidIndex < SIZE(m_CentroidSeqIndexes));
			uint CentroidSeqIndex = m_CentroidSeqIndexes[CentroidIndex];
			const char *CentroidLabel = m_InputSeqs->GetSequence(CentroidSeqIndex)->m_Label.c_str();
			m_CentroidIndexToSeqIndexes[CentroidIndex].push_back(SeqIndex);
			}

		if (!m_LargeScale || SeqIndex+1 == InputSeqCount)
			Validate();
		}
	MakeClusterMFAs();
	}

namespace
{
struct CentroidCompletion
	{
	uint64 Work;
	uint Rank;
	uint End;
	uint Worker;

	bool operator<(const CentroidCompletion &Other) const
		{
		if (Work != Other.Work)
			return Work > Other.Work;
		return Rank > Other.Rank;
		}
	};
}

uint EACluster::GetBestCentroid(uint SeqIndex, float MinEA, float &BestEA)
	{
	if (m_CentroidSeqIndexes.empty()) return UINT_MAX;
	vector<uint> TopSeqIndexes;
	RankEACentroids(*this,SeqIndex,MinEA,TopSeqIndexes);
	return BestRankedCentroid(SeqIndex,MinEA,BestEA,TopSeqIndexes,nullptr);
	}

uint EACluster::BestRankedCentroid(uint SeqIndex, float MinEA, float &BestEA,
  const vector<uint> &TopSeqIndexes, const unordered_map<uint,float> *Cached)
	{
	const uint CentroidCount = SIZE(m_CentroidSeqIndexes);
	const uint TopCount = SIZE(TopSeqIndexes);
	if (TopCount == 0)
		return UINT_MAX;

	const uint Workers = min(kCentroidSearchWidth, TopCount);
	const uint ThreadCount = min(GetRequestedThreadCount(), Workers);
	const string &Label = m_InputSeqs->GetLabelStr(SeqIndex);
	BestEA = 0;
	uint BestCentroidIndex = UINT_MAX;
	uint BestRank = UINT_MAX;
	auto Consider = [&](uint Rank, float EA)
		{
		if (EA > MinEA && (EA > BestEA || (EA == BestEA && Rank < BestRank)))
			{
			BestEA = EA;
			BestRank = Rank;
			BestCentroidIndex = m_SeqIndexToCentroidIndex[TopSeqIndexes[Rank]];
			asserta(BestCentroidIndex < CentroidCount);
			}
		return (BestEA >= MinEA && (BestEA > 0.9 || BestEA - EA > 0.3)) ||
		  (BestEA < MinEA - 0.3 && Rank > 20);
		};
	if (!m_LargeScale && Cached && TopCount == Workers)
		{
		for (uint Rank = 0; Rank < TopCount; ++Rank)
			Consider(Rank,Cached->at(TopSeqIndexes[Rank]));
		return BestCentroidIndex;
		}
	auto Score = [&](uint Rank)
		{
		const uint Target = TopSeqIndexes[Rank];
		if (Cached)
			{
			const auto it = Cached->find(Target);
			if (it != Cached->end()) return it->second;
			}
		return AlignSeqPair(Label, m_InputSeqs->GetLabelStr(Target));
		};
	// Speculative scores may finish in any order. At large scale the greedy
	// stop and tie-break always consume the same serial rank prefix.
	if (m_LargeScale || Workers == 1)
		{
		for (uint Rank = 0; Rank < TopCount; ++Rank)
			if (Consider(Rank, Score(Rank)))
				break;
		return BestCentroidIndex;
		}
	vector<float> Scores(Workers);
	if (TopCount == Workers)
		{
#pragma omp parallel for num_threads(ThreadCount) schedule(static)
		for (int Rank = 0; Rank < (int) TopCount; ++Rank)
			Scores[Rank] = Score(Rank);
		for (uint Rank = 0; Rank < TopCount; ++Rank)
			Consider(Rank, Scores[Rank]);
		return BestCentroidIndex;
		}

	// Static contiguous rank ranges reproduce the set of initial trials.
	// Order their completions by a deterministic work estimate. A stop
	// prevents new trials, while every already-started trial remains eligible.
	auto TargetLength = [&](uint Rank)
		{
		return m_InputSeqs->GetSequence(TopSeqIndexes[Rank])->GetLength();
		};
	priority_queue<CentroidCompletion> Pending;
	vector<CentroidCompletion> ToScore;
	ToScore.reserve(Workers);
	vector<byte> Ready(Workers, 0);
	auto Start = [&](const CentroidCompletion &C)
		{
		Pending.push(C);
		ToScore.push_back(C);
		Ready[C.Worker] = 0;
		};
	const uint L = m_InputSeqs->GetSeqLength(SeqIndex);
	const uint Base = TopCount / Workers;
	const uint Extra = TopCount % Workers;
	uint First = 0;
	for (uint Worker = 0; Worker < Workers; ++Worker)
		{
		const uint End = First + Base + (Worker < Extra);
		const uint LY = TargetLength(First);
		// For a fixed query, matrix work scales with target length in each
		// of the two HMM sweeps. Give earlier k-mer ranges a small head start,
		// reduced in proportion to the shorter/longer length ratio.
		const uint64 Offset = uint64(Worker)*min(L, LY)/max(1u, max(L, LY));
		Start({2*uint64(LY) + Offset, First, End, Worker});
		First = End;
		}
	bool Stop = false;
	while (!Pending.empty())
		{
		const CentroidCompletion C = Pending.top();
		Pending.pop();
		if (!Ready[C.Worker])
			{
			const int Count = (int) ToScore.size();
#pragma omp parallel for num_threads(ThreadCount) if(Count > 1) schedule(static)
			for (int i = 0; i < Count; ++i)
				{
				const CentroidCompletion &Trial = ToScore[i];
				Scores[Trial.Worker] = Score(Trial.Rank);
				Ready[Trial.Worker] = 1;
				}
			ToScore.clear();
			}
		if (Consider(C.Rank, Scores[C.Worker]))
			Stop = true;
		const uint Next = C.Rank + 1;
		if (!Stop && Next < C.End)
			Start({C.Work + 2*uint64(TargetLength(Next)), Next, C.End, C.Worker});
		}
	return BestCentroidIndex;
	}

void EACluster::GetClusterMFAs(vector<MultiSequence *> &MFAs) const
	{
	const uint N = SIZE(m_ClusterMFAs);
	MFAs.clear();
	for (uint i = 0; i < N; ++i)
		{
		MultiSequence *ClusterMFA = m_ClusterMFAs[i];
		AssertSameLabels(*ClusterMFA);
		MFAs.push_back(ClusterMFA);
		}
	}

void EACluster::WriteMFAs(const string &FileNamePattern) const
	{
	const uint CentroidCount = SIZE(m_ClusterMFAs);
	for (uint CentroidIndex = 0; CentroidIndex < CentroidCount; ++CentroidIndex)
		{
		ProgressStep(CentroidIndex, CentroidCount, "Write cluster MFAs");

		const MultiSequence *MFA = m_ClusterMFAs[CentroidIndex];
		asserta(MFA != 0);

		string FileName;
		MakeReplicateFileName_N(FileNamePattern, CentroidIndex+1, FileName);

		MFA->WriteMFA(FileName);
		}
	}

void EACluster::MakeClusterMFAs()
	{
	const uint CentroidCount = SIZE(m_CentroidSeqIndexes);
	m_ClusterMFAs.clear();
	for (uint CentroidIndex = 0; CentroidIndex < CentroidCount; ++CentroidIndex)
		{
		ProgressStep(CentroidIndex, CentroidCount, "Make cluster MFAs");

		MultiSequence *ClusterMFA = new MultiSequence;
		asserta(ClusterMFA != 0);

		const vector<uint> &SeqIndexes =
		  m_CentroidIndexToSeqIndexes[CentroidIndex];
		const uint MemberCount = SIZE(SeqIndexes);
		for (uint i = 0; i < MemberCount; ++i)
			{
			uint SeqIndex = SeqIndexes[i];
			const Sequence *seq = m_InputSeqs->GetSequence(SeqIndex);
			ClusterMFA->AddSequence(seq, false);
			}
		AssertSameLabels(*ClusterMFA);
		m_ClusterMFAs.push_back(ClusterMFA);
		}
	AssertSameSeqsVec(*m_InputSeqs, m_ClusterMFAs);
	}

float EACluster::AlignSeqPair(const string &Label1, const string &Label2, ClusteringHmmScratch *Scratch)
	{
	const Sequence &X = GetGlobalInputSeqByLabel(Label1), &Y = GetGlobalInputSeqByLabel(Label2);
	const uint LX = X.GetLength(), LY = Y.GetLength();
	asserta(LX > 0 && LY > 0);
	AlnSpanStats Span;
	const volatile float EA = CalcClusteringEA(X,Y,ClusteringGuardedHmmPolicy(LX,LY),Scratch,
	  m_LargeScale ? &Span : nullptr);
	if (m_LargeScale)
		return m_DomainPolicy.RescalePairEAWithSpan(EA, LX, LY, &Span);
	// Temporary consensus labels can shadow an input. Keep the original input lengths here.
	return m_DomainPolicy.RescalePairEA(EA, GetSeqLengthByGSI(GetSeqGSI(X)), GetSeqLengthByGSI(GetSeqGSI(Y)));
	}

void EACluster::Validate() const
	{
	const uint SeqCount = m_InputSeqs->GetSeqCount();
	const uint CentroidCount = SIZE(m_CentroidSeqIndexes);
	asserta(SIZE(m_CentroidIndexToSeqIndexes) == CentroidCount);
	for (uint CentroidIndex = 0; CentroidIndex < CentroidCount; ++CentroidIndex)
		{
		uint CentroidSeqIndex = m_CentroidSeqIndexes[CentroidIndex];
		asserta(CentroidSeqIndex < SeqCount);
		const vector<uint> &MemberSeqIndexes = m_CentroidIndexToSeqIndexes[CentroidIndex];
		const uint MemberCount = SIZE(MemberSeqIndexes);
		for (uint MemberIndex = 0; MemberIndex < MemberCount; ++MemberIndex)
			{
			uint MemberSeqIndex = MemberSeqIndexes[MemberIndex];
			asserta(MemberSeqIndex < SeqCount);
			uint CentroidIndex2 = m_SeqIndexToCentroidIndex[MemberSeqIndex];
			asserta(CentroidIndex2 == CentroidIndex);
			}
		}
	}

void cmd_eacluster()
	{
	MultiSequence InputSeqs;
	LoadInput(InputSeqs);

	const float MinEA = (float) optd(minea, 0.9);
	string OutputFileNamePattern = optd(output, "cluster%.afa");

	bool Nucleo = false;
	if (opt(nt))
		Nucleo = true;
	else if (opt(amino))
		Nucleo = false;
	else
		Nucleo = InputSeqs.GuessIsNucleo();

	SetAlpha(Nucleo ? ALPHA_Nucleo : ALPHA_Amino);
	InitProbcons();

	EACluster EC;
	EC.Run(InputSeqs, MinEA);
	EC.WriteMFAs(OutputFileNamePattern);
	}

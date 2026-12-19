#include "muscle.h"
#include "uclust.h"
#include "pwpath.h"
#include "hmmrolling.h"
#include "hmmsimd.h"
#include "mega.h"
#include "hmmbatchavx2.h"

float UClust::AlignSeqPair(uint SeqIndex1, uint SeqIndex2, string &Path)
	{
	Path.clear();
	const Sequence *Seq1 = m_InputSeqs->GetSequence(SeqIndex1);
	const Sequence *Seq2 = m_InputSeqs->GetSequence(SeqIndex2);
	const string &Label1 = Seq1->m_Label;
	const string &Label2 = Seq2->m_Label;
	asserta(Seq1 != 0);
	asserta(Seq2 != 0);
	const bool guarded = ClusteringGuardedHmmPolicy(GetSeqLengthByGlobalLabel(Label1),
	  GetSeqLengthByGlobalLabel(Label2));
	return AlignPairFlat(Label1, Label2, Path, guarded);
	}

void UClust::AddSeqToIndex(uint SeqIndex)
	{
	const Sequence *Seq = m_InputSeqs->GetSequence(SeqIndex);
	const byte *ByteSeq = Seq->GetBytePtr();
	const uint L = Seq->GetLength();
	m_US.AddSeq(ByteSeq, L, SeqIndex);
	}

template<class Rank>
static void FilterCentroidRanks(UClust &U, uint L, uint Limit, vector<uint> &Ranked, Rank rank)
	{
	rank(Limit);
	if (U.m_DomainPolicy.IsActive() && !Ranked.empty())
		{
		bool HasIncomp = false;
		for (uint i = 0; i < SIZE(Ranked); ++i)
			{
			const uint LY = U.m_InputSeqs->GetSeqLength(Ranked[i]);
			if (U.m_DomainPolicy.RejectCentroidAbsorption(L, LY))
				{
				HasIncomp = true;
				break;
				}
			}
		if (HasIncomp)
			{
			rank(Limit*8);
			uint Out = 0;
			for (uint i = 0; i < SIZE(Ranked); ++i)
				{
				const uint Target = Ranked[i];
				const uint LY = U.m_InputSeqs->GetSeqLength(Target);
				if (!U.m_DomainPolicy.RejectCentroidAbsorption(L, LY))
					Ranked[Out++] = Target;
				}
			Ranked.resize(Out);
			}
		}
	if (Ranked.size() > Limit)
		Ranked.resize(Limit);
	}

static void RankCentroids(UClust &U, uint Query, uint Limit, vector<uint> &Ranked,
  const vector<uint> *Cached = nullptr)
	{
	uint L;
	const byte *Seq = U.m_InputSeqs->GetByteSeq(Query, L);
	if (L < U.m_US.m_WordLength || U.m_US.m_IndexSeqIndexes.empty())
		{ Ranked.clear(); return; }
	vector<uint> Counts, Words;
	if (!Cached)
		{
		U.m_US.EncodeWords(Seq,L,Words);
		U.m_US.CountWords(Words,Counts);
		Cached = &Counts;
		}
	FilterCentroidRanks(U,L,Limit,Ranked,[&](uint n) { U.m_US.RankFromCounts(*Cached,n,Ranked); });
	}


#if MUSCLE_HMM_SIMD
static constexpr float RetryScore = ClusteringHmmScratch::RetryScore;
static float ScoreCentroid(const Sequence &X, const Sequence &Y, ClusteringHmmScratch &Scratch,
  float MinEA, string &Path, bool deferSmallTrace = false)
	{
	return Scratch.Score(X,Y,ClusteringGuardedHmmPolicy(X.GetLength(),Y.GetLength()),
	  MinEA,&Path,nullptr,deferSmallTrace);
	}

// Each rank has a private result. Only the caller evaluates deferred pairs
// and publishes the first passing rank, after the scoring team has joined.
static bool SearchCentroidWave(UClust &U, uint Query, const vector<uint> &Ranked,
  uint Requested, vector<ClusteringHmmScratch> &Scratch, uint &Hit, string &Path)
	{
	const uint Count = SIZE(Ranked);
	if (Count < 2 || Requested < 2 || Mega::m_Loaded)
		return false;
	const Sequence &X = GetGlobalInputSeqByLabel(U.m_InputSeqs->GetLabelStr(Query));
	const uint Team = min(8u,Requested), Workers = min(Count,Team);
	vector<float> Scores(Workers);
	vector<string> Paths(Workers);
	for (uint First = 0; First < Count; First += Workers)
		{
		const int N = int(min(Count-First,Workers));
#pragma omp parallel for num_threads(Team) if(N > 1) schedule(static)
		for (int i = 0; i < N; ++i)
			{
			const string &Label = U.m_InputSeqs->GetLabelStr(Ranked[First+i]);
			const Sequence &Y = GetGlobalInputSeqByLabel(Label);
			ClusteringHmmScratch &Work = Scratch[omp_get_thread_num()];
			Scores[i] = ScoreCentroid(X,Y,Work,U.m_MinEA,Paths[i]);
			}
		for (uint w = 0; w < Team; ++w)
			Scratch[w].Trim();
		for (int i = 0; i < N; ++i)
			{
			const uint Target = Ranked[First+i];
			if (Scores[i] == RetryScore)
				Scores[i] = U.AlignSeqPair(Query,Target,Paths[i]);
			if (Scores[i] >= U.m_MinEA)
				{
				Hit = Target;
				Path.swap(Paths[i]);
				return true;
				}
			}
		}
	Hit = UINT_MAX;
	Path.clear();
	return true;
	}

static uint SearchRanked(UClust &U, uint Query, const vector<uint> &Ranked,
  uint Threads, vector<ClusteringHmmScratch> &Scratch, string &Path)
	{
	uint Hit;
	if (SearchCentroidWave(U,Query,Ranked,Threads,Scratch,Hit,Path))
		return Hit;
	const Sequence &X = GetGlobalInputSeqByLabel(U.m_InputSeqs->GetLabelStr(Query));
	for (uint Target : Ranked)
		{
		const Sequence &Y = GetGlobalInputSeqByLabel(U.m_InputSeqs->GetLabelStr(Target));
		float EA = ScoreCentroid(X,Y,Scratch[0],U.m_MinEA,Path);
		Scratch[0].Trim();
		if (EA == RetryScore) EA = U.AlignSeqPair(Query,Target,Path);
		if (EA >= U.m_MinEA) return Target;
		}
	Path.clear();
	return UINT_MAX;
	}

// Rank against a fixed index, score queries in parallel and commit in input order.
class CentroidQueryBatch
	{
	struct Trial
		{
		vector<uint> Tried, Deferred;
		vector<uint> Words, WordCounts;
		uint Hit;
		string Path;
		};

	UClust &U;
	const vector<uint> &Order;
	const uint Limit;
	vector<const Sequence *> Seqs;
	vector<Trial> Trials;
	vector<ClusteringHmmScratch> WorkerScratch;
	uint Threads = 0;
	uint Start = 0, End = 0, IndexSize = 0;
	uint USIndexSize = 0;

	void Prepare(uint First)
		{
		Start = First;
		IndexSize = SIZE(U.m_CentroidSeqIndexes);
		USIndexSize = SIZE(U.m_US.m_IndexSeqIndexes);
		uint TargetBatch = uint(Trials.size());
		if (IndexSize < Threads)
			TargetBatch = min(TargetBatch, max(8u, 2u*IndexSize));
		const uint Count = min(TargetBatch, uint(Order.size())-First);
		End = Start + Count;
#pragma omp parallel for num_threads(Threads) schedule(dynamic, 1)
		for (int j = 0; j < (int) Count; ++j)
			{
			const uint Q = Order[First+j];
			Trial &T = Trials[j];
			uint L;
			const byte *Seq = U.m_InputSeqs->GetByteSeq(Q,L);
			U.m_US.EncodeWords(Seq,L,T.Words);
			U.m_US.CountWords(T.Words,T.WordCounts);
			RankCentroids(U,Q,Limit,T.Tried,&T.WordCounts);
			T.Hit = UINT_MAX;
			T.Deferred.clear();
			T.Path.clear();
			ClusteringHmmScratch &Work = WorkerScratch[omp_get_thread_num()];
			for (uint k = 0; k < T.Tried.size(); ++k)
				{
				const uint Target = T.Tried[k];
				const float EA = ScoreCentroid(*Seqs[Q],*Seqs[Target],Work,U.m_MinEA,T.Path);
				if (EA == RetryScore)
					{
					T.Deferred.assign(T.Tried.begin()+k,T.Tried.end());
					T.Tried.resize(k);
					break;
					}
				if (EA >= U.m_MinEA)
					{
					T.Hit = Target;
					T.Tried.resize(k+1);
					break;
					}
				}
			}
		for (auto &Work : WorkerScratch) Work.Trim();
		}

	template<class Counter>
	void AppendCentroidCounts(uint First, const vector<uint> &Words, vector<vector<uint>> *Ranked)
		{
		vector<Counter> multiplicity(U.m_US.m_DictSize,0);
		for (uint w : Words) ++multiplicity[w];
#pragma omp parallel for num_threads(Threads) if(End-First > 2) schedule(static)
		for (int s = 0; s < int(End-First); ++s)
			{
			Trial &T = Trials[First+s-Start];
			uint hits = 0;
			for (uint w : T.Words) hits += multiplicity[w];
			T.WordCounts.push_back(hits);
			if (Ranked) RankCentroids(U,Order[First+s],Limit,(*Ranked)[s],&T.WordCounts);
			}
		}

	void RefreshFrom(uint First)
		{
		struct Delta
			{
			uint Query, Target;
			float EA;
			string Path;
			};
		IndexSize = SIZE(U.m_CentroidSeqIndexes);
		const uint current = SIZE(U.m_US.m_IndexSeqIndexes);
		if (USIndexSize == current) return; // A short centroid added no postings.
		const uint Count = End-First;
		vector<vector<uint>> Ranked(Count);
		vector<size_t> Starts(Count+1);
		vector<Delta> Tasks;
		// Short centroids never enter the word index. All remaining trials
		// share the same indexed prefix, independent of the centroid count.
		vector<uint> Words;
		for (; USIndexSize < current; ++USIndexSize)
			{
			uint L;
			const byte *Seq = U.m_InputSeqs->GetByteSeq(U.m_US.m_IndexSeqIndexes[USIndexSize],L);
			U.m_US.EncodeWords(Seq,L,Words);
			auto *ranks = USIndexSize+1 == current ? &Ranked : nullptr;
			if (Words.size() <= UINT16_MAX) AppendCentroidCounts<uint16_t>(First,Words,ranks);
			else AppendCentroidCounts<uint>(First,Words,ranks);
			}
		for (uint s = 0; s < Count; ++s)
			{
			const uint Q = Order[First+s];
			const Trial &T = Trials[First+s-Start];
			Starts[s] = Tasks.size();
			for (uint target : Ranked[s])
				{
				if (target == T.Hit) break;
				if (find(T.Tried.begin(),T.Tried.end(),target) == T.Tried.end())
					Tasks.push_back({Q,target,RetryScore,{}});
				}
			}
		Starts[Count] = Tasks.size();
		if (!Tasks.empty())
			{
#pragma omp parallel for num_threads(Threads) if(Tasks.size() > 1) schedule(dynamic, 1)
			for (int64_t j = 0; j < int64_t(Tasks.size()); ++j)
				{
				Delta &D = Tasks[j];
				D.EA = ScoreCentroid(*Seqs[D.Query],*Seqs[D.Target],
				  WorkerScratch[omp_get_thread_num()],U.m_MinEA,D.Path);
				}
			for (auto &Work : WorkerScratch) Work.Trim();
			}
		for (uint s = 0; s < Count; ++s)
			{
			Trial &T = Trials[First+s-Start];
			const uint PriorHit = T.Hit;
			T.Hit = UINT_MAX;
			T.Tried.clear();
			T.Deferred.clear();
			size_t next = Starts[s];
			// Tasks follow each query's new rank order. A cached miss needs
			// no result slot. A retry defers the entire current suffix.
			for (auto it = Ranked[s].begin(); it != Ranked[s].end(); ++it)
				{
				const uint target = *it;
				if (target == PriorHit)
					{
					T.Hit = target;
					T.Tried.push_back(target);
					break;
					}
				if (next < Starts[s+1] && Tasks[next].Target == target)
					{
					Delta &D = Tasks[next++];
					if (D.EA == RetryScore)
						{
						T.Deferred.assign(it,Ranked[s].end());
						break;
						}
					if (D.EA >= U.m_MinEA)
						{
						T.Hit = target;
						T.Path.swap(D.Path);
						}
					}
				T.Tried.push_back(target);
				if (T.Hit != UINT_MAX) break;
				}
			if (T.Hit == UINT_MAX) T.Path.clear();
			}
		}

public:
	CentroidQueryBatch(UClust &Owner, const vector<uint> &Queries, uint MaxRejects)
	  : U(Owner), Order(Queries), Limit(MaxRejects)
		{
		const uint Requested = GetRequestedThreadCount();
		if (Requested < 2 || Order.size() < 2*size_t(Requested) || Mega::m_Loaded)
			return;
		Threads = Requested;
		Seqs.resize(U.m_InputSeqs->GetSeqCount());
		for (uint i : Order)
			Seqs[i] = &GetGlobalInputSeqByLabel(U.m_InputSeqs->GetLabelStr(i));
		Trials.resize(size_t(Threads)*(U.m_InputSeqs->GetMaxSeqLength() > 1024 ? 4 : 2));
		WorkerScratch = vector<ClusteringHmmScratch>(Threads);
		}
	bool Available() const { return Threads != 0; }

	uint Search(uint k, string &Path)
		{
		if (k == End)
			{
			if (U.m_CentroidSeqIndexes.empty())
				{
				Start = k;
				End = k+1;
				IndexSize = 0;
				Path.clear();
				return UINT_MAX;
				}
			Prepare(k);
			}
		if (SIZE(U.m_CentroidSeqIndexes) != IndexSize)
			RefreshFrom(k);
		Trial &T = Trials[k-Start];
		if (!T.Deferred.empty())
			T.Hit = SearchRanked(U,Order[k],T.Deferred,Threads,WorkerScratch,T.Path);
		Path.swap(T.Path);
		return T.Hit;
		}
	};

#endif

uint UClust::Search(uint SeqIndex, string &Path)
	{
	vector<uint> TopSeqIndexes;
	RankCentroids(*this, SeqIndex, MAX_REJECTS, TopSeqIndexes);
	const uint TopCount = SIZE(TopSeqIndexes);
	if (TopCount == 0)
		return UINT_MAX;
	uint ThreadCount = GetRequestedThreadCount();

	uint CentroidSeqIndex = UINT_MAX;
#if MUSCLE_HMM_SIMD
	if (!Mega::m_Loaded)
		{
		vector<ClusteringHmmScratch> Scratch(min(8u,ThreadCount));
		return SearchRanked(*this,SeqIndex,TopSeqIndexes,ThreadCount,Scratch,Path);
		}
#endif
	for (int TopIndex = 0; TopIndex < (int) TopCount; ++TopIndex)
		{
		uint TopSeqIndex = TopSeqIndexes[TopIndex];
		float EA = AlignSeqPair(SeqIndex, TopSeqIndex, Path);
		if (EA >= m_MinEA)
			{
			CentroidSeqIndex = TopSeqIndex;
			break;
			}
		}
	return CentroidSeqIndex;
	}

void UClust::ClusterFragments(const vector<uint> &FragIndexes)
	{
	const float FragMinEA = 0.75f;
	const uint FragMaxRejects = 16;
	constexpr uint FragmentBlock = 64;
	const uint Threads = min(32u, min(GetRequestedThreadCount(), SIZE(FragIndexes)));
	asserta(Threads > 0 && !m_CentroidSeqIndexes.empty());
	const bool batchHmm = BatchHmmEnabled(m_DomainPolicy.m_LargeScale);
	const uint blockSize = batchHmm ? FragmentBlock : 1, parentMxcsr = CaptureMxcsr();
	// The core index is immutable throughout this pass. Each worker owns its
	// ranking buffers and writes only the query's unique-index result slot.
#pragma omp parallel num_threads(Threads) if(Threads > 1)
		{
		if (batchHmm) SyncMxcsr(parentMxcsr);
		vector<vector<uint>> ranks(blockSize);
		vector<uint> WordCounts;
#if MUSCLE_HMM_SIMD
		ClusteringHmmScratch Work;
#endif
#pragma omp for schedule(dynamic, 1)
		for (int64_t k = 0; k < int64_t(FragIndexes.size()); k += blockSize)
			{
			const uint n = min(blockSize, SIZE(FragIndexes)-uint(k));
			for (uint p = 0; p < n; ++p)
				{
				const Sequence &x = *m_InputSeqs->GetSequence(FragIndexes[k+p]);
				m_US.SearchSeq(x.GetBytePtr(), x.GetLength(), ranks[p], WordCounts, FragMaxRejects);
				}
			float firstEA[FragmentBlock] = {};
#if MUSCLE_HMM_SIMD && defined(__AVX2__)
			if (batchHmm)
				{
				BatchHmmTask tasks[FragmentBlock];
				uint count = 0;
				for (uint p = 0; p < n; ++p)
					if (!ranks[p].empty())
						tasks[count++] = {m_InputSeqs->GetSequence(FragIndexes[k+p]),
						  m_InputSeqs->GetSequence(ranks[p][0]), p};
				ScoreBatchHmmTasks<false>(tasks, count, 1,
				  [&](size_t p, float ea, uint, uint, const AlnSpanStats &) { firstEA[p] = ea; });
				}
#endif
			for (uint p = 0; p < n; ++p)
				{
				const uint q = FragIndexes[k+p];
#if MUSCLE_HMM_SIMD
				const Sequence &x = *m_InputSeqs->GetSequence(q);
#endif
				string &Path = m_SeqIndexToPath[q];
				const uint first = batchHmm && firstEA[p] < FragMinEA ? 1 : 0;
				for (uint r = first; r < ranks[p].size(); ++r)
					{
					const uint target = ranks[p][r];
					float EA;
#if MUSCLE_HMM_SIMD
					const Sequence &y = *m_InputSeqs->GetSequence(target);
					EA = ScoreCentroid(x, y, Work, FragMinEA, Path, batchHmm && r > 0);
					if (EA == RetryScore)
#endif
						EA = AlignSeqPair(q, target, Path);
					if (EA >= FragMinEA)
						{
						m_SeqIndexToCentroidSeqIndex[q] = target;
						break;
						}
					}
#if MUSCLE_HMM_SIMD
				Work.Trim();
#endif
				}
			}
		}

	MultiSequence Orphans;
	vector<uint> OrphanIndexes;
	for (uint q : FragIndexes)
		if (m_SeqIndexToCentroidSeqIndex[q] == UINT_MAX)
			{
			OrphanIndexes.push_back(q);
			Orphans.AddSequence(m_InputSeqs->GetSequence(q), false);
			}
	const uint OrphanCount = Orphans.GetSeqCount();
	ProgressLog("Grafted %u of %u fragments to %u core centroids, %u orphans\n",
	  SIZE(FragIndexes)-OrphanCount, SIZE(FragIndexes), SIZE(m_CentroidSeqIndexes), OrphanCount);
	if (OrphanCount == 0) return;
	// Every orphan is shorter than FragmentFloor (<= 0.60x median), so the
	// core-calibrated multi-domain policy does not apply within this subset.
	UClust OrphanClusters;
	if (m_MillionScale && OrphanCount >= 8192)
		{
		vector<uint> OrphanOrder;
		Orphans.GetLengthOrder(OrphanOrder);
		OrphanClusters.m_MillionScale = true;
		OrphanClusters.RunStrided(Orphans, m_MinEA, OrphanOrder);
		}
	else
		OrphanClusters.Run(Orphans, m_MinEA);
	for (uint c : OrphanClusters.m_CentroidSeqIndexes)
		{
		const uint q = OrphanIndexes[c];
		m_CentroidSeqIndexes.push_back(q);
		AddSeqToIndex(q);
		}
	for (uint i = 0; i < OrphanCount; ++i)
		{
		const uint q = OrphanIndexes[i];
		m_SeqIndexToCentroidSeqIndex[q] = OrphanIndexes[OrphanClusters.m_SeqIndexToCentroidSeqIndex[i]];
		m_SeqIndexToPath[q].swap(OrphanClusters.m_SeqIndexToPath[i]);
		}
	}

void UClust::Run(MultiSequence &InputSeqs, float MinEA, const vector<uint> *QueryOrder)
	{
	m_InputSeqs = &InputSeqs;
	m_MinEA = MinEA;
	m_CentroidSeqIndexes.clear();
	m_US.m_IndexSeqIndexes.clear();
	m_US.Init();

	const uint InputSeqCount = m_InputSeqs->GetSeqCount();
	AssertSameLabels(InputSeqs);

	uint CentroidCount = 0;
	uint MemberCount = 0;

	m_SeqIndexToCentroidSeqIndex.clear();
	m_SeqIndexToPath.clear();

	m_SeqIndexToCentroidSeqIndex.resize(InputSeqCount, UINT_MAX);
	m_SeqIndexToPath.resize(InputSeqCount);

#if DEBUG
	vector<bool> Done(InputSeqCount, false);
#endif
	vector<uint> LengthOrder;
	if (!QueryOrder) InputSeqs.GetLengthOrder(LengthOrder);
	const vector<uint> &Order = QueryOrder ? *QueryOrder : LengthOrder;
	const uint QueryCount = SIZE(Order);
#if MUSCLE_HMM_SIMD
	CentroidQueryBatch Batch(*this, Order, MAX_REJECTS);
#endif
	uint LastLength = UINT_MAX;
	const float MinEE = (1 - m_MinEA);
	for (uint k = 0; k < QueryCount; ++k)
		{
		uint SeqIndex = Order[k];
		asserta(SeqIndex < InputSeqCount);
#if DEBUG
		asserta(Done[SeqIndex] == false);
		Done[SeqIndex] = true;
#endif
		const uint L = (uint) InputSeqs.GetSeqLength(SeqIndex);
		asserta(L <= LastLength);
		LastLength = L;

		ProgressStep(k, QueryCount,
		  "UCLUST %u seqs EE<%.2f, %u centroids, %u members",
		  QueryCount, MinEE, CentroidCount, MemberCount);

		string &Path = m_SeqIndexToPath[SeqIndex];
		uint RepSeqIndex;
#if MUSCLE_HMM_SIMD
		if (Batch.Available())
			RepSeqIndex = Batch.Search(k, Path);
		else
#endif
			RepSeqIndex = Search(SeqIndex, Path);
		if (RepSeqIndex == UINT_MAX)
			{
			m_CentroidSeqIndexes.push_back(SeqIndex);
			AddSeqToIndex(SeqIndex);
			++CentroidCount;
			RepSeqIndex = SeqIndex;
			Path.clear();
			}
		else
			++MemberCount;
		  
		m_SeqIndexToCentroidSeqIndex[SeqIndex] = RepSeqIndex;
		}
	}

void ComposePWPaths(const string &PathAB, const string &PathBC, uint LA, uint LC, string &PathAC)
	{
	string Out;
	Out.reserve(max(PathAB.size(), PathBC.size()));
	size_t i = 0, j = 0;
	while (i < PathAB.size() || j < PathBC.size())
		{
		// Fresh inserts precede target inserts at the same backbone boundary.
		if (i < PathAB.size() && PathAB[i] == 'X')
			{ Out += 'X'; ++i; }
		else if (j < PathBC.size() && PathBC[j] == 'Y')
			{ Out += 'Y'; ++j; }
		else
			{
			asserta(i < PathAB.size() && j < PathBC.size());
			const char ab = PathAB[i++], bc = PathBC[j++];
			asserta((ab == 'B' || ab == 'Y') && (bc == 'B' || bc == 'X'));
			if (ab == 'B') Out += bc;
			else if (bc == 'B') Out += 'Y';
			}
		}
	asserta(i == PathAB.size() && j == PathBC.size());
	asserta(Out.size() - std::count(Out.begin(), Out.end(), 'Y') == LA);
	asserta(Out.size() - std::count(Out.begin(), Out.end(), 'X') == LC);
	PathAC.swap(Out);
	}

static uint LengthBand(uint L, const DomainLengthPolicy &Policy)
	{
	if (!Policy.IsActive()) return 0;
	const uint med = Policy.MedLen();
	if (!ExceedsRatioStrict(L, med, 27, 20)) return 0;
	if (!ExceedsRatioStrict(L, med, 5, 2)) return 1;
	if (!ExceedsRatioStrict(L, med, 9, 2)) return 2;
	return 3;
	}

static bool IsProtectedBandSeq(uint Band, uint BandRank)
	{
	if (Band == 0) return BandRank < 768 || BandRank % 128 == 0;
	if (Band == 1) return BandRank < 512 || BandRank % 128 == 0;
	return BandRank < 128;
	}

void UClust::ClusterShard(const vector<uint> &Queries, const vector<uint> &BandRank, uint MinBand,
  uint First, uint Stride, float RoundMinEA, uint ScoreThreads, uint ParentMxcsr)
	{
	USorter Bands[4];
	for (auto &B : Bands) B.Init();
	vector<uint> Cand, Ranked(MAX_REJECTS), WordCounts;
	vector<float> Scores(MAX_REJECTS);
	vector<string> Paths(MAX_REJECTS);
	for (size_t k = First; k < Queries.size(); k += Stride)
		{
		const uint q = Queries[k];
		const Sequence &X = *m_InputSeqs->GetSequence(q);
		const uint L = X.GetLength();
		const uint b = LengthBand(L, m_DomainPolicy);
		if (b < MinBand)
			{
			m_SeqIndexToCentroidSeqIndex[q] = q;
			m_SeqIndexToPath[q].clear();
			continue;
			}
		const float MinEA = IsProtectedBandSeq(b, BandRank[q]) ? m_MinEA : RoundMinEA;
		const bool Relaxed = MinEA < m_MinEA;
		const uint Probe = Relaxed || m_DomainPolicy.IsActive() ? MAX_REJECTS*6 : MAX_REJECTS;
		uint Count = 0;
		auto collect = [&](uint band, uint probe)
			{
			if (Count == MAX_REJECTS || Bands[band].m_IndexSeqIndexes.empty()) return;
			Bands[band].SearchSeq(X.GetBytePtr(), L, Cand, WordCounts, probe);
			for (uint t : Cand)
				{
				const uint LT = m_InputSeqs->GetSeqLength(t);
				if (MinBand == 0 && (m_DomainPolicy.RejectCentroidAbsorption(L, LT) ||
				  (Relaxed && m_DomainPolicy.IsCrossDomainPair(L, LT))))
					continue;
				Ranked[Count++] = t;
				if (Count == MAX_REJECTS) break;
				}
			};
		collect(b, Probe);
		if (MinBand == 0 && m_DomainPolicy.IsActive() && b + 1 < 4)
			collect(b + 1, MAX_REJECTS*4);

		auto score = [&](uint t, string &path, bool deferSmallTrace = false)
			{
#if MUSCLE_HMM_SIMD
			if (!Mega::m_Loaded)
				{
				auto &work = ThreadWorkspace<ClusteringHmmScratch>();
				const float ea = ScoreCentroid(X, *m_InputSeqs->GetSequence(t), work, MinEA, path, deferSmallTrace);
				work.Trim();
				if (ea != RetryScore) return ea;
				}
#endif
			return AlignSeqPair(q, t, path);
			};
		string &Path = m_SeqIndexToPath[q];
		uint Hit = q;
#if MUSCLE_HMM_SIMD && defined(__AVX2__)
		if (BatchHmmEnabled(m_MillionScale) && Count >= 4)
			{
			// Reuse the first candidate's posterior for traceback only if it passes.
			if (score(Ranked[0], Path, true) >= MinEA)
				Hit = Ranked[0];
			else
				{
				BatchHmmTask tasks[MAX_REJECTS];
				for (uint r = 1; r < Count; ++r)
					tasks[r-1] = {&X, m_InputSeqs->GetSequence(Ranked[r]), r};
				ScoreBatchHmmTasks<false>(tasks, Count-1, ScoreThreads,
				  [&](size_t r, float ea, uint, uint, const AlnSpanStats &) { Scores[r] = ea; });
				for (uint r = 1; r < Count; ++r)
					if (Scores[r] >= MinEA && score(Ranked[r], Path) >= MinEA)
						{ Hit = Ranked[r]; break; }
				}
			}
		else
#endif
		if (ScoreThreads > 1 && Count > 1)
			{
			const uint Team = min(ScoreThreads, Count);
#pragma omp parallel num_threads(Team)
				{
				SyncMxcsr(ParentMxcsr);
#pragma omp for schedule(static)
				for (int r = 0; r < int(Count); ++r)
					Scores[r] = score(Ranked[r], Paths[r]);
				}
			for (uint r = 0; r < Count; ++r)
				if (Scores[r] >= MinEA)
					{ Hit = Ranked[r]; Path.swap(Paths[r]); break; }
			}
		else
			{
			for (uint r = 0; r < Count; ++r)
				if (score(Ranked[r], Path) >= MinEA)
					{ Hit = Ranked[r]; break; }
			}
		m_SeqIndexToCentroidSeqIndex[q] = Hit;
		if (Hit == q)
			{
			Path.clear();
			Bands[b].AddSeq(X.GetBytePtr(), L, q);
			}
		}
	}

void UClust::RunStrided(MultiSequence &InputSeqs, float MinEA, const vector<uint> &Order)
	{
	const uint ShardTarget = 20480u;
	const uint CoreCount = SIZE(Order), InputCount = InputSeqs.GetSeqCount();
	const uint Threads = GetRequestedThreadCount(), ParentMxcsr = CaptureMxcsr();
	m_InputSeqs = &InputSeqs;
	m_MinEA = MinEA;
	m_SeqIndexToCentroidSeqIndex.assign(InputCount, UINT_MAX);
	m_SeqIndexToPath.assign(InputCount, string());
	vector<uint> CoreRank(InputCount, UINT_MAX), BandRank(InputCount, UINT_MAX);
	uint BandCounts[4] = {};
	for (uint k = 0; k < CoreCount; ++k)
		{
		const uint q = Order[k];
		asserta(q < InputCount && CoreRank[q] == UINT_MAX);
		CoreRank[q] = k;
		const uint b = LengthBand(InputSeqs.GetSeqLength(q), m_DomainPolicy);
		BandRank[q] = BandCounts[b]++;
		}
	m_CentroidSeqIndexes = Order;
	auto pass = [&](uint Shards, float Threshold, uint MinBand)
		{
		auto &Roots = m_CentroidSeqIndexes;
		if (Shards == 1)
			ClusterShard(Roots, BandRank, MinBand, 0, 1, Threshold, Threads, ParentMxcsr);
		else
			{
			const uint Team = min(Threads, Shards);
#pragma omp parallel num_threads(Team)
				{
				SyncMxcsr(ParentMxcsr);
#pragma omp for schedule(dynamic, 1)
				for (int s = 0; s < int(Shards); ++s)
					ClusterShard(Roots, BandRank, MinBand, uint(s), Shards, Threshold, 1, ParentMxcsr);
				}
			}
		const uint N = SIZE(Roots);
		Roots.erase(std::remove_if(Roots.begin(), Roots.end(),
		  [&](uint q) { return m_SeqIndexToCentroidSeqIndex[q] != q; }), Roots.end());
		ProgressLog("UCLUST %u core candidates, %u shards, min EA %.2f, %u centroids\n",
		  N, Shards, Threshold, SIZE(Roots));
		};
	auto shards = [&](uint n) { return 1 + (n-1)/ShardTarget; };
	auto needsMore = [&]() -> bool
		{
		if (MinEA != DEFAULT_MIN_EA_SUPER5_PASS1) return false;
		uint64 coreRes = 0;
		uint coreRoots = 0;
		for (uint q : m_CentroidSeqIndexes)
			{
			const uint L = InputSeqs.GetSeqLength(q);
			if (LengthBand(L, m_DomainPolicy) <= 1)
				{
				++coreRoots;
				coreRes += L;
				}
			}
		return coreRoots > 36000u || (coreRoots > 16000u && coreRes > 5500000ULL);
		};
	auto polyRootsCount = [&]() -> uint
		{
		uint cnt = 0;
		for (uint q : m_CentroidSeqIndexes)
			if (LengthBand(InputSeqs.GetSeqLength(q), m_DomainPolicy) >= 2)
				++cnt;
		return cnt;
		};

	float ShardMinEA = MinEA;
	if (MinEA == DEFAULT_MIN_EA_SUPER5_PASS1 && CoreCount >= 400000)
		ShardMinEA = min(MinEA, 0.96f);
	if (CoreCount > 0)
		{
		const uint initialShards = shards(CoreCount);
		pass(initialShards, ShardMinEA, 0);
		if (initialShards > 1 && m_CentroidSeqIndexes.size() <= 36000)
			pass(1, ShardMinEA, 0);
		}
	for (float Threshold : {0.91f, 0.87f, 0.81f, 0.75f})
		{
		if (!needsMore()) break;
		if (m_CentroidSeqIndexes.size() > 36000)
			pass(shards(SIZE(m_CentroidSeqIndexes)), Threshold, 0);
		if (needsMore() && m_CentroidSeqIndexes.size() <= 36000)
			pass(1, Threshold, 0);
		}
	for (float Threshold : {0.55f, 0.38f})
		{
		if (MinEA != DEFAULT_MIN_EA_SUPER5_PASS1) break;
		const uint poly = polyRootsCount();
		if (poly <= 2048) break;
		pass(shards(poly), Threshold, 2);
		}

	// Earlier parents have already been flattened. Compose in place so a
	// million members never require a second array of traceback strings.
	auto &Parent = m_SeqIndexToCentroidSeqIndex;
	for (uint q : Order)
		{
		const uint p = Parent[q];
		if (q == p) continue;
		asserta(CoreRank[p] < CoreRank[q]);
		const uint root = Parent[p];
		if (p == root) continue;
		ComposePWPaths(m_SeqIndexToPath[q], m_SeqIndexToPath[p], InputSeqs.GetSeqLength(q),
		  InputSeqs.GetSeqLength(root), m_SeqIndexToPath[q]);
		Parent[q] = root;
		}

	// The core index is for fragment lookup. Keep long representatives in
	// the guide tree: a good match to a short domain cannot place their flanks.
	m_US.m_IndexSeqIndexes.clear();
	m_US.Init();
	uint indexedCore = 0;
	for (uint root : m_CentroidSeqIndexes)
		if (LengthBand(InputSeqs.GetSeqLength(root), m_DomainPolicy) <= 1)
			{
			AddSeqToIndex(root);
			++indexedCore;
			}
	if (indexedCore < 256)
		{
		m_US.m_IndexSeqIndexes.clear();
		m_US.Init();
		for (uint root : m_CentroidSeqIndexes) AddSeqToIndex(root);
		}
	}

// Strided passes compose paths through intermediate parents. Once the root
// set is fixed, compare the member directly with its root and, for weak
// matches, with alternative roots from the complete index.
void UClust::RefineMemberPaths()
	{
	const uint N = m_InputSeqs->GetSeqCount();
	if (m_CentroidSeqIndexes.size() == N) return;

	// Longer words keep the posting lists selective across all shards.
	USorter Index;
	Index.m_WordLength = 5;
	Index.m_DictSize = myipow(g_AlphaSize, Index.m_WordLength);
	Index.m_Rows.resize(Index.m_DictSize);
	vector<uint> Length(N);
	for (uint i = 0; i < N; ++i)
		Length[i] = m_InputSeqs->GetSeqLength(i);
	for (uint c : m_CentroidSeqIndexes)
		Index.AddSeq(m_InputSeqs->GetSequence(c)->GetBytePtr(), Length[c], c);

	const uint Threads = GetRequestedThreadCount(), ParentMxcsr = CaptureMxcsr();
#pragma omp parallel num_threads(Threads)
		{
		SyncMxcsr(ParentMxcsr);
		USorter::NormalizedSearchScratch Scratch(Index);
		string Direct, Trial;
#pragma omp for schedule(dynamic, 16)
		for (int64_t i = 0; i < int64_t(N); ++i)
			{
			const uint q = uint(i), L = Length[q];
			uint &Parent = m_SeqIndexToCentroidSeqIndex[q];
			// Only representatives have a root until the forest is expanded.
			if (Parent == UINT_MAX || Parent == q || !FitsMemberDP(L, Length[Parent])) continue;
			string &Path = m_SeqIndexToPath[q];
			auto score = [&](uint c, string &p)
				{
				// EA is normalized by the shorter row. Express the expected
				// matches per query residue and discount excess target flanks.
				const float EA = AlignSeqPair(q, c, p);
				return MemberScore(EA, L, Length[c]);
				};

			float Best = score(Parent, Direct);
			// At fixed row lengths, a longer path introduces more insertions.
			if (Direct.size() <= Path.size()) Path.swap(Direct);
			if (!SearchMemberRoots(Best)) continue;
			// Require an improvement over the original root, then rank
			// competing candidates by the same score with stable ties.
			Best = RequiredMemberScore(Best);
			const auto &Targets = Index.SearchSeqTopKNormalizedExcludeSelf(
			  m_InputSeqs->GetSequence(q)->GetBytePtr(), q, Length, MemberCandidateCount(), Scratch);
			for (uint c : Targets)
				{
				if (c == Parent || !FitsMemberDP(L, Length[c])) continue;
				const float Value = score(c, Trial);
				if (Value > Best && Value >= 0.60f)
					{
					Best = Value;
					Parent = c;
					Path.swap(Trial);
					}
				}
			}
		}
	}

// K-mer support is counted once per sequence, including truncated rows.
// Index words with bounded posting lists, then keep only the
// strongest few overlaps per row. All rankings have a total integer order.
vector<vector<OverlapHit>> GetOverlapNeighbors(const vector<vector<byte>> &Letters,
  uint K, uint Limit, uint MinPer16, uint MaxHits)
	{
	const uint N = SIZE(Letters);
	uint Dict = 1;
	for (uint i = 0; i < K; ++i) Dict *= 20;
	vector<vector<uint>> Words(N);
	const uint Threads = GetRequestedThreadCount();
#pragma omp parallel for num_threads(Threads) schedule(static)
	for (int64_t i = 0; i < N; ++i)
		{
		auto &w = Words[i];
		w.reserve(Letters[i].size());
		uint code = 0, run = 0;
		for (byte a : Letters[i])
			{
			if (a == 20) { run = code = 0; continue; }
			code = (code*20 + a)%Dict;
			if (++run >= K) w.push_back(code);
			}
		std::sort(w.begin(), w.end());
		w.erase(std::unique(w.begin(), w.end()), w.end());
		}

	vector<size_t> Start(Dict+1);
	for (const auto &row : Words)
		for (uint w : row) ++Start[w];
	size_t total = 0;
	for (size_t &end : Start)
		{
		total += end;
		end = total;
		}
	// Fill backwards so each end becomes the start of the list.
	vector<uint> Hits(total);
	for (uint i = 0; i < N; ++i)
		for (uint w : Words[i])
			Hits[--Start[w]] = i;

	vector<vector<OverlapHit>> Rows(N);
#pragma omp parallel num_threads(Threads)
		{
		vector<uint> Count(N), Touched;
		vector<OverlapHit> Ranked;
#pragma omp for schedule(dynamic, 32)
		for (int64_t i = 0; i < N; ++i)
			{
			Touched.clear();
			for (uint w : Words[i])
				{
				if (Start[w+1]-Start[w] > MaxHits) continue;
				for (size_t k = Start[w]; k < Start[w+1]; ++k)
					if (!Count[Hits[k]]++) Touched.push_back(Hits[k]);
				}
			Ranked.clear();
			for (uint j : Touched)
				{
				const uint n = Count[j];
				Count[j] = 0;
				if (i == j || n < 3 || !UClust::FitsMemberDP(SIZE(Letters[i]), SIZE(Letters[j]))) continue;
				// Require support on the shorter row, then rank by Dice
				// similarity so longer overlaps win at equal coverage.
				const uint a = SIZE(Words[i]), b = SIZE(Words[j]);
				if (uint64(n)*16 < uint64(min(a,b))*MinPer16) continue;
				const uint score = uint((uint64(n)<<24)/(a+b));
				Ranked.push_back({UINT_MAX-score, j});
				}
			const uint keep = min(Limit, SIZE(Ranked));
			std::partial_sort(Ranked.begin(), Ranked.begin()+keep, Ranked.end());
			Rows[i].assign(Ranked.begin(), Ranked.begin()+keep);
			}
		}

	return Rows;
	}

static vector<vector<uint>> OverlapForest(const vector<vector<byte>> &Letters)
	{
	const uint N = SIZE(Letters);
	const auto Rows = GetOverlapNeighbors(Letters, 6, 4, 1, 512);
	using Edge = pair<uint, pair<uint, uint>>;
	// Kruskal in descending similarity order. Bound the number of rows
	// sharing a single coordinate system to limit transitive gap drift.
	vector<Edge> Edges;
	Edges.reserve(4*size_t(N));
	for (uint i = 0; i < N; ++i)
		for (const auto &hit : Rows[i]) Edges.push_back({hit.first, {i, hit.second}});
	std::sort(Edges.begin(), Edges.end());
	vector<vector<uint>> Adj(N);
	vector<uint> Parent(N), Size(N, 1);
	for (uint i = 0; i < N; ++i) Parent[i] = i;
	auto root = [&](uint i)
		{
		while (Parent[i] != i) i = Parent[i] = Parent[Parent[i]];
		return i;
		};
	for (const auto &e : Edges)
		{
		const uint i = e.second.first, j = e.second.second;
		uint a = root(i), b = root(j);
		if (a == b || Size[a]+Size[b] > 128) continue;
		if (Size[a] < Size[b]) std::swap(a,b);
		Parent[b] = a;
		Size[a] += Size[b];
		Adj[i].push_back(j);
		Adj[j].push_back(i);
		}
	return Adj;
	}

// Free terminal gaps distinguish truncation from an internal deletion.
// Use the guide's BLOSUM62 scores in hundredths of a bit, including its
// affine indel costs. The traceback requires one byte per cell.
static string AlignOverlap(const vector<byte> &X, const vector<byte> &Y, const int Score[][21])
	{
	const uint m = SIZE(X), n = SIZE(Y);
	const size_t stride = size_t(n)+1;
	constexpr int Open = 550, Extend = 50;
	vector<int> H(stride), V(stride, -Open);
	vector<byte> Trace((size_t(m)+1)*stride);
	int best = 0;
	uint u = 0, v = 0;
	for (uint i = 1; i <= m; ++i)
		{
		const int *row = Score[X[i-1]];
		int diag = 0, gap = -Open;
		for (uint j = 1; j <= n; ++j)
			{
			const int left = H[j-1]-Open, up = H[j]-Open;
			gap = max(gap-Extend, left);
			V[j] = max(V[j]-Extend, up);
			const int match = diag + row[Y[j-1]];
			diag = H[j];
			const int h = H[j] = max(match, max(V[j], gap));
			Trace[i*stride+j] = byte((h == match ? 0 : h == V[j] ? 1 : 2) |
			  (V[j] > up ? 4 : 0) | (gap > left ? 8 : 0));
			if ((i == m || j == n) && h > best) { best = h; u = i; v = j; }
			}
		}
	string path(m-u, 'X');
	path.append(n-v, 'Y');
	uint same = 0, paired = 0, state = 0;
	while (u && v)
		{
		const byte t = Trace[u*stride+v];
		if (!state) state = t & 3;
		if (state == 1) { path += 'X'; --u; state = (t & 4) ? 1 : 0; }
		else if (state == 2) { path += 'Y'; --v; state = (t & 8) ? 2 : 0; }
		else
			{
			path += 'B';
			++paired;
			--u;
			--v;
			if (X[u] == Y[v] && X[u] < 20) ++same;
			}
		}
	if (2*paired < min(m,n) || 2*same < paired) return {};
	path.append(u, 'X');
	path.append(v, 'Y');
	std::reverse(path.begin(), path.end());
	return path;
	}

// A truncated intermediate has no coordinates for its missing flanks.
// Extend from the nearest shared column on either side, instead of
// turning a reappearing flank into an independent insertion.
static void ComposeOverlap(const string &Child, const string &Parent, string &Out)
	{
	size_t i = 0, j = 0;
	Out.clear();
	Out.reserve(max(Child.size(), Parent.size()));
	while (i < Child.size() || j < Parent.size())
		{
		const size_t x = i, y = j;
		while (i < Child.size() && Child[i] == 'X') ++i;
		while (j < Parent.size() && Parent[j] == 'Y') ++j;
		const size_t nx = i-x, ny = j-y;
		const size_t both = min(nx, ny);
		if (x || y) Out.append(both, 'B');
		Out.append(nx-both, 'X');
		Out.append(ny-both, 'Y');
		if (!x && !y) Out.append(both, 'B');
		if (i == Child.size()) { asserta(j == Parent.size()); break; }
		asserta(j < Parent.size());
		if (Child[i] == 'B') Out += Parent[j];
		else if (Parent[j] == 'B') Out += 'Y';
		++i;
		++j;
		}
	}

static void BuildOverlapPaths(const MultiSequence &Input, const vector<uint> &Order,
  const vector<uint> &Fragments, vector<uint> &Parent, vector<uint> &Visit, vector<string> &Paths)
	{
	const uint N = Input.GetSeqCount(), Threads = GetRequestedThreadCount();
	vector<vector<byte>> Letters(N);
	for (uint i = 0; i < N; ++i)
		{
		const Sequence &s = *Input.GetSequence(i);
		auto &v = Letters[i];
		v.reserve(s.GetLength());
		for (char c : s.m_CharVec) v.push_back(byte(min(20u, uint(CharToLetter(c)))));
		}
	const auto Adj = OverlapForest(Letters);
	// Start with the longest core row in each component. Visit parents
	// before children, then process fragment-only components in input order.
	Parent.assign(N, UINT_MAX);
	Visit.reserve(N);
	auto visit = [&](uint a)
		{
		if (Parent[a] != UINT_MAX) return;
		Parent[a] = a;
		size_t k = Visit.size();
		Visit.push_back(a);
		while (k < Visit.size())
			{
			const uint p = Visit[k++];
			for (uint q : Adj[p])
				if (Parent[q] == UINT_MAX)
					{
					Parent[q] = p;
					Visit.push_back(q);
					}
			}
		};
	for (uint i : Order) visit(i);
	for (uint i : Fragments) visit(i);
	extern float Blosum62_sij[20][20];
	int Score[21][21];
	for (uint a = 0; a <= 20; ++a)
		for (uint b = 0; b <= 20; ++b)
			Score[a][b] = a == 20 || b == 20 ? -100 : int(std::lround(100*Blosum62_sij[a][b]));
	Paths.resize(N);
#pragma omp parallel for num_threads(Threads) schedule(dynamic, 16)
	for (int64_t i = 0; i < N; ++i)
		{
		const uint p = Parent[i];
		if (p == uint(i)) continue;
		Paths[i] = AlignOverlap(Letters[i], Letters[p], Score);
		if (Paths[i].empty()) Parent[i] = uint(i);
		}
	}

void UClust::RunOverlaps(MultiSequence &Input, float MinEA, vector<uint> &Order, vector<uint> &Fragments)
	{
	vector<uint> Parent, Visit;
	vector<string> Paths;
	BuildOverlapPaths(Input, Order, Fragments, Parent, Visit, Paths);
	auto child = [&](uint i) { return Parent[i] != i; };
	Order.erase(std::remove_if(Order.begin(), Order.end(), child), Order.end());
	Fragments.erase(std::remove_if(Fragments.begin(), Fragments.end(), child), Fragments.end());
	ProgressLog("Overlap forest: %u rows, %u core and %u fragment representatives\n",
	  Input.GetSeqCount(), SIZE(Order), SIZE(Fragments));
	RunStrided(Input, MinEA, Order);
	if (!Fragments.empty()) ClusterFragments(Fragments);
	RefineMemberPaths();
	for (uint i : Visit)
		{
		const uint p = Parent[i];
		if (p == i) continue;
		const uint root = m_SeqIndexToCentroidSeqIndex[p];
		m_SeqIndexToCentroidSeqIndex[i] = root;
		if (p == root) m_SeqIndexToPath[i].swap(Paths[i]);
		else ComposeOverlap(Paths[i], m_SeqIndexToPath[p], m_SeqIndexToPath[i]);
		}
	}

void UClust::GetCentroidSeqs(MultiSequence &CentroidSeqs) const
	{
	const uint CentroidCount = SIZE(m_CentroidSeqIndexes);
	for (uint i = 0; i < CentroidCount; ++i)
		{
		uint SeqIndex = m_CentroidSeqIndexes[i];
		const Sequence *Seq = m_InputSeqs->GetSequence(SeqIndex);
		CentroidSeqs.AddSequence(Seq, false);
		}
	AssertSameLabels(CentroidSeqs);
	}

void UClust::GetGSIs(
  vector<uint> &CentroidGSIs,
  vector<uint> &MemberGSIs,
  vector<uint> &MemberCentroidGSIs,
  vector<string> &GSIToMemberCentroidPath) const
	{
	CentroidGSIs.clear();
	MemberGSIs.clear();
	MemberCentroidGSIs.clear();
	GSIToMemberCentroidPath.clear();

	const uint InputSeqCount = m_InputSeqs->GetSeqCount();
	const uint GSICount = GetGSICount();

	GSIToMemberCentroidPath.resize(GSICount);

	const uint ClusterCount = SIZE(m_CentroidSeqIndexes);
	for (uint ClusterIndex = 0; ClusterIndex < ClusterCount; ++ClusterIndex)
		{
		uint CentroidSeqIndex = m_CentroidSeqIndexes[ClusterIndex];
		const Sequence *Seq = m_InputSeqs->GetSequence(CentroidSeqIndex);
		uint CentroidGSI = GetSeqGSI(*Seq);
		CentroidGSIs.push_back(CentroidGSI);
		}

	asserta(SIZE(m_SeqIndexToCentroidSeqIndex) == InputSeqCount);
	for (uint MemberSeqIndex = 0; MemberSeqIndex < InputSeqCount; ++MemberSeqIndex)
		{
		uint CentroidSeqIndex = m_SeqIndexToCentroidSeqIndex[MemberSeqIndex];
		if (CentroidSeqIndex == MemberSeqIndex)
			continue;

		const string &Path = m_SeqIndexToPath[MemberSeqIndex];
		const Sequence *MemberSeq = m_InputSeqs->GetSequence(MemberSeqIndex);
		const Sequence *CentroidSeq = m_InputSeqs->GetSequence(CentroidSeqIndex);

		uint MemberGSI = GetSeqGSI(*MemberSeq);
		uint MemberCentroidGSI = GetSeqGSI(*CentroidSeq);

		MemberGSIs.push_back(MemberGSI);
		MemberCentroidGSIs.push_back(MemberCentroidGSI);

		asserta(!Path.empty());
		GSIToMemberCentroidPath[MemberGSI] = Path;
		}
	}

void cmd_uclust()
	{
	const string &InputFileName = opt(uclust);
	const string &OutputFileName = opt(output);
	const float MinEA = (float) optd(minea, 0.9);

	MultiSequence InputSeqs;
	LoadInput(InputSeqs);

	bool IsNucleo = InputSeqs.GuessIsNucleo();
	if (IsNucleo)
		SetAlpha(ALPHA_Nucleo);
	else
		SetAlpha(ALPHA_Amino);

	UClust U;
	U.Run(InputSeqs, MinEA);

	MultiSequence *CentroidSeqs = new MultiSequence;
	U.GetCentroidSeqs(*CentroidSeqs);
	CentroidSeqs->WriteMFA(OutputFileName);
	}

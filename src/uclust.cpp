#include "muscle.h"
#include "uclust.h"
#include "pwpath.h"
#include "hmmrolling.h"
#include "hmmsimd.h"
#include "mega.h"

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
  float MinEA, string &Path)
	{
	return Scratch.Score(X,Y,ClusteringGuardedHmmPolicy(X.GetLength(),Y.GetLength()),MinEA,&Path);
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
	const uint Threads = min(32u, min(GetRequestedThreadCount(), SIZE(FragIndexes)));
	asserta(Threads > 0 && !m_CentroidSeqIndexes.empty());
	// The core index is immutable throughout this pass. Each worker owns its
	// ranking buffers and writes only the query's unique-index result slot.
#pragma omp parallel num_threads(Threads) if(Threads > 1)
		{
		vector<uint> Ranked, WordCounts;
#if MUSCLE_HMM_SIMD
		ClusteringHmmScratch Work;
#endif
#pragma omp for schedule(dynamic, 8)
		for (int k = 0; k < int(FragIndexes.size()); ++k)
			{
			const uint q = FragIndexes[k];
			const Sequence &X = *m_InputSeqs->GetSequence(q);
			m_US.SearchSeq(X.GetBytePtr(), X.GetLength(), Ranked, WordCounts, FragMaxRejects);
			string &Path = m_SeqIndexToPath[q];
			for (uint target : Ranked)
				{
				float EA;
#if MUSCLE_HMM_SIMD
				EA = ScoreCentroid(X, *m_InputSeqs->GetSequence(target), Work, FragMinEA, Path);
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
	UClust OrphanClusters;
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
	const uint GSICount = GetGlobalMSSeqCount();
	vector<uint> GSIToInputSeqIndex(GSICount, UINT_MAX);
	for (uint SeqIndex = 0; SeqIndex < InputSeqCount; ++SeqIndex)
		{
		const string Label = string(m_InputSeqs->GetLabel(SeqIndex));
		uint GSI = GetGSIByLabel(Label);
		asserta(GSI < GSICount);
		asserta(GSIToInputSeqIndex[GSI] == UINT_MAX);
		GSIToInputSeqIndex[GSI] = SeqIndex;
		}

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

static bool IsProtectedCoreSeq(uint Rank, uint L, const DomainLengthPolicy &Policy)
	{
	return Rank < 1024 || (Rank < 8192 && Policy.IsActive() && ExceedsRatioStrict(L, Policy.MedLen(), 27, 20));
	}

void UClust::ClusterShard(const vector<uint> &Queries, const vector<uint> &CoreRank,
  uint First, uint Stride, float RoundMinEA, uint ScoreThreads, uint ParentMxcsr)
	{
	USorter Index;
	Index.Init();
	vector<uint> Ranked, WordCounts;
	vector<float> Scores(MAX_REJECTS);
	vector<string> Paths(MAX_REJECTS);
	for (size_t k = First; k < Queries.size(); k += Stride)
		{
		const uint q = Queries[k];
		const Sequence &X = *m_InputSeqs->GetSequence(q);
		const uint L = X.GetLength();
		const float MinEA = IsProtectedCoreSeq(CoreRank[q], L, m_DomainPolicy) ? m_MinEA : RoundMinEA;
		const bool Relaxed = MinEA < m_MinEA;
		const uint Probe = Relaxed || m_DomainPolicy.IsActive() ? MAX_REJECTS*8 : MAX_REJECTS;
		Index.SearchSeq(X.GetBytePtr(), L, Ranked, WordCounts, Probe);
		uint Count = 0;
		for (uint t : Ranked)
			{
			const uint LT = m_InputSeqs->GetSeqLength(t);
			if (m_DomainPolicy.RejectCentroidAbsorption(L, LT) ||
			  (Relaxed && m_DomainPolicy.IsCrossDomainPair(L, LT))) continue;
			Ranked[Count++] = t;
			if (Count == MAX_REJECTS) break;
			}

		auto score = [&](uint t, string &path)
			{
#if MUSCLE_HMM_SIMD
			if (!Mega::m_Loaded)
				{
				auto &work = ThreadWorkspace<ClusteringHmmScratch>();
				const float ea = ScoreCentroid(X, *m_InputSeqs->GetSequence(t), work, MinEA, path);
				work.Trim();
				if (ea != RetryScore) return ea;
				}
#endif
			return AlignSeqPair(q, t, path);
			};
		string &Path = m_SeqIndexToPath[q];
		uint Hit = q;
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
			Index.AddSeq(X.GetBytePtr(), L, q);
			}
		}
	}

void UClust::RunStrided(MultiSequence &InputSeqs, float MinEA, const vector<uint> &Order)
	{
	const uint ShardTarget = 20480u, TargetMaxCentroids = 20000u;
	const uint CoreCount = SIZE(Order), InputCount = InputSeqs.GetSeqCount();
	const uint Threads = GetRequestedThreadCount(), ParentMxcsr = CaptureMxcsr();
	m_InputSeqs = &InputSeqs;
	m_MinEA = MinEA;
	m_SeqIndexToCentroidSeqIndex.assign(InputCount, UINT_MAX);
	m_SeqIndexToPath.assign(InputCount, string());
	vector<uint> CoreRank(InputCount, UINT_MAX);
	for (uint k = 0; k < CoreCount; ++k)
		{
		const uint q = Order[k];
		asserta(q < InputCount && CoreRank[q] == UINT_MAX);
		CoreRank[q] = k;
		}
	m_CentroidSeqIndexes = Order;
	auto pass = [&](uint Shards, float Threshold)
		{
		auto &Roots = m_CentroidSeqIndexes;
		if (Shards == 1)
			ClusterShard(Roots, CoreRank, 0, 1, Threshold, Threads, ParentMxcsr);
		else
			{
			const uint Team = min(Threads, Shards);
#pragma omp parallel num_threads(Team)
				{
				SyncMxcsr(ParentMxcsr);
#pragma omp for schedule(dynamic, 1)
				for (int s = 0; s < int(Shards); ++s)
					ClusterShard(Roots, CoreRank, uint(s), Shards, Threshold, 1, ParentMxcsr);
				}
			}
		const uint N = SIZE(Roots);
		Roots.erase(std::remove_if(Roots.begin(), Roots.end(),
		  [&](uint q) { return m_SeqIndexToCentroidSeqIndex[q] != q; }), Roots.end());
		ProgressLog("UCLUST %u core candidates, %u shards, min EA %.2f, %u centroids\n",
		  N, Shards, Threshold, SIZE(Roots));
		};
	auto shards = [&](uint n) { return 1 + (n-1)/ShardTarget; };
	float ShardMinEA = MinEA;
	if (!optset_super5_minea1 && CoreCount >= 400000)
		ShardMinEA = min(MinEA, CoreCount >= 1200000 ? 0.93f : 0.96f);
	if (CoreCount > 0) pass(shards(CoreCount), ShardMinEA);
	for (float Threshold : {0.92f, 0.87f})
		{
		if (optset_super5_minea1 || m_CentroidSeqIndexes.size() <= TargetMaxCentroids) break;
		if (m_CentroidSeqIndexes.size() > 32768)
			pass(shards(SIZE(m_CentroidSeqIndexes)), Threshold);
		if (m_CentroidSeqIndexes.size() > TargetMaxCentroids && m_CentroidSeqIndexes.size() <= 32768)
			pass(1, Threshold);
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
	m_US.m_IndexSeqIndexes.clear();
	m_US.Init();
	for (uint root : m_CentroidSeqIndexes) AddSeqToIndex(root);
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
		uint CentroidGSI = GetGSIByLabel(Seq->m_Label);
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

		uint MemberGSI = GetGSIByLabel(MemberSeq->m_Label);
		uint MemberCentroidGSI = GetGSIByLabel(CentroidSeq->m_Label);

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

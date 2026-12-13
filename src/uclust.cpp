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
		if (optset_super5_minea1) return false;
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
	if (!optset_super5_minea1 && CoreCount >= 400000)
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
		if (optset_super5_minea1) break;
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
			// Stay within the same matrix budget as ClusteringHmmScratch.
			// A composed path is already available for larger pairs.
			auto fits = [&](uint c)
				{
				return Length[c] && (uint64(L)+1) <= (64ULL*1024*1024)/(uint64(Length[c])+1);
				};
			if (Parent == q || !L || !fits(Parent)) continue;
			string &Path = m_SeqIndexToPath[q];
			auto score = [&](uint c, string &p)
				{
				// EA is normalized by the shorter row. Express the expected
				// matches per query residue and discount excess target flanks.
				const float EA = AlignSeqPair(q, c, p);
				return EA * (float(min(L, Length[c]))/L) * sqrtf(float(L)/max(L, Length[c]));
				};

			float Best = score(Parent, Direct);
			// At fixed row lengths, a longer path introduces more insertions.
			if (Direct.size() <= Path.size()) Path.swap(Direct);
			if (Best >= 0.75f) continue;
			// Require an improvement over the original root, then rank
			// competing candidates by the same score with stable ties.
			Best += 0.05f;
			const auto &Targets = Index.SearchSeqTopKNormalizedExcludeSelf(
			  m_InputSeqs->GetSequence(q)->GetBytePtr(), q, Length, 3, Scratch);
			for (uint c : Targets)
				{
				if (c == Parent || !fits(c)) continue;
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

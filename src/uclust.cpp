#include "muscle.h"
#include "uclust.h"
#include "pwpath.h"
#include "hmmrolling.h"
#include "hmmsimd.h"
#include "mega.h"
#ifdef __linux__
#include <sys/mman.h>
#endif

float UClust::AlignSeqPair(uint SeqIndex1, uint SeqIndex2, string &Path)
	{
	Path.clear();
	const Sequence *Seq1 = m_InputSeqs->GetSequence(SeqIndex1);
	const Sequence *Seq2 = m_InputSeqs->GetSequence(SeqIndex2);
	const string &Label1 = Seq1->m_Label;
	const string &Label2 = Seq2->m_Label;
	asserta(Seq1 != 0);
	asserta(Seq2 != 0);
	float EA = AlignPairFlat(Label1, Label2, Path);
	return EA;
	}

void UClust::AddSeqToIndex(uint SeqIndex)
	{
	const Sequence *Seq = m_InputSeqs->GetSequence(SeqIndex);
	const byte *ByteSeq = Seq->GetBytePtr();
	const uint L = Seq->GetLength();
	m_US.AddSeq(ByteSeq, L, SeqIndex);
	}

static void RankCentroids(UClust &U, uint Query, uint Limit, vector<uint> &Ranked)
	{
	uint L;
	const byte *Seq = U.m_InputSeqs->GetByteSeq(Query, L);
	vector<uint> Counts;
	U.m_US.SearchSeq(Seq, L, Ranked, Counts, Limit);
	asserta(Ranked.size() == Counts.size());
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
			U.m_US.SearchSeq(Seq, L, Ranked, Counts, Limit * 8);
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

#if MUSCLE_HMM_SIMD && defined(__linux__)
struct MmapScratch
	{
	float *Floats = nullptr;
	char *TB = nullptr;
	size_t FloatCapacity = 0, TBCapacity = 0;

	MmapScratch() = default;
	MmapScratch(const MmapScratch &) = delete;
	MmapScratch &operator=(const MmapScratch &) = delete;
	~MmapScratch()
		{
		Release(Floats,FloatCapacity);
		Release(TB,TBCapacity);
		}

	template<class T>
	static void Release(T *&Buffer, size_t &Capacity)
		{
		if (Buffer) munmap(Buffer,Capacity*sizeof(T));
		Buffer = nullptr;
		Capacity = 0;
		}

	template<class T>
	static bool Reserve(T *&Buffer, size_t &Capacity, size_t Count)
		{
		if (Count <= Capacity) return true;
		const size_t Page = 4096/sizeof(T);
		const size_t MinCount = (256u*1024)/sizeof(T);
		const size_t Grown = Capacity <= SIZE_MAX/2 ? Capacity*2 : Count;
		Count = max(Count, max(MinCount, Grown));
		Count = (Count+Page-1)/Page*Page;
		void *p = mmap(nullptr, Count*sizeof(T), PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
		if (p == MAP_FAILED) return false;
		if (Buffer) munmap(Buffer,Capacity*sizeof(T));
		Buffer = static_cast<T *>(p);
		Capacity = Count;
		return true;
		}

	void Trim()
		{
		const size_t Limit = 64u*1024*1024;
		if (FloatCapacity*sizeof(float) > Limit)
			Release(Floats,FloatCapacity);
		if (TBCapacity > Limit-FloatCapacity*sizeof(float))
			Release(TB,TBCapacity);
		}
	};

// EA is nonnegative. Defer an oversized pair or failed mapping to the serial
// caller, where AlignSeqPair can safely use MUSCLE's allocation accounting.
static constexpr float RetryScore = -1.0f;
static float ScoreCentroid(const Sequence &X, const Sequence &Y, MmapScratch &Scratch,
  float MinEA, string &Path)
	{
	const uint LX = X.GetLength(), LY = Y.GetLength();
	const uint64 Width = uint64(LY)+1;
	if (!LX || !LY || uint64(LX)+1 > (64ULL*1024*1024)/Width)
		return RetryScore;
	const size_t Cells = (size_t(LX)+1)*size_t(Width);
	const size_t PostAndWorkFloats = Cells + size_t(Width)*FWD_INSERT_FLOATS_PER_COLUMN;
	if (!Scratch.Reserve(Scratch.Floats,Scratch.FloatCapacity,PostAndWorkFloats))
		return RetryScore;
	float *Rows = Scratch.Floats+Cells;
	CalcRollingPostInPlace(X.GetBytePtr(),LX,Y.GetBytePtr(),LY,Scratch.Floats);
	if (Cells <= 256u*256u)
		{
		if (!Scratch.Reserve(Scratch.TB,Scratch.TBCapacity,Cells))
			return RetryScore;
		const float EA = CalcAlnFlat(Scratch.Floats,LX,LY,Rows,Scratch.TB,Path)/min(LX,LY);
		if (EA < MinEA) Path.clear();
		return EA;
		}
	const float EA = CalcAlnScoreFlat(Scratch.Floats,LX,LY,Rows)/min(LX,LY);
	if (EA >= MinEA)
		{
		if (!Scratch.Reserve(Scratch.TB,Scratch.TBCapacity,Cells))
			return RetryScore;
		CalcAlnFlat(Scratch.Floats,LX,LY,Rows,Scratch.TB,Path);
		}
	else Path.clear();
	return EA;
	}

// Each rank has a private result. Only the caller evaluates deferred pairs
// and publishes the first passing rank, after the scoring team has joined.
static bool SearchCentroidWave(UClust &U, uint Query, const vector<uint> &Ranked,
  uint Requested, vector<MmapScratch> &Scratch, uint &Hit, string &Path)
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
			MmapScratch &Work = Scratch[omp_get_thread_num()];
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
  uint Threads, vector<MmapScratch> &Scratch, string &Path)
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
		uint Hit;
		string Path;
		};

	UClust &U;
	const vector<uint> &Order;
	const uint Limit;
	vector<const Sequence *> Seqs;
	vector<Trial> Trials;
	vector<MmapScratch> WorkerScratch;
	uint Threads = 0;
	uint Start = 0, End = 0, IndexSize = 0;

	void Prepare(uint First)
		{
		Start = First;
		const uint Count = min(uint(Trials.size()), uint(Order.size())-First);
		End = Start + Count;
		IndexSize = SIZE(U.m_CentroidSeqIndexes);
		// The word sorter uses MUSCLE's process-wide allocation accounting.
		// Keep ranking on the caller and parallelize only the pair scoring.
		for (uint j = 0; j < Count; ++j)
			RankCentroids(U, Order[First+j], Limit, Trials[j].Tried);
#pragma omp parallel for num_threads(Threads) schedule(dynamic, 1)
		for (int j = 0; j < (int) Count; ++j)
			{
			const uint Q = Order[First+j];
			Trial &T = Trials[j];
			T.Hit = UINT_MAX;
			T.Deferred.clear();
			T.Path.clear();
			MmapScratch &Work = WorkerScratch[omp_get_thread_num()];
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

public:
	CentroidQueryBatch(UClust &Owner, const vector<uint> &Queries, uint MaxRejects)
	  : U(Owner), Order(Queries), Limit(MaxRejects)
		{
		const uint Requested = GetRequestedThreadCount();
		if (Requested < 2 || Order.size() < 2*size_t(Requested) || Mega::m_Loaded)
			return;
		Threads = Requested;
		Seqs.resize(Order.size());
		for (uint i = 0; i < Seqs.size(); ++i)
			Seqs[i] = &GetGlobalInputSeqByLabel(U.m_InputSeqs->GetLabelStr(i));
		Trials.resize(2*size_t(Threads));
		WorkerScratch = vector<MmapScratch>(Threads);
		}
	bool Available() const { return Threads != 0; }

	uint Search(uint k, string &Path)
		{
		if (k == End)
			Prepare(k);
		Trial &T = Trials[k-Start];
		if (SIZE(U.m_CentroidSeqIndexes) == IndexSize)
			{
			if (!T.Deferred.empty())
				T.Hit = SearchRanked(U,Order[k],T.Deferred,Threads,WorkerScratch,T.Path);
			Path.swap(T.Path);
			return T.Hit;
			}
		const uint Q = Order[k];
		vector<uint> Ranked, Untried;
		RankCentroids(U, Q, Limit, Ranked);
		// Every tried rank preceding the cached winner failed. A newly
		// ranked target can supersede that winner only before its new rank.
		bool ReachedHit = false;
		for (uint Target : Ranked)
			{
			if (Target == T.Hit) { ReachedHit = true; break; }
			if (find(T.Tried.begin(),T.Tried.end(),Target) == T.Tried.end())
				Untried.push_back(Target);
			}
		if (!Untried.empty())
			{
			const uint Hit = SearchRanked(U,Q,Untried,Threads,WorkerScratch,Path);
			if (Hit != UINT_MAX) return Hit;
			}
		if (!ReachedHit) { Path.clear(); return UINT_MAX; }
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
#if MUSCLE_HMM_SIMD && defined(__linux__)
	if (!Mega::m_Loaded)
		{
		vector<MmapScratch> Scratch(min(8u,ThreadCount));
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

void UClust::Run(MultiSequence &InputSeqs, float MinEA)
	{
	m_InputSeqs = &InputSeqs;
	m_MinEA = MinEA;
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
	vector<uint> Order;
	InputSeqs.GetLengthOrder(Order);
#if MUSCLE_HMM_SIMD && defined(__linux__)
	CentroidQueryBatch Batch(*this, Order, MAX_REJECTS);
#endif
	uint LastLength = UINT_MAX;
	const float MinEE = (1 - m_MinEA);
	for (uint k = 0; k < InputSeqCount; ++k)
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

		ProgressStep(k, InputSeqCount,
		  "UCLUST %u seqs EE<%.2f, %u centroids, %u members",
		  InputSeqCount, MinEE, CentroidCount, MemberCount);

		string &Path = m_SeqIndexToPath[SeqIndex];
		uint RepSeqIndex;
#if MUSCLE_HMM_SIMD && defined(__linux__)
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

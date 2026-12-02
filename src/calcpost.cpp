#include "muscle.h"
#include "mega.h"
#include "hmmrolling.h"
#include "hmmsimd.h"
#include <limits>
#include <new>
#ifdef __linux__
#include <sys/mman.h>
#endif
#if MUSCLE_HMM_SIMD && defined(__AVX2__)
#include "hmmdiagonal.h"
#endif

void AlnSpanStats::FromPost(const float *post, uint lx, uint ly)
	{
	*this = {};
	for (uint i = 0; i < lx; ++i, post += ly)
		for (uint j = 0; j < ly; ++j)
			if (post[j] >= 0.25f) Include(i, j);
	}

static float *AllocRollingFB(uint64 MatchCells, uint64 InsertFloats)
	{
	const uint64 Count = MatchCells + InsertFloats;
	if (Count > std::numeric_limits<size_t>::max()/sizeof(float))
		Die("HMM rolling buffer exceeds size_t");
	return myalloc(float, size_t(Count));
	}

#if MUSCLE_HMM_SIMD
static void CalcRollingPostFallback(const byte *X, uint LX, const byte *Y, uint LY, float *Fwd)
	{
	const size_t Cells = (size_t(LX) + 1)*(size_t(LY) + 1);
	float *Work = Fwd + Cells;
	float FwdEnd[HMMSTATE_COUNT];
	CalcFwdRolling(X, LX, Y, LY, Fwd, Work, FwdEnd);

	float BwdEnd[HMMSTATE_COUNT];
	GetBwdEnd(BwdEnd);
	const float Total = CalcTotalProbFlat(FwdEnd, BwdEnd, 0, 0);
	static_assert(BWD_POST_FLOATS_PER_COLUMN <= FWD_INSERT_FLOATS_PER_COLUMN,
	  "Forward insertion rows must hold the backward workspace");
	// The backward recurrence reads a forward match only when decoding that cell.
	// Write the posterior to the very same cell, keeping both leading axes.
	const size_t Width = size_t(LY) + 1;
	CalcBwdPostStrided(X, LX, Y, LY, Fwd, BwdEnd, Total, Work, Fwd + Width + 1, Width);
	// Other stages expect contiguous rows without either leading axis.
	for (uint i = 0; i < LX; ++i)
		memmove(Fwd + size_t(i)*LY, Fwd + (size_t(i)+1)*Width+1, size_t(LY)*sizeof(float));
	}

bool CalcRollingPostInPlaceGuarded(const byte *X, uint LX, const byte *Y, uint LY,
  float *Fwd, bool guarded, alnrow::RowSpan *Spans)
	{
#ifdef __AVX2__
	if (diagonal_hmm::eligible(LX, LY))
		{
		const auto result = diagonal_hmm::tryDiagonal(X,LX,Y,LY,Fwd,guarded,Spans);
		if (result != diagonal_hmm::Output::Unavailable)
			return result == diagonal_hmm::Output::Banded;
		}
#endif
	CalcRollingPostFallback(X,LX,Y,LY,Fwd);
	return false;
	}

void CalcRollingPostInPlace(const byte *X, uint LX, const byte *Y, uint LY,
  float *Fwd)
	{ CalcRollingPostInPlaceGuarded(X,LX,Y,LY,Fwd,false); }

template<class T>
static void ReleaseScratch(T *&buffer, size_t &capacity)
	{
#ifdef __linux__
	if (buffer) munmap(buffer,capacity*sizeof(T));
#else
	delete[] buffer;
#endif
	buffer = nullptr;
	capacity = 0;
	}

template<class T>
static bool ReserveScratch(T *&buffer, size_t &capacity, size_t count)
	{
	if (count <= capacity) return true;
	const size_t page = 4096/sizeof(T);
	count = max(count, max((256u*1024)/sizeof(T), 2*capacity));
	count = (count+page-1)/page*page;
#ifdef __linux__
	void *p = mmap(nullptr,count*sizeof(T),PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
	if (p == MAP_FAILED) return false;
#else
	T *p = new (std::nothrow) T[count];
	if (!p) return false;
#endif
	ReleaseScratch(buffer,capacity);
	buffer = static_cast<T *>(p);
	capacity = count;
	return true;
	}

ClusteringHmmScratch::~ClusteringHmmScratch()
	{
	ReleaseScratch(Floats,FloatCapacity);
	ReleaseScratch(TB,TBCapacity);
	}

void ClusteringHmmScratch::Trim()
	{
	const size_t limit = 64u*1024*1024;
	if (FloatCapacity*sizeof(float) > limit) ReleaseScratch(Floats,FloatCapacity);
	if (TBCapacity > limit-FloatCapacity*sizeof(float)) ReleaseScratch(TB,TBCapacity);
	}

float ClusteringHmmScratch::Compute(const byte *X, uint LX, const byte *Y, uint LY, bool guarded,
  float MinEA, string *Path, MySparseMx *SparseOut, AlnSpanStats *SpanOut, bool deferSmallTrace)
	{
	if (SpanOut) *SpanOut = {};
	const size_t Width = size_t(LY)+1;
	if (!LX || !LY || uint64(LX)+1 > (64ULL*1024*1024)/(uint64(LY)+1))
		return RetryScore;
	const size_t Cells = (size_t(LX)+1)*Width;
#ifdef __AVX2__
	bool diagonal = diagonal_hmm::eligible(LX,LY);
	if (diagonal && guarded && diagonal_hmm::useBand(LX,LY))
		{
		const auto result = diagonal_hmm::tryDiagonalBandedSparse(X,LX,Y,LY,SparseBuf);
		if (result == diagonal_hmm::BandResult::Accepted)
			{
			if (SpanOut)
				for (uint i = 0; i < LX; ++i)
					for (uint k = SparseBuf.Offsets[i]; k < SparseBuf.Offsets[i+1]; ++k)
						if (SparseBuf.Probs[k] >= 0.25f) SpanOut->Include(i, SparseBuf.Cols[k]);
			if (SparseOut) SparseOut->FromSparseBuf(LX,LY,SparseBuf);
			const float EA = alnrow::ScoreSparse(LX,LY,SparseBuf)/min(LX,LY);
			if (Path && EA >= MinEA)
				{
				if (uint64(LX)*LY > 256u*256u &&
				  alnrow::TryScoreWithTraceSparseBanded(LX,LY,SparseBuf,CompactTB,*Path))
					return EA;
				if (!ReserveScratch(TB,TBCapacity,Cells)) return RetryScore;
				alnrow::ScoreWithTraceSparse(LX,LY,SparseBuf,TB);
				TraceBackFlat(TB,LX,LY,*Path);
				}
			else if (Path) Path->clear();
			return EA;
			}
		diagonal = result == diagonal_hmm::BandResult::Escaped;
		}
#endif
	if (!ReserveScratch(Floats,FloatCapacity,Cells+Width*FWD_INSERT_FLOATS_PER_COLUMN))
		return RetryScore;
#ifdef __AVX2__
	if (!diagonal || diagonal_hmm::calculateDense(X,LX,Y,LY,Floats) == diagonal_hmm::Output::Unavailable)
#endif
		CalcRollingPostFallback(X,LX,Y,LY,Floats);
	if (SpanOut) SpanOut->FromPost(Floats,LX,LY);
	if (SparseOut) SparseOut->FromPost(Floats,LX,LY);
	float *Rows = Floats+Cells;
	if (Path && Cells <= 256u*256u && !deferSmallTrace)
		{
		if (!ReserveScratch(TB,TBCapacity,Cells)) return RetryScore;
		const float EA = CalcAlnFlat(Floats,LX,LY,Rows,TB,*Path)/min(LX,LY);
		if (EA < MinEA) Path->clear();
		return EA;
		}
	const float score = CalcAlnScoreFlat(Floats,LX,LY,Rows);
	const float EA = score/min(LX,LY);
	if (Path && EA >= MinEA)
		{
		if (!ReserveScratch(TB,TBCapacity,Cells)) return RetryScore;
		CalcAlnFlat(Floats,LX,LY,Rows,TB,*Path);
		}
	else if (Path) Path->clear();
	return EA;
	}
#endif

float *CalcPost(const string &LabelX, const string &LabelY, bool guarded)
	{
	uint LX = GetSeqLengthByGlobalLabel(LabelX);
	uint LY = GetSeqLengthByGlobalLabel(LabelY);
	if (double(LX)*double(LY)*5 + 100 > double(INT_MAX))
		Die("HMM overflow, sequence lengths %u, %u (max ~21k)", LX, LY);

	float *Fwd;
	float *Bwd;
	float *Post;
	if (Mega::m_Loaded)
		{
		Fwd = AllocFB(LX, LY);
		Bwd = AllocFB(LX, LY);
		const vector<vector<byte> > &ProfileX = *Mega::GetProfileByLabel(LabelX);
		const vector<vector<byte> > &ProfileY = *Mega::GetProfileByLabel(LabelY);
		asserta(SIZE(ProfileX) == LX);
		asserta(SIZE(ProfileY) == LY);
		Mega::CalcFwdFlat_mega(ProfileX, ProfileY, Fwd);
		Mega::CalcBwdFlat_mega(ProfileX, ProfileY, Bwd);
		Post = AllocPost(LX, LY);
		CalcPostFlat(Fwd, Bwd, LX, LY, Post);
		}
	else
		{
		const byte *X = GetGlobalByteSeqByLabel(LabelX);
		const byte *Y = GetGlobalByteSeqByLabel(LabelY);
#if MUSCLE_HMM_SIMD && defined(__AVX2__)
		if (diagonal_hmm::eligible(LX, LY))
			{
			Post = AllocPost(LX, LY);
			if (diagonal_hmm::tryDiagonal(X,LX,Y,LY,Post,guarded) != diagonal_hmm::Output::Unavailable)
				return Post;
			myfree(Post);
			}
#endif
		const uint64 Width = uint64(LY) + 1;
		const uint64 Cells = (uint64(LX) + 1)*Width;
		Fwd = AllocRollingFB(Cells, Width*FWD_INSERT_FLOATS_PER_COLUMN);
#if MUSCLE_HMM_SIMD
		CalcRollingPostFallback(X,LX,Y,LY,Fwd);
		return Fwd;
#else
		Bwd = AllocFB(LX, LY);
		float FwdEnd[HMMSTATE_COUNT];
		CalcFwdRolling(X, LX, Y, LY, Fwd, Fwd + Cells, FwdEnd);
		CalcBwdFlat(X, LX, Y, LY, Bwd);
		const float *BwdEnd = Bwd + (Cells - 1)*HMMSTATE_COUNT;
		// The contiguous exit states form a single cell of the flat layout.
		const float Total = CalcTotalProbFlat(FwdEnd, BwdEnd, 0, 0);
		Post = AllocPost(LX, LY);
		CalcPostFromMatches<1, HMMSTATE_COUNT>(Fwd, Bwd, LX, LY, Total, Post);
#endif
		}

	myfree(Fwd);
	myfree(Bwd);
	return Post;
	}

float *CalcPost(const string &LabelX, const string &LabelY)
	{ return CalcPost(LabelX,LabelY,false); }

float *CalcProfilePost(const string &LabelX,const string &LabelY)
	{ return CalcPost(LabelX,LabelY,Super5GuardedHmmPolicy()); }

float CalcProfileEA(const Sequence &X, const Sequence &Y, MySparseMx &Out, ClusteringHmmScratch *Scratch)
	{
#if MUSCLE_HMM_SIMD
	if (Scratch && !Mega::m_Loaded)
		{
		const float EA = Scratch->ScoreAndSparse(X,Y,Super5GuardedHmmPolicy(),Out);
		if (EA != ClusteringHmmScratch::RetryScore) return EA;
		}
#endif
	const uint LX = X.GetLength(), LY = Y.GetLength();
	float *Post = CalcProfilePost(X.GetLabel(),Y.GetLabel());
	Out.FromPost(Post,LX,LY);
	float *Rows = AllocDPRows(LX,LY);
	const float Score = CalcAlnScoreFlat(Post,LX,LY,Rows);
	myfree(Rows);
	myfree(Post);
	return Score/min(LX,LY);
	}

float CalcClusteringEA(const Sequence &X, const Sequence &Y, bool guarded,
  ClusteringHmmScratch *WorkerScratch, AlnSpanStats *SpanOut)
	{
#if MUSCLE_HMM_SIMD
	if (!Mega::m_Loaded)
		{
		ClusteringHmmScratch &Scratch = WorkerScratch ? *WorkerScratch : ThreadWorkspace<ClusteringHmmScratch>();
		const float EA = Scratch.Score(X,Y,guarded,0,nullptr,SpanOut);
		if (!WorkerScratch) Scratch.Trim();
		if (EA != ClusteringHmmScratch::RetryScore) return EA;
		}
#endif
	string Path;
	return AlignPairFlat(X.GetLabel(),Y.GetLabel(),Path,guarded,SpanOut);
	}

#pragma once

#include "muscle.h"
#include "alnrowavx2.h"
#include "hmmsimd.h"

inline bool Super5GuardedHmmPolicy()
	{
	return optset_super5 && g_Alpha == ALPHA_Amino && !optset_hmmin &&
	  (!optset_perturb || opt_perturb == 0);
	}

inline bool ClusteringGuardedHmmPolicy(uint LX, uint LY)
	{ return max(LX, LY) > 1024u && Super5GuardedHmmPolicy(); }

const uint FWD_INSERT_FLOATS_PER_COLUMN = 2*(HMMSTATE_COUNT - 1);
const uint BWD_POST_ROW_STATES = 4;
const uint BWD_POST_FLOATS_PER_COLUMN = 2*BWD_POST_ROW_STATES;

void CalcFwdRolling(const byte *X, uint LX, const byte *Y, uint LY,
  float *Match, float *Insert, float *End);

inline void GetBwdEnd(float *End)
	{
	const float *Start = PairHMM::m_StartScore;
	End[HMMSTATE_M] = Start[HMMSTATE_M];
	End[HMMSTATE_IX] = End[HMMSTATE_IY] = Start[HMMSTATE_IX];
	End[HMMSTATE_JX] = End[HMMSTATE_JY] = Start[HMMSTATE_JX];
	}

// Work holds two rows of four floats per column, including column zero.
void CalcBwdPost(const byte *X, uint LX, const byte *Y, uint LY,
  const float *Fwd, const float *End, float Total, float *Work, float *Post);
void CalcBwdPostStrided(const byte *X, uint LX, const byte *Y, uint LY,
  const float *Fwd, const float *End, float Total, float *Work, float *Post, size_t PostStride);

float *CalcProfilePost(const string &LabelX,const string &LabelY);
float *CalcPost(const string &LabelX, const string &LabelY, bool guarded);
float AlignPairFlat(const string &LabelX, const string &LabelY, string &Path, bool guarded,
  AlnSpanStats *SpanOut = nullptr);

// Reserve (LX+1)*(LY+1) + (LY+1)*FWD_INSERT_FLOATS_PER_COLUMN floats
// so the rolling fallback fits when per-thread diagonal scratch is unavailable.
// The first LX*LY floats contain the dense posterior on return.
void CalcRollingPostInPlace(const byte *X, uint LX, const byte *Y, uint LY,
  float *Fwd);
// True only when the guard accepted the band. With Spans supplied, the
// exterior is unspecified on success. Every other result is a dense matrix.
bool CalcRollingPostInPlaceGuarded(const byte *X, uint LX, const byte *Y, uint LY,
  float *Fwd, bool guarded, alnrow::RowSpan *Spans = nullptr);

// Private to one scoring worker. Both mappings are grown on demand, and only
// a passing centroid needs traceback storage. A failed reservation is retried
// by the caller using the ordinary allocation path.
class ClusteringHmmScratch
	{
	float *Floats = nullptr;
	char *TB = nullptr;
	size_t FloatCapacity = 0, TBCapacity = 0;
	alnrow::SparsePostBuf SparseBuf;
	vector<char> CompactTB;
	float Compute(const byte *X, uint LX, const byte *Y, uint LY, bool guarded,
	  float MinEA, string *Path, MySparseMx *SparseOut, AlnSpanStats *SpanOut = nullptr,
	  bool deferSmallTrace = false);
public:
	ClusteringHmmScratch() = default;
	ClusteringHmmScratch(const ClusteringHmmScratch &) = delete;
	ClusteringHmmScratch &operator=(const ClusteringHmmScratch &) = delete;
	~ClusteringHmmScratch();
	void Trim();
	static constexpr float RetryScore = -1.0f;
	float Score(const byte *X, uint LX, const byte *Y, uint LY, bool guarded, float MinEA, string *Path,
	  AlnSpanStats *SpanOut = nullptr)
		{ return Compute(X,LX,Y,LY,guarded,MinEA,Path,nullptr,SpanOut); }
	float Score(const Sequence &X, const Sequence &Y, bool guarded, float MinEA, string *Path,
	  AlnSpanStats *SpanOut = nullptr, bool deferSmallTrace = false)
		{ return Compute(X.GetBytePtr(),X.GetLength(),Y.GetBytePtr(),Y.GetLength(),guarded,
		  MinEA,Path,nullptr,SpanOut,deferSmallTrace); }
	float ScoreAndSparse(const byte *X, uint LX, const byte *Y, uint LY, bool guarded, MySparseMx &Out)
		{ return Compute(X,LX,Y,LY,guarded,0,nullptr,&Out); }
	float ScoreAndSparse(const Sequence &X, const Sequence &Y, bool guarded, MySparseMx &Out)
		{ return ScoreAndSparse(X.GetBytePtr(),X.GetLength(),Y.GetBytePtr(),Y.GetLength(),guarded,Out); }
	};

float CalcProfileEA(const Sequence &X, const Sequence &Y, MySparseMx &Out, ClusteringHmmScratch *Scratch);
float CalcClusteringEA(const Sequence &X, const Sequence &Y, bool guarded,
  ClusteringHmmScratch *WorkerScratch = nullptr, AlnSpanStats *SpanOut = nullptr);

// The match state is the first float of each cell in either layout.
template<uint FwdStride, uint BwdStride, bool HasLeadingAxes = true>
#if defined(__GNUC__) && !defined(__clang__)
// Keep the flat build's (Fwd + Bwd) - Total and scalar expf under -ffast-math.
__attribute__((optimize("no-tree-vectorize", "no-associative-math")))
#endif
void CalcPostFromMatches(const float *Fwd, const float *Bwd,
  uint LX, uint LY, float Total, float *Post)
	{
	size_t Cell = HasLeadingAxes ? size_t(LY) + 2 : 0;
	for (uint i = 0; i < LX; ++i)
		{
		for (uint j = 0; j < LY; ++j, ++Cell)
			{
			float Score = Fwd[Cell*FwdStride] + Bwd[Cell*BwdStride] - Total;
			if (Score < MIN_SPARSE_SCORE)
				*Post++ = 0;
			else
				*Post++ = (Score >= LOG_ONE ? 1.0f : expf(Score));
			}
		Cell += HasLeadingAxes ? 1 : 0;
		}
	}

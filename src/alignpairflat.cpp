#include "muscle.h"
#include "hmmrolling.h"

static float AlignPairWithPost(const string &Label1, const string &Label2,
  string &Path, MySparseMx *SparsePost, bool guarded, AlnSpanStats *SpanOut)
	{
	uint L1 = GetSeqLengthByGlobalLabel(Label1);
	uint L2 = GetSeqLengthByGlobalLabel(Label2);
	float *Post = CalcPost(Label1, Label2, guarded);
	if (SpanOut) SpanOut->FromPost(Post, L1, L2);
	float *DPRows = AllocDPRows(L1, L2);
	char *TB = AllocTB(L1, L2);
	float Score = CalcAlnFlat(Post, L1, L2, DPRows, TB, Path);
	if (SparsePost != 0)
		SparsePost->FromPost(Post, L1, L2);
	myfree(Post);
	myfree(DPRows);
	myfree(TB);

	asserta(L1 > 0 && L2 > 0);
	float EA = Score/min(L1, L2);
	return EA;
	}

float AlignPairFlat_SparsePost(const string &Label1, const string &Label2,
  string &Path, MySparseMx *SparsePost, AlnSpanStats *SpanOut)
	{
	return AlignPairWithPost(Label1, Label2, Path, SparsePost, false, SpanOut);
	}

float AlignPairFlat(const string &Label1, const string &Label2, string &Path)
	{ return AlignPairWithPost(Label1, Label2, Path, nullptr, false, nullptr); }

float AlignPairFlat(const string &Label1, const string &Label2, string &Path, bool guarded, AlnSpanStats *SpanOut)
	{ return AlignPairWithPost(Label1, Label2, Path, nullptr, guarded, SpanOut); }

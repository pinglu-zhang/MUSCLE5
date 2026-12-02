#include "muscle.h"
#include "mpcflat.h"
#include "hmmrolling.h"

void CalcPostFlat(const float *FlatFwd, const float *FlatBwd,
  uint LX, uint LY, float *Post)
	{
	float Total = CalcTotalProbFlat(FlatFwd, FlatBwd, LX, LY);

	CalcPostFromMatches<HMMSTATE_COUNT, HMMSTATE_COUNT>(FlatFwd, FlatBwd, LX, LY, Total, Post);
	}

void MPCFlat::CalcFwdFlat_MPCFlat(uint GSIX, uint LX,
  uint GSIY, uint LY, float *Flat)
	{
	const byte *X = GetByteSeqByGSI(GSIX);
	const byte *Y = GetByteSeqByGSI(GSIY);
	CalcFwdFlat(X, LX, Y, LY, Flat);
	}

void MPCFlat::CalcBwdFlat_MPCFlat(uint GSIX, uint LX,
  uint GSIY, uint LY, float *Flat)
	{
	const byte *X = GetByteSeqByGSI(GSIX);
	const byte *Y = GetByteSeqByGSI(GSIY);
	CalcBwdFlat(X, LX, Y, LY, Flat);
	}

void MPCFlat::CalcPosterior(uint PairIndex, ClusteringHmmScratch *Scratch)
	{
	const pair<uint, uint> &Pair = GetPair(PairIndex);

	const uint SeqIndexX = Pair.first;
	const uint SeqIndexY = Pair.second;

	uint LX = m_MyInputSeqs->GetSeqLength(SeqIndexX);
	uint LY = m_MyInputSeqs->GetSeqLength(SeqIndexY);
	if (double(LX)*double(LY)*5 + 100 > double(INT_MAX))
		{
		ProgressLog("\nSequence length %u >%s\n",
		  LX, GetLabel(SeqIndexX));
		ProgressLog("Sequence length %u >%s\n",
		  LY, GetLabel(SeqIndexY));
		Die("HMM overflow, sequence lengths %u, %u (max ~21k)", LX, LY);
		}

	const Sequence &X = GetGlobalInputSeqByLabel(m_MyInputSeqs->GetLabelStr(SeqIndexX));
	const Sequence &Y = GetGlobalInputSeqByLabel(m_MyInputSeqs->GetLabelStr(SeqIndexY));
	asserta(X.GetLength() == LX && Y.GetLength() == LY);
	MySparseMx &SparsePost = GetSparsePost(PairIndex);
	const float EA = CalcProfileEA(X,Y,SparsePost,Scratch);
	SparsePost.m_X = GetBytePtr(SeqIndexX);
	SparsePost.m_Y = GetBytePtr(SeqIndexY);
	m_DistMx[SeqIndexX][SeqIndexY] = EA;
	m_DistMx[SeqIndexY][SeqIndexX] = EA;
	}

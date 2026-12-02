#include "muscle.h"
#include "pprog.h"
#include "alnrowavx2.h"

// Bucket posterior terms by output row. Appending in sampled-pair order
// preserves the sequence of rounded additions at every alignment column.
static void AlignSparseRows(const MultiSequence &MSA1, const MultiSequence &MSA2,
  const vector<uint> &Indexes1, const vector<uint> &Indexes2,
  vector<MySparseMx *> &SparseMxs, string &Path)
	{
	const uint NX = MSA1.GetColCount(), NY = MSA2.GetColCount();
	struct Entry { uint Column; float Prob; };
	vector<size_t> Offsets(size_t(NX)+1);
	vector<Entry> Entries;
		{
		vector<vector<uint>> Map1(MSA1.GetSeqCount()), Map2(MSA2.GetSeqCount());
		for (size_t p = 0; p < SparseMxs.size(); ++p)
			{
			auto &Cols1 = Map1[Indexes1[p]], &Cols2 = Map2[Indexes2[p]];
			if (Cols1.empty()) MSA1.GetSequence(Indexes1[p])->GetPosToCol(Cols1);
			if (Cols2.empty()) MSA2.GetSequence(Indexes2[p])->GetPosToCol(Cols2);
			const MySparseMx &Mx = *SparseMxs[p];
			asserta(Cols1.size() == Mx.m_LX && Cols2.size() == Mx.m_LY);
			for (uint x = 0; x < Mx.m_LX; ++x)
				Offsets[size_t(Cols1[x])+1] += Mx.m_Offsets[x+1]-Mx.m_Offsets[x];
			}
		for (uint i = 0; i < NX; ++i)
			Offsets[size_t(i)+1] += Offsets[i];
		Entries.resize(Offsets.back());
		vector<size_t> Cursor(Offsets.begin(),Offsets.end()-1);
		for (size_t p = 0; p < SparseMxs.size(); ++p)
			{
			const MySparseMx &Mx = *SparseMxs[p];
			const auto &Cols1 = Map1[Indexes1[p]], &Cols2 = Map2[Indexes2[p]];
			for (uint x = 0; x < Mx.m_LX; ++x)
				{
				size_t &Next = Cursor[Cols1[x]];
				for (uint k = Mx.m_Offsets[x]; k < Mx.m_Offsets[x+1]; ++k)
					Entries[Next++] = {Cols2[Mx.GetCol_Offset(k)],Mx.GetProb_Offset(k)};
				}
			delete SparseMxs[p];
			}
		SparseMxs.clear();
		}

	const size_t Width = size_t(NY)+1;
	vector<float> PostRow(NY), Row(Width);
	char *TB = AllocTB(NX,NY);
	std::memset(TB,'Y',Width);
	for (uint i = 0; i < NX; ++i)
		{
		const size_t Begin = Offsets[i], End = Offsets[size_t(i)+1];
		for (size_t k = Begin; k < End; ++k)
			PostRow[Entries[k].Column] += Entries[k].Prob;
		alnrow::StepRow<true>(PostRow.data(),NY,Row.data(),TB+(size_t(i)+1)*Width);
		for (size_t k = Begin; k < End; ++k)
			PostRow[Entries[k].Column] = 0.0f;
		}
	TraceBackFlat(TB,NX,NY,Path);
	myfree(TB);
	}

float PProg::AlignMSAsFlat(const string &ProgressStr,
  const MultiSequence &MSA1, const MultiSequence &MSA2,
  uint TargetPairCount, string &Path)
	{
	SampledPairs Pairs;
	GetPairs(MSA1.GetSeqCount(), MSA2.GetSeqCount(), TargetPairCount, Pairs.First, Pairs.Second);
	return AlignMSAsFlat(ProgressStr, MSA1, MSA2, Pairs, Path);
	}

float PProg::AlignMSAsFlat(const string &ProgressStr,
  const MultiSequence &MSA1, const MultiSequence &MSA2, const SampledPairs &Pairs, string &Path)
	{
	asserta(MSA1.IsAligned() && MSA2.IsAligned());
	const uint ColCount1 = MSA1.GetColCount();
	const uint ColCount2 = MSA2.GetColCount();
	const auto &SeqIndexes1 = Pairs.First;
	const auto &SeqIndexes2 = Pairs.Second;
	const uint PairCount = SIZE(SeqIndexes1);
	asserta(SIZE(SeqIndexes2) == PairCount);

	vector<MySparseMx *> SparseMxs;
	float AvgEA = GetPostPairsAlignedFlat(ProgressStr, MSA1, MSA2,
	  SeqIndexes1, SeqIndexes2, SparseMxs);

	if (uint64(ColCount1)*ColCount2 > 4ULL*1024*1024)
		{
		AlignSparseRows(MSA1,MSA2,SeqIndexes1,SeqIndexes2,SparseMxs,Path);
		return AvgEA;
		}

	float *Post = AllocPost(ColCount1, ColCount2);
	CalcPosteriorFlat3(MSA1, MSA2, SeqIndexes1, SeqIndexes2, SparseMxs, Post);

	for (uint i = 0; i < PairCount; ++i)
		delete SparseMxs[i];
	SparseMxs.clear();

	float *DPRows = AllocDPRows(ColCount1, ColCount2);
	char *TB = AllocTB(ColCount1, ColCount2);

	CalcAlnFlat(Post, ColCount1, ColCount2, DPRows, TB, Path);

	myfree(Post);
	myfree(DPRows);
	myfree(TB);

	return AvgEA;
	}

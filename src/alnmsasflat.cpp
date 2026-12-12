#include "muscle.h"
#include "pprog.h"
#include "alnrowavx2.h"

namespace
{
class SampledColumns
	{
	const vector<uint> &Indexes;
	vector<uint> Slots;
	vector<vector<uint>> Maps;
public:
	SampledColumns(const MultiSequence &MSA, const vector<uint> &indexes) : Indexes(indexes)
		{
		if (indexes.size() < (size_t(MSA.GetSeqCount()) + 1) / 2)
			{
			unordered_map<uint, uint> byRow;
			byRow.reserve(indexes.size());
			Slots.reserve(indexes.size());
			for (uint row : indexes)
				{
				const auto slot = byRow.emplace(row, SIZE(Maps));
				if (slot.second)
					{
					Maps.emplace_back();
					MSA.GetSequence(row)->GetPosToCol(Maps.back());
					}
				Slots.push_back(slot.first->second);
				}
			}
		else
			{
			Maps.resize(MSA.GetSeqCount());
			for (uint row : indexes)
				if (Maps[row].empty()) MSA.GetSequence(row)->GetPosToCol(Maps[row]);
			}
		}

	const vector<uint> &operator[](size_t p) const
		{ return Maps[Slots.empty() ? Indexes[p] : Slots[p]]; }
	};

// A zero posterior ties two independent gaps in the maximum-accuracy DP.
// Preserve the scored traceback, but do not assert homology for these
// ties when recombining the projected subalignments.
template<class HasSupport>
void SplitUnsupported(string &Path, HasSupport Supported)
	{
	string Result;
	Result.reserve(Path.size());
	uint x = 0, y = 0;
	for (char Op : Path)
		{
		if (Op == 'B' && !Supported(x, y))
			Result += "XY";
		else
			Result += Op;
		x += Op != 'Y';
		y += Op != 'X';
		}
	Path.swap(Result);
	}

class CompressedTraceback
	{
	struct Run { uint EndCol; char Op; };
	struct Row { size_t Offset; uint RunCount; };
	vector<Row> Rows;
	vector<Run> Runs;
	vector<byte> Packed;
public:
	void Append(const vector<char> &steps)
		{
		const size_t first = Runs.size(), width = steps.size();
		const size_t packedBytes = (width + 3) / 4;
		for (size_t j = 0; j < width; ++j)
			if (j + 1 == width || steps[j] != steps[j + 1])
				{
				Runs.push_back({uint(j), steps[j]});
				if ((Runs.size() - first) * sizeof(Run) > packedBytes)
					{
					// A row with many short runs fits in two bits per cell.
					Runs.resize(first);
					const size_t start = Packed.size();
					Rows.push_back({start, 0});
					Packed.resize(start + packedBytes, 0);
					for (size_t k = 0; k < width; ++k)
						{
						const byte code = steps[k] == 'B' ? 0 : (steps[k] == 'X' ? 1 : 2);
						Packed[start + k/4] |= byte(code << (2*(k%4)));
						}
					return;
					}
				}
		Rows.push_back({first, uint(Runs.size() - first)});
		}

	void Trace(uint i, uint j, string &Path) const
		{
		Path.clear();
		while (i)
			{
			const Row &row = Rows[i - 1];
			char op;
			if (row.RunCount)
				{
				auto first = Runs.begin() + row.Offset;
				op = std::lower_bound(first, first + row.RunCount, j,
				  [](const Run &run, uint col) { return run.EndCol < col; })->Op;
				}
			else
				op = "BXY"[(Packed[row.Offset + j/4] >> (2*(j%4))) & 3];
			Path.push_back(op);
			if (op != 'Y') --i;
			if (op != 'X') --j;
			}
		Path.append(j, 'Y');
		std::reverse(Path.begin(), Path.end());
		}
	};
}

// Bucket posterior terms by output row. Appending in sampled-pair order
// preserves the sequence of rounded additions at every alignment column.
void PProg::AlignSparseRows(const MultiSequence &MSA1, const MultiSequence &MSA2,
  const vector<uint> &Indexes1, const vector<uint> &Indexes2,
  vector<MySparseMx *> &SparseMxs, string &Path)
	{
	const uint NX = MSA1.GetColCount(), NY = MSA2.GetColCount();
	struct Entry { uint Column; float Prob; };
	vector<size_t> Offsets(size_t(NX)+1);
	vector<Entry> Entries;
		{
		const SampledColumns Map1(MSA1, Indexes1), Map2(MSA2, Indexes2);
		for (size_t p = 0; p < SparseMxs.size(); ++p)
			{
			const auto &Cols1 = Map1[p], &Cols2 = Map2[p];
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
			const auto &Cols1 = Map1[p], &Cols2 = Map2[p];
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
	const bool compressed = (uint64(NX) + 1) * Width > 32ULL * 1024 * 1024;
	char *TB = compressed ? nullptr : AllocTB(NX,NY);
	vector<char> RowTB(compressed ? Width : 0);
	CompressedTraceback trace;
	if (TB) std::memset(TB,'Y',Width);
	for (uint i = 0; i < NX; ++i)
		{
		const size_t Begin = Offsets[i], End = Offsets[size_t(i)+1];
		for (size_t k = Begin; k < End; ++k)
			PostRow[Entries[k].Column] += Entries[k].Prob;
		char *steps = compressed ? RowTB.data() : TB + (size_t(i) + 1)*Width;
		alnrow::StepRow<true>(PostRow.data(),NY,Row.data(),steps);
		if (compressed) trace.Append(RowTB);
		for (size_t k = Begin; k < End; ++k)
			PostRow[Entries[k].Column] = 0.0f;
		}
	if (compressed)
		trace.Trace(NX,NY,Path);
	else
		{
		TraceBackFlat(TB,NX,NY,Path);
		myfree(TB);
		}
	if (!m_RefinementGroups.empty())
		SplitUnsupported(Path, [&](uint x, uint y)
			{
			for (size_t k = Offsets[x]; k < Offsets[x+1]; ++k)
				if (Entries[k].Column == y && Entries[k].Prob > 0)
					return true;
			return false;
			});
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
  const MultiSequence &MSA1, const MultiSequence &MSA2, const SampledPairs &InPairs, string &Path)
	{
	asserta(MSA1.IsAligned() && MSA2.IsAligned());
	SampledPairs Augmented;
	const SampledPairs &Pairs = AugmentMultiDomainPairs(MSA1, MSA2, InPairs, Augmented);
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

	if (!m_RefinementGroups.empty())
		SplitUnsupported(Path, [&](uint x, uint y) { return Post[size_t(x)*ColCount2+y] > 0; });

	myfree(Post);
	myfree(DPRows);
	myfree(TB);

	return AvgEA;
	}

#include "muscle.h"
#include "mpcflat.h"
#include "alnrowavx2.h"

float CalcAlnFlat(const float *Post, uint LX, uint LY,
  float *DPRows, char *TB, string &Path);

MultiSequence *MPCFlat::AlignAlns(const MultiSequence &MSA1,
  const MultiSequence &MSA2, float *ptrScore)
	{
	return AlignAlns(MSA1, MSA2, ptrScore, false);
	}

MultiSequence *AlignRefinementScored(MPCFlat &M, const MultiSequence &MSA1,
  const MultiSequence &MSA2, float *ptrScore, bool UseRowPosts, const string *OldPath, double *Gain);

MultiSequence *MPCFlat::AlignAlns(const MultiSequence &MSA1,
  const MultiSequence &MSA2, float *ptrScore, bool UseRowPosts)
	{
	return AlignRefinementScored(*this,MSA1,MSA2,ptrScore,UseRowPosts,nullptr,nullptr);
	}

// Vectors retain capacity across all progressive and refinement joins in a run.
template<class T> static T *AlnBuffer(vector<T> &buffer, size_t count)
	{
	if (buffer.size() < count) buffer.resize(count);
	return buffer.data();
	}

struct WeightedAlnEntry
	{
	uint column;
	float prob, weight;
	WeightedAlnEntry(uint c, float p, float w) : column(c), prob(p), weight(w) {}
	// Retain both operands so the accumulation can contract exactly as in BuildPost.
	void AddTo(float *row) const { row[column] += weight*prob; }
	};

template<class Entry>
static float AlignPostRows(MPCFlat &M, const MultiSequence &MSA1, const MultiSequence &MSA2,
  vector<vector<Entry>> &buckets, float *row, char *tb, string &path)
	{
	const uint nx = MSA1.GetColCount(), ny = MSA2.GetColCount();
	const uint n1 = MSA1.GetSeqCount(), n2 = MSA2.GetSeqCount();
	vector<vector<uint>> xcols(n1), ycols(n2);
	vector<uint> yid(n2);
	for (uint j = 0; j < n2; ++j)
		{
		MSA2.GetSequence(j)->GetPosToCol(ycols[j]);
		yid[j] = M.GetMyInputSeqIndex(MSA2.GetLabelStr(j));
		}
	struct PairRows { const MySparseMx *mx; bool forward; };
	vector<PairRows> pairs;
	uint64 entries = 0;
	for (uint i = 0; i < n1; ++i)
		{
		MSA1.GetSequence(i)->GetPosToCol(xcols[i]);
		const uint x = M.GetMyInputSeqIndex(MSA1.GetLabelStr(i));
		for (uint y : yid)
			{
			const auto &mx = M.GetSparsePost(M.GetPairIndex(min(x,y),max(x,y)));
			pairs.push_back({&mx,x < y});
			entries += mx.m_Offsets[mx.m_LX];
			}
		}
	// For large profiles, partition the output rows so repeated contributions
	// from many sequence pairs need only a stripe of temporary buckets.
	const uint stripe = uint(min<uint64>(nx,max<uint64>(1,uint64(nx)*262144/max<uint64>(1,entries))));
	if (buckets.size() < stripe) buckets.resize(stripe);
	const size_t width = size_t(ny)+1;
	float *post = AlnBuffer(M.m_AlnPost,ny);
	std::fill_n(post,ny,0.0f);
	std::fill_n(row,width,0.0f);
	std::memset(tb,'Y',width);
	for (uint lo = 0; lo < nx;)
		{
		const uint hi = lo + min(stripe,nx-lo);
		for (uint i = 0; i < n1; ++i)
			{
			const auto &xc = xcols[i];
			const uint first = uint(std::lower_bound(xc.begin(),xc.end(),lo)-xc.begin());
			const uint last = uint(std::lower_bound(xc.begin()+first,xc.end(),hi)-xc.begin());
			if (first == last) continue;
			for (uint j = 0; j < n2; ++j)
				{
				const auto &pair = pairs[size_t(i)*n2+j];
				const auto &mx = *pair.mx;
				const auto &yc = ycols[j];
				const float weight = M.m_Weights[i]*M.m_Weights[j];
				if (pair.forward)
					{
					for (uint x = first; x < last; ++x)
						{
						auto &bucket = buckets[xc[x]-lo];
						for (uint k = mx.m_Offsets[x]; k < mx.m_Offsets[x+1]; ++k)
							bucket.emplace_back(yc[mx.GetCol_Offset(k)],mx.GetProb_Offset(k),weight);
						}
					}
				else
					{
					for (uint y = 0; y < mx.m_LX; ++y)
						{
						const uint begin = mx.m_Offsets[y], end = mx.m_Offsets[y+1];
						if (begin == end || mx.GetCol_Offset(end-1) < first) continue;
						for (uint k = begin; k < end; ++k)
							{
							const uint x = mx.GetCol_Offset(k);
							if (x >= last) break;
							if (x >= first) buckets[xc[x]-lo].emplace_back(yc[y],mx.GetProb_Offset(k),weight);
							}
						}
					}
				}
			}
		for (uint r = lo; r < hi; ++r)
			{
			auto &bucket = buckets[r-lo];
			for (const auto &e : bucket) e.AddTo(post);
			alnrow::StepRow<true>(post,ny,row,tb+(size_t(r)+1)*width);
			for (const auto &e : bucket) post[e.column] = 0;
			bucket.clear();
			}
		lo = hi;
		}
	TraceBackFlat(tb,nx,ny,path);
	return row[ny];
	}

static float AlignPost(MPCFlat &M, const MultiSequence &MSA1, const MultiSequence &MSA2,
  bool UseRowPosts, const string *OldPath, double *Gain, string &Path)
	{
	const uint ColCount1 = MSA1.GetColCount();
	const uint ColCount2 = MSA2.GetColCount();
	const size_t cells = size_t(GetPostSize(ColCount1,ColCount2));
	float *DPRows = AlnBuffer(M.m_AlnDPRows,size_t(ColCount2)+1);
	char *TB = AlnBuffer(M.m_AlnTB,size_t(GetTBSize(ColCount1,ColCount2)));
	// For many sequence pairs, a contiguous posterior avoids repeated
	// sparse scans and bucket writes. Bound its extra storage at 4 MiB.
	const uint64 Pairs = uint64(MSA1.GetSeqCount())*MSA2.GetSeqCount();
	const size_t DenseLimit = Pairs >= 32 ? 1024u*1024u : 256u*256u;
	if (!UseRowPosts && !OldPath && cells > DenseLimit)
		{
		if (std::all_of(M.m_Weights.begin(),M.m_Weights.end(),[](float w) { return w == 1.0f; }))
			return AlignPostRows(M,MSA1,MSA2,M.m_AlnBuckets,DPRows,TB,Path);
		vector<vector<WeightedAlnEntry>> buckets;
		return AlignPostRows(M,MSA1,MSA2,buckets,DPRows,TB,Path);
		}
	float *Post = AlnBuffer(M.m_AlnPost,max(size_t(1),cells));
	if (UseRowPosts)
		M.BuildRefinementPost(MSA1, MSA2, Post);
	else
		M.BuildPost(MSA1, MSA2, Post);

	const float Score = CalcAlnFlat(Post, ColCount1, ColCount2, DPRows, TB, Path);
	if (OldPath)
		{
		auto crossScore = [&](const string &merge)
			{
			uint i=0,j=0;
			double sum=0;
			for (char step : merge)
				{
				if (step=='B') sum+=Post[size_t(i)*ColCount2+j];
				if (step!='Y') ++i;
				if (step!='X') ++j;
				}
			asserta(i==ColCount1 && j==ColCount2);
			return sum;
			};
		const double before=crossScore(*OldPath),after=crossScore(Path);
		*Gain=std::fabs(after-before)/max(1.0,before);
		}
	return Score;
	}

MultiSequence *AlignRefinementScored(MPCFlat &M, const MultiSequence &MSA1,
  const MultiSequence &MSA2, float *ptrScore, bool UseRowPosts, const string *OldPath, double *Gain)
	{
	const uint SeqCount1 = MSA1.GetSeqCount(), SeqCount2 = MSA2.GetSeqCount();
	const uint SeqCount = M.GetSeqCount();
	if (SIZE(M.m_Weights) != SeqCount)
		M.m_Weights.assign(SeqCount,1.0f);
	string Path;
	float Score = AlignPost(M,MSA1,MSA2,UseRowPosts,OldPath,Gain,Path);
	if (ptrScore) *ptrScore = Score;

	MultiSequence *result = new MultiSequence();
	for (uint SeqIndex1 = 0; SeqIndex1 < SeqCount1; ++SeqIndex1)
		{
		const Sequence *InputRow = MSA1.GetSequence(SeqIndex1);
		Sequence *AlignedRow = InputRow->AddGapsPath(Path, 'X');
		result->AddSequence(AlignedRow, true);
		}

	for (uint SeqIndex2 = 0; SeqIndex2 < SeqCount2; ++SeqIndex2)
		{
		const Sequence *InputRow = MSA2.GetSequence(SeqIndex2);
		Sequence *AlignedRow = InputRow->AddGapsPath(Path, 'Y');
		result->AddSequence(AlignedRow, true);
		}

	return result;
	}

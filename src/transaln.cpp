#include "muscle.h"
#include "transaln.h"
#include "uclust.h"
#include <iterator>

/***
PWPath:
	Pair-wise path Fresh + MSASeq {XYB}

MSAPath:
	Length = columns in MSA
	Path MSASeq to columns in MSA {MG}

TPath1:
	Fresh sequence F to MSA columns
	Length = columns in MSA plus nr. inserts in F {FGgI}
		F = fresh letter
		G = gap in F in pair-wise alignment
		I = insert in F in pair-wise alignment
		g = gap because MSA seq has gap in MSA

TPath2:
	Fresh sequence F to expanded MSA columns
	Length = columns in expanded MSA {FGgIi}
		F = fresh letter
		G = gap in F in pair-wise alignment
		g = gap because MSA seq has gap in MSA
		I = insert in F in pair-wise alignment
		i = padding insert because longer insert in other fresh sequence

MPath:
	MSA to expanded MSA
	Length = columns in expanded MSA {Mi}
		M = MSA column
		i = padding insert
***/

void TransAln::LogMe() const
	{
	Log("\n");
	Log("Pair-wise alignments:\n");
	const uint FreshCount = GetFreshCount();
	for (uint FreshIndex = 0; FreshIndex < FreshCount; ++FreshIndex)
		{
		const Sequence &FreshSeq = GetFreshSeq(FreshIndex);
		const uint MSAIndex = GetMSAIndex(FreshIndex);
		Sequence *UngappedMSASeq = GetMSASeq(MSAIndex).CopyDeleteGaps();
		const string &PWPath = GetPWPath(FreshIndex);
		LogAln(FreshSeq, *UngappedMSASeq, PWPath);
		DeleteSequence(UngappedMSASeq);
		}

	Log("\n");
	Log("MSAPaths:\n");
	const uint MSACount = GetMSACount();
	for (uint MSAIndex = 0; MSAIndex < MSACount; ++MSAIndex)
		{
		string MSAPath;
		MakeMSAPath(MSAIndex, MSAPath);
		const string &MSALabel = GetMSALabel(MSAIndex);
		Log("%s", MSAPath.c_str());
		Log("  >%s", MSALabel.c_str());
		Log("\n");
		}

	Log("\n");
	Log("MaxInserts:\n");
	uint M = 0;
	for (uint Col = 0; Col < SIZE(m_MSAColToMaxInserts); ++Col)
		{
		uint n = m_MSAColToMaxInserts[Col];
		if (n > 0)
			{
			Log(" [%u]=%u", Col, n);
			++M;
			}
		}
	Log(" (%u)\n", M);
	Log("ExtendedColCount = %u\n", m_ExtendedMSAColCount);
	Log("\n");

	Log("\n");
	Log("TPaths1:\n");
	for (uint i = 0; i < FreshCount; ++i)
		{
		string Path1;
		MakeTPath1(i, Path1);
		const string &FreshLabel = GetFreshLabel(i);
		Log("%s", Path1.c_str());
		Log("  >%s", FreshLabel.c_str());
		Log("\n");
		}

	for (uint i = 0; i < FreshCount; ++i)
		LogTPath1Aln(i);

	Log("\n");
	Log("TPaths2:\n");
	for (uint i = 0; i < FreshCount; ++i)
		{
		string Path2;
		MakeTPath2(i, Path2);
		const string &FreshLabel = GetFreshLabel(i);
		Log("%s", Path2.c_str());
		Log("  >%s", FreshLabel.c_str());
		Log("\n");
		}
	Log("\n");
	Log("MPath\n");
	string MPath;
	MakeMPath(MPath);
	Log("%s\n", MPath.c_str());

	for (uint i = 0; i < FreshCount; ++i)
		LogTPath2Aln(i, true);

	Log("\n");
	for (uint i = 0; i < MSACount; ++i)
		LogMPathAln(i, false);
	for (uint i = 0; i < FreshCount; ++i)
		LogTPath2Aln(i, false);
	}

uint TransAln::GetFreshCount() const
	{
	return SIZE(m_FreshRows);
	}

uint TransAln::GetMSACount() const
	{
	asserta(m_MSA != 0);
	return m_MSA->GetSeqCount();
	}

uint TransAln::GetMSAIndex(uint FreshIndex) const
	{
	asserta(FreshIndex < GetFreshCount());
	return m_FreshRows[FreshIndex].MSAIndex;
	}

const string &TransAln::GetPWPath(uint FreshIndex) const
	{
	asserta(FreshIndex < GetFreshCount());
	return *m_FreshRows[FreshIndex].Path;
	}

const string &TransAln::GetMSALabel(uint MSAIndex) const
	{
	const Sequence &Seq = GetMSASeq(MSAIndex);
	return Seq.GetLabel();
	}

const string &TransAln::GetFreshLabel(uint FreshIndex) const
	{
	const Sequence &Seq = GetFreshSeq(FreshIndex);
	return Seq.GetLabel();
	}

const Sequence &TransAln::GetMSASeq(uint MSAIndex) const
	{
	asserta(m_MSA != 0);
	const Sequence *Seq = m_MSA->GetSequence(MSAIndex);
	asserta(Seq != 0);
	return *Seq;
	}

const Sequence &TransAln::GetFreshSeq(uint FreshIndex) const
	{
	asserta(FreshIndex < GetFreshCount());
	return *m_FreshRows[FreshIndex].Seq;
	}

uint TransAln::GetUngappedMSASeqLength(uint MSAIndex) const
	{
	return SIZE(m_PosToCol[MSAIndex]);
	}

uint TransAln::GetFreshSeqLength(uint FreshIndex) const
	{
	const Sequence &Seq = GetFreshSeq(FreshIndex);
	uint L = Seq.GetLength();
	return L;
	}

void TransAln::MakeTPath1(uint FreshIndex, string &Path1) const
	{
	Path1.clear();

	const uint MSAColCount = GetMSAColCount();
	const uint MSAIndex = GetMSAIndex(FreshIndex);
	const string &PWPath = GetPWPath(FreshIndex);
	string MSAPath;
	MakeMSAPath(MSAIndex, MSAPath);
	const uint FreshL = GetFreshSeqLength(FreshIndex);
	const uint UL = GetUngappedMSASeqLength(MSAIndex);

	const uint PWColCount = SIZE(PWPath);
	uint NF = 0;
	uint NG = 0;
	uint NI = 0;
	uint Ng = 0;
	uint MSACol = 0;
	for (uint PWCol = 0; PWCol < PWColCount; ++PWCol)
		{
		char c = PWPath[PWCol];
		if (c == 'B' || c == 'Y')
			{
			while (MSAPath[MSACol] == 'G')
				{
				++MSACol;
				Path1 += 'g';
				++Ng;
				}
			}

		switch (c)
			{
		case 'B':
			Path1 += 'F';
			++NF;
			++MSACol;
			break;

		case 'X':
			Path1 += 'I';
			++NI;
			break;

		case 'Y':
			Path1 += 'G';
			++NG;
			++MSACol;
			break;

		default:
			asserta(false);
			}
		}

	while (MSACol < MSAColCount)
		{
		asserta(MSAPath[MSACol] == 'G');
		++MSACol;
		Path1 += 'g';
		++Ng;
		}

	asserta(NF + NG + Ng == MSAColCount);
	asserta(NF + NI == FreshL);
	asserta(NF + NG == UL);
	}

void TransAln::MakeMSAPath(uint MSAIndex, string &MSAPath) const
	{
	MSAPath.clear();
	const Sequence &MSASeq = GetMSASeq(MSAIndex);
	const byte *ByteSeq = MSASeq.GetBytePtr();
	asserta(MSASeq.GetLength() == m_MSAColCount);
	for (uint Col = 0; Col < m_MSAColCount; ++Col)
		{
		byte c = ByteSeq[Col];
		if (c == '-')
			MSAPath += 'G';
		else
			MSAPath += 'M';
		}
	}

void TransAln::MakeMPath(string &MPath) const
	{
	MPath.clear();
	asserta(SIZE(m_MSAColToMaxInserts) == m_MSAColCount + 1);
	for (uint Col = 0; Col <= m_MSAColCount; ++Col)
		{
		uint Ins = m_MSAColToMaxInserts[Col];
		for (uint i = 0; i < Ins; ++i)
			MPath += 'i';
		if (Col < m_MSAColCount)
			MPath += 'M';
		}
	}

void TransAln::Init(const MultiSequence &MSA,
  const MultiSequence &FreshSeqs,
  const vector<uint> &FreshIndexToMSAIndex,
  const vector<string> &PWPaths)
	{
	const uint FreshCount = FreshSeqs.GetSeqCount();
	asserta(FreshIndexToMSAIndex.size() == FreshCount && PWPaths.size() == FreshCount);
	vector<FreshRow> Rows;
	Rows.reserve(FreshCount);
	for (uint i = 0; i < FreshCount; ++i)
		Rows.push_back({FreshSeqs.GetSequence(i), FreshIndexToMSAIndex[i], &PWPaths[i]});
	InitProjection(MSA, std::move(Rows));
	m_FreshSeqs = &FreshSeqs;
	m_FreshIndexToMSAIndex = &FreshIndexToMSAIndex;
	m_PWPaths = &PWPaths;
	}

// X consumes fresh letters at the boundary after the last consumed backbone
// residue, before even the first gap preceding the next residue.
template<class Match, class Insert>
static void WalkFreshPath(const TransAln::FreshRow &Row, const vector<uint> &Columns,
  uint MSACols, Match match, Insert insert)
	{
	const string &Path = *Row.Path;
	uint RefPos = 0, FreshPos = 0, Boundary = 0, Gaps = 0;
	for (size_t p = 0; p < Path.size();)
		{
		const char op = Path[p++];
		if (op == 'X')
			{
			const size_t Begin = p-1;
			while (p < Path.size() && Path[p] == 'X') ++p;
			const uint Count = uint(p-Begin);
			insert(Boundary, FreshPos, Count);
			FreshPos += Count;
			}
		else
			{
			asserta((op == 'B' || op == 'Y') && RefPos < Columns.size());
			const uint Col = Columns[RefPos++];
			Gaps += Col-Boundary;
			Boundary = Col+1;
			if (op == 'B') match(Col, FreshPos++);
			}
		}
	Gaps += MSACols-Boundary;
	// RefPos = NF+NG, FreshPos = NF+NI, and Gaps includes trailing MSA gaps.
	asserta(RefPos+Gaps == MSACols && FreshPos == Row.Seq->GetLength() && RefPos == Columns.size());
	}

void TransAln::InitProjection(const MultiSequence &MSA, vector<FreshRow> Rows)
	{
	m_FreshSeqs = nullptr;
	m_FreshIndexToMSAIndex = nullptr;
	m_PWPaths = nullptr;
	m_Columns.clear();
	m_MSA = &MSA;
	m_ExtendedMSA = nullptr;
	m_MSAColCount = MSA.GetColCount();
	m_FreshRows = std::move(Rows);
	const uint N = MSA.GetSeqCount();
	m_PosToCol.resize(N);
	const uint Threads = omp_in_parallel() ? 1u : GetRequestedThreadCount();
#pragma omp parallel for num_threads(Threads) if(Threads > 1 && N >= 256) schedule(static)
	for (int64_t i = 0; i < N; ++i)
		{
		const Sequence &Seq = *MSA.GetSequence(uint(i));
		asserta(Seq.GetLength() == m_MSAColCount);
		Seq.GetPosToCol(m_PosToCol[i]);
		}
	SetMaxInserts();
	}

void TransAln::SetMaxInserts()
	{
	const uint N = GetFreshCount();
	const uint Threads = omp_in_parallel() ? 1u : min(GetRequestedThreadCount(), max(1u, N));
	const size_t Bounds = size_t(m_MSAColCount)+1;
	vector<vector<uint>> Local(Threads);
#pragma omp parallel num_threads(Threads) if(Threads > 1)
		{
		auto &MaxIns = Local[omp_get_thread_num()];
		MaxIns.assign(Bounds, 0);
#pragma omp for schedule(static)
		for (int64_t i = 0; i < N; ++i)
			{
			const auto &Row = m_FreshRows[i];
			asserta(Row.MSAIndex < m_PosToCol.size());
			WalkFreshPath(Row, m_PosToCol[Row.MSAIndex], m_MSAColCount, [](uint, uint) {},
			  [&](uint col, uint, uint count) { MaxIns[col] = max(MaxIns[col], count); });
			}
		}
	m_MSAColToMaxInserts.swap(Local[0]);
	for (uint t = 1; t < Threads; ++t)
		for (size_t c = 0; c < Local[t].size(); ++c)
			m_MSAColToMaxInserts[c] = max(m_MSAColToMaxInserts[c], Local[t][c]);
	m_InsertStart.resize(Bounds);
	uint64 End = 0;
	for (size_t c = 0; c < Bounds; ++c)
		{
		m_InsertStart[c] = uint(End);
		End += uint64(m_MSAColToMaxInserts[c]) + (c < m_MSAColCount);
		asserta(End <= UINT_MAX);
		}
	m_ExtendedMSAColCount = uint(End);
	}

void TransAln::MakeTPath2(uint FreshIndex, string &Path2) const
	{
	Path2.clear();
	Path2.reserve(m_ExtendedMSAColCount);
	asserta(SIZE(m_MSAColToMaxInserts) == m_MSAColCount + 1);
	string Path1;
	MakeTPath1(FreshIndex, Path1);
	uint MSACol = 0;
	uint InsertCount = 0;
	for (char c : Path1)
		{
		if (c == 'I')
			{
			Path2 += c;
			++InsertCount;
			continue;
			}

		asserta(c == 'F' || c == 'G' || c == 'g');
		asserta(MSACol < m_MSAColCount);
		const uint MaxInserts = m_MSAColToMaxInserts[MSACol];
		asserta(InsertCount <= MaxInserts);
		// MakeMPath places all insertion slots before their backbone column.
		if (InsertCount < MaxInserts)
			Path2.append(MaxInserts - InsertCount, 'i');
		Path2 += c;
		++MSACol;
		InsertCount = 0;
		}

	asserta(MSACol == m_MSAColCount);
	const uint TrailingMax = m_MSAColToMaxInserts[MSACol];
	asserta(InsertCount <= TrailingMax);
	Path2.append(TrailingMax - InsertCount, 'i');
	asserta(SIZE(Path2) == m_ExtendedMSAColCount);
	}

void TransAln::LogTPath1Aln(uint FreshIndex) const
	{
	string TPath1;
	MakeTPath1(FreshIndex, TPath1);
	const uint MSAIndex = GetMSAIndex(FreshIndex);
	const Sequence &F = GetFreshSeq(FreshIndex);
	Sequence *U = GetMSASeq(MSAIndex).CopyDeleteGaps();
	const uint FL = F.GetLength();
	const uint UL = U->GetLength();
	const string &FLabel = GetFreshLabel(FreshIndex);
	const string &ULabel = GetMSALabel(MSAIndex);
	const byte *Fb = F.GetBytePtr();
	const byte *Ub = U->GetBytePtr();
	const uint ColCount = SIZE(TPath1);
	uint FPos = 0;
	uint UPos = 0;
	string FRow;
	string URow;
	for (uint Col = 0; Col < ColCount; ++Col)
		{
		char c = TPath1[Col];
		switch (c)
			{
		case 'F':
			{
			char f = Fb[FPos];
			char u = Ub[UPos];
			FRow += f;
			URow += u;
			++FPos;
			++UPos;
			break;
			}

		case 'G':
			{
			char u = Ub[UPos];
			FRow += '-';
			URow += u;
			++UPos;
			break;
			}

		case 'I':
			{
			char f = Fb[FPos];
			FRow += f;
			URow += '.';
			++FPos;
			break;
			}

		case 'g':
			{
			FRow += '.';
			URow += '.';
			break;
			}
			}
		}
	Log("\n");
	Log("%s\n", TPath1.c_str());
	Log("%s  >%s\n", FRow.c_str(), FLabel.c_str());
	Log("%s  >%s\n", URow.c_str(), ULabel.c_str());
	asserta(FPos == FL);
	asserta(UPos == UL);
	DeleteSequence(U);
	}

void TransAln::LogTPath2Aln(uint FreshIndex, bool WithPath) const
	{
	string TPath2;
	MakeTPath2(FreshIndex, TPath2);
	const uint MSAIndex = GetMSAIndex(FreshIndex);
	const Sequence &F = GetFreshSeq(FreshIndex);
	Sequence *U = GetMSASeq(MSAIndex).CopyDeleteGaps();
	const uint FL = F.GetLength();
	const uint UL = U->GetLength();
	const string &FLabel = GetFreshLabel(FreshIndex);
	const string &ULabel = GetMSALabel(MSAIndex);
	const byte *Fb = F.GetBytePtr();
	const byte *Ub = U->GetBytePtr();
	const uint ColCount = SIZE(TPath2);
	uint FPos = 0;
	uint UPos = 0;
	string FRow;
	string URow;
	for (uint Col = 0; Col < ColCount; ++Col)
		{
		char c = TPath2[Col];
		switch (c)
			{
		case 'F':
			{
			char f = Fb[FPos];
			char u = Ub[UPos];
			FRow += f;
			URow += u;
			++FPos;
			++UPos;
			break;
			}

		case 'G':
			{
			char u = Ub[UPos];
			FRow += '-';
			URow += u;
			++UPos;
			break;
			}

		case 'I':
			{
			char f = Fb[FPos];
			FRow += f;
			URow += '.';
			++FPos;
			break;
			}

		case 'g':
			{
			FRow += '.';
			URow += '.';
			break;
			}

		case 'i':
			{
			FRow += '.';
			URow += '.';
			break;
			}
			}
		}
	if (WithPath)
		{
		Log("\n");
		Log("%s\n", TPath2.c_str());
		}
	Log("%s  [F] >%s\n", FRow.c_str(), FLabel.c_str());
	Log("%s  [U] >%s\n", URow.c_str(), ULabel.c_str());
	asserta(FPos == FL);
	asserta(UPos == UL);
	DeleteSequence(U);
	}

void TransAln::LogMPathAln(uint MSAIndex, bool WithPath) const
	{
	const Sequence &M = GetMSASeq(MSAIndex);
	const byte *Mb = M.GetBytePtr();
	string MPath;
	MakeMPath(MPath);
	const uint ColCount = SIZE(MPath);
	const string &MLabel = GetMSALabel(MSAIndex);
	uint MSACol = 0;
	string MRow;
	for (uint Col = 0; Col < ColCount; ++Col)
		{
		char c = MPath[Col];
		switch (c)
			{
		case 'M':
			{
			MRow += Mb[MSACol];
			++MSACol;
			break;
			}

		case 'i':
			{
			MRow += '.';
			break;
			}
			}
		}
	if (WithPath)
		{
		Log("\n");
		Log("%s\n", MPath.c_str());
		}
	Log("%s  [M] >%s\n", MRow.c_str(), MLabel.c_str());
	asserta(MSACol == m_MSAColCount);
	}

template<class Put>
void TransAln::WalkProjection(uint RowIndex, Put put) const
	{
	auto backbone = [&](uint col) { return m_InsertStart[col] + m_MSAColToMaxInserts[col]; };
	const uint N = GetMSACount();
	if (RowIndex < N)
		{
		const char *Seq = GetMSASeq(RowIndex).GetCharPtr();
		for (uint col : m_PosToCol[RowIndex]) put(backbone(col), Seq[col]);
		}
	else
		{
		const auto &Row = m_FreshRows[RowIndex-N];
		const char *Seq = Row.Seq->GetCharPtr();
		WalkFreshPath(Row, m_PosToCol[Row.MSAIndex], m_MSAColCount,
		  [&](uint col, uint pos) { put(backbone(col), Seq[pos]); },
		  [&](uint col, uint pos, uint count)
			{
			const uint start = m_InsertStart[col];
			for (uint k = 0; k < count; ++k) put(start+k, Seq[pos+k]);
			});
		}
	}

void TransAln::PlaceResidues(uint Row, uint FirstCol, uint ColCount, char *Dest, bool Wrap) const
	{
	auto put = [&](uint Col, char Letter)
		{
		const uint i = Col-FirstCol;
		if (i < ColCount) Dest[size_t(i) + (Wrap ? i/80 : 0)] = Letter;
		};
	if (m_Columns.empty())
		return WalkProjection(Row, put);

	// Keep the original character, including case and ambiguous letters.
	// Only backbone rows have gaps in their source sequence.
	const uint N = GetMSACount();
	const char *Seq = (Row < N ? GetMSASeq(Row) : GetFreshSeq(Row-N)).GetCharPtr();
	const auto &Cols = m_Columns[Row];
	for (uint i = 0; i < Cols.size(); ++i)
		put(Cols[i], Seq[Row < N ? m_PosToCol[Row][i] : i]);
	}

void TransAln::RenderRow(uint Row, uint FirstCol, uint ColCount, char *Dest, bool Wrap) const
	{
	asserta(FirstCol <= m_ExtendedMSAColCount && ColCount <= m_ExtendedMSAColCount-FirstCol);
	if (ColCount == 0) return;
	const size_t Lines = Wrap ? (size_t(ColCount)+79)/80 : 0;
	std::fill_n(Dest, size_t(ColCount)+Lines, '-');
	for (size_t line = 0; line < Lines; ++line)
		Dest[min(size_t(ColCount), (line+1)*80)+line] = '\n';
	PlaceResidues(Row, FirstCol, ColCount, Dest, Wrap);
	}

Sequence *TransAln::ExtendFreshSeq(uint FreshIndex) const
	{
	Sequence *Seq = Sequence::NewSequence();
	const Sequence &FreshSeq = GetFreshSeq(FreshIndex);
	Seq->m_Label = FreshSeq.m_Label;
	Seq->m_GSI = FreshSeq.m_GSI;
	Seq->m_CharVec.resize(m_ExtendedMSAColCount);
	RenderRow(GetMSACount()+FreshIndex, 0, m_ExtendedMSAColCount, Seq->m_CharVec.data(), false);
	return Seq;
	}

Sequence *TransAln::ExtendMSASeq(uint MSAIndex) const
	{
	Sequence *Seq = Sequence::NewSequence();
	const Sequence &MSASeq = GetMSASeq(MSAIndex);
	Seq->m_Label = MSASeq.m_Label;
	Seq->m_GSI = MSASeq.m_GSI;
	Seq->m_CharVec.resize(m_ExtendedMSAColCount);
	RenderRow(MSAIndex, 0, m_ExtendedMSAColCount, Seq->m_CharVec.data(), false);
	return Seq;
	}

void TransAln::MakeExtendedMSA()
	{
	const uint MSACount = GetMSACount();
	const uint Count = MSACount + GetFreshCount();
	m_ExtendedMSA = new MultiSequence;
	m_ExtendedMSA->m_Seqs.resize(Count);
	m_ExtendedMSA->m_Owners.assign(Count, true);
	const uint Threads = omp_in_parallel() ? 1u : GetRequestedThreadCount();
#pragma omp parallel for num_threads(Threads) if(Count >= 256 && Threads > 1) schedule(static)
	for (int64_t i = 0; i < Count; ++i)
		m_ExtendedMSA->m_Seqs[i] = i < MSACount ? ExtendMSASeq(uint(i)) : ExtendFreshSeq(uint(i)-MSACount);
	}

static constexpr int ProjectionOpen = 250;

static void ProjectionScores(int Score[][21], int MatchBonus)
	{
	extern float Blosum62_sij[20][20];
	for (uint a = 0; a <= 20; ++a)
		for (uint b = 0; b <= 20; ++b)
			Score[a][b] = MatchBonus + (a == 20 || b == 20 ? -100 : int(std::lround(100*Blosum62_sij[a][b])));
	}

static vector<vector<uint>> ProjectionGroups(const vector<vector<OverlapHit>> &Neighbors)
	{
	const uint N = SIZE(Neighbors);
	vector<uint> Parent(N), Size(N, 1);
	for (uint i = 0; i < N; ++i) Parent[i] = i;
	auto root = [&](uint i)
		{
		while (i != Parent[i]) i = Parent[i] = Parent[Parent[i]];
		return i;
		};
	for (uint i = 0; i < N; ++i)
		for (const auto &hit : Neighbors[i])
			{
			// The overlap score is 2^23 times the Dice coefficient.
			// Link rows sharing at least a quarter of their 5-mers.
			if (UINT_MAX-hit.first < (1u << 23)/4) break;
			// Match the component bound of the overlap forest.
			uint a = root(i), b = root(hit.second);
			if (a == b || Size[a]+Size[b] > 128) continue;
			if (Size[a] < Size[b]) std::swap(a, b);
			Size[a] += Size[b];
			Parent[b] = a;
			}
	vector<vector<uint>> Groups(N);
	for (uint i = 0; i < N; ++i) Groups[root(i)].push_back(i);
	return Groups;
	}

struct ProjectionSite
	{
	int Value[21] = {};
	int Total = 0;
	};

// Expected substitution score against a whole column. Gaps contribute
// zero. Use fixed point for the number of independent rows it represents.
static constexpr uint RowUnit = 256;

static vector<ProjectionSite> ColumnScores(const vector<vector<byte>> &Letters,
  const vector<vector<uint>> &Columns, uint Width, const int Score[][21], uint Weight)
	{
	const uint N = SIZE(Letters);
	vector<ProjectionSite> Profile(Width);
	for (uint i = 0; i < N; ++i)
		for (uint k = 0; k < Columns[i].size(); ++k)
			{
			auto &s = Profile[Columns[i][k]];
			++s.Total;
			if (Weight) ++s.Value[Letters[i][k]];
			}
	if (!Weight) return Profile;
	for (auto &s : Profile)
		{
		const auto Counts = s;
		for (uint a = 0; a <= 20; ++a)
			{
			int64_t sum = 0;
			for (uint b = 0; b <= 20; ++b)
				sum += int64_t(Counts.Value[b])*Score[b][a];
			s.Value[a] = int(sum*Weight/N/RowUnit);
			}
		}
	return Profile;
	}

// Moving each group as a profile preserves the residue pairs within it.
static void PlaceProfiles(const vector<vector<byte>> &Letters,
  vector<vector<uint>> &Columns, uint Width, const vector<vector<OverlapHit>> &Neighbors)
	{
	const uint N = SIZE(Letters);
	const auto Groups = ProjectionGroups(Neighbors);
	// A matched site avoids one gap opening between the two profiles.
	int Score[21][21];
	ProjectionScores(Score, ProjectionOpen);
	const auto Profile = ColumnScores(Letters, Columns, Width, Score, RowUnit);
	constexpr int Stay = 50;
	vector<uint> Core;
	for (uint c = 0; c < Width; ++c)
		if (uint64(Profile[c].Total)*4 >= N) Core.push_back(c);
#pragma omp parallel num_threads(GetRequestedThreadCount())
		{
		vector<ProjectionSite> Local(Width);
		vector<uint> Used, Target, Map(Width);
		vector<int64_t> Best;
		vector<byte> Trace;
#pragma omp for schedule(dynamic, 16)
		for (int64_t g = 0; g < N; ++g)
			{
			const auto &Group = Groups[g];
			if (Group.empty()) continue;
			Used.clear();
			for (uint i : Group)
				for (uint k = 0; k < Columns[i].size(); ++k)
					{
					const uint c = Columns[i][k];
					auto &s = Local[c];
					if (!s.Total) Used.push_back(c);
					++s.Total;
					++s.Value[Letters[i][k]];
					}
			std::sort(Used.begin(), Used.end());
			Target.clear();
			std::set_union(Used.begin(), Used.end(), Core.begin(), Core.end(), std::back_inserter(Target));
			const size_t stride = Target.size()-Used.size()+1;
			// Map the ordered group columns into their original slots
			// and the shared core. Each DP step places a whole column
			// or skips a target, so no two group columns can collide.
			Best.assign(stride, 0);
			Trace.resize(stride*Used.size());
			for (uint r = 0; r < Used.size(); ++r)
				{
				const uint c = Used[r];
				const auto &s = Local[c];
				for (size_t k = 0; k < stride; ++k)
					{
					const uint d = Target[r+k];
					int score = d == c ? Stay*s.Total : 0;
					for (uint a = 0; a <= 20; ++a)
						score += s.Value[a]*Profile[d].Value[a];
					const int64_t v = Best[k] + score;
					const bool skip = k && Best[k-1] > v;
					Best[k] = skip ? Best[k-1] : v;
					Trace[r*stride+k] = skip;
					}
				}
			size_t k = stride-1;
			for (size_t r = Used.size(); r-- > 0; )
				{
				while (Trace[r*stride+k]) --k;
				Map[Used[r]] = Target[r+k];
				Local[Used[r]] = {};
				}
			for (uint i : Group)
				for (uint &c : Columns[i]) c = Map[c];
			}
		}
	}

// Place every residue in order in the union of the row's original slots
// and its neighbours' slots. Process rows with strong overlap support
// first. Freeze the profile within each block, so only the ranking and
// not the OpenMP scheduling determines which coordinates are visible.
static void RefineLocalColumns(const vector<vector<byte>> &Letters,
  vector<vector<uint>> &Columns, uint &Width,
  const vector<vector<OverlapHit>> &Neighbors, int Occupancy, int EndOpen, uint Missing)
	{
	const uint N = SIZE(Letters);
	vector<pair<uint, uint>> Order;
	Order.reserve(N);
	for (uint i = 0; i < N; ++i)
		{
		uint support = 0;
		for (const auto &hit : Neighbors[i]) support += UINT_MAX-hit.first;
		Order.push_back({UINT_MAX-support, i});
		}
	std::sort(Order.begin(), Order.end());
	auto Reference = Columns;
	// Scores in hundredths of a bit. A match replaces two residue-gap
	// comparisons, and keeping the current coordinate earns a small prior.
	constexpr int Stay = 20;
	int Score[21][21];
	ProjectionScores(Score, 75);
	const auto Global = ColumnScores(Letters, Columns, Width, Score, Missing);

	const uint Threads = GetRequestedThreadCount();
#pragma omp parallel num_threads(Threads)
		{
		struct ProfileCol
			{
			int Weight = 0, Prior = 0;
			int Match[21] = {};
			};
		vector<ProfileCol> Profile(Width);
		vector<uint> Used, Target;
		vector<int64_t> Best;
		vector<byte> Trace;
		constexpr uint Blocks = 8;
		for (uint block = 0; block < Blocks; ++block)
			{
			const int64_t lo = int64_t(N)*block/Blocks, hi = int64_t(N)*(block+1)/Blocks;
#pragma omp for schedule(dynamic, 16)
			for (int64_t u = lo; u < hi; ++u)
				{
				const uint i = Order[u].second;
				const auto &Source = Reference[i];
				Used.clear();
				int Total = 0;
				for (const auto &hit : Neighbors[i])
					{
					const uint j = hit.second;
					// Bound the traceback area by the member matrix budget.
					if (!UClust::FitsMemberDP(SIZE(Source), SIZE(Used)+SIZE(Reference[j]))) break;
					const int weight = 1 + int((UINT_MAX-hit.first) >> 16);
					Total += weight;
					for (uint k = 0; k < Reference[j].size(); ++k)
						{
						const uint c = Reference[j][k];
						auto &col = Profile[c];
						if (!col.Weight) Used.push_back(c);
						col.Weight += weight;
						const int *s = Score[Letters[j][k]];
						for (uint a = 0; a <= 20; ++a) col.Match[a] += weight*s[a];
						}
					}

				std::sort(Used.begin(), Used.end());
				Target.clear();
				std::set_union(Source.begin(), Source.end(), Used.begin(), Used.end(), std::back_inserter(Target));
				// Global occupancy gives common columns a modest prior even
				// when a local profile is dominated by truncated rows.
				for (uint c : Target)
					Profile[c].Prior = int(int64_t(Occupancy)*Total*Global[c].Total/N);
				// State (r,k) places the first r+1 residues in r+k+1 columns.
				// Leading columns before residue 0 are skipped freely; each
				// subsequent skipped run pays once at its first column (ProjectionOpen
				// internally, or EndOpen after the final residue).
				const size_t stride = Target.size()-Source.size()+1;
				Best.assign(stride, 0);
				Trace.resize(stride*Source.size());
				for (size_t r = 0; r < Source.size(); ++r)
					{
					const int Open = r+1 == Source.size() ? EndOpen : ProjectionOpen;
					int64_t gap = 0;
					const uint aa = Letters[i][r];
					for (size_t k = 0; k < stride; ++k)
						{
						const uint c = Target[r+k];
						const auto &col = Profile[c];
						int64_t value = Best[k] + col.Match[aa] + col.Prior +
						  Total*(Global[c].Value[aa] + (c == Source[r] ? Stay : 0));
						byte step = 0;
						if (k)
							{
							const int64_t start = Best[k-1] - Open*col.Weight;
							if (k > 1 && gap > start) step = 2;
							else gap = start;
							if (gap > value) { value = gap; step |= 1; }
							}
						Trace[r*stride+k] = step;
						Best[k] = value;
						}
					}
				size_t k = stride-1;
				for (size_t r = Source.size(); r-- > 0; )
					{
					while (Trace[r*stride+k] & 1)
						{
						while (Trace[r*stride+k] & 2) --k;
						--k;
						}
					Columns[i][r] = Target[r+k];
					}
				for (uint c : Used) Profile[c] = {};
				}
#pragma omp for schedule(static)
			for (int64_t u = lo; u < hi; ++u)
				{
				const uint i = Order[u].second;
				Reference[i] = Columns[i];
				}
			}
		}

	// Eliminate columns vacated by all rows without changing their order.
	vector<uint> Index(Width);
	for (const auto &row : Columns)
		for (uint c : row) Index[c] = 1;
	Width = 0;
	for (uint &c : Index) if (c) c = Width++;
#pragma omp parallel for num_threads(Threads) schedule(static)
	for (int64_t i = 0; i < N; ++i)
		for (uint &c : Columns[i]) c = Index[c];
	}

void TransAln::RefineProjection(uint ProfileCount)
	{
	const uint N = GetMSACount(), Count = N + GetFreshCount();
	vector<vector<byte>> Letters(Count);
	m_Columns.resize(Count);
	const uint Threads = omp_in_parallel() ? 1u : GetRequestedThreadCount();
#pragma omp parallel for num_threads(Threads) if(Threads > 1) schedule(static)
	for (int64_t i = 0; i < Count; ++i)
		{
		const uint L = i < N ? SIZE(m_PosToCol[i]) : GetFreshSeqLength(uint(i)-N);
		auto &Cols = m_Columns[i];
		auto &Codes = Letters[i];
		Cols.clear();
		Cols.reserve(L);
		Codes.reserve(L);
		WalkProjection(uint(i), [&](uint col, char letter)
			{
			Cols.push_back(col);
			Codes.push_back(byte(min(20u, uint(CharToLetter(letter)))));
			});
		}
	// A well-supported backbone gives reliable column occupancy and
	// permits terminal overhangs. Compare roots/profile to rows/root.
	const uint64 RootPairs = uint64(N)*N, RowProfiles = uint64(Count)*ProfileCount;
	const int Occupancy = RootPairs >= RowProfiles ? 50 : 40;
	const int EndOpen = RootPairs >= RowProfiles ? 0 : ProjectionOpen;

	// If a profile outgrows the local neighborhood and has fewer than
	// four independent roots, borrow global scores for the missing rows.
	constexpr uint Broad = 48;
	const uint64 Quartet = uint64(ProfileCount)*4;
	const uint Missing = Count > uint64(ProfileCount)*Broad && N < Quartet
	  ? uint((Quartet-N)*RowUnit/ProfileCount) : 0;
	RefineLocalColumns(Letters, m_Columns, m_ExtendedMSAColCount,
	  GetOverlapNeighbors(Letters, 4, Broad, 0, 1024), Occupancy, EndOpen, Missing);

	// Keep groups on their backbone when most rows are projected.
	// Revisit individual indels only for dense roots or a pooled profile.
	if (uint64(N)*4 < Count && !Missing) return;
	const auto Close = GetOverlapNeighbors(Letters, 5, 12, 1, 1024);
	if (uint64(N)*4 >= Count)
		PlaceProfiles(Letters, m_Columns, m_ExtendedMSAColCount, Close);
	RefineLocalColumns(Letters, m_Columns, m_ExtendedMSAColCount, Close, Occupancy, EndOpen, Missing);
	}

void cmd_transaln()
	{
	const string &InputFileName = opt(transaln);
	const string &RefFileName = opt(ref);
	const string &OutputFileName = opt(output);

	MultiSequence InputSeqs;
	InputSeqs.FromFASTA(InputFileName);
	const uint InputSeqCount = InputSeqs.GetSeqCount();

	MultiSequence RefMSA;
	RefMSA.FromFASTA(RefFileName);

	const uint RefSeqCount = RefMSA.GetSeqCount();
	MultiSequence UngappedRefSeqs;
	for (uint i = 0; i < RefSeqCount; ++i)
		{
		const Sequence *AlignedRefSeq = RefMSA.GetSequence(i);
		Sequence *UngappedRefSeq = AlignedRefSeq->CopyDeleteGaps();
		UngappedRefSeqs.AddSequence(UngappedRefSeq, true);
		}

	MultiSequence AllSeqs;
	for (const Sequence *Seq : InputSeqs.m_Seqs) AllSeqs.AddSequence(Seq, false);
	for (const Sequence *Seq : UngappedRefSeqs.m_Seqs) AllSeqs.AddSequence(Seq, false);
	SetGlobalInputMS(AllSeqs);
	const bool Nucleo = opt(nt) || (!opt(amino) && AllSeqs.GuessIsNucleo());
	SetAlpha(Nucleo ? ALPHA_Nucleo : ALPHA_Amino);
	InitProbcons();

	vector<string> PWPaths;
	vector<uint> FreshIndexToMSAIndex;
	for (uint InputSeqIndex = 0; InputSeqIndex < InputSeqCount; ++InputSeqIndex)
		{
		const uint RefSeqIndex = InputSeqIndex%RefSeqCount;
		FreshIndexToMSAIndex.push_back(RefSeqIndex);

		const Sequence *InputSeq = InputSeqs.GetSequence(InputSeqIndex);
		const Sequence *RefSeq = UngappedRefSeqs.GetSequence(RefSeqIndex);
		const string &InputLabel = InputSeq->m_Label;
		const string &RefLabel = RefSeq->m_Label;

		string PWPath;
		AlignPairFlat(InputLabel, RefLabel, PWPath);

		PWPaths.push_back(PWPath);
		}
	TransAln TA;
	TA.Init(RefMSA, InputSeqs, FreshIndexToMSAIndex, PWPaths);
	TA.MakeExtendedMSA();
	asserta(TA.m_ExtendedMSA != 0);
	TA.m_ExtendedMSA->WriteMFA(OutputFileName);
	delete TA.m_ExtendedMSA;
	}

#include "muscle.h"
#include "transaln.h"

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
	m_FreshSeqs = &FreshSeqs;
	m_FreshIndexToMSAIndex = &FreshIndexToMSAIndex;
	m_PWPaths = &PWPaths;
	vector<FreshRow> Rows;
	Rows.reserve(FreshCount);
	for (uint i = 0; i < FreshCount; ++i)
		Rows.push_back({FreshSeqs.GetSequence(i), FreshIndexToMSAIndex[i], &PWPaths[i]});
	InitProjection(MSA, std::move(Rows));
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

void TransAln::RenderRow(uint RowIndex, uint FirstCol, uint ColCount, char *Dest, bool Wrap) const
	{
	asserta(FirstCol <= m_ExtendedMSAColCount && ColCount <= m_ExtendedMSAColCount-FirstCol);
	if (ColCount == 0) return;
	const size_t Lines = Wrap ? (size_t(ColCount)+79)/80 : 0;
	std::fill_n(Dest, size_t(ColCount)+Lines, '-');
	for (size_t line = 0; line < Lines; ++line)
		Dest[min(size_t(ColCount), (line+1)*80)+line] = '\n';

	auto put = [&](uint Col, char Letter)
		{
		const uint i = Col-FirstCol;
		if (i < ColCount) Dest[size_t(i) + (Wrap ? i/80 : 0)] = Letter;
		};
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

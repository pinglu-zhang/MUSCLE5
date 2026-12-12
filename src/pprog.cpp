#include "muscle.h"
#include "pprog.h"

uint PProg::EffectiveTargetPairs(uint N1, uint N2) const
	{
	if (!m_ScaleSpinePairs) return m_TargetPairCount;
	const uint64 cap = std::max<uint64>(192u, 96ull * std::min(N1, N2));
	return uint(std::min<uint64>(m_TargetPairCount, cap));
	}

void ReadStringsFromFile(const string &FileName,
  vector<string> &Strings)
	{
	Strings.clear();
	FILE *f = OpenStdioFile(FileName);
	string Line;
	while (ReadLineStdioFile(f, Line))
		Strings.push_back(Line);
	}

void InvertPath(const string &Path, string &InvertedPath)
	{
	InvertedPath.clear();
	const uint n = SIZE(Path);
	for (uint i = 0; i < n; ++i)
		{
		char c = Path[i];
		if (c == 'B')
			InvertedPath.push_back('B');
		else if (c == 'X')
			InvertedPath.push_back('Y');
		else if (c == 'Y')
			InvertedPath.push_back('X');
		else
			Die("Invalid path char '%c'", c);
		}
	}

void ValidatePath(const string &Path, uint LX, uint LY)
	{
	uint nX = 0;
	uint nY = 0;
	for (uint i = 0; i < SIZE(Path); ++i)
		{
		char c = toupper(Path[i]);
		switch (c)
			{
		case 'X':	++nX; break;
		case 'Y':	++nY; break;
		case 'M':
		case 'B':	++nX, ++nY; break;
		default:	asserta(false);
			}
		}
	asserta(nX == LX);
	asserta(nY == LY);
	}

void MoveOrAlignMSAsByPath(const MultiSequence &MSA1, const MultiSequence &MSA2,
  const string &Path, MultiSequence &MSA12, vector<bool> *Owners1, vector<bool> *Owners2)
	{
	uint LX = MSA1.GetColCount();
	uint LY = MSA2.GetColCount();
	ValidatePath(Path, LX, LY);
	const uint SeqCount1 = MSA1.GetSeqCount();
	const uint SeqCount2 = MSA2.GetSeqCount();

	const uint Count = SeqCount1 + SeqCount2;
	const bool Move1 = Owners1 && Path.find('Y') == string::npos;
	const bool Move2 = Owners2 && Path.find('X') == string::npos;
	const size_t Start = MSA12.m_Seqs.size();
	MSA12.m_Seqs.resize(Start + Count);
	MSA12.m_Owners.resize(Start + Count, true);
	const uint Threads = Count >= 512 && !omp_in_parallel() ? GetRequestedThreadCount() : 1u;
#pragma omp parallel for num_threads(Threads) if(Threads > 1) schedule(static)
	for (int64_t i = 0; i < Count; ++i)
		{
		const bool First = i < SeqCount1;
		const uint row = First ? uint(i) : uint(i) - SeqCount1;
		const Sequence *Seq = (First ? MSA1 : MSA2).GetSequence(row);
		const bool Move = First ? (Move1 && (*Owners1)[row]) : (Move2 && (*Owners2)[row]);
		MSA12.m_Seqs[Start+i] = Move ? Seq : Seq->AddGapsPath(Path, First ? 'X' : 'Y');
		}
	// vector<bool> packs neighboring flags into a word. Clear each side after the parallel reads.
	if (Move1) std::fill(Owners1->begin(), Owners1->end(), false);
	if (Move2) std::fill(Owners2->begin(), Owners2->end(), false);
	}

void AlignMSAsByPath(const MultiSequence &MSA1, const MultiSequence &MSA2,
  const string &Path, MultiSequence &MSA12)
	{
	MoveOrAlignMSAsByPath(MSA1, MSA2, Path, MSA12, nullptr, nullptr);
	}

void PProg::DeleteIndexesFromPending(uint Index1, uint Index2)
	{
	bool Found1 = false;
	bool Found2 = false;
	vector<uint> NewPending;
	for (uint i = 0; i < SIZE(m_Pending); ++i)
		{
		uint Index = m_Pending[i];
		if (Index == Index1)
			{
			asserta(!Found1);
			Found1 = true;
			continue;
			}
		if (Index == Index2)
			{
			asserta(!Found2);
			Found2 = true;
			continue;
			}
		NewPending.push_back(Index);
		}
	asserta(Found1);
	asserta(Found2);
	asserta(SIZE(NewPending) + 2 == SIZE(m_Pending));
	m_Pending = NewPending;
	}

void PProg::FindBestPair(uint &BestIndex1, uint &BestIndex2) const
	{
	const uint N = SIZE(m_Pending);
	asserta(N >= 2);
	BestIndex1 = m_Pending[0];
	BestIndex2 = m_Pending[1];
	asserta(BestIndex1 < m_NodeCount);
	asserta(BestIndex2 < m_NodeCount);
	float BestScore = m_ScoreMx[BestIndex1][BestIndex2];
	for (uint i = 0; i < N; ++i)
		{
		uint Indexi = m_Pending[i];
		for (uint j = i+1; j < N; ++j)
			{
			uint Indexj = m_Pending[j];
			asserta(Indexi < SIZE(m_ScoreMx));
			asserta(Indexj < SIZE(m_ScoreMx[Indexi]));
			float Score = m_ScoreMx[Indexi][Indexj];
			if (Score > BestScore)
				{
				BestScore = Score;
				BestIndex1 = Indexi;
				BestIndex2 = Indexj;
				}
			}
		}
	}

const string &PProg::GetMSALabel(uint Index) const
	{
	asserta(Index < SIZE(m_MSALabels));
	const string &Label = m_MSALabels[Index];
	asserta(!Label.empty());
	return Label;
	}

void PProg::SetMSA(uint Index, const MultiSequence &MSA)
	{
	asserta(Index < SIZE(m_MSAs));
//	asserta(m_MSAs[Index] == 0); // TODO: memory leak
	m_MSAs[Index] = &MSA;
	}

void PProg::SetMSALabel(uint Index, const string &Label)
	{
	asserta(Index < SIZE(m_MSALabels));
	asserta(m_MSALabels[Index].empty());
	m_MSALabels[Index] = Label;
	asserta(m_MSALabelToIndex.find(Label) == m_MSALabelToIndex.end());
	m_MSALabelToIndex[Label] = Index;
	}

const MultiSequence &PProg::GetMSA(uint Index) const
	{
	asserta(Index < SIZE(m_MSAs));
	const MultiSequence *MSA = m_MSAs[Index];
	asserta(MSA != 0);
	return *MSA;
	}

const MultiSequence &PProg::GetFinalMSA() const
	{
	asserta(m_InputMSACount > 0);
	uint FinalIndex = 2*(m_InputMSACount - 1);
	asserta(FinalIndex + 1 == SIZE(m_MSAs));
	const MultiSequence *MSA = m_MSAs[FinalIndex];
	asserta(MSA != 0);
	return *MSA;
	}

// Estimate a second guide from shared alignment columns, where the two
// profiles can now be compared in the same coordinate system. Restrict
// the quadratic table to the ordinary (non-large) protein path.
static bool BuildRefinementTree(const MultiSequence &MSA, vector<uint> &Left,
  vector<uint> &Right, vector<uint> &Count)
	{
	const uint N = MSA.GetSeqCount(), W = MSA.GetColCount();
	vector<uint> Occupancy(W);
	uint64 Residues = 0;
	for (const Sequence *S : MSA.m_Seqs)
		for (uint j = 0; j < W; ++j)
			if (!isgap(S->GetChar(j)))
				++Occupancy[j];
	vector<uint> Core;
	for (uint j = 0; j < W; ++j)
		{
		Residues += Occupancy[j];
		if (uint64(Occupancy[j])*3 >= N)
			Core.push_back(j);
		}
	// Don't rebuild the guide from a few common columns in a mixture of
	// unrelated groups. The core must span at least a third of a typical row.
	const uint D = SIZE(Core);
	if (!D || uint64(D)*3*N < Residues)
		return false;

	const uint Threads = GetRequestedThreadCount();
		{
		vector<byte> X(size_t(N)*D), Y(X.size());
		vector<uint> Length(N);
		for (uint i = 0; i < N; ++i)
			{
			const Sequence &S = *MSA.GetSequence(i);
			for (uint j = 0; j < D; ++j)
				{
				const uint a = CharToLetter(S.GetChar(Core[j]));
				const size_t k = size_t(i)*D+j;
				X[k] = byte(min(a, 20u));
				Y[k] = a < 20 ? byte(a) : byte(21);
				Length[i] += a < 20;
				}
			}

		// Dice similarity of aligned letters. Different sentinels ensure that
		// gaps and unknowns in both rows never count as agreement.
		vector<float> Sim(size_t(N)*N);
#pragma omp parallel for num_threads(Threads) schedule(dynamic, 8)
		for (int i = 0; i < (int) N; ++i)
			for (uint j = 0; j < uint(i); ++j)
				{
				const byte *A = X.data()+size_t(i)*D, *B = Y.data()+size_t(j)*D;
				uint Matches = 0;
#pragma omp simd reduction(+:Matches)
				for (int64_t k = 0; k < int64_t(D); ++k)
					Matches += A[k] == B[k];
				const float S = 2.0f*Matches/max(1u, Length[i]+Length[j]);
				Sim[size_t(i)*N+j] = Sim[size_t(j)*N+i] = S;
				}

		// Average linkage via reciprocal nearest neighbors. Prefer the previous
		// element on ties so that a chain cannot cycle on equal similarities.
		vector<uint> Slot(N), Chain;
		for (uint i = 0; i < N; ++i) Slot[i] = i;
		for (uint Node = N; Node < 2*N-1; )
			{
			if (Chain.empty())
				{
				uint First = 0;
				while (Slot[First] == UINT_MAX) ++First;
				Chain.push_back(First);
				}
			const uint i = Chain.back();
			const uint Prev = Chain.size() > 1 ? Chain[Chain.size()-2] : UINT_MAX;
			uint j = Prev;
			const float *Scores = Sim.data()+size_t(i)*N;
			for (uint k = 0; k < N; ++k)
				if (k != i && Slot[k] != UINT_MAX && (j == UINT_MAX || Scores[k] > Scores[j]))
					j = k;
			if (j != Prev)
				{
				Chain.push_back(j);
				continue;
				}
			Chain.resize(Chain.size()-2);
			Left[Node] = Slot[i];
			Right[Node] = Slot[j];
			const uint A = Count[Slot[i]], B = Count[Slot[j]];
			Count[Node] = A+B;
			for (uint k = 0; k < N; ++k)
				if (k != i && k != j && Slot[k] != UINT_MAX)
					{
					const float S = (Sim[size_t(i)*N+k]*A + Sim[size_t(j)*N+k]*B)/(A+B);
					Sim[size_t(i)*N+k] = Sim[size_t(k)*N+i] = S;
					}
			Slot[i] = Node++;
			Slot[j] = UINT_MAX;
			}
		}

	ProgressLog("Refinement guide from %u shared columns\n", D);
	return true;
	}

void PProg::RefineProteinGroups(MultiSequence &MSA)
	{
	const uint N = MSA.GetSeqCount(), W = MSA.GetColCount();
	vector<uint> Left(2*N-1, UINT_MAX), Right(2*N-1, UINT_MAX), Count(2*N-1, 1);
	if (!BuildRefinementTree(MSA, Left, Right, Count))
		return;

	// Keep complete subtrees intact. Remove columns empty in each group,
	// then run the ordinary posterior alignment on the contracted tree.
	constexpr uint GroupSize = 24;
	vector<uint> Index(2*N-1, UINT_MAX), I, J;
	PProg PP;
	auto &Groups = PP.m_RefinementGroups;
	vector<const MultiSequence *> Input;
	vector<string> Labels;
	vector<byte> Active(W);
	for (uint Node = N; Node < 2*N-1; ++Node)
		if (Count[Node] > GroupSize)
			for (uint Child : {Left[Node], Right[Node]})
				{
				if (Count[Child] > GroupSize) continue;
				Index[Child] = SIZE(Input);
				vector<uint> Stack(1, Child), Rows;
				while (!Stack.empty())
					{
					const uint k = Stack.back();
					Stack.pop_back();
					if (k < N) Rows.push_back(k);
					else
						{
						Stack.push_back(Right[k]);
						Stack.push_back(Left[k]);
						}
					}
				std::fill(Active.begin(), Active.end(), 0);
				for (uint i : Rows)
					{
					const char *s = MSA.GetCharPtr(i);
					for (uint j = 0; j < W; ++j) Active[j] |= !isgap(s[j]);
					}
				Groups.emplace_back(new MultiSequence);
				for (uint i : Rows)
					{
					const Sequence &S = *MSA.GetSequence(i);
					Sequence *Copy = NewSequence();
					Copy->m_Label = S.m_Label;
					Copy->m_GSI = S.m_GSI;
					for (uint j = 0; j < W; ++j)
						if (Active[j]) Copy->AppendChar(S.GetChar(j));
					Groups.back()->AddSequence(Copy, true);
					}
				Input.push_back(Groups.back().get());
				Labels.push_back(std::to_string(Child));
				}
	for (uint Node = N; Node < 2*N-1; ++Node)
		if (Count[Node] > GroupSize)
			{
			Index[Node] = SIZE(Input)+SIZE(I);
			I.push_back(Index[Left[Node]]);
			J.push_back(Index[Right[Node]]);
			}
	ProgressLog("Refining %u protein groups\n", SIZE(Input));
	PP.SetMSAs(Input, Labels);
	// Preserve exhaustive comparisons for two full groups. Limit
	// repeated sampling higher up the contracted guide.
	PP.m_TargetPairCount = GroupSize*32;
	PP.Run2(I, J);
	PP.TakeFinalMSA(MSA);
	}

void PProg::TakeFinalMSA(MultiSequence &Dest)
	{
	// A non-leaf root is owned by the join. Transfer its rows before the next
	// replicate reuses that node, keeping GetFinalMSA() valid for this result.
	asserta(m_InputMSACount > 1);
	MultiSequence *Root = const_cast<MultiSequence *>(&GetFinalMSA());
	Dest.Clear();
	Dest.m_Seqs.swap(Root->m_Seqs);
	Dest.m_Owners.swap(Root->m_Owners);
	m_MSAs.back() = &Dest;
	delete Root;
	if (!m_LargeScale && !m_GuideNeighbors.empty())
		RefineProteinGroups(Dest);
	}

void PProg::SetMSAs(const vector<const MultiSequence *> &MSAs,
  const vector<string> &MSALabels)
	{
	m_MSALabelToIndex.clear();
	m_InputMSACount = SIZE(MSAs);
	asserta(SIZE(MSALabels) == m_InputMSACount);
	m_MSAs = MSAs;
	m_MSALabels = MSALabels;

	uint TotalMSACount = 2*m_InputMSACount - 1;
	m_MSAs.resize(TotalMSACount, 0);
	m_MSALabels.resize(TotalMSACount, "");

	for (uint MSAIndex = 0; MSAIndex < m_InputMSACount; ++MSAIndex)
		{
		const string &MSALabel = MSALabels[MSAIndex];
		asserta(m_MSALabelToIndex.find(MSALabel) == m_MSALabelToIndex.end());
		m_MSALabelToIndex[MSALabel] = MSAIndex;
		}
	}

void PProg::LoadMSAs(const vector<string> &FileNames, bool &IsNucleo)
	{
	m_MSALabelToIndex.clear();
	m_MSAs.clear();
	m_MSALabels.clear();

	m_InputMSACount = SIZE(FileNames);
	asserta(m_InputMSACount > 1);

	uint TotalMSACount = 2*m_InputMSACount - 1;
	m_MSAs.resize(TotalMSACount, 0);
	m_MSALabels.resize(TotalMSACount, "");

	m_JoinCount = m_InputMSACount - 1;
	m_NodeCount = m_InputMSACount + m_JoinCount;

	for (uint MSAIndex = 0; MSAIndex < m_InputMSACount; ++MSAIndex)
		{
		const string &FileName = FileNames[MSAIndex];
		ProgressStep(MSAIndex, m_InputMSACount, "Reading %s", FileName.c_str());
		MultiSequence &MSA = *new MultiSequence;
		MSA.LoadMFA(FileName);
		bool IsNuc = MSA.GuessIsNucleo();
		if (MSAIndex == 0)
			IsNucleo = IsNuc;
		else
			asserta(IsNucleo == IsNuc);

		string MSALabel;
		GetBaseName(FileName, MSALabel);

		SetMSALabel(MSAIndex, MSALabel);
		SetMSA(MSAIndex, MSA);
		}
	}

void PProg::Run()
	{
	m_JoinMSAIndexes1.clear();
	m_JoinMSAIndexes2.clear();
	m_ScoreMx.clear();
	m_PathMx.clear();

	for (uint i = 0; i < m_InputMSACount; ++i)
		m_Pending.push_back(i);

	m_JoinCount = m_InputMSACount - 1;
	m_NodeCount = m_InputMSACount + m_JoinCount;
	AlignAllInputPairs();

	for (m_JoinIndex = 0; m_JoinIndex < m_JoinCount; ++m_JoinIndex)
		{
		ProgressLog("____________________________________________\n");
		ProgressLog("Join %u/%u, pending %u\n", 
		  m_JoinIndex+1, m_JoinCount, SIZE(m_Pending));
		uint Index1;
		uint Index2;
		FindBestPair(Index1, Index2);
		asserta(Index1 != Index2);
		Join_ByPrecomputedPath(Index1, Index2);
		AlignNewToPending();
		}
	}

void PProg::AlignAllInputPairs()
	{
	const uint PairCount = (m_InputMSACount*(m_InputMSACount - 1))/2;
	m_ScoreMx.resize(m_NodeCount);
	m_PathMx.resize(m_NodeCount);
	for (uint i = 0; i < m_NodeCount; ++i)
		{
		m_ScoreMx[i].resize(m_NodeCount);
		m_PathMx[i].resize(m_NodeCount);
		}

	uint PairIndex = 0;
	for (uint MSAIndex1 = 0; MSAIndex1 < m_InputMSACount; ++MSAIndex1)
		{
		const string &MSALabel1 = GetMSALabel(MSAIndex1);
		const MultiSequence &MSA1 = GetMSA(MSAIndex1);
		const uint SeqCount1 = MSA1.GetSeqCount();
		for (uint MSAIndex2 = MSAIndex1+1; MSAIndex2 < m_InputMSACount; ++MSAIndex2)
			{
			++PairIndex;
			Progress("Input pair %u / %u (%.1f%%)\n",
			  PairIndex, PairCount, GetPct(PairIndex, PairCount));

			const string &MSALabel2 = GetMSALabel(MSAIndex2);
			const MultiSequence &MSA2 = GetMSA(MSAIndex2);
			const uint SeqCount2 = MSA2.GetSeqCount();

			string Path;
			float Score = AlignMSAsFlat(MSALabel1 + "+" + MSALabel2,
			  MSA1, MSA2, m_TargetPairCount, Path);

			const uint ColCount1 = MSA1.GetColCount();
			const uint ColCount2 = MSA2.GetColCount();
			ValidatePath(Path, ColCount1, ColCount2);

			string InvertedPath;
			InvertPath(Path, InvertedPath);
			ValidatePath(InvertedPath, ColCount2, ColCount1);

			m_ScoreMx[MSAIndex1][MSAIndex2] = Score;
			m_ScoreMx[MSAIndex2][MSAIndex1] = Score;

			m_PathMx[MSAIndex1][MSAIndex2] = Path;
			m_PathMx[MSAIndex2][MSAIndex1] = InvertedPath;
			}
		}
	}

void PProg::LogPending(const string &s) const
	{
	Log("\nLogPending(%s) m_JoinIndex=%u\n", s.c_str(), m_JoinIndex);
	for (uint i = 0; i < SIZE(m_Pending); ++i)
		{
		uint Index = m_Pending[i];
		const MultiSequence &MSA = GetMSA(Index);
		uint SeqCount = MSA.GetSeqCount();
		uint ColCount = MSA.GetColCount();
		Log("  [%4u]  seqs=%u,cols=%u %s\n",
		  Index, SeqCount, ColCount, GetMSALabel(Index).c_str());
		}
	}

void PProg::Join_ByPrecomputedPath(uint Index1, uint Index2)
	{
	LogPending("Join start");

	asserta(SIZE(m_JoinMSAIndexes1) == m_JoinIndex);
	asserta(SIZE(m_JoinMSAIndexes2) == m_JoinIndex);
	m_JoinMSAIndexes1.push_back(Index1);
	m_JoinMSAIndexes2.push_back(Index2);

	uint NewMSAIndex = m_InputMSACount + m_JoinIndex;

	string NewMSALabel;
	Ps(NewMSALabel, "Join%u", m_JoinIndex+1);

	const string &MSALabel1 = m_MSALabels[Index1];
	const string &MSALabel2 = m_MSALabels[Index2];

	const MultiSequence &MSA1 = GetMSA(Index1);
	const MultiSequence &MSA2 = GetMSA(Index2);
	MultiSequence *MSA12 = new MultiSequence;
	const string &Path = m_PathMx[Index1][Index2];
	AlignMSAsByPath(MSA1, MSA2, Path, *MSA12);
	//AssertSeqsEq(MSA1, *MSA12);
	//AssertSeqsEq(MSA2, *MSA12);

	ProgressLog("Join %u/%u best pair %u, %u\n",
	  m_JoinIndex+1, m_JoinCount, Index1, Index2);
	Log("  Join_%u.X=%s\n", m_JoinIndex+1, MSALabel1.c_str());
	Log("  Join_%u.Y=%s\n", m_JoinIndex+1, MSALabel2.c_str());

	SetMSA(NewMSAIndex, *MSA12);
	SetMSALabel(NewMSAIndex, NewMSALabel);

	string JoinFileName = ".";
	if (optset_savedir)
		{
		string Prefix = opt(savedir);
		Dirize(Prefix);
		Ps(JoinFileName, "%sjoin%u", Prefix.c_str(), m_JoinIndex);
		ProgressLog("Writing join MSA: %s\n", JoinFileName.c_str());
		MSA12->WriteMFA(JoinFileName);
		}

	const uint JoinedSeqCount = MSA12->GetSeqCount();
	const uint JoinedColCount = MSA12->GetColCount();

	m_Pending.push_back(NewMSAIndex);

	uint PendingCountBeforeJoin = SIZE(m_Pending);
	DeleteIndexesFromPending(Index1, Index2);
	uint PendingCountAfterJoin = SIZE(m_Pending);
	asserta(PendingCountAfterJoin + 2 == PendingCountBeforeJoin);
	LogPending("Join end");
	}

void PProg::AlignNewToPending()
	{
	const uint PendingCount = SIZE(m_Pending);
	LogPending("AlignNewToPending");

	asserta(PendingCount > 0);
	const uint NewIndex = m_Pending[PendingCount-1];

	const string &NewMSALabel = m_MSALabels[NewIndex];
	const MultiSequence *NewMSA = &GetMSA(NewIndex);
	for (uint i = 0; i + 1 < PendingCount; ++i)
		{
		ProgressLog("Join %u/%u new vs. pending %u/%u\n\n",
		  m_JoinIndex+1, m_JoinCount, i+1, PendingCount);
		uint Index = m_Pending[i];
		const MultiSequence *MSA = &GetMSA(Index);

		const string &MSALabeli = m_MSALabels[i];
		string Path;
		float Score = AlignMSAsFlat(NewMSALabel + "+" + MSALabeli,
		  *NewMSA, *MSA, m_TargetPairCount, Path);

		string InvertedPath;
		InvertPath(Path, InvertedPath);

		m_ScoreMx[NewIndex][Index] = Score;
		m_ScoreMx[Index][NewIndex] = Score;

		m_PathMx[NewIndex][Index] = Path;
		m_PathMx[Index][NewIndex] = InvertedPath;
		}
	}

void PProg::WriteGuideTree(const string &FileName) const
	{
	if (FileName.empty())
		return;
	Tree GuideTree;
	MakeGuideTreeFromJoinOrder(m_JoinMSAIndexes1, m_JoinMSAIndexes2,
	  m_MSALabelToIndex, GuideTree);
	GuideTree.ToFile(FileName);
	}

//void PProg::CalcFwdFlat_PProg(uint GSI1, uint L1, 
//  uint GSI2, uint L2, float *Flat)
//	{
//	const byte *ByteSeq1 = GetByteSeqByGSI(GSI1);
//	const byte *ByteSeq2 = GetByteSeqByGSI(GSI2);
//	CalcFwdFlat(ByteSeq1, L1, ByteSeq2, L2, Flat);
//	}
//
//void PProg::CalcBwdFlat_PProg(uint GSI1, uint L1, 
//  uint GSI2, uint L2, float *Flat)
//	{
//	const byte *ByteSeq1 = GetByteSeqByGSI(GSI1);
//	const byte *ByteSeq2 = GetByteSeqByGSI(GSI2);
//	CalcBwdFlat(ByteSeq1, L1, ByteSeq2, L2, Flat);
//	}

void cmd_pprog()
	{
	PProg PP;
	vector<string> MSAFileNames;
	ReadStringsFromFile(opt(pprog), MSAFileNames);

	const uint MSACount = SIZE(MSAFileNames);
	asserta(MSACount > 1);
	const string &OutputFileName = opt(output);

	PP.m_TargetPairCount = DEFAULT_TARGET_PAIR_COUNT;
	if (optset_paircount)
		PP.m_TargetPairCount = int(opt(paircount));

	bool IsNucleo;
	PP.LoadMSAs(MSAFileNames, IsNucleo);
	SetAlpha(IsNucleo ? ALPHA_Nucleo : ALPHA_Amino);

	InitProbcons();

	PP.Run();

	asserta(SIZE(PP.m_Pending) == 1);
	uint Index = PP.m_Pending[0];
	const MultiSequence &FinalMSA = PP.GetFinalMSA();
	FinalMSA.WriteMFA(OutputFileName);
	PP.WriteGuideTree(opt(guidetreeout));
	}

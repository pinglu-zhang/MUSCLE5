#include "muscle.h"
#include "pprog.h"
#include "hmmsimd.h"
#include <tuple>

void ReadStringsFromFile(const string &FileName,
  vector<string> &Strings);

void PProg::AlignAndJoin(uint Index1, uint Index2)
	{
	m_JoinMSAIndexes1.push_back(Index1);
	m_JoinMSAIndexes2.push_back(Index2);
	Join(m_JoinIndex, Index1, Index2, nullptr);
	}

void PProg::Join(uint j, uint Index1, uint Index2, const SampledPairs *Pairs)
	{
	const MultiSequence &MSA1 = GetMSA(Index1);
	const MultiSequence &MSA2 = GetMSA(Index2);
#if DEBUG
	const bool Verify = true;
#else
	const bool Verify = j + 1 == m_JoinCount;
#endif
	if (Verify)
		{
		AssertSameLabels(MSA1);
		AssertSameLabels(MSA2);
		}

	const string ProgressStr = "Join " + std::to_string(j+1) + " / " + std::to_string(m_JoinCount);
	string Path;
	if (Pairs)
		AlignMSAsFlat(ProgressStr, MSA1, MSA2, *Pairs, Path);
	else
		AlignMSAsFlat(ProgressStr, MSA1, MSA2, EffectiveTargetPairs(MSA1.GetSeqCount(), MSA2.GetSeqCount()), Path);

	MultiSequence *MSA12 = new MultiSequence;
	auto owners = [&](uint index) -> vector<bool> *
		{
		if (index < m_InputMSACount || optset_savedir) return nullptr;
		return &const_cast<MultiSequence *>(m_MSAs[index])->m_Owners;
		};
	MoveOrAlignMSAsByPath(MSA1, MSA2, Path, *MSA12, owners(Index1), owners(Index2));
	asserta(MSA12->GetSeqCount() == MSA1.GetSeqCount() + MSA2.GetSeqCount());
	if (Verify)
		{
		AssertSeqsEq(MSA1, *MSA12);
		AssertSeqsEq(MSA2, *MSA12);
		AssertSameSeqsJoin(MSA1, MSA2, *MSA12);
		AssertSameLabels(*MSA12);
		}
	if (Index1 >= m_InputMSACount)
		{
		delete &MSA1;
		m_MSAs[Index1] = 0;
		}
	if (Index2 >= m_InputMSACount)
		{
		delete &MSA2;
		m_MSAs[Index2] = 0;
		}

	uint NewMSAIndex = m_InputMSACount + j;
	SetMSA(NewMSAIndex, *MSA12);
	if (optset_savedir)
		{
		string Prefix = opt(savedir);
		Dirize(Prefix);
		string JoinFileName;
		Ps(JoinFileName, "%sjoin%u", Prefix.c_str(), j);
		ProgressLog("Writing join MSA: %s\n", JoinFileName.c_str());
		MSA12->WriteMFA(JoinFileName);
		}
	}

// A join concatenates its left and right rows. Compute these intervals once,
// before either child can be consumed by another worker.
void PProg::SelectGuidePairs(const vector<uint> &Left, const vector<uint> &Right,
  const vector<uint> &Counts, vector<SampledPairs> &Pairs) const
	{
	asserta(m_GuideNeighbors.size() == m_InputMSACount);
	vector<uint> Start(m_NodeCount), Leaf(Counts.back());
	for (uint j = m_JoinCount; j-- > 0; )
		{
		Start[Left[j]] = Start[m_InputMSACount + j];
		Start[Right[j]] = Start[Left[j]] + Counts[Left[j]];
		}
	for (uint i = 0; i < m_InputMSACount; ++i)
		Leaf[Start[i]] = i;

	using Link = std::tuple<float, uint, uint>;
	vector<Link> Links;
	for (uint j = 0; j < m_JoinCount; ++j)
		{
		const uint a = Left[j], b = Right[j];
		auto &p = Pairs[j];
		if (p.First.size() == uint64(Counts[a])*Counts[b]) continue;
		// Scan only the smaller subtree. Each leaf is scanned at most
		// log2(total rows) times, even on a very unbalanced tree.
		const uint small = Counts[a] <= Counts[b] ? a : b, other = small == a ? b : a;
		Links.clear();
		for (uint row = Start[small]; row < Start[small]+Counts[small]; )
			{
			const uint x = Leaf[row];
			for (const auto &edge : m_GuideNeighbors[x])
				{
				const uint y = edge.second;
				if (Start[y] < Start[other] || Start[y] >= Start[other]+Counts[other]) continue;
				Links.emplace_back(edge.first, small == a ? x : y, small == a ? y : x);
				}
			row += Counts[x];
			}
		if (Links.empty()) continue;
		const uint budget = min(256u, SIZE(p.First)), guided = budget*3/4;
		const size_t keep = min(size_t(guided), Links.size());
		std::partial_sort(Links.begin(), Links.begin()+keep, Links.end());
		Links.resize(keep);
		// Visit different links before adding more rows from the same stars.
		// Reserve part of the sample for regions not captured by the guide.
		set<pair<uint, uint>> selected;
		for (uint k = 0; selected.size() < guided; ++k)
			{
			const size_t before = selected.size();
			for (const Link &link : Links)
				{
				const uint x = std::get<1>(link), y = std::get<2>(link);
				if (k >= uint64(Counts[x])*Counts[y]) continue;
				selected.emplace(Start[x]-Start[a] + k%Counts[x],
				  Start[y]-Start[b] + (k%Counts[x]+k/Counts[x])%Counts[y]);
				if (selected.size() == guided) break;
				}
			if (selected.size() == before) break;
			}
		// Two-pass profiles need the distant pairs as well as guide hits.
		const bool keepAll = m_LargeScale && !m_ScaleSpinePairs &&
		  m_TargetPairCount == DEFAULT_TARGET_PAIR_COUNT;
		const uint n = SIZE(p.First);
		const uint needed = keepAll ? n : budget - SIZE(selected);
		for (uint i = 0; i < needed; ++i)
			{
			const uint idx = uint(uint64(i)*n/needed);
			selected.emplace(p.First[idx], p.Second[idx]);
			}
		p.First.clear();
		p.Second.clear();
		for (const auto &pair : selected)
			{
			p.First.push_back(pair.first);
			p.Second.push_back(pair.second);
			}
		}
	}

void PProg::RunWavefront(const vector<uint> &Indexes1, const vector<uint> &Indexes2, uint Threads)
	{
	vector<uint> SeqCounts(m_NodeCount), Parent(m_NodeCount, UINT_MAX), Pending(m_JoinCount);
	vector<SampledPairs> Pairs(m_JoinCount);
	vector<uint> Heavy, Light;
	auto makeReady = [&](uint j)
		{
		(Pairs[j].First.size() >= uint64(Threads)*4 ? Heavy : Light).push_back(j);
		};

	// Sample in the original join order, before a worker can consume either child.
	for (uint i = 0; i < m_InputMSACount; ++i)
		SeqCounts[i] = GetMSA(i).GetSeqCount();
	for (uint j = 0; j < m_JoinCount; ++j)
		{
		const uint a = Indexes1[j], b = Indexes2[j];
		SeqCounts[m_InputMSACount+j] = SeqCounts[a] + SeqCounts[b];
		GetPairs(SeqCounts[a], SeqCounts[b], EffectiveTargetPairs(SeqCounts[a], SeqCounts[b]),
		  Pairs[j].First, Pairs[j].Second);
		Parent[a] = Parent[b] = j;
		Pending[j] = uint(a >= m_InputMSACount) + uint(b >= m_InputMSACount);
		}
	if (!m_GuideNeighbors.empty())
		SelectGuidePairs(Indexes1, Indexes2, SeqCounts, Pairs);
	for (uint j = 0; j < m_JoinCount; ++j)
		if (Pending[j] == 0) makeReady(j);
	m_JoinMSAIndexes1.insert(m_JoinMSAIndexes1.end(), Indexes1.begin(), Indexes1.end());
	m_JoinMSAIndexes2.insert(m_JoinMSAIndexes2.end(), Indexes2.begin(), Indexes2.end());
	PrepareWorkerScratch();
	if (Threads == 1)
		{
		for (m_JoinIndex = 0; m_JoinIndex < m_JoinCount; ++m_JoinIndex)
			Join(m_JoinIndex, Indexes1[m_JoinIndex], Indexes2[m_JoinIndex], &Pairs[m_JoinIndex]);
		return;
		}

	auto finish = [&](uint j)
		{
		Pairs[j] = SampledPairs();
		const uint parent = Parent[m_InputMSACount+j];
		if (parent != UINT_MAX && --Pending[parent] == 0) makeReady(parent);
		};
	m_JoinIndex = 0;
	vector<uint> Batch;
	while (!Heavy.empty() || !Light.empty())
		{
		if (!Heavy.empty() || Light.size() == 1)
			{
			auto &Queue = Heavy.empty() ? Light : Heavy;
			const uint j = Queue.back();
			Queue.pop_back();
			Join(j, Indexes1[j], Indexes2[j], &Pairs[j]);
			finish(j);
			++m_JoinIndex;
			}
		else
			{
			Batch.clear();
			Batch.swap(Light);
			std::stable_sort(Batch.begin(), Batch.end(), [&](uint a, uint b)
				{ return Pairs[a].First.size() > Pairs[b].First.size(); });
			const uint Team = min(Threads, SIZE(Batch));
			const uint parentMxcsr = CaptureMxcsr();
#pragma omp parallel for num_threads(Team) schedule(dynamic, 1)
			for (int k = 0; k < int(Batch.size()); ++k)
				{
				SyncMxcsr(parentMxcsr);
				const uint j = Batch[k];
				Join(j, Indexes1[j], Indexes2[j], &Pairs[j]);
				}
			for (uint j : Batch) finish(j);
			m_JoinIndex += SIZE(Batch);
			}
		ProgressStep(m_JoinIndex-1, m_JoinCount, "Guide tree joins");
		}
	asserta(m_JoinIndex == m_JoinCount);
	}

void PProg::Run2(const vector<uint> &Indexes1,
  const vector<uint> &Indexes2)
	{
	asserta(m_InputMSACount > 0);
	m_JoinCount = m_InputMSACount - 1;
	m_NodeCount = m_InputMSACount + m_JoinCount;

	asserta(SIZE(Indexes1) == m_JoinCount);
	asserta(SIZE(Indexes2) == m_JoinCount);

	ValidateJoinOrder(Indexes1, Indexes2);

	const uint Threads = GetRequestedThreadCount();
	const bool Parallel = Threads >= 2 && m_JoinCount >= 16 && !optset_savedir && !Mega::m_Loaded && !omp_in_parallel();
	if (Parallel || !m_GuideNeighbors.empty())
		{
		RunWavefront(Indexes1, Indexes2, Parallel ? Threads : 1u);
		return;
		}

	for (m_JoinIndex = 0; m_JoinIndex < m_JoinCount; ++m_JoinIndex)
		{
		uint Index1 = Indexes1[m_JoinIndex];
		uint Index2 = Indexes2[m_JoinIndex];
		AlignAndJoin(Index1, Index2);
		}
	}

void cmd_pprog2()
	{
	PProg PP;
	vector<string> MSAFileNames;
	ReadStringsFromFile(opt(pprog2), MSAFileNames);

	const uint MSACount = SIZE(MSAFileNames);
	asserta(MSACount > 1);
	const string &OutputFileName = opt(output);

	PP.m_TargetPairCount = DEFAULT_TARGET_PAIR_COUNT;
	if (optset_paircount)
		PP.m_TargetPairCount = int(opt(paircount));

	bool IsNucleo;
	PP.LoadMSAs(MSAFileNames, IsNucleo);
	MultiSequence Ungapped;
	for (uint i = 0; i < MSACount; ++i)
		for (const Sequence *Seq : PP.GetMSA(i).m_Seqs)
			Ungapped.AddSequence(Seq->CopyDeleteGaps(), true);
	SetGlobalInputMS(Ungapped);
	SetAlpha(IsNucleo ? ALPHA_Nucleo : ALPHA_Amino);
	InitProbcons();

	vector<uint> Indexes1;
	vector<uint> Indexes2;
	FILE *f = OpenStdioFile(opt(joins));
	string Line;
	vector<string> Fields;
	while (ReadLineStdioFile(f, Line))
		{
		Split(Line, Fields, '\t');
		asserta(SIZE(Fields) == 2);
		uint Index1 = StrToUint(Fields[0]);
		uint Index2 = StrToUint(Fields[1]);
		Indexes1.push_back(Index1);
		Indexes2.push_back(Index2);
		}
	CloseStdioFile(f);
	f = 0;

	PP.Run2(Indexes1, Indexes2);

	const MultiSequence &FinalMSA = PP.GetFinalMSA();
	FinalMSA.WriteMFA(OutputFileName);
	}

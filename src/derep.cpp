#include "muscle.h"
#include "derep.h"

void Derep::Clear()
	{
	m_SeqIndexToRepSeqIndex.clear();
	m_RepSeqIndexes.clear();
	m_RepSeqIndexToSeqIndexes.clear();
	m_HashToSeqIndexes.clear();
	}

// Case-insensitive 64-bit FNV-1a, before reduction to a bucket.
static uint64 RawHash(const Sequence &Seq)
	{
	uint64 hash = 0xcbf29ce484222325ULL;
	for (unsigned char c : Seq.m_CharVec)
		{
		hash ^= uint64(tolower(c));
		hash *= 1099511628211ULL;
		}
	return hash;
	}

uint Derep::CalcHash(const Sequence *Seq) const
	{
	return uint(RawHash(*Seq) % m_SlotCount);
	}

uint Derep::FindRep(uint SeqIndex, const vector<uint> &Row, const vector<uint64> &rawHashes) const
	{
	if (!m_Disable)
		for (uint candidate : Row)
			if ((rawHashes.empty() || rawHashes[candidate] == rawHashes[SeqIndex]) && SeqsEq(SeqIndex, candidate))
				return candidate;
	return UINT_MAX;
	}

uint Derep::Search(uint SeqIndex) const
	{
	if (m_Disable) return UINT_MAX;
	return FindRep(SeqIndex, m_HashToSeqIndexes[CalcHash(m_InputSeqs->GetSequence(SeqIndex))], {});
	}

void Derep::AddToHash(uint SeqIndex)
	{
	m_HashToSeqIndexes[CalcHash(m_InputSeqs->GetSequence(SeqIndex))].push_back(SeqIndex);
	}

void Derep::Run(MultiSequence &InputSeqs, bool ShowProgress)
	{
	Clear();
	m_InputSeqs = &InputSeqs;
	const uint InputSeqCount = InputSeqs.GetSeqCount();
	m_SlotCount = 3*InputSeqCount + 7;

	m_HashToSeqIndexes.resize(m_SlotCount);
	m_SeqIndexToRepSeqIndex.resize(InputSeqCount, UINT_MAX);
	m_RepSeqIndexToSeqIndexes.resize(InputSeqCount);

	vector<uint64> rawHashes;
	if (!m_Disable && InputSeqCount >= 256)
		{
		rawHashes.resize(InputSeqCount);
		const uint threads = omp_in_parallel() ? 1u : GetRequestedThreadCount();
#pragma omp parallel for num_threads(threads) if(threads > 1) schedule(static)
		for (int64_t i = 0; i < InputSeqCount; ++i)
			rawHashes[i] = RawHash(*InputSeqs.GetSequence(uint(i)));
		}

	uint UniqueCount = 0;
	uint DupeCount = 0;
	for (uint SeqIndex = 0; SeqIndex < InputSeqCount; ++SeqIndex)
		{
		const uint64 h64 = rawHashes.empty() ? RawHash(*InputSeqs.GetSequence(SeqIndex)) : rawHashes[SeqIndex];
		auto &Row = m_HashToSeqIndexes[h64 % m_SlotCount];
		const uint RepSeqIndex = FindRep(SeqIndex, Row, rawHashes);
		if (RepSeqIndex == UINT_MAX)
			{
			Row.push_back(SeqIndex);
			asserta(SIZE(m_RepSeqIndexes) == UniqueCount);
			m_RepSeqIndexes.push_back(SeqIndex);
			m_RepSeqIndexToSeqIndexes[SeqIndex].push_back(SeqIndex);
			m_SeqIndexToRepSeqIndex[SeqIndex] = SeqIndex;
			++UniqueCount;
			}
		else
			{
			m_RepSeqIndexToSeqIndexes[RepSeqIndex].push_back(SeqIndex);
			m_SeqIndexToRepSeqIndex[SeqIndex] = RepSeqIndex;
			++DupeCount;
			}
		if (ShowProgress)
			ProgressStep(SeqIndex, InputSeqCount, "Derep %u uniques, %u dupes",
				UniqueCount, DupeCount);
		}
	}

bool Derep::SeqsEq(uint SeqIndex1, uint SeqIndex2) const
	{
	if (m_Disable)
		return false;
	const Sequence *Seq1 = m_InputSeqs->GetSequence(SeqIndex1);
	const Sequence *Seq2 = m_InputSeqs->GetSequence(SeqIndex2);
	const uint L = Seq1->GetLength();
	const uint L2 = Seq2->GetLength();
	if (L2 != L)
		return false;
	for (uint i = 0; i < L; ++i)
		{
		unsigned char c1 = Seq1->GetChar(i);
		unsigned char c2 = Seq2->GetChar(i);
		if (toupper(c1) != toupper(c2))
			return false;
		}
	return true;
	}

void Derep::GetUniqueSeqs(MultiSequence &UniqueSeqs)
	{
	asserta(UniqueSeqs.GetSeqCount() == 0);
	const uint UniqueCount = SIZE(m_RepSeqIndexes);
	for (uint i = 0; i < UniqueCount; ++i)
		{
		uint SeqIndex = m_RepSeqIndexes[i];
		const Sequence *Seq = m_InputSeqs->GetSequence(SeqIndex);
		UniqueSeqs.AddSequence(Seq, false);
		}
	//AssertSameLabels(UniqueSeqs);
	}

void Derep::GetRepLabelToDupeLabels(
  unordered_map<string, vector<string> > &RepLabelToMemberLabels) const
	{
	RepLabelToMemberLabels.clear();
	const uint SeqCount = m_InputSeqs->GetSeqCount();
	const uint ClusterCount = SIZE(m_RepSeqIndexes);

	vector<string> Empty;
	for (uint ClusterIndex = 0; ClusterIndex < ClusterCount; ++ClusterIndex)
		{
		uint RepSeqIndex = m_RepSeqIndexes[ClusterIndex];
		const string &RepLabel = m_InputSeqs->GetLabelStr(RepSeqIndex);
		const vector<uint> &MemberSeqIndexes =
		  m_RepSeqIndexToSeqIndexes[RepSeqIndex];
		const uint MemberCount = SIZE(MemberSeqIndexes);
		if (MemberCount == 1)
			continue;
		RepLabelToMemberLabels[RepLabel] = Empty;
		for (uint MemberIndex = 0; MemberIndex < MemberCount; ++MemberIndex)
			{
			uint MemberSeqIndex = MemberSeqIndexes[MemberIndex];
			const string &MemberLabel =
			  m_InputSeqs->GetLabelStr(MemberSeqIndex);
			if (MemberLabel != RepLabel)
				RepLabelToMemberLabels[RepLabel].push_back(MemberLabel);
			}
		}
	}

void Derep::Validate() const
	{
	asserta(m_InputSeqs != 0);
	const uint InputSeqCount = m_InputSeqs->GetSeqCount();
	asserta(SIZE(m_SeqIndexToRepSeqIndex) == InputSeqCount);
	asserta(SIZE(m_RepSeqIndexToSeqIndexes) == InputSeqCount);

	vector<uint8_t> Seen(InputSeqCount, 0);
	uint UniqueCount = 0;
	for (uint Rep : m_SeqIndexToRepSeqIndex)
		{
		asserta(Rep < InputSeqCount);
		if (!Seen[Rep])
			{
			Seen[Rep] = 1;
			++UniqueCount;
			}
		}

	asserta(UniqueCount == m_RepSeqIndexes.size());
	for (uint RepSeqIndex : m_RepSeqIndexes)
		{
		asserta(RepSeqIndex < InputSeqCount && Seen[RepSeqIndex]);
		Seen[RepSeqIndex] = 0;

		const vector<uint> &MemberSeqIndexes =
		  m_RepSeqIndexToSeqIndexes[RepSeqIndex];

		const uint MemberCount = SIZE(MemberSeqIndexes);
		asserta(MemberCount > 0);
		for (uint j = 0; j < MemberCount; ++j)
			{
			uint MemberSeqIndex = MemberSeqIndexes[j];
			uint MemberRepSeqIndex = m_SeqIndexToRepSeqIndex[MemberSeqIndex];
			asserta(MemberRepSeqIndex == RepSeqIndex);
			}
		}
	}

void Derep::GetDupeGSIs(vector<uint> &GSIs,
  vector<uint> &GlobalRepSeqIndexes) const
	{
	GSIs.clear();
	GlobalRepSeqIndexes.clear();

	const uint InputSeqCount = m_InputSeqs->GetSeqCount();
	const uint GlobalMSSeqCount = GetGlobalMSSeqCount();
	const uint ClusterCount = SIZE(m_RepSeqIndexes);

	for (uint ClusterIndex = 0; ClusterIndex < ClusterCount; ++ClusterIndex)
		{
		uint RepSeqIndex = m_RepSeqIndexes[ClusterIndex];
		asserta(RepSeqIndex < InputSeqCount);
		const vector<uint> &MemberSeqIndexes =
		  m_RepSeqIndexToSeqIndexes[RepSeqIndex];
		const uint MemberCount = SIZE(MemberSeqIndexes);
		const Sequence *Seq = m_InputSeqs->GetSequence(RepSeqIndex);
		uint GlobalRepSeqIndex = GetSeqGSI(*Seq);
		asserta(GlobalRepSeqIndex < GlobalMSSeqCount);
		asserta(MemberSeqIndexes[0] == RepSeqIndex);
		for (uint i = 1; i < MemberCount; ++i)
			{
			uint MemberSeqIndex = MemberSeqIndexes[i];
			const Sequence *Seq = m_InputSeqs->GetSequence(MemberSeqIndex);
			uint GlobalMemberSeqIndex = GetSeqGSI(*Seq);
			asserta(GlobalMemberSeqIndex < GlobalMSSeqCount);
			GSIs.push_back(GlobalMemberSeqIndex);
			GlobalRepSeqIndexes.push_back(GlobalRepSeqIndex);
			}
		}
	}

void cmd_derep()
	{
	const string &InputFileName = opt(derep);
	const string &OutputFileName = opt(output);

	MultiSequence InputSeqs;
	InputSeqs.FromFASTA(InputFileName);

	Derep D;
	D.Run(InputSeqs);
	D.Validate();

	MultiSequence *UniqueSeqs = new MultiSequence;
	D.GetUniqueSeqs(*UniqueSeqs);
	UniqueSeqs->WriteMFA(OutputFileName);
	}

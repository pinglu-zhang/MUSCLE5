#include "muscle.h"
#include <atomic>
#include <memory>

static std::atomic<uint> g_AssertOkCount(0);

namespace
{
struct GSIStamps
	{
	vector<uint> Stamp;
	uint Epoch = 0;

	void Begin(uint n)
		{
		// Reserve consecutive stamps for presence in the input and consumption in the output.
		Epoch += 2;
		if (Epoch == 0)
			{
			std::fill(Stamp.begin(), Stamp.end(), 0);
			Epoch = 2;
			}
		Stamp.resize(n);
		}
	};

uint CheckedGSI(const char *File, uint Line, const Sequence &Seq)
	{
	const uint GSI = GetSeqGSI(Seq);
	if (GSI >= GetGlobalMSSeqCount() || GetSequenceByGSI(GSI)->m_Label != Seq.m_Label)
		Die("%s:%u Invalid GSI=%u for label '%s'", File, Line, GSI, Seq.m_Label.c_str());
	return GSI;
	}

template<bool IgnoreCase>
bool UngappedEqual(const Sequence &A, const Sequence &B)
	{
	if (&A == &B) return true;
	const auto &x = A.m_CharVec, &y = B.m_CharVec;
	size_t i = 0, j = 0;
	for (;;)
		{
		while (i < x.size() && x[i] == '-') ++i;
		while (j < y.size() && y[j] == '-') ++j;
		if (i == x.size() || j == y.size())
			return i == x.size() && j == y.size();
		const unsigned char a = x[i++], b = y[j++];
		if (a != b && (!IgnoreCase || toupper(a) != toupper(b)))
			return false;
		}
	}

// Compare the union of disjoint parts without materializing a combined MSA.
void CheckParts(const char *File, uint Line, const MultiSequence &MS,
  const MultiSequence *const *Parts, size_t PartCount)
	{
	auto &Seen = ThreadWorkspace<GSIStamps>();
	Seen.Begin(GetGlobalMSSeqCount());
	for (const Sequence *Seq : MS.m_Seqs)
		{
		const uint GSI = CheckedGSI(File, Line, *Seq);
		if (Seen.Stamp[GSI] == Seen.Epoch)
			Die("%s:%u AssertSameSeqs dupe GSI1=%u", File, Line, GSI);
		Seen.Stamp[GSI] = Seen.Epoch;
		}
	size_t Count = 0;
	for (size_t p = 0; p < PartCount; ++p)
		{
		for (const Sequence *Seq : Parts[p]->m_Seqs)
			{
			const uint GSI = CheckedGSI(File, Line, *Seq);
			if (Seen.Stamp[GSI] == Seen.Epoch - 1)
				Die("%s:%u AssertSameSeqs dupe GSI2=%u", File, Line, GSI);
			if (Seen.Stamp[GSI] != Seen.Epoch)
				Die("%s:%u AssertSameSeqs GSI2=%u missing in MS1", File, Line, GSI);
			Seen.Stamp[GSI] = Seen.Epoch - 1;
			++Count;
			}
		}
	if (Count != MS.GetSeqCount())
		Die("%s:%u AssertSameSeqs N1=%u, N2=%zu", File, Line, MS.GetSeqCount(), Count);
	}
}

void _AssertSeqsEq(const char *File, uint Line, const MultiSequence &MSA1, const MultiSequence &MSA2)
	{
	const uint n1 = MSA1.GetSeqCount(), n2 = MSA2.GetSeqCount();
	std::unique_ptr<unordered_map<string, uint>> ByLabel;
	for (uint i = 0; i < n1; ++i)
		{
		const Sequence &A = *MSA1.GetSequence(i);
		uint j = i;
		if (j >= n2 || MSA2.GetLabelStr(j) != A.m_Label)
			{
			if (n2 >= n1 && MSA2.GetLabelStr(n2 - n1 + i) == A.m_Label)
				j = n2 - n1 + i;
			else
				{
				if (!ByLabel)
					{
					ByLabel.reset(new unordered_map<string, uint>);
					ByLabel->reserve(size_t(n2) * 2);
					for (uint k = 0; k < n2; ++k)
						ByLabel->emplace(MSA2.GetLabelStr(k), k);
					}
				const auto it = ByLabel->find(A.m_Label);
				if (it == ByLabel->end())
					Die("%s:%u AssertSeqsEq missing >%s", File, Line, A.m_Label.c_str());
				j = it->second;
				}
			}
		const Sequence &B = *MSA2.GetSequence(j);
		if (!UngappedEqual<false>(A, B))
			{
			const Sequence *x = A.CopyDeleteGaps(), *y = B.CopyDeleteGaps();
			Log("\nAssertSeqsEq >%s\nSeq1[%u]  ", A.m_Label.c_str(), x->GetLength());
			for (char c : x->m_CharVec) Log("%c", c);
			Log("\nSeq2[%u]  ", y->GetLength());
			for (char c : y->m_CharVec) Log("%c", c);
			Log("\n");
			Die("AssertSeqsEq %s:%u", File, Line);
			}
		}
	}

void _AssertSeqsEqInput(const char *File, uint Line, const MultiSequence &MS)
	{
	for (const Sequence *Seq : MS.m_Seqs)
		{
		const uint GSI = CheckedGSI(File, Line, *Seq);
		if (!UngappedEqual<true>(*Seq, *GetSequenceByGSI(GSI)))
			Die("%s:%u AssertSeqsEqInput GSI=%u sequence mismatch for >%s",
			  File, Line, GSI, Seq->m_Label.c_str());
		}
	}

void _AssertSameLabels(const char *File, uint Line, const MultiSequence &MS)
	{
	auto &Seen = ThreadWorkspace<GSIStamps>();
	Seen.Begin(GetGlobalMSSeqCount());
	for (const Sequence *Seq : MS.m_Seqs)
		{
		const uint GSI = CheckedGSI(File, Line, *Seq);
		if (Seen.Stamp[GSI] == Seen.Epoch)
			Die("%s:%u AssertSameLabels dupe GSI=%u", File, Line, GSI);
		Seen.Stamp[GSI] = Seen.Epoch;
		}
	}

void _AssertSameSeqs(const char *File, uint Line, const MultiSequence &MS1, const MultiSequence &MS2)
	{
	const MultiSequence *Part = &MS2;
	CheckParts(File, Line, MS1, &Part, 1);
	g_AssertOkCount.fetch_add(1, std::memory_order_relaxed);
	}

void _AssertSameSeqsVec(const char *File, uint Line,
  const MultiSequence &MS, vector<const MultiSequence *> &v)
	{
	CheckParts(File, Line, MS, v.data(), v.size());
	g_AssertOkCount.fetch_add(2, std::memory_order_relaxed);
	}

void _AssertSameSeqsVec(const char *File, uint Line,
  const MultiSequence &MS, vector<MultiSequence *> &v)
	{
	CheckParts(File, Line, MS, v.data(), v.size());
	g_AssertOkCount.fetch_add(2, std::memory_order_relaxed);
	}

void _AssertSameSeqsJoin(const char *File, uint Line, const MultiSequence &MS1,
  const MultiSequence &MS2, const MultiSequence &MS12)
	{
	const MultiSequence *Parts[] = {&MS1, &MS2};
	CheckParts(File, Line, MS12, Parts, 2);
	g_AssertOkCount.fetch_add(2, std::memory_order_relaxed);
	}

uint GetAssertSameSeqsOkCount()
	{
	return g_AssertOkCount.load(std::memory_order_relaxed);
	}

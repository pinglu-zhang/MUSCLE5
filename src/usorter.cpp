#include <cmath>
#include "muscle.h"
#include "usorter.h"
#include "sort.h"

void USorter::Init()
	{
	asserta(g_AlphaSize > 0);
	if (g_Alpha == ALPHA_Amino)
		{
		m_WordLength = 3;
		m_DictSize = myipow(20, m_WordLength);
		}
	else if (g_Alpha == ALPHA_Nucleo)
		{
		m_WordLength = 8;
		m_DictSize = myipow(4, m_WordLength);
		}
	else
		asserta(false);

	m_Rows.clear();
	m_Rows.resize(m_DictSize);
	}

uint USorter::CharsToWord(const byte *Chars) const
	{
	if (g_Alpha == ALPHA_Amino)
		return CharsToWord_Amino(Chars);
	else if (g_Alpha == ALPHA_Nucleo)
		return CharsToWord_Nucleo(Chars);
	asserta(false);
	return UINT_MAX;
	}

uint USorter::CharsToWord_Amino(const byte *Chars) const
	{
	uint Word = 0;
	for (uint i = 0; i < m_WordLength; ++i)
		{
		uint Letter = g_CharToLetter[Chars[i]];
		if (Letter >= 20)
			return UINT_MAX;
		Word = Word*20 + Letter;
		}
	return Word;
	}

uint USorter::CharsToWord_Nucleo(const byte *Chars) const
	{
	uint Word = 0;
	for (uint i = 0; i < m_WordLength; ++i)
		{
		uint Letter = g_CharToLetter[Chars[i]];
		if (Letter >= 4)
			return UINT_MAX;
		Word = Word*4 + Letter;
		}
	return Word;
	}

void USorter::AddSeq(const byte *Seq, uint L, uint SeqIndex)
	{
	asserta(g_AlphaSize > 0);
	uint Index = SIZE(m_IndexSeqIndexes);
	if (L < m_WordLength)
		return;
	const uint WordCount = L + 1 - m_WordLength;
	for (uint i = 0; i < WordCount; ++i)
		{
		uint Word = CharsToWord(Seq + i);
		if (Word < m_DictSize)
			m_Rows[Word].push_back(Index);
		}
	m_IndexSeqIndexes.push_back(SeqIndex);
	}

namespace {
struct USorterScratch
	{
	struct Hit { int Pos; uint Index; };
	vector<uint32_t> Stamp;
	vector<uint> Counts, Touched, Order;
	vector<Hit> Hits, Work;
	uint32_t Epoch = 0;

	void Reset(uint Size)
		{
		Stamp.resize(max(Stamp.size(), size_t(Size)));
		Counts.resize(max(Counts.size(), size_t(Size)+1));
		Counts[Size] = 0; // All untouched indexes compare equal to this sentinel.
		Touched.clear();
		if (++Epoch == 0)
			{
			std::fill(Stamp.begin(), Stamp.end(), 0);
			Epoch = 1;
			}
		}

	void Add(uint idx)
		{
		if (Stamp[idx] != Epoch)
			{
			Stamp[idx] = Epoch;
			Counts[idx] = 0;
			Touched.push_back(idx);
			}
		++Counts[idx];
		}

	static bool DenseEnough(uint width, size_t hits) { return width <= 4ull*hits; }

	void RankDense(size_t first, uint count)
		{
		RankPrefixDescendingInPlace(Counts.data(), SIZE(Order), count, Order.data());
		std::copy_n(Order.begin(), count, Touched.begin()+first);
		}

	// Mirror the dense Hoare partitions. Equal positive values can exchange
	// places even in a partition whose pivot is an implicit zero. Keep their
	// absolute positions until the subproblem is small enough to materialize.
	void Rank(int left, int right, size_t first, size_t end, uint limit, uint zero)
		{
		if (first >= end || first >= limit) return;
		if (end-first == 1)
			{
			Touched[first] = Hits[first].Index;
			return;
			}
		const uint width = uint(right-left)+1;
		if (DenseEnough(width, end-first))
			{
			Order.assign(width, zero);
			for (size_t k = first; k < end; ++k)
				Order[Hits[k].Pos-left] = Hits[k].Index;
			RankDense(first, uint(min(end-first, limit-first)));
			return;
			}

		const int mid = left + (right-left)/2;
		const auto p = std::lower_bound(Hits.begin()+first, Hits.begin()+end, mid,
		  [](const Hit &h, int pos) { return h.Pos < pos; });
		const uint pivot = p != Hits.begin()+end && p->Pos == mid ? Counts[p->Index] : 0;
		size_t a = first, b = end, lo = first, hi = end;
		int i = left, j = right;
		while (i <= j)
			{
			while (a < b && Hits[a].Pos == i && Counts[Hits[a].Index] > pivot)
				{
				Work[lo++] = Hits[a++];
				++i;
				}
			if (pivot > 0)
				{
				while (a < b && Counts[Hits[b-1].Index] < pivot)
					Work[--hi] = Hits[--b];
				j = a < b ? Hits[b-1].Pos : i-1;
				}
			if (i > j) break;
			const bool lhs = a < b && Hits[a].Pos == i;
			const bool rhs = a < b && Hits[b-1].Pos == j;
			if (!lhs && !rhs)
				{
				// Skip a run of exchanges between two implicit zeros.
				int n = (j-i)/2+1;
				if (a < b) n = min(n, min(Hits[a].Pos-i, j-Hits[b-1].Pos));
				i += n;
				j -= n;
				continue;
				}
			if (i == j)
				{
				// The pivot is already in its final slot, between the children.
				Work[lo] = Hits[a++];
				Touched[lo] = Work[lo].Index;
				}
			else
				{
				if (rhs) Work[lo++] = {i, Hits[--b].Index};
				if (lhs) Work[--hi] = {j, Hits[a++].Index};
				}
			++i;
			--j;
			}
		assert(a == b);
		std::copy(Work.begin()+first, Work.begin()+end, Hits.begin()+first);
		Rank(left, j, first, lo, limit, zero);
		Rank(i, right, hi, end, limit, zero);
		}

	uint Rank(uint IndexSize, uint Limit)
		{
		asserta(IndexSize < INT_MAX);
		// A uint count that wrapped through zero is equivalent to an untouched entry.
		Touched.erase(std::remove_if(Touched.begin(), Touched.end(),
		  [&](uint idx) { return Counts[idx] == 0; }), Touched.end());
		const uint Count = min(SIZE(Touched), Limit);
		if (!Count) return 0;
		// At the root, every hit is still at its original index. Scatter
		// directly into the same dense partition, preserving tie order.
		if (DenseEnough(IndexSize, Touched.size()))
			{
			Order.assign(IndexSize, IndexSize);
			for (uint idx : Touched) Order[idx] = idx;
			RankDense(0, Count);
			return Count;
			}
		Hits.clear();
		for (uint idx : Touched) Hits.push_back({int(idx), idx});
		std::sort(Hits.begin(), Hits.end(), [](const Hit &a, const Hit &b) { return a.Pos < b.Pos; });
		Work.resize(Hits.size());
		Rank(0, int(IndexSize)-1, 0, Hits.size(), Count, IndexSize);
		return Count;
		}
	};
}

void USorter::SearchSeq(const byte *Seq, uint L, vector<uint> &TopSeqIndexes,
  vector<uint> &TopWordCounts)
	{ SearchSeq(Seq,L,TopSeqIndexes,TopWordCounts,UINT_MAX); }

void USorter::SearchSeq(const byte *Seq, uint L, vector<uint> &TopSeqIndexes,
  vector<uint> &TopWordCounts,uint Limit)
	{
	TopSeqIndexes.clear();
	TopWordCounts.clear();

	uint IndexSize = SIZE(m_IndexSeqIndexes);
	if (IndexSize == 0 || Limit == 0)
		return;

	if (L < m_WordLength)
		return;
	const uint WordCount = L + 1 - m_WordLength;
	if (IndexSize >= 4096)
		{
		auto &Scratch = ThreadWorkspace<USorterScratch>();
		Scratch.Reset(IndexSize);
		for (uint i = 0; i < WordCount; ++i)
			{
			const uint Word = CharsToWord(Seq+i);
			if (Word < m_DictSize)
				for (uint idx : m_Rows[Word]) Scratch.Add(idx);
			}
		const uint Count = Scratch.Rank(IndexSize, Limit);
		if (Count) AppendRankedHits(Scratch.Counts, Scratch.Touched.data(), Count, TopSeqIndexes, &TopWordCounts);
		return;
		}
	vector<uint> U(IndexSize, 0);
	for (uint i = 0; i < WordCount; ++i)
		{
		uint Word = CharsToWord(Seq + i);
		if (Word >= m_DictSize)
			continue;
		const vector<uint> &Row = m_Rows[Word];
		const uint n = SIZE(Row);
		for (uint j = 0; j < n; ++j)
			{
			uint TargetSeqIndex = Row[j];
			asserta(TargetSeqIndex < IndexSize);
			U[TargetSeqIndex] += 1;
			}
		}
	RankFromCounts(U,Limit,TopSeqIndexes,&TopWordCounts);
	}

void USorter::EncodeWords(const byte *Seq, uint L, vector<uint> &Words) const
	{
	Words.clear();
	if (L < m_WordLength) return;
	const uint wordCount = L-m_WordLength+1;
	Words.reserve(wordCount);
	for (uint i = 0; i < wordCount; ++i)
		{
		const uint w = CharsToWord(Seq+i);
		if (w < m_DictSize) Words.push_back(w);
		}
	}

void USorter::CountWords(const vector<uint> &Words, vector<uint> &Counts) const
	{
	Counts.assign(m_IndexSeqIndexes.size(),0);
	for (uint w : Words)
		for (uint idx : m_Rows[w])
			++Counts[idx];
	}

void USorter::RankFromCounts(const vector<uint> &U, uint Limit, vector<uint> &TopSeqIndexes,
  vector<uint> *TopWordCounts) const
	{
	TopSeqIndexes.clear();
	if (TopWordCounts) TopWordCounts->clear();
	const uint IndexSize = SIZE(U);
	assert(U.size() == m_IndexSeqIndexes.size());
	if (!IndexSize || !Limit) return;
	auto &Buffer = ThreadWorkspace<vector<uint>>();
	Buffer.resize(IndexSize);
	uint *Order = Buffer.data();
	const uint Count=min(IndexSize,Limit);
	if (Count==IndexSize) QuickSortOrderDesc(U.data(),IndexSize,Order);
	else RankPrefixDescending(U.data(),IndexSize,Count,Order);
	AppendRankedHits(U, Order, Count, TopSeqIndexes, TopWordCounts);
	}

void USorter::AppendRankedHits(const vector<uint> &U, const uint *Order, uint Count,
  vector<uint> &TopSeqIndexes, vector<uint> *TopWordCounts) const
	{
	uint TopSeqIndex = Order[0];
	uint TopWordCount = U[TopSeqIndex];
	uint MinU = TopWordCount/2 - 1;
	if (MinU == 0)
		MinU = 1;
	uint LastWordCount = TopWordCount;
	for (uint i = 0; i < Count; ++i)
		{
		uint Index = Order[i];
		uint WordCount = U[Index];
		asserta(WordCount <= LastWordCount);
		LastWordCount = WordCount;
		if (WordCount < MinU)
			break;
		uint SeqIndex = m_IndexSeqIndexes[Index];
		TopSeqIndexes.push_back(SeqIndex);
		if (TopWordCounts) TopWordCounts->push_back(WordCount);
		}
	}

USorter::NormalizedSearchScratch::NormalizedSearchScratch(const USorter &US)
  : Targets(US.m_IndexSeqIndexes.size()), QueryCounts(US.m_DictSize, 0)
	{
	Order.reserve(Targets.size());
	QueryWords.reserve(US.m_DictSize);
	}

const vector<uint> &USorter::SearchSeqTopKNormalizedExcludeSelf(const byte *Seq, uint SelfSeqIndex,
  const vector<uint> &SeqLengths, uint Limit, NormalizedSearchScratch &Scratch) const
	{
	auto &Order = Scratch.Order;
	Order.clear();
	asserta(SelfSeqIndex < SeqLengths.size());
	const uint L = SeqLengths[SelfSeqIndex];
	if (!Limit || L < m_WordLength || m_IndexSeqIndexes.empty()) return Order;
	asserta(Scratch.Targets.size() == m_IndexSeqIndexes.size() && Scratch.QueryCounts.size() == m_DictSize);
	if (++Scratch.Epoch == 0)
		{
		for (auto &t : Scratch.Targets) t.Stamp = 0;
		Scratch.Epoch = 1;
		}

	// A word contributes query occurrences times target occurrences. Scan its
	// posting list once, even when it appears many times in the query.
	Scratch.QueryWords.clear();
	const uint WordCount = L - m_WordLength + 1;
	for (uint i = 0; i < WordCount; ++i)
		{
		const uint w = CharsToWord(Seq + i);
		if (w < m_DictSize && Scratch.QueryCounts[w]++ == 0)
			Scratch.QueryWords.push_back(w);
		}
	for (uint w : Scratch.QueryWords)
		{
		const uint Occurrences = Scratch.QueryCounts[w];
		Scratch.QueryCounts[w] = 0;
		for (uint idx : m_Rows[w])
			{
			const uint SeqIndex = m_IndexSeqIndexes[idx];
			assert(SeqIndex < SeqLengths.size());
			if (SeqIndex == SelfSeqIndex || SeqLengths[SeqIndex] == 0) continue;
			auto &t = Scratch.Targets[idx];
			if (t.Stamp != Scratch.Epoch)
				{
				t.Stamp = Scratch.Epoch;
				t.WordCount = 0;
				Order.push_back(idx);
				}
			t.WordCount += Occurrences;
			}
		}

	for (uint idx : Order)
		{
		auto &t = Scratch.Targets[idx];
		const uint TargetLength = SeqLengths[m_IndexSeqIndexes[idx]];
		t.Score = float(t.WordCount) / std::sqrt(float(L) * float(TargetLength));
		}
	const uint Count = min(Limit, SIZE(Order));
	std::partial_sort(Order.begin(), Order.begin() + Count, Order.end(), [&](uint a, uint b)
		{
		const auto &x = Scratch.Targets[a], &y = Scratch.Targets[b];
		if (x.Score != y.Score) return x.Score > y.Score;
		if (x.WordCount != y.WordCount) return x.WordCount > y.WordCount;
		return m_IndexSeqIndexes[a] < m_IndexSeqIndexes[b];
		});
	Order.resize(Count);
	for (uint &idx : Order) idx = m_IndexSeqIndexes[idx];
	return Order;
	}

void cmd_usorter()
	{
	const string QueryFileName = opt(usorter);
	const string DBFileName = opt(db);

	MultiSequence Query;
	Query.FromFASTA(QueryFileName);

	MultiSequence DB;
	DB.FromFASTA(DBFileName);

	SetAlpha(ALPHA_Amino);

	USorter US;
	US.Init();
	const uint DBSeqCount = DB.GetSeqCount();
	for (uint DBSeqIndex = 0; DBSeqIndex < DBSeqCount; ++DBSeqIndex)
		{
		const Sequence *seq = DB.GetSequence(DBSeqIndex);
		const byte *SeqChars = (const byte *) seq->GetBytePtr();
		uint L = (uint) seq->GetLength();
		US.AddSeq(SeqChars, L, DBSeqIndex);
		}

	const uint QuerySeqCount = Query.GetSeqCount();
	for (uint QuerySeqIndex = 0; QuerySeqIndex < QuerySeqCount; ++QuerySeqIndex)
		{
		const Sequence *seq = Query.GetSequence(QuerySeqIndex);
		const byte *SeqChars = (const byte *) seq->GetBytePtr();
		uint L = (uint) seq->GetLength();

		vector<uint> TopSeqIndexes;
		vector<uint> TopWordCounts;
		US.SearchSeq(SeqChars, L, TopSeqIndexes, TopWordCounts);

		const uint n = SIZE(TopSeqIndexes);
		asserta(SIZE(TopWordCounts) == n);
		Log("\n");
		Log("Q>%s, %u hits\n", Query.GetLabel(QuerySeqIndex));
		for (uint i = 0; i < n; ++i)
			{
			uint DBSeqIndex = TopSeqIndexes[i];
			uint Count = TopWordCounts[i];
			Log("  [%4u]  %s\n", Count, DB.GetLabel(DBSeqIndex));
			}
		}
	}

#pragma once

class USorter
	{
	void AppendRankedHits(const vector<uint> &Counts, const uint *Order, uint Count,
	  vector<uint> &TopSeqIndexes, vector<uint> *TopWordCounts) const;
public:
	const MultiSequence m_MFA;
	vector<vector<uint> > m_Rows;
	vector<uint> m_IndexSeqIndexes;
	uint m_WordLength = 0; // 3;
	uint m_DictSize = 0; // myipow(20, 3);

public:
	void Init();
	void AddSeq(const byte *Seq, uint L, uint SeqIndex);
	void EncodeWords(const byte *Seq, uint L, vector<uint> &Words) const;
	void CountWords(const vector<uint> &Words, vector<uint> &Counts) const;
	void RankFromCounts(const vector<uint> &Counts, uint Limit, vector<uint> &TopSeqIndexes,
	  vector<uint> *TopWordCounts = nullptr) const;
	uint CharsToWord(const byte *Chars) const;
	uint CharsToWord_Nucleo(const byte *Chars) const;
	uint CharsToWord_Amino(const byte *Chars) const;
	void SearchSeq(const byte *Seq, uint L,
	  vector<uint> &TopSeqIndexes, vector<uint> &TopWordCounts);
	void SearchSeq(const byte *Seq, uint L,
	  vector<uint> &TopSeqIndexes, vector<uint> &TopWordCounts,uint Limit);
	};

#pragma once

class TransAln
	{
public:
// Input data
	const MultiSequence *m_MSA = 0;
	const MultiSequence *m_FreshSeqs = 0;
	const vector<uint> *m_FreshIndexToMSAIndex = 0;
	const vector<string> *m_PWPaths = 0;
	uint m_MSAColCount = 0;

// Derived data
	uint m_ExtendedMSAColCount = 0;
	struct FreshRow
		{
		const Sequence *Seq;
		uint MSAIndex;
		const string *Path;
		};
	vector<FreshRow> m_FreshRows;
	vector<vector<uint>> m_PosToCol;
	vector<vector<uint>> m_Columns; // Refined output column of each ungapped residue.
	vector<uint> m_MSAColToMaxInserts;
	vector<uint> m_InsertStart;
	MultiSequence *m_ExtendedMSA = 0;

public:
	void Init(const MultiSequence &MSA,
	  const MultiSequence &FreshSeqs,
	  const vector<uint> &FreshIndexToMSAIndex,
	  const vector<string> &PWPaths);

	void InitProjection(const MultiSequence &MSA, vector<FreshRow> Rows);
	void RefineProjection(uint ProfileCount);
	template<class Put> void WalkProjection(uint Row, Put put) const;
	// Row indexes start with the backbone, followed by the fresh sequences.
	// A wrapped slice starts on an 80-column boundary and includes its final LF.
	// PlaceResidues writes only letters into an already padded slice.
	void PlaceResidues(uint Row, uint FirstCol, uint ColCount, char *Dest, bool Wrap) const;
	void RenderRow(uint Row, uint FirstCol, uint ColCount, char *Dest, bool Wrap) const;
	void LogMe() const;
	void LogTPath1Aln(uint FreshIndex) const;
	void LogTPath2Aln(uint FreshIndex, bool WithPath = true) const;
	void LogMPathAln(uint MSAIndex, bool WithPath = true) const;

	uint GetFreshCount() const;
	uint GetMSACount() const;
	const string &GetFreshLabel(uint MSAIndex) const;
	const string &GetMSALabel(uint MSAIndex) const;
	const Sequence &GetMSASeq(uint MSAIndex) const;
	const Sequence &GetFreshSeq(uint FreshIndex) const;
	uint GetMSAIndex(uint FreshIndex) const;
	const string &GetPWPath(uint FreshIndex) const;
	void MakeMPath(string &MPath) const;
	uint GetUngappedMSASeqLength(uint MSAIndex) const;
	uint GetFreshSeqLength(uint MSAIndex) const;
	uint GetMSAColCount() const { return m_MSAColCount; }
	void MakeMSAPath(uint MSAIndex, string &MSAPath) const;
	void MakeTPath1(uint FreshIndex, string &Path1) const;
	void MakeTPath2(uint FreshIndex, string &Path2) const;
	void SetMaxInserts();
	void MakeExtendedMSA();
	Sequence *ExtendMSASeq(uint MSAIndex) const;
	Sequence *ExtendFreshSeq(uint MSAIndex) const;
	};

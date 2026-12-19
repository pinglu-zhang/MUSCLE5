#include "muscle.h"
#include "ensemble.h"
#include "qscorer.h"
#include <omp.h>
#include <ctype.h>

#pragma warning(3: 4365)	// signed/unsigned conversion

static inline uint64 SplitMix64_Ens(uint64 x)
	{
	x += 0x9e3779b97f4a7c15ULL;
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
	x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
	return x ^ (x >> 31);
	}

static char ReadFirstChar(const string &FileName)
	{
	FILE *f = fopen(FileName.c_str(), "rb");
	if (f == 0)
		Die("Cannot open %s, errno=%d %s", FileName.c_str(), errno, strerror(errno));
	char Chunk[4096];
	for (;;)
		{
		size_t Got = fread(Chunk, 1, sizeof(Chunk), f);
		if (Got == 0)
			{
			if (ferror(f))
				{
				int err = errno;
				fclose(f);
				Die("Read error in %s, errno=%d %s", FileName.c_str(), err, strerror(err));
				}
			fclose(f);
			return '\0';
			}
		for (size_t i = 0; i < Got; ++i)
			{
			unsigned char ch = (unsigned char) Chunk[i];
			if (ch != ' ' && ch != '\t' && ch != '\r' && ch != '\n')
				{
				fclose(f);
				return (char) ch;
				}
			}
		}
	}

static void ReadWholeFileFast(const string &FileName, vector<char> &Buf)
	{
	FILE *f = fopen(FileName.c_str(), "rb");
	if (f == 0)
		Die("Cannot open %s, errno=%d %s", FileName.c_str(), errno, strerror(errno));
	if (fseek(f, 0, SEEK_END) != 0)
		{
		fclose(f);
		Die("fseek failed on %s", FileName.c_str());
		}
#if defined(_MSC_VER)
	int64 Sz = _ftelli64(f);
#else
	int64 Sz = ftello(f);
#endif
	if (Sz < 0)
		{
		fclose(f);
		Die("ftell failed on %s", FileName.c_str());
		}
	rewind(f);
	Buf.resize(size_t(Sz));
	size_t Off = 0;
	while (Off < size_t(Sz))
		{
		size_t Chunk = min(size_t(Sz) - Off, size_t(1u << 26));
		size_t Got = fread(Buf.data() + Off, 1, Chunk, f);
		if (Got == 0)
			{
			if (ferror(f))
				{
				int err = errno;
				fclose(f);
				Die("Read error in %s, errno=%d %s", FileName.c_str(), err, strerror(err));
				}
			break;
			}
		Off += Got;
		}
	Buf.resize(Off);
	fclose(f);
	}

struct FastaRecordSlice
	{
	const char *label_ptr;
	size_t label_len;
	const char *seq_ptr;
	size_t seq_len;
	};

static void ParseMSAFromBufferFast(const char *Buf, size_t Len, MSA &M)
	{
	M.Clear();
	vector<FastaRecordSlice> Recs;
	size_t i = 0;
	while (i < Len)
		{
		while (i < Len && (Buf[i] == '\n' || Buf[i] == '\r' || Buf[i] == ' ' || Buf[i] == '\t'))
			++i;
		if (i >= Len)
			break;
		if (Buf[i] != '>')
			Die("Invalid FASTA format, expected '>'");
		++i;
		size_t lbl_start = i;
		while (i < Len && Buf[i] != '\n' && Buf[i] != '\r')
			++i;
		size_t lbl_len = i - lbl_start;
		while (i < Len && (Buf[i] == '\n' || Buf[i] == '\r'))
			++i;
		size_t seq_start = i;
		while (i < Len)
			{
			if (Buf[i] == '>' && (i == 0 || Buf[i - 1] == '\n' || Buf[i - 1] == '\r'))
				break;
			++i;
			}
		FastaRecordSlice R;
		R.label_ptr = Buf + lbl_start;
		R.label_len = lbl_len;
		R.seq_ptr = Buf + seq_start;
		R.seq_len = i - seq_start;
		Recs.push_back(R);
		}

	const uint SeqCount = SIZE(Recs);
	if (SeqCount == 0)
		Die("Empty FASTA");

	size_t ColCount64 = 0;
	for (size_t k = 0; k < Recs[0].seq_len; ++k)
		{
		unsigned char ch = (unsigned char) Recs[0].seq_ptr[k];
		if (ch > 32)
			++ColCount64;
		}
	const uint ColCount = uint(ColCount64);
	M.SetSize(SeqCount, ColCount);

	for (uint s = 0; s < SeqCount; ++s)
		{
		const FastaRecordSlice &R = Recs[s];
		char *NameBuf = new char[R.label_len + 1];
		if (R.label_len > 0)
			memcpy(NameBuf, R.label_ptr, R.label_len);
		NameBuf[R.label_len] = 0;
		M.m_szNames[s] = NameBuf;

		char *Dst = M.m_szSeqs[s];
		uint w = 0;
		const char *Src = R.seq_ptr;
		const size_t SLen = R.seq_len;
		for (size_t k = 0; k < SLen; ++k)
			{
			unsigned char ch = (unsigned char) Src[k];
			if (ch > 32)
				{
				if (w >= ColCount)
					Die("MSA not aligned, seq >%s longer than %u", NameBuf, ColCount);
				if (ch >= 'a' && ch <= 'z')
					ch -= 32;
				Dst[w++] = (char) ch;
				}
			}
		if (w != ColCount)
			Die("MSA not aligned, seq lengths %u, %u", ColCount, w);
		Dst[ColCount] = 0;
		}
	}

void Ensemble::SetDerived()
	{
	ToUpper();
	MapLabels();
	SortMSAs();
	SetUngappedSeqs();
	m_ColumnsReady = false;
	}

void Ensemble::EnsureColumns() const
	{
	if (m_ColumnsReady)
		return;
#pragma omp critical(ensemble_columns)
		{
		if (!m_ColumnsReady)
			const_cast<Ensemble *>(this)->BuildColumnsFast();
		}
	}

void Ensemble::MapLabels()
	{
	asserta(!m_MSAs.empty());
	const MSA &M0 = *m_MSAs[0];
	const uint SeqCount = M0.GetSeqCount();
	M0.GetLabelToSeqIndex(m_Labels0, m_LabelToSeqIndex0);
	asserta(SIZE(m_Labels0) == SeqCount);

	m_FastLabelToSeqIndex0.clear();
	m_FastLabelToSeqIndex0.reserve(size_t(SeqCount) * 2 + 1);
	for (uint s = 0; s < SeqCount; ++s)
		m_FastLabelToSeqIndex0.emplace(m_Labels0[s], s);
	}

void Ensemble::SortMSA(MSA &M)
	{
	const MSA &M0 = *m_MSAs[0];
	asserta(&M != &M0);

	const uint SeqCount = GetSeqCount();
	char **szSeqsSorted = myalloc(char *, SeqCount);
	memset_zero(szSeqsSorted, SeqCount);
	for (uint SeqIndex = 0; SeqIndex < SeqCount; ++SeqIndex)
		{
		string Label(M.GetSeqName(SeqIndex));
		auto p = m_FastLabelToSeqIndex0.find(Label);
		if (p == m_FastLabelToSeqIndex0.end())
			Die("SortMSA, different labels (%s)", Label.c_str());
		uint SeqIndex0 = p->second;
		if (szSeqsSorted[SeqIndex0] != 0)
			Die("SortMSA, duplicate label (%s)", Label.c_str());
		szSeqsSorted[SeqIndex0] = M.m_szSeqs[SeqIndex];
		}
	M.m_szNames = M0.m_szNames;
	M.m_szSeqs = szSeqsSorted;
	}

void Ensemble::SortMSAs()
	{
	const uint MSACount = GetMSACount();
	const uint SeqCount = GetSeqCount();
	if (MSACount <= 1)
		return;

	for (uint MSAIndex = 1; MSAIndex < MSACount; ++MSAIndex)
		{
		const uint SeqCount2 = m_MSAs[MSAIndex]->GetSeqCount();
		if (SeqCount2 != SeqCount)
			Die("Bad ensemble, different nr seqs");
		}

	const uint Threads = omp_in_parallel() ? 1u : min(MSACount - 1, GetRequestedThreadCount());
#pragma omp parallel for num_threads(Threads) if(Threads > 1) schedule(dynamic, 1)
	for (int MSAIndex = 1; MSAIndex < (int) MSACount; ++MSAIndex)
		SortMSA(*m_MSAs[MSAIndex]);
	}

void Ensemble::FromEFA(const string &FN)
	{
	Clear();

	vector<char> Buf;
	ReadWholeFileFast(FN, Buf);
	if (Buf.empty())
		Die("Empty EFA (%s)", FN.c_str());

	size_t p = 0;
	while (p < Buf.size() && (Buf[p] == '\n' || Buf[p] == '\r' || Buf[p] == ' ' || Buf[p] == '\t'))
		++p;
	if (p >= Buf.size() || Buf[p] != '<')
		Die("Invalid EFA, must start with '<' (%s)", FN.c_str());

	struct SectionSlice { size_t start; size_t len; };
	vector<SectionSlice> Slices;

	while (p < Buf.size())
		{
		asserta(Buf[p] == '<');
		++p;
		size_t name_start = p;
		while (p < Buf.size() && Buf[p] != '\n' && Buf[p] != '\r')
			++p;
		m_MSANames.emplace_back(Buf.data() + name_start, p - name_start);
		while (p < Buf.size() && (Buf[p] == '\n' || Buf[p] == '\r'))
			++p;
		size_t body_start = p;
		while (p < Buf.size())
			{
			if (Buf[p] == '<' && (p == 0 || Buf[p - 1] == '\n' || Buf[p - 1] == '\r'))
				break;
			++p;
			}
		Slices.push_back({ body_start, p - body_start });
		}

	const uint MSACount = SIZE(Slices);
	if (MSACount == 0 || MSACount != SIZE(m_MSANames))
		Die("Invalid EFA, %u MSAs %u names (%s)", MSACount, SIZE(m_MSANames), FN.c_str());

	m_MSAs.resize(MSACount, 0);
	for (uint m = 0; m < MSACount; ++m)
		m_MSAs[m] = new MSA;

	const uint Threads = omp_in_parallel() ? 1u : min(MSACount, GetRequestedThreadCount());
#pragma omp parallel for num_threads(Threads) if(Threads > 1) schedule(dynamic, 1)
	for (int m = 0; m < (int) MSACount; ++m)
		ParseMSAFromBufferFast(Buf.data() + Slices[m].start, Slices[m].len, *m_MSAs[m]);

	vector<char>().swap(Buf);
	SetDerived();
	}

void Ensemble::ToEFA(const string &FN) const
	{
	if (FN.empty())
		return;
	FILE *f = CreateStdioFile(FN);
	setvbuf(f, NULL, _IOFBF, 1 << 22);
	const uint MSACount = GetMSACount();
	asserta(SIZE(m_MSANames) == MSACount);
	for (uint MSAIndex = 0; MSAIndex < MSACount; ++MSAIndex)
		{
		const string &MSAName = m_MSANames[MSAIndex];
		fprintf(f, "<%s\n", MSAName.c_str());
		const MSA &M = *m_MSAs[MSAIndex];
		M.ToFASTAFile(f);
		}
	CloseStdioFile(f);
	}

void Ensemble::FromFile(const string &FN)
	{
	char c = ReadFirstChar(FN);
	if (c == '<')
		FromEFA(FN);
	else
		FromMSAPaths(FN);
	}

void Ensemble::FromMSAPaths(const string &FN)
	{
	Clear();

	m_MSANames.clear();
	ReadStringsFromFile(FN, m_MSANames);
	const uint MSACount = SIZE(m_MSANames);
	if (MSACount == 0)
		{
		Warning("Empty ensemble");
		return;
		}

	m_MSAs.resize(MSACount, 0);
	for (uint m = 0; m < MSACount; ++m)
		m_MSAs[m] = new MSA;

	const uint Threads = omp_in_parallel() ? 1u : min(MSACount, GetRequestedThreadCount());
#pragma omp parallel for num_threads(Threads) if(Threads > 1) schedule(dynamic, 1)
	for (int MSAIndex = 0; MSAIndex < (int) MSACount; ++MSAIndex)
		{
		vector<char> Buf;
		ReadWholeFileFast(m_MSANames[MSAIndex], Buf);
		ParseMSAFromBufferFast(Buf.data(), Buf.size(), *m_MSAs[MSAIndex]);
		}
	ProgressStep(MSACount - 1, MSACount, "Reading m_MSAs");

	if (opt(basename))
		{
		for (uint MSAIndex = 0; MSAIndex < MSACount; ++MSAIndex)
			{
			const string &MSAFileName = m_MSANames[MSAIndex];
			m_MSANames[MSAIndex] = string(BaseName(MSAFileName.c_str()));
			}
		}

	if (opt(intsuffix))
		{
		for (uint MSAIndex = 0; MSAIndex < MSACount; ++MSAIndex)
			{
			string Name = m_MSANames[MSAIndex];
			Psa(Name, ".%u", MSAIndex);
			m_MSANames[MSAIndex] = Name;
			}
		}

	SetDerived();
	}

uint Ensemble::GetSeqCount() const
	{
	if (m_MSAs.empty())
		return 0;
	uint SeqCount = m_MSAs[0]->GetSeqCount();
	return SeqCount;
	}

void Ensemble::ToUpper()
	{
	const uint MSACount = GetMSACount();
	const uint SeqCount = GetSeqCount();
	if (MSACount == 0 || SeqCount == 0)
		return;

	const uint Threads = omp_in_parallel() ? 1u : min(MSACount, GetRequestedThreadCount());
#pragma omp parallel for num_threads(Threads) if(Threads > 1) schedule(dynamic, 1)
	for (int MSAIndex = 0; MSAIndex < (int) MSACount; ++MSAIndex)
		{
		MSA &M = *m_MSAs[MSAIndex];
		const uint ColCount = M.GetColCount();
		for (uint SeqIndex = 0; SeqIndex < SeqCount; ++SeqIndex)
			{
			char *Seq = M.m_szSeqs[SeqIndex];
			for (uint i = 0; i < ColCount; ++i)
				{
				unsigned char ch = (unsigned char) Seq[i];
				if (ch >= 'a' && ch <= 'z')
					Seq[i] = (char) (ch - 32);
				}
			}
		}
	}

void Ensemble::MakeResampledMSA(const vector<uint> &UniqueIxs, MSA &M) const
	{
	EnsureColumns();
	M.Clear();
	const uint ColCount = SIZE(UniqueIxs);
	const uint SeqCount = GetSeqCount();
	M.SetSize(SeqCount, ColCount);

	for (uint SeqIndex = 0; SeqIndex < SeqCount; ++SeqIndex)
		{
		const string &Label = m_Labels0[SeqIndex];
		M.m_szNames[SeqIndex] = mystrsave(Label.c_str());
		}

	vector<const MSA *> SrcMSAs(ColCount);
	vector<uint> SrcCols(ColCount);
	for (uint ColIndex = 0; ColIndex < ColCount; ++ColIndex)
		{
		uint UniqueIx = UniqueIxs[ColIndex];
		asserta(UniqueIx < SIZE(m_UniqueIxs));
		uint Ix = m_UniqueIxs[UniqueIx];
		SrcMSAs[ColIndex] = m_MSAs[m_IxToMSAIndex[Ix]];
		SrcCols[ColIndex] = m_IxToColIndex[Ix];
		}

	const uint Threads = omp_in_parallel() ? 1u : GetRequestedThreadCount();
#pragma omp parallel for num_threads(Threads) if(Threads > 1 && SeqCount >= 64) schedule(static)
	for (int SeqIndex = 0; SeqIndex < (int) SeqCount; ++SeqIndex)
		{
		char *Dst = M.m_szSeqs[SeqIndex];
		for (uint ColIndex = 0; ColIndex < ColCount; ++ColIndex)
			Dst[ColIndex] = SrcMSAs[ColIndex]->m_szSeqs[SeqIndex][SrcCols[ColIndex]];
		}
	}

void Ensemble::GetHiQualUniqueIxs(double MaxGapFract, double MinConf,
  vector<uint> &UniqueIxs) const
	{
	EnsureColumns();
	UniqueIxs.clear();
	const uint N = SIZE(m_UniqueIxs);
	for (uint UniqueIx = 0; UniqueIx < N; ++UniqueIx)
		{
		uint Ix = m_UniqueIxs[UniqueIx];
		double Conf = GetConf(UniqueIx);
		if (Conf < MinConf)
			continue;
		double GapFract = GetGapFract(Ix);
		if (GapFract <= MaxGapFract)
			UniqueIxs.push_back(UniqueIx);
		}
	}

uint Ensemble::GetMedianHiQualColCount(double MaxGapFract, double MinConf) const
	{
	EnsureColumns();
	vector<uint> ColCounts;
	const uint MSACount = SIZE(m_MSAs);
	if (MSACount == 0)
		return 0;

	for (uint MSAIndex = 0; MSAIndex < MSACount; ++MSAIndex)
		{
		const MSA &M = *m_MSAs[MSAIndex];
		const uint SeqCount = M.GetSeqCount();
		const uint ColCount = M.GetColCount();
		uint NonGappyColCount = 0;
		for (uint ColIndex = 0; ColIndex < ColCount; ++ColIndex)
			{
			double Conf = GetConf_MSACol(MSAIndex, ColIndex);
			if (Conf < MinConf)
				continue;
			uint Ix = m_MSAColToIx[MSAIndex][ColIndex];
			uint GapCount = m_ColGapCounts[Ix];
			double GapFract = double(GapCount)/double(SeqCount);
			if (GapFract <= MaxGapFract)
				++NonGappyColCount;
			}
		ColCounts.push_back(NonGappyColCount);
		}
	sort(ColCounts.begin(), ColCounts.end());
	uint MedianColCount = ColCounts[MSACount/2];
	return MedianColCount;
	}

void Ensemble::SetUngappedSeqs()
	{
	m_UngappedSeqs.clear();
	const MSA &M0 = *m_MSAs[0];
	const uint SeqCount = M0.GetSeqCount();
	m_UngappedSeqs.resize(SeqCount);

	const uint Threads0 = omp_in_parallel() ? 1u : GetRequestedThreadCount();
#pragma omp parallel for num_threads(Threads0) if(Threads0 > 1 && SeqCount >= 64) schedule(static)
	for (int SeqIndex = 0; SeqIndex < (int) SeqCount; ++SeqIndex)
		M0.GetUngappedSeqStr(uint(SeqIndex), m_UngappedSeqs[SeqIndex]);

	const uint MSACount = GetMSACount();
	if (MSACount <= 1)
		return;

	const uint Threads = omp_in_parallel() ? 1u : min(MSACount - 1, GetRequestedThreadCount());
#pragma omp parallel for num_threads(Threads) if(Threads > 1) schedule(dynamic, 1)
	for (int MSAIndex = 1; MSAIndex < (int) MSACount; ++MSAIndex)
		{
		const MSA &M = *m_MSAs[MSAIndex];
		asserta(M.GetSeqCount() == SeqCount);
		string UngappedSeq;
		for (uint SeqIndex = 0; SeqIndex < SeqCount; ++SeqIndex)
			{
			asserta(strcmp(M0.m_szNames[SeqIndex], M.m_szNames[SeqIndex]) == 0);
			M.GetUngappedSeqStr(SeqIndex, UngappedSeq);
			if (UngappedSeq != m_UngappedSeqs[SeqIndex])
				{
#pragma omp critical
				{
				const uint L = SIZE(UngappedSeq);
				const uint L2 = SIZE(m_UngappedSeqs[SeqIndex]);
				Log(">%s\n", M0.m_szNames[SeqIndex]);
				Log("%s\n", UngappedSeq.c_str());
				Log("%s\n", m_UngappedSeqs[SeqIndex].c_str());
				for (uint i = 0; i < max(L, L2); ++i)
					{
					if (i >= min(L, L2))
						{
						Log("*");
						continue;
						}
					char c = UngappedSeq[i];
					char c2 = m_UngappedSeqs[SeqIndex][i];
					if (c == c2)
						Log(" ");
					else
						Log("d");
					}
				Log("\n");
				Die("MSA %u UngappedSeq != m_UngappedSeqs[%u]",
				  uint(MSAIndex), SeqIndex);
				}
				}
			}
		}
	}

void Ensemble::SetColToPosVec()
	{
	// Replaced by row-streaming BuildColumnsFast() without O(MSACount * SeqCount * ColCount) RAM.
	}

void Ensemble::GetColumn(uint MSAIndex, uint ColIndex,
  string &ColStr, vector<int> &PosVec) const
	{
	ColStr.clear();
	PosVec.clear();

	const MSA &M = *m_MSAs[MSAIndex];
	const uint SeqCount = GetSeqCount();
	ColStr.resize(SeqCount, '?');
	PosVec.resize(SeqCount, INT_MAX);
	for (uint SeqIndex = 0; SeqIndex < SeqCount; ++SeqIndex)
		{
		const char *Seq = M.m_szSeqs[SeqIndex];
		char c = Seq[ColIndex];
		ColStr[SeqIndex] = c;

		int Pos = 0;
		for (uint k = 0; k < ColIndex; ++k)
			if (!isgap(Seq[k]))
				++Pos;
		int Pos1 = isgap(c) ? (Pos == 0 ? 0 : -Pos) : (Pos + 1);
		PosVec[SeqIndex] = Pos1;
		}
	}

void Ensemble::BuildColumnsFast()
	{
	m_ColumnStrings.clear();
	m_ColumnPositions.clear();
	m_ColToPosVec.clear();
	m_UniqueColMap.clear();
	m_IxToMSAIndex.clear();
	m_IxToColIndex.clear();
	m_MSAColToIx.clear();
	m_UniqueIxs.clear();
	m_UniqueIxToIxs.clear();
	m_IxToUniqueIx.clear();
	m_ColGapCounts.clear();
	m_DigestToUniqueIx.clear();

	const uint MSACount = GetMSACount();
	const uint SeqCount = GetSeqCount();
	if (MSACount == 0)
		{
		m_ColumnsReady = true;
		return;
		}

	vector<uint> MSAOffsets(MSACount + 1, 0);
	m_MSAColToIx.resize(MSACount);
	uint64 TotalCols64 = 0;
	for (uint m = 0; m < MSACount; ++m)
		{
		uint ColCount = m_MSAs[m]->GetColCount();
		TotalCols64 += ColCount;
		if (TotalCols64 > UINT_MAX)
			Die("Ensemble total columns exceed 32-bit limit (%llu)", (unsigned long long) TotalCols64);
		MSAOffsets[m + 1] = uint(TotalCols64);
		m_MSAColToIx[m].resize(ColCount);
		}

	const uint TotalCols = MSAOffsets[MSACount];
	m_IxToMSAIndex.resize(TotalCols);
	m_IxToColIndex.resize(TotalCols);
	m_ColGapCounts.assign(TotalCols, 0);

	for (uint m = 0; m < MSACount; ++m)
		{
		const uint Base = MSAOffsets[m];
		const uint ColCount = m_MSAs[m]->GetColCount();
		for (uint c = 0; c < ColCount; ++c)
			{
			uint Ix = Base + c;
			m_MSAColToIx[m][c] = Ix;
			m_IxToMSAIndex[Ix] = m;
			m_IxToColIndex[Ix] = c;
			}
		}

	vector<uint64> RS1(SeqCount), RS2(SeqCount), RS3(SeqCount);
	for (uint s = 0; s < SeqCount; ++s)
		{
		RS1[s] = SplitMix64_Ens(uint64(s) * 3ULL + 1ULL);
		RS2[s] = SplitMix64_Ens(uint64(s) * 3ULL + 2ULL);
		RS3[s] = SplitMix64_Ens(uint64(s) * 3ULL + 3ULL);
		}

	vector<EnsembleColDigest> Digests(TotalCols);

	const uint Threads = omp_in_parallel() ? 1u : min(MSACount, GetRequestedThreadCount());
#pragma omp parallel for num_threads(Threads) if(Threads > 1) schedule(dynamic, 1)
	for (int m = 0; m < (int) MSACount; ++m)
		{
		const MSA &M = *m_MSAs[m];
		const uint ColCount = M.GetColCount();
		const uint Base = MSAOffsets[m];
		EnsembleColDigest *D = Digests.data() + Base;
		uint *G = m_ColGapCounts.data() + Base;

		for (uint s = 0; s < SeqCount; ++s)
			{
			const char *Seq = M.m_szSeqs[s];
			const uint64 r1 = RS1[s];
			const uint64 r2 = RS2[s];
			const uint64 r3 = RS3[s];

			int pos = 0;
			uint64 gap_h1 = SplitMix64_Ens(r1 ^ 0ULL);
			uint64 gap_h2 = SplitMix64_Ens(r2 ^ 0ULL);
			uint64 gap_h3 = SplitMix64_Ens(r3 ^ 0ULL);

			for (uint c = 0; c < ColCount; ++c)
				{
				char ch = Seq[c];
				if (isgap(ch))
					{
					D[c].h1 += gap_h1;
					D[c].h2 += gap_h2;
					D[c].h3 += gap_h3;
					++G[c];
					}
				else
					{
					++pos;
					uint64 up = uint64(uint32(pos));
					uint64 un = uint64(uint32(-pos));
					D[c].h1 += SplitMix64_Ens(r1 ^ up);
					D[c].h2 += SplitMix64_Ens(r2 ^ up);
					D[c].h3 += SplitMix64_Ens(r3 ^ up);
					gap_h1 = SplitMix64_Ens(r1 ^ un);
					gap_h2 = SplitMix64_Ens(r2 ^ un);
					gap_h3 = SplitMix64_Ens(r3 ^ un);
					}
				}
			}
		}

	m_DigestToUniqueIx.reserve(size_t(TotalCols) * 2 + 1);
	m_IxToUniqueIx.resize(TotalCols);
	for (uint Ix = 0; Ix < TotalCols; ++Ix)
		{
		const EnsembleColDigest &dg = Digests[Ix];
		auto res = m_DigestToUniqueIx.emplace(dg, SIZE(m_UniqueIxs));
		uint UniqueIx = res.first->second;
		if (res.second)
			{
			m_UniqueIxs.push_back(Ix);
			m_UniqueIxToIxs.emplace_back(1, Ix);
			}
		else
			{
			m_UniqueIxToIxs[UniqueIx].push_back(Ix);
			}
		m_IxToUniqueIx[Ix] = UniqueIx;
		}

	m_ColumnsReady = true;
	}

void Ensemble::SetColumns()
	{
	m_ColumnsReady = false;
	BuildColumnsFast();
	}

void Ensemble::SetUniqueColMap()
	{
	}

void Ensemble::ValidateUniqueColMap1(uint MSAIndex, uint ColIndex) const
	{
	EnsureColumns();
	asserta(ColIndex < SIZE(m_MSAColToIx[MSAIndex]));
	uint Ix = m_MSAColToIx[MSAIndex][ColIndex];
	asserta(Ix < SIZE(m_IxToUniqueIx));
	uint UniqueIx = m_IxToUniqueIx[Ix];
	asserta(UniqueIx < SIZE(m_UniqueIxToIxs));
	}

void Ensemble::ValidateUniqueIx(uint UniqueIx) const
	{
	EnsureColumns();
	asserta(UniqueIx < SIZE(m_UniqueIxs));
	asserta(UniqueIx < SIZE(m_UniqueIxToIxs));
	}

void Ensemble::ValidateUniqueColMap() const
	{
	EnsureColumns();
	}

double Ensemble::GetGapFract(uint Ix) const
	{
	EnsureColumns();
	asserta(Ix < SIZE(m_ColGapCounts));
	const uint SeqCount = GetSeqCount();
	return double(m_ColGapCounts[Ix]) / double(SeqCount);
	}

void Ensemble::SubsampleWithReplacement(double MaxGapFract,
  uint ColCount, MSA &M) const
	{
	EnsureColumns();
	vector<uint> Ixs;
	GetIxSubset(MaxGapFract, Ixs);
	SubsampleWithReplacement(Ixs, ColCount, M);
	}

void Ensemble::SubsampleWithReplacement(const vector<uint> &Ixs,
  uint ColCount, MSA &M) const
	{
	EnsureColumns();
	asserta(ColCount > 0);
	const uint SeqCount = GetSeqCount();
	M.SetSize(SeqCount, ColCount);

	asserta(SIZE(m_Labels0) == SeqCount);
	for (uint SeqIndex = 0; SeqIndex < SeqCount; ++SeqIndex)
		{
		const string &Label = m_Labels0[SeqIndex];
		M.m_szNames[SeqIndex] = mystrsave(Label.c_str());
		}

	const uint N = SIZE(Ixs);
	const uint Limit = min(ColCount, N);
	for (uint i = 0; i < Limit; ++i)
		{
		uint r = randu32()%N;
		uint Ix = Ixs[r];
		const MSA &SrcM = *m_MSAs[m_IxToMSAIndex[Ix]];
		uint SrcCol = m_IxToColIndex[Ix];
		for (uint SeqIndex = 0; SeqIndex < SeqCount; ++SeqIndex)
			M.m_szSeqs[SeqIndex][i] = SrcM.m_szSeqs[SeqIndex][SrcCol];
		}
	}

void Ensemble::GetIxSubset(double MaxGapFract, vector<uint> &Ixs) const
	{
	EnsureColumns();
	Ixs.clear();
	const uint IxCount = SIZE(m_ColGapCounts);
	for (uint Ix = 0; Ix < IxCount; ++Ix)
		{
		double GapFract = GetGapFract(Ix);
		if (GapFract <= MaxGapFract)
			Ixs.push_back(Ix);
		}
	}

void Ensemble::GetAbToCountAll(vector<uint> &AbToCountAll)
	{
	EnsureColumns();
	const uint MSACount = GetMSACount();
	AbToCountAll.clear();
	AbToCountAll.resize(MSACount+1, 0);
	for (uint MSAIndex = 0; MSAIndex < MSACount; ++MSAIndex)
		{
		vector<uint> AbToCount;
		GetAbToCount(MSAIndex, AbToCount);
		asserta(SIZE(AbToCount) == MSACount + 1);
		for (uint i = 0; i <= MSACount; ++i)
			AbToCountAll[i] += AbToCount[i];
		}
	}

void Ensemble::GetAbToCount(uint MSAIndex, vector<uint> &AbToCount)
	{
	EnsureColumns();
	const uint MSACount = GetMSACount();
	asserta(MSAIndex < MSACount);
	AbToCount.clear();
	AbToCount.resize(MSACount+1, 0);
	const MSA &M = *m_MSAs[MSAIndex];
	const uint ColCount = M.GetColCount();
	for (uint Col = 0; Col < ColCount; ++Col)
		{
		uint Ab = GetAb(MSAIndex, Col);
		asserta(Ab > 0);
		asserta(Ab <= MSACount);
		++AbToCount[Ab];
		}
	}

uint Ensemble::GetIx(uint MSAIndex, uint ColIndex) const
	{
	EnsureColumns();
	asserta(MSAIndex < SIZE(m_MSAColToIx));
	asserta(ColIndex < SIZE(m_MSAColToIx[MSAIndex]));
	uint Ix = m_MSAColToIx[MSAIndex][ColIndex];
	return Ix;
	}

uint Ensemble::GetUniqueIx(uint MSAIndex, uint ColIndex) const
	{
	EnsureColumns();
	uint Ix = GetIx(MSAIndex, ColIndex);
	asserta(Ix < SIZE(m_IxToUniqueIx));
	uint UniqueIx = m_IxToUniqueIx[Ix];
	return UniqueIx;
	}

double Ensemble::GetMedianConf(uint MSAIndex) const
	{
	EnsureColumns();
	asserta(MSAIndex < SIZE(m_MSAs));
	const MSA &M = *m_MSAs[MSAIndex];
	const uint ColCount = M.GetColCount();
	vector<double> Confs;
	Confs.reserve(ColCount);
	for (uint ColIndex = 0; ColIndex < ColCount; ++ColIndex)
		{
		uint Ix = m_MSAColToIx[MSAIndex][ColIndex];
		asserta(Ix < SIZE(m_IxToUniqueIx));
		uint UniqueIx = m_IxToUniqueIx[Ix];
		double Conf = GetConf(UniqueIx);
		Confs.push_back(Conf);
		}
	sort(Confs.begin(), Confs.end());
	double MedianConf = Confs[ColCount/2];
	return MedianConf;
	}

double Ensemble::GetTotalConf(uint MSAIndex) const
	{
	EnsureColumns();
	asserta(MSAIndex < SIZE(m_MSAs));
	const MSA &M = *m_MSAs[MSAIndex];
	const uint ColCount = M.GetColCount();
	asserta(MSAIndex < SIZE(m_MSAColToIx));
	asserta(SIZE(m_MSAColToIx[MSAIndex]) == ColCount);
	double SumConf = 0;
	for (uint ColIndex = 0; ColIndex < ColCount; ++ColIndex)
		{
		uint Ix = m_MSAColToIx[MSAIndex][ColIndex];
		asserta(Ix < SIZE(m_IxToUniqueIx));
		uint UniqueIx = m_IxToUniqueIx[Ix];
		double Conf = GetConf(UniqueIx);
		SumConf += Conf;
		}
	return SumConf;
	}

double Ensemble::GetConf_MSACol(uint MSAIndex, uint ColIndex) const
	{
	EnsureColumns();
	asserta(MSAIndex < SIZE(m_MSAColToIx));
	asserta(ColIndex < SIZE(m_MSAColToIx[MSAIndex]));
	uint Ix = m_MSAColToIx[MSAIndex][ColIndex];
	uint UniqueIx = m_IxToUniqueIx[Ix];
	double Conf = GetConf(UniqueIx);
	return Conf;
	}

double Ensemble::GetConf(uint UniqueIx) const
	{
	EnsureColumns();
	const uint MSACount = GetMSACount();
	asserta(UniqueIx < SIZE(m_UniqueIxToIxs));
	const vector<uint> &Ixs = m_UniqueIxToIxs[UniqueIx];
	uint Ab = SIZE(Ixs);
	double Conf = double(Ab)/MSACount;
	return Conf;
	}

uint Ensemble::GetAb(uint MSAIndex, uint ColIndex) const
	{
	EnsureColumns();
	uint UniqueIx = GetUniqueIx(MSAIndex, ColIndex);
	asserta(UniqueIx < SIZE(m_UniqueIxToIxs));
	const vector<uint> &Ixs = m_UniqueIxToIxs[UniqueIx];
	uint Ab = SIZE(Ixs);
	asserta(Ab > 0);
	return Ab;
	}

uint Ensemble::GetN1(uint MSAIndex) const
	{
	EnsureColumns();
	asserta(MSAIndex < SIZE(m_MSAs));
	const MSA &M = *m_MSAs[MSAIndex];
	const uint ColCount = M.GetColCount();
	uint N1 = 0;
	for (uint ColIndex = 0; ColIndex < ColCount; ++ColIndex)
		{
		uint Ab = GetAb(MSAIndex, ColIndex);
		if (Ab == 1)
			++N1;
		}
	return N1;
	}

void Ensemble::GetDispersion(double MaxGapFract,
  double &D_LetterPairs, double &D_Columns) const
	{
	QScorer QS;
	QS.m_MaxGapFract = MaxGapFract;

	vector<double> Qs;
	vector<double> TCs;
	const uint MSACount = GetMSACount();
	const uint PairCount = (MSACount*(MSACount - 1))/2;
	uint PairIndex = 0;
	for (uint i = 0; i < MSACount; ++i)
		{
		const MSA &MSAi = *m_MSAs[i];
		const string &Namei = m_MSANames[i];
		for (uint j = i + 1; j < MSACount; ++j)
			{
			ProgressStep(PairIndex++, PairCount, "Pairwise dists");

			const MSA &MSAj = *m_MSAs[j];
			const string &Namej = m_MSANames[j];
			QS.Run(Namei, MSAi, MSAj);
			double Qij = QS.m_Q;
			double TCij = QS.m_TC;

			QS.Run(Namej, MSAj, MSAi);
			double Qji = QS.m_Q;
			double TCji = QS.m_TC;

			double Q = (Qij + Qji)/2;
			double TC = (TCij + TCji)/2;
			asserta(Q >= 0 && Q <= 1);
			asserta(TC >= 0 && TC <= 1);
			Qs.push_back(Q);
			TCs.push_back(TC);
			}
		}
	sort(Qs.begin(), Qs.end());
	sort(TCs.begin(), TCs.end());
	const uint N = SIZE(Qs);
	asserta(SIZE(TCs) == N);

	double MedianQ = Qs[N/2];
	double MedianTC = TCs[N/2];

	D_LetterPairs = 1.0 - MedianQ;
	D_Columns = 1.0 - MedianTC;
	asserta(D_LetterPairs >= 0 && D_LetterPairs <= 1);
	asserta(D_Columns >= 0 && D_Columns <= 1);
	}

void Ensemble::CheckRefMSA(const MSA &Ref) const
	{
	const uint SeqCount = GetSeqCount();
	const uint RefSeqCount = Ref.GetSeqCount();

	if (RefSeqCount != SeqCount)
		Die("Different nr seqs");

	for (uint SeqIndex = 0; SeqIndex < SeqCount; ++SeqIndex)
		{
		const string Label = string(Ref.GetSeqName(SeqIndex));
		if (Label != m_Labels0[SeqIndex])
			Die("GetRefUniqueIxs, not sorted");
		}
	}

void Ensemble::GetRefUniqueIxs(const MSA &Ref,
  set<uint> &UniqueIxs, double MaxGapFract) const
	{
	EnsureColumns();
	UniqueIxs.clear();
	CheckRefMSA(Ref);

	const uint SeqCount = GetSeqCount();
	const uint RefColCount = Ref.GetColCount();
	vector<EnsembleColDigest> RefDigests(RefColCount);

	for (uint s = 0; s < SeqCount; ++s)
		{
		const char *Seq = Ref.m_szSeqs[s];
		const uint64 r1 = SplitMix64_Ens(uint64(s) * 3ULL + 1ULL);
		const uint64 r2 = SplitMix64_Ens(uint64(s) * 3ULL + 2ULL);
		const uint64 r3 = SplitMix64_Ens(uint64(s) * 3ULL + 3ULL);
		int pos = 0;
		uint64 gap_h1 = SplitMix64_Ens(r1 ^ 0ULL);
		uint64 gap_h2 = SplitMix64_Ens(r2 ^ 0ULL);
		uint64 gap_h3 = SplitMix64_Ens(r3 ^ 0ULL);
		for (uint c = 0; c < RefColCount; ++c)
			{
			char ch = Seq[c];
			if (isgap(ch))
				{
				RefDigests[c].h1 += gap_h1;
				RefDigests[c].h2 += gap_h2;
				RefDigests[c].h3 += gap_h3;
				}
			else
				{
				++pos;
				uint64 up = uint64(uint32(pos));
				uint64 un = uint64(uint32(-pos));
				RefDigests[c].h1 += SplitMix64_Ens(r1 ^ up);
				RefDigests[c].h2 += SplitMix64_Ens(r2 ^ up);
				RefDigests[c].h3 += SplitMix64_Ens(r3 ^ up);
				gap_h1 = SplitMix64_Ens(r1 ^ un);
				gap_h2 = SplitMix64_Ens(r2 ^ un);
				gap_h3 = SplitMix64_Ens(r3 ^ un);
				}
			}
		}

	for (uint RefColIndex = 0; RefColIndex < RefColCount; ++RefColIndex)
		{
		if (!Ref.ColIsUpper(RefColIndex, MaxGapFract))
			continue;
		auto p = m_DigestToUniqueIx.find(RefDigests[RefColIndex]);
		if (p != m_DigestToUniqueIx.end())
			UniqueIxs.insert(p->second);
		}
	}

void Ensemble::GetRefPosSet(const MSA &Ref, double MaxGapFract,
  set<pair<uint, int> > &PosSet) const
	{
	PosSet.clear();

	CheckRefMSA(Ref);
	const uint SeqCount = GetSeqCount();
	const uint RefColCount = Ref.GetColCount();

	vector<vector<int> > ColToPosVec(SeqCount);
	for (uint SeqIndex = 0; SeqIndex < SeqCount; ++SeqIndex)
		Ref.GetColToPos1(SeqIndex, ColToPosVec[SeqIndex]);

	for (uint RefColIndex = 0; RefColIndex < RefColCount; ++RefColIndex)
		{
		bool IsUpper = Ref.ColIsUpper(RefColIndex, MaxGapFract);
		if (!IsUpper)
			continue;
		
		for (uint SeqIndex = 0; SeqIndex < SeqCount; ++SeqIndex)
			{
			int Pos = ColToPosVec[SeqIndex][RefColIndex];
			pair<uint, int> SeqPos(SeqIndex, Pos);
			PosSet.insert(SeqPos);
			}
		}
	}

void Ensemble::GetTestUniqueIxs(uint MSAIndex,
  const set<pair<uint, int> > &RefPosSet, vector<uint> &UniqueIxs,
  vector<double> &Confs) const
	{
	EnsureColumns();
	UniqueIxs.clear();
	Confs.clear();

	const uint MSACount = GetMSACount();
	const uint SeqCount = GetSeqCount();
	asserta(MSAIndex < MSACount);

	const MSA &M = *m_MSAs[MSAIndex];
	const uint ColCount = M.GetColCount();
	vector<uint> FoundCounts(ColCount, 0);
	for (uint SeqIndex = 0; SeqIndex < SeqCount; ++SeqIndex)
		{
		const char *Seq = M.m_szSeqs[SeqIndex];
		int pos = 0;
		for (uint ColIndex = 0; ColIndex < ColCount; ++ColIndex)
			{
			if (!isgap(Seq[ColIndex]))
				{
				++pos;
				if (RefPosSet.find(make_pair(SeqIndex, pos)) != RefPosSet.end())
					++FoundCounts[ColIndex];
				}
			}
		}

	for (uint ColIndex = 0; ColIndex < ColCount; ++ColIndex)
		{
		if (FoundCounts[ColIndex] >= SeqCount/2)
			{
			uint Ix = m_MSAColToIx[MSAIndex][ColIndex];
			uint UniqueIx = m_IxToUniqueIx[Ix];
			double Conf = GetConf(UniqueIx);
			UniqueIxs.push_back(UniqueIx);
			Confs.push_back(Conf);
			}
		}
	}

const MSA &Ensemble::GetMSA(uint MSAIndex) const
	{
	asserta(MSAIndex < SIZE(m_MSAs));
	return *m_MSAs[MSAIndex];
	}

const string &Ensemble::GetMSAName(uint MSAIndex) const
	{
	asserta(MSAIndex < SIZE(m_MSANames));
	return m_MSANames[MSAIndex];
	}

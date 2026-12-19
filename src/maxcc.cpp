#include "muscle.h"
#include "ensemble.h"
#include <algorithm>
#include <omp.h>
#include <unordered_map>
#ifdef _MSC_VER
#include <process.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

static inline uint64 SplitMix64_MaxCC(uint64 x)
	{
	x += 0x9e3779b97f4a7c15ULL;
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
	x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
	return x ^ (x >> 31);
	}

static inline uint64 HashLabel_MaxCC(const string &Label)
	{
	uint64 h = 0xcbf29ce484222325ULL;
	for (unsigned char c : Label)
		{
		h ^= uint64(c);
		h *= 0x100000001b3ULL;
		}
	return SplitMix64_MaxCC(h);
	}

static char ReadFirstNonSpaceChar_MaxCC(const string &FileName)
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
			Die("Empty input file %s", FileName.c_str());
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

static void CheckNotSameFile_MaxCC(const string &OutPath, const string &InPath)
	{
	if (OutPath == InPath)
		Die("Output file %s overwrites input file %s", OutPath.c_str(), InPath.c_str());
#ifndef _MSC_VER
	struct stat stOut, stIn;
	if (stat(OutPath.c_str(), &stOut) == 0 && stat(InPath.c_str(), &stIn) == 0 &&
	  stOut.st_dev == stIn.st_dev && stOut.st_ino == stIn.st_ino)
		Die("Output file %s overwrites input file %s", OutPath.c_str(), InPath.c_str());
#endif
	}

static void SeekFile64_MaxCC(FILE *f, uint64 Pos, const string &FileName)
	{
#ifdef _MSC_VER
	if (_fseeki64(f, (__int64) Pos, SEEK_SET) != 0)
#else
	if (fseeko(f, (off_t) Pos, SEEK_SET) != 0)
#endif
		Die("Seek failed in %s at %llu, errno=%d %s",
		  FileName.c_str(), (unsigned long long) Pos, errno, strerror(errno));
	}

template <typename Fn>
static void WriteOutputAtomically_MaxCC(const string &OutputFileName, Fn &&write_body)
	{
	bool DirectWrite = (OutputFileName == "-");
#ifndef _MSC_VER
	struct stat stOut;
	if (!DirectWrite && stat(OutputFileName.c_str(), &stOut) == 0 && !S_ISREG(stOut.st_mode))
		DirectWrite = true;
#endif
	if (DirectWrite)
		{
		FILE *fOut = (OutputFileName == "-") ? stdout : fopen(OutputFileName.c_str(), "wb");
		if (fOut == 0)
			Die("Cannot create %s, errno=%d %s", OutputFileName.c_str(), errno, strerror(errno));
		setvbuf(fOut, NULL, _IOFBF, 1 << 22);
		write_body(fOut);
		bool Bad = (fflush(fOut) != 0 || ferror(fOut) != 0);
		int Err = errno;
		if (OutputFileName != "-" && fclose(fOut) != 0 && !Bad)
			{
			Bad = true;
			Err = errno;
			}
		if (Bad)
			Die("Write error on %s, errno=%d %s", OutputFileName.c_str(), Err, strerror(Err));
		return;
		}

#ifdef _MSC_VER
	const int pid = _getpid();
#else
	const int pid = (int) getpid();
#endif
	string TmpFileName = OutputFileName + ".tmp." + std::to_string(pid);
	FILE *fOut = fopen(TmpFileName.c_str(), "wb");
	if (fOut == 0)
		Die("Cannot create %s, errno=%d %s", TmpFileName.c_str(), errno, strerror(errno));
	setvbuf(fOut, NULL, _IOFBF, 1 << 22);
	write_body(fOut);
	bool Bad = (fflush(fOut) != 0 || ferror(fOut) != 0);
	int Err = errno;
	if (fclose(fOut) != 0 && !Bad)
		{
		Bad = true;
		Err = errno;
		}
	if (Bad)
		{
		remove(TmpFileName.c_str());
		Die("Write error on %s, errno=%d %s", TmpFileName.c_str(), Err, strerror(Err));
		}
#ifdef _MSC_VER
	remove(OutputFileName.c_str());
#endif
	if (rename(TmpFileName.c_str(), OutputFileName.c_str()) != 0)
		{
		Err = errno;
		remove(TmpFileName.c_str());
		Die("Cannot rename %s to %s, errno=%d %s",
		  TmpFileName.c_str(), OutputFileName.c_str(), Err, strerror(Err));
		}
	}

static uint64 HashUngappedSeq(const char *Seq, uint ColCount, uint &OutUngappedLen)
	{
	uint64 h = 0xcbf29ce484222325ULL;
	uint len = 0;
	for (uint c = 0; c < ColCount; ++c)
		{
		unsigned char ch = (unsigned char) Seq[c];
		if (!isgap((char) ch))
			{
			if (ch >= 'a' && ch <= 'z')
				ch -= 32;
			h ^= uint64(ch);
			h *= 0x100000001b3ULL;
			++len;
			}
		}
	OutUngappedLen = len;
	return h;
	}

// Positive integer BLOSUM62 pair weights max(0, BLOSUM62(a, b)) in standard ARNDCQEGHILKMFPSTWYV order.
static constexpr char kAAOrder_MaxCC[21] = "ARNDCQEGHILKMFPSTWYV";
static constexpr uint8_t kPosBlosum62_MaxCC[20][20] = {
	{ 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0},
	{ 0, 5, 0, 0, 0, 1, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0},
	{ 0, 0, 6, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0},
	{ 0, 0, 1, 6, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
	{ 0, 0, 0, 0, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
	{ 0, 1, 0, 0, 0, 5, 2, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0},
	{ 0, 0, 0, 2, 0, 2, 5, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0},
	{ 0, 0, 0, 0, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
	{ 0, 0, 1, 0, 0, 0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0},
	{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 2, 0, 1, 0, 0, 0, 0, 0, 0, 3},
	{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 4, 0, 2, 0, 0, 0, 0, 0, 0, 1},
	{ 0, 2, 0, 0, 0, 1, 1, 0, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0, 0},
	{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 0, 5, 0, 0, 0, 0, 0, 0, 1},
	{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 6, 0, 0, 0, 1, 3, 0},
	{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 7, 0, 0, 0, 0, 0},
	{ 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 1, 0, 0, 0},
	{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 5, 0, 0, 0},
	{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0,11, 2, 0},
	{ 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 3, 0, 0, 0, 2, 7, 0},
	{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 1, 0, 1, 0, 0, 0, 0, 0, 0, 4},
};

static constexpr int8_t MapAA_MaxCC(char ch)
	{
	if (ch >= 'a' && ch <= 'z')
		ch = char(ch - 32);
	switch (ch)
		{
		case 'A': return 0;  case 'R': return 1;  case 'N': return 2;  case 'D': return 3;
		case 'C': return 4;  case 'Q': return 5;  case 'E': return 6;  case 'G': return 7;
		case 'H': return 8;  case 'I': return 9;  case 'L': return 10; case 'K': return 11;
		case 'M': return 12; case 'F': return 13; case 'P': return 14; case 'S': return 15;
		case 'T': return 16; case 'W': return 17; case 'Y': return 18; case 'V': return 19;
		default: return -1;
		}
	}

static constexpr bool CheckAAMap_MaxCC()
	{
	for (int8_t i = 0; i < 20; ++i)
		{
		if (MapAA_MaxCC(kAAOrder_MaxCC[i]) != i)
			return false;
		if (MapAA_MaxCC(char(kAAOrder_MaxCC[i] + 32)) != i)
			return false;
		for (int8_t j = 0; j < 20; ++j)
			if (kPosBlosum62_MaxCC[i][j] != kPosBlosum62_MaxCC[j][i])
				return false;
		}
	return true;
	}
static_assert(CheckAAMap_MaxCC(), "MaxCC BLOSUM62 alphabet order or symmetry mismatch");

static inline bool IsNucChar_MaxCC(char ch)
	{
	if (ch >= 'a' && ch <= 'z')
		ch = char(ch - 32);
	return ch == 'A' || ch == 'C' || ch == 'G' || ch == 'T' || ch == 'U' || ch == 'N';
	}

// Stream a single FASTA alignment file one sequence at a time (O(ColCount) RAM).
// Uses raw fopen/fclose directly so parallel OpenMP calls never race on myutils FileToFileName.
template <typename Fn>
static uint StreamFastaFile(const string &FileName, Fn &&on_seq)
	{
	FILE *f = fopen(FileName.c_str(), "rb");
	if (f == 0)
		Die("Cannot open %s, errno=%d %s", FileName.c_str(), errno, strerror(errno));
	setvbuf(f, NULL, _IOFBF, 1 << 20);
	string Label;
	string Seq;
	uint SeqCount = 0;
	uint ExpectedCols = UINT_MAX;
	bool HaveRecord = false;

	auto FlushRecord = [&]()
		{
		if (!HaveRecord)
			return;
		if (ExpectedCols == UINT_MAX)
			ExpectedCols = uint(Seq.size());
		else if (uint(Seq.size()) != ExpectedCols)
			Die("MSA not aligned in %s, seq lengths %u, %u",
			  FileName.c_str(), ExpectedCols, uint(Seq.size()));
		on_seq(SeqCount, Label, Seq);
		++SeqCount;
		};

	char Chunk[1 << 16];
	bool AtLineStart = true;
	bool InLabel = false;
	Label.clear();
	Seq.clear();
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
			break;
			}
		for (size_t i = 0; i < Got; ++i)
			{
			unsigned char ch = (unsigned char) Chunk[i];
			if (AtLineStart)
				{
				if (ch == '\n' || ch == '\r')
					continue;
				if (ch == '>')
					{
					FlushRecord();
					HaveRecord = true;
					InLabel = true;
					AtLineStart = false;
					Label.clear();
					Seq.clear();
					if (ExpectedCols != UINT_MAX)
						Seq.reserve(ExpectedCols);
					continue;
					}
				AtLineStart = false;
				if (!HaveRecord)
					Die("Invalid FASTA in %s (missing '>')", FileName.c_str());
				if (ch != ' ' && ch != '\t')
					Seq.push_back((char) ch);
				}
			else if (InLabel)
				{
				if (ch == '\n')
					{
					while (!Label.empty() && (Label.back() == '\r' || Label.back() == ' ' || Label.back() == '\t'))
						Label.pop_back();
					InLabel = false;
					AtLineStart = true;
					}
				else if (ch != '\r')
					Label.push_back((char) ch);
				}
			else
				{
				if (ch == '\n')
					AtLineStart = true;
				else if (ch != '\r' && ch != ' ' && ch != '\t')
					Seq.push_back((char) ch);
				}
			}
		}
	FlushRecord();
	fclose(f);
	if (ExpectedCols == UINT_MAX)
		Die("Empty FASTA file %s", FileName.c_str());
	return ExpectedCols;
	}

static void WriteFasta60(FILE *fOut, const char *Label, const char *Seq, uint ColCount)
	{
	fputc('>', fOut);
	fputs(Label, fOut);
	fputc('\n', fOut);
	for (uint off = 0; off < ColCount; off += 60)
		{
		uint chunk = min(60u, ColCount - off);
		fwrite(Seq + off, 1, chunk, fOut);
		fputc('\n', fOut);
		}
	}

// Index raw file byte spans of each FASTA sequence body in WinnerPath, then stream-reorder
// into M0 label order using bounded 256 MiB batches sorted by file offset (O(N) index, < 300 MiB RAM).
static void WriteReorderedWinnerFasta_MaxCC(
  const string &WinnerPath,
  uint Cols,
  const vector<string> &Labels0,
  const unordered_map<string, uint> &LabelToIdx0,
  FILE *fOut)
	{
	struct RecordSpan
		{
		uint64 offset = 0;
		uint64 length = 0;
		};
	const uint SeqCount = SIZE(Labels0);
	vector<RecordSpan> Spans(SeqCount);
	vector<uint8_t> Seen(SeqCount, 0);

	FILE *fIn = fopen(WinnerPath.c_str(), "rb");
	if (fIn == 0)
		Die("Cannot open %s, errno=%d %s", WinnerPath.c_str(), errno, strerror(errno));
	setvbuf(fIn, NULL, _IOFBF, 1 << 20);

	char Chunk[1 << 16];
	uint64 FileBase = 0;
	bool AtLineStart = true;
	bool InLabel = false;
	bool HaveRecord = false;
	uint CurIdx0 = UINT_MAX;
	uint FoundCount = 0;
	string Label;

	for (;;)
		{
		size_t Got = fread(Chunk, 1, sizeof(Chunk), fIn);
		if (Got == 0)
			{
			if (ferror(fIn))
				{
				int err = errno;
				fclose(fIn);
				Die("Read error in %s, errno=%d %s", WinnerPath.c_str(), err, strerror(err));
				}
			break;
			}
		for (size_t i = 0; i < Got; ++i)
			{
			unsigned char ch = (unsigned char) Chunk[i];
			const uint64 Pos = FileBase + uint64(i);
			if (AtLineStart)
				{
				if (ch == '\n' || ch == '\r')
					continue;
				if (ch == '>')
					{
					if (HaveRecord)
						{
						if (InLabel)
							{
							fclose(fIn);
							Die("Truncated FASTA header in %s", WinnerPath.c_str());
							}
						Spans[CurIdx0].length = Pos - Spans[CurIdx0].offset;
						}
					HaveRecord = true;
					InLabel = true;
					AtLineStart = false;
					Label.clear();
					continue;
					}
				AtLineStart = false;
				if (!HaveRecord)
					{
					fclose(fIn);
					Die("Invalid FASTA in %s (missing '>')", WinnerPath.c_str());
					}
				}
			else if (InLabel)
				{
				if (ch == '\n')
					{
					while (!Label.empty() && (Label.back() == '\r' || Label.back() == ' ' || Label.back() == '\t'))
						Label.pop_back();
					auto it = LabelToIdx0.find(Label);
					if (it == LabelToIdx0.end() || Seen[it->second])
						{
						fclose(fIn);
						Die("Unexpected or duplicate label in %s (%s)", WinnerPath.c_str(), Label.c_str());
						}
					CurIdx0 = it->second;
					Seen[CurIdx0] = 1;
					Spans[CurIdx0].offset = Pos + 1;
					++FoundCount;
					InLabel = false;
					AtLineStart = true;
					}
				else if (ch != '\r')
					Label.push_back((char) ch);
				}
			else if (ch == '\n')
				AtLineStart = true;
			}
		FileBase += uint64(Got);
		}
	if (HaveRecord)
		{
		if (InLabel)
			{
			fclose(fIn);
			Die("Truncated FASTA header in %s", WinnerPath.c_str());
			}
		Spans[CurIdx0].length = FileBase - Spans[CurIdx0].offset;
		}
	if (FoundCount != SeqCount)
		{
		fclose(fIn);
		Die("Sequence count mismatch while reading %s (%u != %u)", WinnerPath.c_str(), FoundCount, SeqCount);
		}

	if (Cols == 0)
		{
		fclose(fIn);
		for (uint idx0 = 0; idx0 < SeqCount; ++idx0)
			WriteFasta60(fOut, Labels0[idx0].c_str(), "", 0);
		return;
		}

	static constexpr size_t kBatchBudgetBytes = 256ULL << 20;
	const uint BatchRows = uint(max<size_t>(1, min<size_t>(SeqCount, kBatchBudgetBytes / size_t(Cols))));
	vector<char> BatchBuf(size_t(BatchRows) * size_t(Cols));
	vector<char> RawBuf;

	struct ReadReq
		{
		uint64 offset;
		uint64 length;
		uint slot;
		};
	vector<ReadReq> Reqs;
	Reqs.reserve(BatchRows);

	for (uint baseIdx0 = 0; baseIdx0 < SeqCount; baseIdx0 += BatchRows)
		{
		const uint count = min(BatchRows, SeqCount - baseIdx0);
		Reqs.resize(count);
		for (uint slot = 0; slot < count; ++slot)
			{
			const RecordSpan &sp = Spans[baseIdx0 + slot];
			Reqs[slot] = {sp.offset, sp.length, slot};
			}
		sort(Reqs.begin(), Reqs.end(), [](const ReadReq &a, const ReadReq &b)
			{ return a.offset < b.offset; });

		for (const ReadReq &req : Reqs)
			{
			SeekFile64_MaxCC(fIn, req.offset, WinnerPath);
			RawBuf.resize(size_t(req.length));
			if (req.length > 0)
				{
				size_t Got = fread(RawBuf.data(), 1, size_t(req.length), fIn);
				if (Got != size_t(req.length))
					{
					int err = errno;
					fclose(fIn);
					Die("Short read in %s, errno=%d %s", WinnerPath.c_str(), err, strerror(err));
					}
				}
			char *Dst = BatchBuf.data() + size_t(req.slot) * size_t(Cols);
			uint pos = 0;
			for (size_t i = 0; i < size_t(req.length); ++i)
				{
				unsigned char ch = (unsigned char) RawBuf[i];
				if (ch == '\n' || ch == '\r' || ch == ' ' || ch == '\t')
					continue;
				if (ch >= 'a' && ch <= 'z')
					ch -= 32;
				if (pos >= Cols)
					{
					fclose(fIn);
					Die("MSA column overflow while reading %s", WinnerPath.c_str());
					}
				Dst[pos++] = (char) ch;
				}
			if (pos != Cols)
				{
				fclose(fIn);
				Die("MSA column underflow while reading %s (%u != %u)", WinnerPath.c_str(), pos, Cols);
				}
			}

		for (uint slot = 0; slot < count; ++slot)
			WriteFasta60(fOut, Labels0[baseIdx0 + slot].c_str(),
			  BatchBuf.data() + size_t(slot) * size_t(Cols), Cols);
		}
	fclose(fIn);
	}

// Compute Expected Homology-Weighted Pairwise Q-Consensus across the ensemble:
//   Score(m) = mean_{k != m} WeightedSharedPairs(m, k) / WeightedTotalPairs(k)
// For proteins, shared aligned residue pairs are weighted by max(0, BLOSUM62(a, b)),
// naturally filtering misaligned non-homologous residue pairs while rewarding conserved homology.
// For nucleotide alignments, falls back cleanly to unit pair weight (1.0).
// Exact over all sequences when SeqCount <= kMaxSampleSeqs (2048); otherwise deterministically
// selects the 2048 sequences with smallest (label_hash, label) (order-invariant, O(K * L) RAM).
static const uint kMaxSampleSeqs_MaxCC = 2048;

static inline double PosBlosumPairWeight(const uint32_t Cnt[20])
	{
	double Sum = 0.0;
	for (int x = 0; x < 20; ++x)
		{
		if (Cnt[x] == 0)
			continue;
		uint8_t wd = kPosBlosum62_MaxCC[x][x];
		if (wd > 0 && Cnt[x] >= 2)
			Sum += double(Cnt[x]) * double(Cnt[x] - 1) * 0.5 * double(wd);
		for (int y = x + 1; y < 20; ++y)
			{
			if (Cnt[y] == 0)
				continue;
			uint8_t w = kPosBlosum62_MaxCC[x][y];
			if (w > 0)
				Sum += double(Cnt[x]) * double(Cnt[y]) * double(w);
			}
		}
	return Sum;
	}

static void ComputeExpectedPairConsensus(
  const vector<vector<uint32_t> > &SampleCols,
  const vector<int8_t> &SampleAA,
  bool UseBlosumWeight,
  const vector<uint> &ColCounts,
  uint Threads,
  vector<double> &OutScores)
	{
	const uint MSACount = SIZE(SampleCols);
	OutScores.assign(MSACount, 0.0);
	if (MSACount == 0)
		return;
	if (MSACount == 1)
		{
		OutScores[0] = 1.0;
		return;
		}
	const size_t TotalSampleRes = SampleCols[0].size();

	vector<double> TotalPairs(MSACount, 0.0);
	if (UseBlosumWeight)
		{
		for (uint m = 0; m < MSACount; ++m)
			{
			const uint C = ColCounts[m];
			vector<uint32_t> AACnt(size_t(C) * 20, 0);
			const uint32_t *Cols = SampleCols[m].data();
			for (size_t r = 0; r < TotalSampleRes; ++r)
				{
				int8_t aa = SampleAA[r];
				if (aa >= 0)
					++AACnt[size_t(Cols[r]) * 20 + size_t(aa)];
				}
			double Pairs = 0.0;
			for (uint c = 0; c < C; ++c)
				Pairs += PosBlosumPairWeight(AACnt.data() + size_t(c) * 20);
			TotalPairs[m] = Pairs;
			}
		}
	else
		{
		for (uint m = 0; m < MSACount; ++m)
			{
			vector<uint32_t> Cnt(ColCounts[m], 0);
			const uint32_t *Cols = SampleCols[m].data();
			for (size_t r = 0; r < TotalSampleRes; ++r)
				++Cnt[Cols[r]];
			double Pairs = 0.0;
			for (uint c = 0; c < ColCounts[m]; ++c)
				if (Cnt[c] >= 2)
					Pairs += double(Cnt[c]) * double(Cnt[c] - 1) * 0.5;
			TotalPairs[m] = Pairs;
			}
		}

	vector<pair<uint, uint> > PairList;
	PairList.reserve(size_t(MSACount) * size_t(MSACount - 1) / 2);
	for (uint a = 0; a < MSACount; ++a)
		for (uint b = a + 1; b < MSACount; ++b)
			PairList.push_back({a, b});

	vector<double> Shared(size_t(MSACount) * size_t(MSACount), 0.0);
	const uint PairThreads = omp_in_parallel() ? 1u : min(max(1u, Threads), max(1u, uint(PairList.size())));
#pragma omp parallel for num_threads(PairThreads) if(PairThreads > 1 && PairList.size() > 1) schedule(dynamic, 4)
	for (int pi = 0; pi < int(PairList.size()); ++pi)
		{
		const uint a = PairList[pi].first;
		const uint b = PairList[pi].second;
		const uint32_t *ca = SampleCols[a].data();
		const uint32_t *cb = SampleCols[b].data();

		double Sh = 0.0;
		if (UseBlosumWeight)
			{
			struct ColPairItem { uint64 key; int8_t aa; };
			vector<ColPairItem> Items(TotalSampleRes);
			for (size_t r = 0; r < TotalSampleRes; ++r)
				Items[r] = {(uint64(ca[r]) << 32) | uint64(cb[r]), SampleAA[r]};
			sort(Items.begin(), Items.end(), [](const ColPairItem &x, const ColPairItem &y)
				{ return x.key < y.key; });

			size_t i = 0;
			while (i < TotalSampleRes)
				{
				uint64 Cur = Items[i].key;
				size_t j = i + 1;
				while (j < TotalSampleRes && Items[j].key == Cur)
					++j;
				if (j - i >= 2)
					{
					uint32_t Cnt[20] = {0};
					for (size_t q = i; q < j; ++q)
						{
						int8_t aa = Items[q].aa;
						if (aa >= 0)
							++Cnt[aa];
						}
					Sh += PosBlosumPairWeight(Cnt);
					}
				i = j;
				}
			}
		else
			{
			vector<uint64> Keys(TotalSampleRes);
			for (size_t r = 0; r < TotalSampleRes; ++r)
				Keys[r] = (uint64(ca[r]) << 32) | uint64(cb[r]);
			sort(Keys.begin(), Keys.end());

			size_t i = 0;
			while (i < TotalSampleRes)
				{
				uint64 Cur = Keys[i];
				size_t j = i + 1;
				while (j < TotalSampleRes && Keys[j] == Cur)
					++j;
				size_t Cnt = j - i;
				if (Cnt >= 2)
					Sh += double(Cnt) * double(Cnt - 1) * 0.5;
				i = j;
				}
			}
		Shared[size_t(a) * MSACount + b] = Sh;
		Shared[size_t(b) * MSACount + a] = Sh;
		}

	for (uint a = 0; a < MSACount; ++a)
		{
		double SumQ = 0.0;
		for (uint b = 0; b < MSACount; ++b)
			{
			if (a == b)
				continue;
			if (TotalPairs[b] > 0.0)
				SumQ += Shared[size_t(a) * MSACount + b] / TotalPairs[b];
			}
		OutScores[a] = SumQ / double(MSACount - 1);
		}
	}

static void RunMaxCCStreamingFromPaths(const string &ListFileName, const string &OutputFileName)
	{
	CheckNotSameFile_MaxCC(OutputFileName, ListFileName);
	vector<string> Paths;
	ReadStringsFromFile(ListFileName, Paths);
	const uint MSACount = SIZE(Paths);
	if (MSACount == 0)
		Die("Ensemble is empty");
	for (uint m = 0; m < MSACount; ++m)
		CheckNotSameFile_MaxCC(OutputFileName, Paths[m]);

	vector<string> Names = Paths;
	if (opt(basename))
		{
		for (uint m = 0; m < MSACount; ++m)
			Names[m] = string(BaseName(Paths[m].c_str()));
		}
	if (opt(intsuffix))
		{
		for (uint m = 0; m < MSACount; ++m)
			Psa(Names[m], ".%u", m);
		}

	// Pass 1: Stream MSA 0 to establish canonical label order, ungapped sequence hashes,
	// and deterministic top-K sampled sequences by (label_hash, label) in O(K * L) RAM.
	vector<string> Labels0;
	unordered_map<string, uint> LabelToIdx0;
	vector<uint64> UngappedHash0;
	vector<uint> UngappedLen0;
	vector<uint> ColCounts(MSACount, 0);

	struct SampleSeq0
		{
		uint idx0;
		vector<uint32_t> cols;
		vector<int8_t> aas;
		uint nuc_chars;
		};
	vector<uint64> KeptHashes;
	vector<SampleSeq0> Kept0;
	KeptHashes.reserve(kMaxSampleSeqs_MaxCC);
	Kept0.reserve(kMaxSampleSeqs_MaxCC);
	uint64 CurMaxHash = UINT64_MAX;
	uint CurMaxSlot = 0;

	auto BetterSampleKey = [](uint64 ha, const string &la, uint64 hb, const string &lb) -> bool
		{
		return ha != hb ? ha < hb : la < lb;
		};
	auto RecomputeWorstSlot = [&]()
		{
		CurMaxSlot = 0;
		for (uint i = 1; i < kMaxSampleSeqs_MaxCC; ++i)
			if (BetterSampleKey(KeptHashes[CurMaxSlot], Labels0[Kept0[CurMaxSlot].idx0],
			  KeptHashes[i], Labels0[Kept0[i].idx0]))
				CurMaxSlot = i;
		CurMaxHash = KeptHashes[CurMaxSlot];
		};

	ColCounts[0] = StreamFastaFile(Paths[0], [&](uint seq_idx, const string &label, const string &seq)
		{
		auto res = LabelToIdx0.emplace(label, seq_idx);
		if (!res.second)
			Die("Duplicate label in MSA 0 (%s)", label.c_str());
		Labels0.push_back(label);
		uint ulen = 0;
		uint64 uh = HashUngappedSeq(seq.data(), uint(seq.size()), ulen);
		UngappedHash0.push_back(uh);
		UngappedLen0.push_back(ulen);

		auto ExtractSample = [&]() -> SampleSeq0
			{
			SampleSeq0 Rec;
			Rec.idx0 = seq_idx;
			Rec.nuc_chars = 0;
			Rec.cols.reserve(ulen);
			Rec.aas.reserve(ulen);
			const uint C = uint(seq.size());
			const char *S = seq.data();
			for (uint c = 0; c < C; ++c)
				{
				if (!isgap(S[c]))
					{
					Rec.cols.push_back(c);
					Rec.aas.push_back(MapAA_MaxCC(S[c]));
					if (IsNucChar_MaxCC(S[c]))
						++Rec.nuc_chars;
					}
				}
			return Rec;
			};

		uint64 lh = HashLabel_MaxCC(label);
		if (KeptHashes.size() < kMaxSampleSeqs_MaxCC)
			{
			KeptHashes.push_back(lh);
			Kept0.push_back(ExtractSample());
			if (KeptHashes.size() == kMaxSampleSeqs_MaxCC)
				RecomputeWorstSlot();
			}
		else if (BetterSampleKey(lh, label, CurMaxHash, Labels0[Kept0[CurMaxSlot].idx0]))
			{
			KeptHashes[CurMaxSlot] = lh;
			Kept0[CurMaxSlot] = ExtractSample();
			RecomputeWorstSlot();
			}
		});
	const uint SeqCount = SIZE(Labels0);
	const uint K = uint(Kept0.size());

	vector<uint> Order(K);
	for (uint i = 0; i < K; ++i)
		Order[i] = i;
	sort(Order.begin(), Order.end(), [&](uint a, uint b)
		{
		return BetterSampleKey(KeptHashes[a], Labels0[Kept0[a].idx0],
		  KeptHashes[b], Labels0[Kept0[b].idx0]);
		});

	vector<int32_t> Idx0ToSample(SeqCount, -1);
	vector<size_t> SampleOffset(K + 1, 0);
	uint64 TotalNucChars = 0;
	for (uint s = 0; s < K; ++s)
		{
		const SampleSeq0 &Rec = Kept0[Order[s]];
		Idx0ToSample[Rec.idx0] = int32_t(s);
		SampleOffset[s + 1] = SampleOffset[s] + Rec.cols.size();
		TotalNucChars += Rec.nuc_chars;
		}
	const size_t TotalSampleRes = SampleOffset[K];
	const bool UseBlosumWeight = (TotalSampleRes > 0) && (TotalNucChars * 10ULL < uint64(TotalSampleRes) * 9ULL);

	vector<vector<uint32_t> > SampleCols(MSACount, vector<uint32_t>(TotalSampleRes, 0));
	vector<int8_t> SampleAA(TotalSampleRes, -1);
	for (uint s = 0; s < K; ++s)
		{
		const SampleSeq0 &Rec = Kept0[Order[s]];
		if (!Rec.cols.empty())
			{
			memcpy(SampleCols[0].data() + SampleOffset[s], Rec.cols.data(),
			  Rec.cols.size() * sizeof(uint32_t));
			memcpy(SampleAA.data() + SampleOffset[s], Rec.aas.data(), Rec.aas.size());
			}
		}
	Kept0.clear();
	Kept0.shrink_to_fit();
	KeptHashes.clear();
	KeptHashes.shrink_to_fit();

	// Pass 2: Stream remaining MSAs in parallel (validating all sequences + populating sampled residue cols)
	vector<uint8_t> SameOrderAs0(MSACount, 1);
	const uint ReqThreads = GetRequestedThreadCount();
	const uint ReadThreads = omp_in_parallel() ? 1u : min(max(1u, MSACount - 1), ReqThreads);
#pragma omp parallel for num_threads(ReadThreads) if(ReadThreads > 1 && MSACount > 1) schedule(dynamic, 1)
	for (int m = 1; m < (int) MSACount; ++m)
		{
		vector<uint8_t> Seen(SeqCount, 0);
		uint LocalCount = 0;
		bool SameOrder = true;
		ColCounts[m] = StreamFastaFile(Paths[m], [&](uint seq_idx, const string &label, const string &seq)
			{
			auto it = LabelToIdx0.find(label);
			if (it == LabelToIdx0.end())
				Die("SortMSA, different labels (%s)", label.c_str());
			uint idx0 = it->second;
			if (idx0 != seq_idx)
				SameOrder = false;
			if (Seen[idx0])
				Die("SortMSA, duplicate label (%s)", label.c_str());
			Seen[idx0] = 1;
			uint ulen = 0;
			uint64 uh = HashUngappedSeq(seq.data(), uint(seq.size()), ulen);
			if (ulen != UngappedLen0[idx0] || uh != UngappedHash0[idx0])
				Die("MSA %u UngappedSeq != m_UngappedSeqs[%u]", uint(m), idx0);
			int32_t s = Idx0ToSample[idx0];
			if (s >= 0)
				{
				uint32_t *Dst = SampleCols[m].data() + SampleOffset[size_t(s)];
				size_t p = 0;
				const uint C = uint(seq.size());
				const char *S = seq.data();
				for (uint c = 0; c < C; ++c)
					if (!isgap(S[c]))
						Dst[p++] = c;
				}
			++LocalCount;
			});
		if (LocalCount != SeqCount)
			Die("Bad ensemble, different nr seqs");
		SameOrderAs0[m] = SameOrder ? 1 : 0;
		}
	UngappedHash0.clear();
	UngappedHash0.shrink_to_fit();
	UngappedLen0.clear();
	UngappedLen0.shrink_to_fit();
	Idx0ToSample.clear();
	Idx0ToSample.shrink_to_fit();

	vector<double> Scores;
	ComputeExpectedPairConsensus(SampleCols, SampleAA, UseBlosumWeight, ColCounts, ReqThreads, Scores);
	SampleCols.clear();
	SampleCols.shrink_to_fit();
	SampleAA.clear();
	SampleAA.shrink_to_fit();

	uint BestMSAIndex = 0;
	double BestConf = 0;
	double SumConf = 0;
	double MinConf = 0;
	for (uint m = 0; m < MSACount; ++m)
		{
		double TotalConf = Scores[m];
		ProgressStep(m, MSACount, "%s (%.4f)", Names[m].c_str(), TotalConf);
		Log("%u/%u %s (%.6f)\n", m, MSACount, Names[m].c_str(), TotalConf);
		if (m == 0 || TotalConf < MinConf)
			MinConf = TotalConf;
		SumConf += TotalConf;
		if (m == 0 || TotalConf > BestConf)
			{
			BestMSAIndex = m;
			BestConf = TotalConf;
			}
		}

	const string &BestName = Names[BestMSAIndex];
	double AvgConf = SumConf / MSACount;
	ProgressLog("CC min %.4f, avg %.4f, max %.4f, best %s\n",
	  MinConf, AvgConf, BestConf, BestName.c_str());

	// Write BestMSA atomically in exact M0 label order and exact MSA::ToFASTAFile 60-col uppercase format
	if (SameOrderAs0[BestMSAIndex])
		{
		LabelToIdx0.clear();
		Labels0.clear();
		Labels0.shrink_to_fit();
		WriteOutputAtomically_MaxCC(OutputFileName, [&](FILE *fOut)
			{
			StreamFastaFile(Paths[BestMSAIndex], [&](uint, const string &label, const string &seq)
				{
				string Upper = seq;
				for (char &ch : Upper)
					if (ch >= 'a' && ch <= 'z')
						ch = char(ch - 32);
				WriteFasta60(fOut, label.c_str(), Upper.data(), uint(Upper.size()));
				});
			});
		}
	else
		{
		WriteOutputAtomically_MaxCC(OutputFileName, [&](FILE *fOut)
			{
			WriteReorderedWinnerFasta_MaxCC(Paths[BestMSAIndex], ColCounts[BestMSAIndex],
			  Labels0, LabelToIdx0, fOut);
			});
		}
	}

void cmd_maxcc()
	{
	const string &InputFileName = opt(maxcc);
	const string &OutputFileName = opt(output);
	if (OutputFileName.empty())
		Die("Must set -output");
	CheckNotSameFile_MaxCC(OutputFileName, InputFileName);

	if (ReadFirstNonSpaceChar_MaxCC(InputFileName) != '<')
		{
		RunMaxCCStreamingFromPaths(InputFileName, OutputFileName);
		return;
		}

	Ensemble E;
	E.FromFile(InputFileName);
	const uint MSACount = E.GetMSACount();
	if (MSACount == 0)
		Die("Ensemble is empty");

	const MSA &M0 = *E.m_MSAs[0];
	const uint SeqCount = M0.GetSeqCount();
	vector<pair<uint64, uint> > LabelHashes;
	LabelHashes.reserve(SeqCount);
	for (uint s = 0; s < SeqCount; ++s)
		LabelHashes.push_back({HashLabel_MaxCC(string(M0.GetSeqName(s))), s});
	sort(LabelHashes.begin(), LabelHashes.end(), [&](const pair<uint64, uint> &a, const pair<uint64, uint> &b)
		{
		if (a.first != b.first)
			return a.first < b.first;
		return string(M0.GetSeqName(a.second)) < string(M0.GetSeqName(b.second));
		});
	const uint K = min(SeqCount, kMaxSampleSeqs_MaxCC);

	vector<uint> SampleSeqIdx(K);
	vector<size_t> SampleOffset(K + 1, 0);
	const uint C0 = M0.GetColCount();
	uint64 TotalNucChars = 0;
	for (uint k = 0; k < K; ++k)
		{
		uint s = LabelHashes[k].second;
		SampleSeqIdx[k] = s;
		size_t ulen = 0;
		const char *S = M0.GetSeqCharPtr(s);
		for (uint c = 0; c < C0; ++c)
			if (!isgap(S[c]))
				{
				++ulen;
				if (IsNucChar_MaxCC(S[c]))
					++TotalNucChars;
				}
		SampleOffset[k + 1] = SampleOffset[k] + ulen;
		}
	const size_t TotalSampleRes = SampleOffset[K];
	const bool UseBlosumWeight = (TotalSampleRes > 0) && (TotalNucChars * 10ULL < uint64(TotalSampleRes) * 9ULL);

	vector<int8_t> SampleAA(TotalSampleRes, -1);
	for (uint k = 0; k < K; ++k)
		{
		const char *S = M0.GetSeqCharPtr(SampleSeqIdx[k]);
		int8_t *DstAA = SampleAA.data() + SampleOffset[k];
		size_t p = 0;
		for (uint c = 0; c < C0; ++c)
			if (!isgap(S[c]))
				DstAA[p++] = MapAA_MaxCC(S[c]);
		}

	vector<uint> ColCounts(MSACount, 0);
	vector<vector<uint32_t> > SampleCols(MSACount, vector<uint32_t>(TotalSampleRes, 0));
	for (uint m = 0; m < MSACount; ++m)
		{
		const MSA &M = *E.m_MSAs[m];
		const uint C = M.GetColCount();
		ColCounts[m] = C;
		for (uint k = 0; k < K; ++k)
			{
			const char *S = M.GetSeqCharPtr(SampleSeqIdx[k]);
			uint32_t *Dst = SampleCols[m].data() + SampleOffset[k];
			size_t p = 0;
			for (uint c = 0; c < C; ++c)
				if (!isgap(S[c]))
					Dst[p++] = c;
			}
		}

	vector<double> Scores;
	ComputeExpectedPairConsensus(SampleCols, SampleAA, UseBlosumWeight, ColCounts, GetRequestedThreadCount(), Scores);

	uint BestMSAIndex = 0;
	double BestConf = 0;
	double SumConf = 0;
	double MinConf = 0;
	for (uint MSAIndex = 0; MSAIndex < MSACount; ++MSAIndex)
		{
		const string &Name = E.GetMSAName(MSAIndex);
		double TotalConf = Scores[MSAIndex];
		ProgressStep(MSAIndex, MSACount, "%s (%.4f)", Name.c_str(), TotalConf);
		Log("%u/%u %s (%.6f)\n", MSAIndex, MSACount, Name.c_str(), TotalConf);
		if (MSAIndex == 0 || TotalConf < MinConf)
			MinConf = TotalConf;
		SumConf += TotalConf;
		if (MSAIndex == 0 || TotalConf > BestConf)
			{
			BestMSAIndex = MSAIndex;
			BestConf = TotalConf;
			}
		}

	const string &BestName = E.GetMSAName(BestMSAIndex);
	const MSA *BestMSA = E.m_MSAs[BestMSAIndex];
	double AvgConf = SumConf/MSACount;
	ProgressLog("CC min %.4f, avg %.4f, max %.4f, best %s\n",
	  MinConf, AvgConf, BestConf, BestName.c_str());

	asserta(BestMSA != 0);
	const uint OutSeqs = BestMSA->GetSeqCount();
	const uint OutCols = BestMSA->GetColCount();
	WriteOutputAtomically_MaxCC(OutputFileName, [&](FILE *fOut)
		{
		for (uint s = 0; s < OutSeqs; ++s)
			WriteFasta60(fOut, BestMSA->GetSeqName(s), BestMSA->GetSeqCharPtr(s), OutCols);
		});
	}

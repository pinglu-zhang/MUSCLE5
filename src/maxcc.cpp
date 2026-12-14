#include "muscle.h"
#include "ensemble.h"
#include <omp.h>
#include <unordered_map>

static inline uint64 SplitMix64_MaxCC(uint64 x)
	{
	x += 0x9e3779b97f4a7c15ULL;
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
	x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
	return x ^ (x >> 31);
	}

static char ReadFirstChar_MaxCC(const string &FileName)
	{
	FILE *f = OpenStdioFile(FileName);
	char c;
	ReadStdioFile(f, &c, 1);
	CloseStdioFile(f);
	return c;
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
			break;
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
				InLabel = false;
				}
			if (InLabel)
				{
				if (ch == '\n' || ch == '\r')
					{
					InLabel = false;
					AtLineStart = true;
					}
				else
					Label.push_back((char) ch);
				}
			else
				{
				if (ch == '\n' || ch == '\r')
					AtLineStart = true;
				else if (ch > 32)
					{
					if (ch >= 'a' && ch <= 'z')
						ch -= 32;
					Seq.push_back((char) ch);
					}
				}
			}
		}
	FlushRecord();
	fclose(f);
	if (SeqCount == 0)
		Die("Empty FASTA (%s)", FileName.c_str());
	return ExpectedCols;
	}

static void AccumulateSeqDigest(uint RefSeqIdx, const string &Seq,
  vector<EnsembleColDigest> &Digests)
	{
	const uint ColCount = uint(Seq.size());
	const char *S = Seq.data();
	const uint64 r1 = SplitMix64_MaxCC(uint64(RefSeqIdx) * 3ULL + 1ULL);
	const uint64 r2 = SplitMix64_MaxCC(uint64(RefSeqIdx) * 3ULL + 2ULL);
	const uint64 r3 = SplitMix64_MaxCC(uint64(RefSeqIdx) * 3ULL + 3ULL);
	int pos = 0;
	uint64 gap_h1 = SplitMix64_MaxCC(r1 ^ 0ULL);
	uint64 gap_h2 = SplitMix64_MaxCC(r2 ^ 0ULL);
	uint64 gap_h3 = SplitMix64_MaxCC(r3 ^ 0ULL);
	EnsembleColDigest *D = Digests.data();
	for (uint c = 0; c < ColCount; ++c)
		{
		if (isgap(S[c]))
			{
			D[c].h1 += gap_h1;
			D[c].h2 += gap_h2;
			D[c].h3 += gap_h3;
			}
		else
			{
			++pos;
			uint64 up = uint64(uint32(pos));
			uint64 un = uint64(uint32(-pos));
			D[c].h1 += SplitMix64_MaxCC(r1 ^ up);
			D[c].h2 += SplitMix64_MaxCC(r2 ^ up);
			D[c].h3 += SplitMix64_MaxCC(r3 ^ up);
			gap_h1 = SplitMix64_MaxCC(r1 ^ un);
			gap_h2 = SplitMix64_MaxCC(r2 ^ un);
			gap_h3 = SplitMix64_MaxCC(r3 ^ un);
			}
		}
	}

static void WriteFasta60(FILE *fOut, const char *Label, const char *Seq, uint ColCount)
	{
	static const uint FASTA_BLOCK_LEN = 60;
	fputc('>', fOut);
	fputs(Label, fOut);
	fputc('\n', fOut);
	for (uint off = 0; off < ColCount; off += FASTA_BLOCK_LEN)
		{
		uint chunk = min(FASTA_BLOCK_LEN, ColCount - off);
		fwrite(Seq + off, 1, chunk, fOut);
		fputc('\n', fOut);
		}
	}

static void RunMaxCCStreamingFromPaths(const string &ListFileName, const string &OutputFileName)
	{
	vector<string> Paths;
	ReadStringsFromFile(ListFileName, Paths);
	const uint MSACount = SIZE(Paths);
	if (MSACount == 0)
		Die("Ensemble is empty");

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

	// Pass 1: Stream MSA 0 to establish canonical label order & ungapped sequence hashes
	vector<string> Labels0;
	unordered_map<string, uint> LabelToIdx0;
	vector<uint64> UngappedHash0;
	vector<uint> UngappedLen0;
	vector<vector<EnsembleColDigest> > AllDigests(MSACount);

	uint ColCount0 = 0;
	ColCount0 = StreamFastaFile(Paths[0], [&](uint seq_idx, const string &label, const string &seq)
		{
		if (seq_idx == 0)
			AllDigests[0].assign(seq.size(), EnsembleColDigest());
		auto res = LabelToIdx0.emplace(label, seq_idx);
		if (!res.second)
			Die("Duplicate label in MSA 0 (%s)", label.c_str());
		Labels0.push_back(label);
		uint ulen = 0;
		uint64 uh = HashUngappedSeq(seq.data(), uint(seq.size()), ulen);
		UngappedHash0.push_back(uh);
		UngappedLen0.push_back(ulen);
		AccumulateSeqDigest(seq_idx, seq, AllDigests[0]);
		});
	(void) ColCount0;
	const uint SeqCount = SIZE(Labels0);

	// Pass 2: Stream remaining MSAs in parallel (each thread uses O(ColCount) RAM!)
	vector<uint8_t> SameOrderAs0(MSACount, 1);
	const uint Threads = omp_in_parallel() ? 1u : min(max(1u, MSACount - 1), GetRequestedThreadCount());
#pragma omp parallel for num_threads(Threads) if(Threads > 1 && MSACount > 1) schedule(dynamic, 1)
	for (int m = 1; m < (int) MSACount; ++m)
		{
		vector<uint8_t> Seen(SeqCount, 0);
		uint LocalCount = 0;
		bool SameOrder = true;
		StreamFastaFile(Paths[m], [&](uint seq_idx, const string &label, const string &seq)
			{
			if (seq_idx == 0)
				AllDigests[m].assign(seq.size(), EnsembleColDigest());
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
			AccumulateSeqDigest(idx0, seq, AllDigests[m]);
			++LocalCount;
			});
		if (LocalCount != SeqCount)
			Die("Bad ensemble, different nr seqs");
		SameOrderAs0[m] = SameOrder ? 1 : 0;
		}

	// Count exact column abundance across all MSAs
	size_t TotalCols = 0;
	for (uint m = 0; m < MSACount; ++m)
		TotalCols += AllDigests[m].size();

	unordered_map<EnsembleColDigest, uint, EnsembleColDigestHash> ColAb;
	ColAb.reserve(TotalCols * 2 + 1);
	for (uint m = 0; m < MSACount; ++m)
		{
		const auto &D = AllDigests[m];
		for (size_t c = 0; c < D.size(); ++c)
			++ColAb[D[c]];
		}

	uint BestMSAIndex = 0;
	double BestConf = 0;
	double SumConf = 0;
	double MinConf = 0;
	for (uint m = 0; m < MSACount; ++m)
		{
		const auto &D = AllDigests[m];
		double TotalConf = 0;
		for (size_t c = 0; c < D.size(); ++c)
			TotalConf += double(ColAb[D[c]]) / double(MSACount);
		ProgressStep(m, MSACount, "%s (%.3g)", Names[m].c_str(), TotalConf);
		Log("%u/%u %s (%.3g)\n", m, MSACount, Names[m].c_str(), TotalConf);
		if (m == 0 || TotalConf < MinConf)
			MinConf = TotalConf;
		SumConf += TotalConf;
		if (TotalConf >= BestConf)
			{
			BestMSAIndex = m;
			BestConf = TotalConf;
			}
		}

	const string &BestName = Names[BestMSAIndex];
	double AvgConf = SumConf / MSACount;
	ProgressLog("CC min %.3g, avg %.3g, max %.3g, best %s\n",
	  MinConf, AvgConf, BestConf, BestName.c_str());

	// Write BestMSA in exact M0 label order and exact MSA::ToFASTAFile 60-col uppercase format
	if (SameOrderAs0[BestMSAIndex])
		{
		FILE *fOut = CreateStdioFile(OutputFileName);
		setvbuf(fOut, NULL, _IOFBF, 1 << 22);
		StreamFastaFile(Paths[BestMSAIndex], [&](uint, const string &label, const string &seq)
			{
			WriteFasta60(fOut, label.c_str(), seq.data(), uint(seq.size()));
			});
		CloseStdioFile(fOut);
		}
	else
		{
		// Reorder to M0 label order (exact match with Ensemble::SortMSA + MSA::ToFASTAFile)
		MSA BestM;
		BestM.FromFASTAFile(Paths[BestMSAIndex]);
		const uint Cols = BestM.GetColCount();
		vector<uint> Idx0ToSrc(SeqCount, UINT_MAX);
		for (uint s = 0; s < SeqCount; ++s)
			{
			auto it = LabelToIdx0.find(string(BestM.GetSeqName(s)));
			asserta(it != LabelToIdx0.end());
			Idx0ToSrc[it->second] = s;
			}
		FILE *fOut = CreateStdioFile(OutputFileName);
		setvbuf(fOut, NULL, _IOFBF, 1 << 22);
		for (uint idx0 = 0; idx0 < SeqCount; ++idx0)
			{
			uint s = Idx0ToSrc[idx0];
			char *S = BestM.m_szSeqs[s];
			for (uint c = 0; c < Cols; ++c)
				{
				unsigned char ch = (unsigned char) S[c];
				if (ch >= 'a' && ch <= 'z')
					S[c] = (char) (ch - 32);
				}
			WriteFasta60(fOut, Labels0[idx0].c_str(), S, Cols);
			}
		CloseStdioFile(fOut);
		}
	}

void cmd_maxcc()
	{
	const string &InputFileName = opt(maxcc);
	const string &OutputFileName = opt(output);
	if (OutputFileName.empty())
		Die("Must set -output");

	if (ReadFirstChar_MaxCC(InputFileName) != '<')
		{
		RunMaxCCStreamingFromPaths(InputFileName, OutputFileName);
		return;
		}

	Ensemble E;
	E.FromFile(InputFileName);
	const uint MSACount = E.GetMSACount();
	if (MSACount == 0)
		Die("Ensemble is empty");

	uint BestMSAIndex = 0;
	double BestConf = 0;
	double SumConf = 0;
	double MinConf = 0;
	for (uint MSAIndex = 0; MSAIndex < MSACount; ++MSAIndex)
		{
		const string &Name = E.GetMSAName(MSAIndex);
		double TotalConf = E.GetTotalConf(MSAIndex);
		ProgressStep(MSAIndex, MSACount, "%s (%.3g)", Name.c_str(), TotalConf);
		Log("%u/%u %s (%.3g)\n", MSAIndex, MSACount, Name.c_str(), TotalConf);
		if (MSAIndex == 0 || TotalConf < MinConf)
			MinConf = TotalConf;
		SumConf += TotalConf;
		if (TotalConf >= BestConf)
			{
			BestMSAIndex = MSAIndex;
			BestConf = TotalConf;
			}
		}

	const string &BestName = E.GetMSAName(BestMSAIndex);
	const MSA *BestMSA = E.m_MSAs[BestMSAIndex];
	double AvgConf = SumConf/MSACount;
	ProgressLog("CC min %.3g, avg %.3g, max %.3g, best %s\n",
	  MinConf, AvgConf, BestConf, BestName.c_str());

	asserta(BestMSA != 0);
	BestMSA->ToFASTAFile(OutputFileName);
	}

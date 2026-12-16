#include "muscle.h"
#include "ensemble.h"
#include <algorithm>
#include <omp.h>
#include <unordered_map>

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

// Positive BLOSUM62 pair weights (ARNDCQEGHILKMFPSTWYV): non-homologous pairs (<=0) contribute 0.
static const char kAAOrder_MaxCC[21] = "ARNDCQEGHILKMFPSTWYV";
static const uint8_t kPosBlosum62_MaxCC[20][20] = {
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

static inline int8_t MapAA_MaxCC(char ch)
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

// Compute Expected Homology-Weighted Pairwise Q-Consensus across the ensemble:
//   Score(m) = mean_{k != m} WeightedSharedPairs(m, k) / WeightedTotalPairs(k)
// For proteins, shared aligned residue pairs are weighted by max(0, BLOSUM62(a, b)),
// naturally filtering misaligned non-homologous residue pairs while rewarding conserved homology.
// For nucleotide alignments, falls back cleanly to unit pair weight (1.0).
// Exact over all sequences when SeqCount <= kMaxSampleSeqs (2048); otherwise deterministically
// selects the 2048 sequences with smallest label hash (order-invariant, O(K * L) RAM).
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
	(void) kAAOrder_MaxCC;
	const uint MSACount = SIZE(SampleCols);
	OutScores.assign(MSACount, 0.0);
	if (MSACount == 0)
		return;
	if (MSACount == 1)
		{
		OutScores[0] = 1.0;
		return;
		}
	const uint32_t TotalSampleRes = uint32_t(SampleCols[0].size());

	vector<double> TotalPairs(MSACount, 0.0);
	if (UseBlosumWeight)
		{
		for (uint m = 0; m < MSACount; ++m)
			{
			const uint C = ColCounts[m];
			vector<uint32_t> AACnt(size_t(C) * 20, 0);
			const uint32_t *Cols = SampleCols[m].data();
			for (uint32_t r = 0; r < TotalSampleRes; ++r)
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
			for (uint32_t r = 0; r < TotalSampleRes; ++r)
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
			for (uint32_t r = 0; r < TotalSampleRes; ++r)
				Items[r] = {(uint64(ca[r]) << 32) | uint64(cb[r]), SampleAA[r]};
			sort(Items.begin(), Items.end(), [](const ColPairItem &x, const ColPairItem &y)
				{ return x.key < y.key; });

			uint32_t i = 0;
			while (i < TotalSampleRes)
				{
				uint64 Cur = Items[i].key;
				uint32_t j = i + 1;
				while (j < TotalSampleRes && Items[j].key == Cur)
					++j;
				if (j - i >= 2)
					{
					uint32_t Cnt[20] = {0};
					for (uint32_t q = i; q < j; ++q)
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
			for (uint32_t r = 0; r < TotalSampleRes; ++r)
				Keys[r] = (uint64(ca[r]) << 32) | uint64(cb[r]);
			sort(Keys.begin(), Keys.end());

			uint32_t i = 0;
			while (i < TotalSampleRes)
				{
				uint64 Cur = Keys[i];
				uint32_t j = i + 1;
				while (j < TotalSampleRes && Keys[j] == Cur)
					++j;
				uint32_t Cnt = j - i;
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

	// Pass 1: Stream MSA 0 to establish canonical label order, ungapped sequence hashes,
	// and deterministic top-K sampled sequences (by label hash) in O(K * L) RAM.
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
				{
				CurMaxHash = KeptHashes[0];
				CurMaxSlot = 0;
				for (uint i = 1; i < kMaxSampleSeqs_MaxCC; ++i)
					if (KeptHashes[i] > CurMaxHash)
						{
						CurMaxHash = KeptHashes[i];
						CurMaxSlot = i;
						}
				}
			}
		else if (lh < CurMaxHash)
			{
			KeptHashes[CurMaxSlot] = lh;
			Kept0[CurMaxSlot] = ExtractSample();
			CurMaxHash = KeptHashes[0];
			CurMaxSlot = 0;
			for (uint i = 1; i < kMaxSampleSeqs_MaxCC; ++i)
				if (KeptHashes[i] > CurMaxHash)
					{
					CurMaxHash = KeptHashes[i];
					CurMaxSlot = i;
					}
			}
		});
	const uint SeqCount = SIZE(Labels0);
	const uint K = uint(Kept0.size());

	vector<uint> Order(K);
	for (uint i = 0; i < K; ++i)
		Order[i] = i;
	sort(Order.begin(), Order.end(), [&](uint a, uint b)
		{
		if (KeptHashes[a] != KeptHashes[b])
			return KeptHashes[a] < KeptHashes[b];
		return Labels0[Kept0[a].idx0] < Labels0[Kept0[b].idx0];
		});

	vector<int32_t> Idx0ToSample(SeqCount, -1);
	vector<uint32_t> SampleOffset(K + 1, 0);
	uint64 TotalNucChars = 0;
	for (uint s = 0; s < K; ++s)
		{
		const SampleSeq0 &Rec = Kept0[Order[s]];
		Idx0ToSample[Rec.idx0] = int32_t(s);
		SampleOffset[s + 1] = SampleOffset[s] + uint32_t(Rec.cols.size());
		TotalNucChars += Rec.nuc_chars;
		}
	const uint32_t TotalSampleRes = SampleOffset[K];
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
				uint32_t *Dst = SampleCols[m].data() + SampleOffset[s];
				uint32_t p = 0;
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

	vector<double> Scores;
	ComputeExpectedPairConsensus(SampleCols, SampleAA, UseBlosumWeight, ColCounts, ReqThreads, Scores);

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

	// Write BestMSA in exact M0 label order and exact MSA::ToFASTAFile 60-col uppercase format
	if (SameOrderAs0[BestMSAIndex])
		{
		FILE *fOut = CreateStdioFile(OutputFileName);
		setvbuf(fOut, NULL, _IOFBF, 1 << 22);
		StreamFastaFile(Paths[BestMSAIndex], [&](uint, const string &label, const string &seq)
			{
			string Upper = seq;
			for (char &ch : Upper)
				if (ch >= 'a' && ch <= 'z')
					ch = char(ch - 32);
			WriteFasta60(fOut, label.c_str(), Upper.data(), uint(Upper.size()));
			});
		CloseStdioFile(fOut);
		}
	else
		{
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
	vector<uint32_t> SampleOffset(K + 1, 0);
	const uint C0 = M0.GetColCount();
	uint64 TotalNucChars = 0;
	for (uint k = 0; k < K; ++k)
		{
		uint s = LabelHashes[k].second;
		SampleSeqIdx[k] = s;
		uint ulen = 0;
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
	const uint32_t TotalSampleRes = SampleOffset[K];
	const bool UseBlosumWeight = (TotalSampleRes > 0) && (TotalNucChars * 10ULL < uint64(TotalSampleRes) * 9ULL);

	vector<int8_t> SampleAA(TotalSampleRes, -1);
	for (uint k = 0; k < K; ++k)
		{
		const char *S = M0.GetSeqCharPtr(SampleSeqIdx[k]);
		int8_t *DstAA = SampleAA.data() + SampleOffset[k];
		uint32_t p = 0;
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
			uint32_t p = 0;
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
	BestMSA->ToFASTAFile(OutputFileName);
	}

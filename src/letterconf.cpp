#include "muscle.h"
#include "qscorer.h"
#include "ensemble.h"
#include <atomic>
#include <omp.h>
#include <unordered_map>

char ConfToChar_1(double Conf);
void WriteLetterConfHTML(const string &FileName,
  const MSA &Ref, const MSA &ConfAln);
void WriteLetterConfJalView(const string &FileName,
  const MSA &Ref, const MSA &ConfAln);

void Ensemble::GetLetterConfsVec(const MSA &Ref, double MaxGapFract,
  vector<vector<double> > &LetterConfsVec) const
	{
	(void) MaxGapFract;
	const uint TestMSACount = GetMSACount();
	const uint RefSeqCount = Ref.GetSeqCount();
	const uint RefColCount = Ref.GetColCount();

	if (opt(bysequence))
		{
		QScorer QS;
		vector<vector<uint> > LetterCountsVec;
		for (uint TestMSAIndex = 0; TestMSAIndex < TestMSACount; ++TestMSAIndex)
			{
			const MSA &Test = GetMSA(TestMSAIndex);
			QS.Run("Ensemble::GetLetterConfsVec()", Test, Ref);
			QS.UpdateRefLetterCounts(LetterCountsVec);
			}
		asserta(SIZE(LetterCountsVec) == RefSeqCount);
		asserta(SIZE(LetterCountsVec[0]) == RefColCount);
		LetterConfsVec.assign(RefSeqCount, vector<double>());
		for (uint r = 0; r < RefSeqCount; ++r)
			{
			LetterConfsVec[r].resize(RefColCount, 0.0);
			for (uint c = 0; c < RefColCount; ++c)
				{
				char ch = Ref.GetChar(r, c);
				if (ch != '-' && ch != '.')
					LetterConfsVec[r][c] = double(LetterCountsVec[r][c]) / TestMSACount;
				}
			}
		return;
		}

	unordered_map<string, uint> RefLabelToSeq;
	RefLabelToSeq.reserve(size_t(RefSeqCount) * 2 + 1);
	for (uint r = 0; r < RefSeqCount; ++r)
		{
		string Label(Ref.GetSeqName(r));
		auto res = RefLabelToSeq.emplace(Label, r);
		if (!res.second)
			Die("Dupe ref label >%s", Label.c_str());
		}

	const uint Threads0 = omp_in_parallel() ? 1u : GetRequestedThreadCount();
	vector<uint8_t> IsActiveRefCol(RefColCount, 0);
	uint ActiveCount = 0;
#pragma omp parallel for num_threads(Threads0) if(Threads0 > 1 && RefColCount >= 256) reduction(+:ActiveCount) schedule(static)
	for (int rc = 0; rc < (int) RefColCount; ++rc)
		{
		if (Ref.ColIsUpper(uint(rc), 1.0))
			{
			IsActiveRefCol[rc] = 1;
			++ActiveCount;
			}
		}
	if (ActiveCount == 0)
		Die("Qscorer: No upper case columns in ref");

	vector<vector<uint> > PosToRefCol(RefSeqCount);
	vector<string> RefUngappedUpper(RefSeqCount);
#pragma omp parallel for num_threads(Threads0) if(Threads0 > 1 && RefSeqCount >= 64) schedule(static)
	for (int r = 0; r < (int) RefSeqCount; ++r)
		{
		const char *Seq = Ref.m_szSeqs[r];
		vector<uint> &P2C = PosToRefCol[r];
		string &Up = RefUngappedUpper[r];
		for (uint c = 0; c < RefColCount; ++c)
			{
			char ch = Seq[c];
			if (!isgap(ch))
				{
				P2C.push_back(c);
				unsigned char u = (unsigned char) ch;
				if (u >= 'a' && u <= 'z')
					u -= 32;
				Up.push_back((char) u);
				}
			}
		}

	vector<size_t> PosOffsets(RefSeqCount + 1, 0);
	for (uint r = 0; r < RefSeqCount; ++r)
		PosOffsets[r + 1] = PosOffsets[r] + PosToRefCol[r].size();
	const size_t TotalResidues = PosOffsets[RefSeqCount];

	vector<std::atomic<uint> > ResCounts(TotalResidues);
	for (size_t z = 0; z < TotalResidues; ++z)
		ResCounts[z].store(0u, std::memory_order_relaxed);

	const uint Threads = omp_in_parallel() ? 1u : min(max(1u, TestMSACount), GetRequestedThreadCount());
#pragma omp parallel num_threads(Threads) if(Threads > 1)
	{
	vector<uint> cand(RefColCount, UINT_MAX);
	vector<uint> lead(RefColCount, 0);
	vector<uint> exact_cnt(RefColCount, 0);
	vector<uint> total_cnt(RefColCount, 0);
	vector<pair<uint, uint> > MatchedPairs;
	vector<uint8_t> SeenRef(RefSeqCount, 0);

#pragma omp for schedule(dynamic, 1)
	for (int m = 0; m < (int) TestMSACount; ++m)
		{
		const MSA &Test = GetMSA(uint(m));
		const uint TestSeqCount = Test.GetSeqCount();
		const uint TestColCount = Test.GetColCount();

		MatchedPairs.clear();
		MatchedPairs.reserve(TestSeqCount);
		fill(SeenRef.begin(), SeenRef.end(), 0);
		for (uint ts = 0; ts < TestSeqCount; ++ts)
			{
			string Label(Test.GetSeqName(ts));
			auto it = RefLabelToSeq.find(Label);
			if (it == RefLabelToSeq.end())
				continue;
			uint r = it->second;
			if (SeenRef[r])
				Warning("Ref label found twice in test MSA >%s", Label.c_str());
			SeenRef[r] = 1;
			MatchedPairs.emplace_back(r, ts);
			}
		if (MatchedPairs.empty())
			{
			Warning("No ref matches to Ensemble::GetLetterConfsVec()");
			continue;
			}

		fill(cand.begin(), cand.end(), UINT_MAX);
		fill(lead.begin(), lead.end(), 0);
		fill(exact_cnt.begin(), exact_cnt.end(), 0);
		fill(total_cnt.begin(), total_cnt.end(), 0);

		// Pass 1: Boyer-Moore strict-majority candidate per active RefCol + sequence validation
		for (size_t idx = 0; idx < MatchedPairs.size(); ++idx)
			{
			const uint r = MatchedPairs[idx].first;
			const uint ts = MatchedPairs[idx].second;
			const char *tseq = Test.m_szSeqs[ts];
			const uint *p2rc = PosToRefCol[r].data();
			const char *rup = RefUngappedUpper[r].data();
			const uint rlen = uint(PosToRefCol[r].size());
			uint pos = 0;
			for (uint tc = 0; tc < TestColCount; ++tc)
				{
				char ch = tseq[tc];
				if (!isgap(ch))
					{
					if (pos >= rlen)
						Die("Seq lengths differ ref=%u, test>%u >%s", rlen, pos, Ref.GetSeqName(r));
					unsigned char uch = (unsigned char) ch;
					if (uch >= 'a' && uch <= 'z')
						uch -= 32;
					if (uch != (unsigned char) rup[pos])
						Die("Sequences differ pos %u test %c ref %c >%s", pos, ch, rup[pos], Ref.GetSeqName(r));
					uint rc = p2rc[pos++];
					if (IsActiveRefCol[rc])
						{
						if (lead[rc] == 0)
							{
							cand[rc] = tc;
							lead[rc] = 1;
							}
						else if (cand[rc] == tc)
							++lead[rc];
						else
							--lead[rc];
						}
					}
				}
			if (pos != rlen)
				Die("Seq lengths differ ref=%u, test=%u >%s", rlen, pos, Ref.GetSeqName(r));
			}

		// Pass 2: Verify strict > 50% majority (MaxCount > TestLetterCount / 2)
		for (size_t idx = 0; idx < MatchedPairs.size(); ++idx)
			{
			const uint r = MatchedPairs[idx].first;
			const uint ts = MatchedPairs[idx].second;
			const char *tseq = Test.m_szSeqs[ts];
			const uint *p2rc = PosToRefCol[r].data();
			uint pos = 0;
			for (uint tc = 0; tc < TestColCount; ++tc)
				{
				if (!isgap(tseq[tc]))
					{
					uint rc = p2rc[pos++];
					if (IsActiveRefCol[rc])
						{
						++total_cnt[rc];
						if (tc == cand[rc])
							++exact_cnt[rc];
						}
					}
				}
			}

		for (uint rc = 0; rc < RefColCount; ++rc)
			{
			if (!IsActiveRefCol[rc] || exact_cnt[rc] <= total_cnt[rc] / 2)
				cand[rc] = UINT_MAX;
			}

		// Pass 3: Accumulate per-residue best-match hits
		for (size_t idx = 0; idx < MatchedPairs.size(); ++idx)
			{
			const uint r = MatchedPairs[idx].first;
			const uint ts = MatchedPairs[idx].second;
			const char *tseq = Test.m_szSeqs[ts];
			const uint *p2rc = PosToRefCol[r].data();
			const size_t base = PosOffsets[r];
			uint pos = 0;
			for (uint tc = 0; tc < TestColCount; ++tc)
				{
				if (!isgap(tseq[tc]))
					{
					uint rc = p2rc[pos];
					if (cand[rc] == tc)
						ResCounts[base + pos].fetch_add(1u, std::memory_order_relaxed);
					++pos;
					}
				}
			}
		}
	}

	LetterConfsVec.assign(RefSeqCount, vector<double>());
#pragma omp parallel for num_threads(Threads0) if(Threads0 > 1 && RefSeqCount >= 64) schedule(static)
	for (int r = 0; r < (int) RefSeqCount; ++r)
		{
		vector<double> &Row = LetterConfsVec[r];
		Row.assign(RefColCount, 0.0);
		const vector<uint> &P2C = PosToRefCol[r];
		const size_t base = PosOffsets[r];
		const uint rlen = uint(P2C.size());
		for (uint pos = 0; pos < rlen; ++pos)
			{
			uint n = ResCounts[base + pos].load(std::memory_order_relaxed);
			Row[P2C[pos]] = double(n) / double(TestMSACount);
			}
		}
	}

void cmd_letterconf()
	{
	const string EnsembleFileName = opt(letterconf);
	const string RefFileName = opt(ref);

	double MaxGapFract = optd(max_gap_fract, 1.0);

	string Name;
	GetBaseName(RefFileName.c_str(), Name);

	MSA Ref;
	MSA RefPC;
	Ref.FromFASTAFile(RefFileName);
	const bool NeedPC = !opt(html).empty() || !opt(jalview).empty();
	if (NeedPC)
		RefPC.FromFASTAFile_PreserveCase(RefFileName);
	const uint RefSeqCount = Ref.GetSeqCount();
	const uint RefColCount = Ref.GetColCount();

	Ensemble E;
	E.FromFile(EnsembleFileName);

	vector<vector<double> > LetterConfsVec;
	E.GetLetterConfsVec(Ref, MaxGapFract, LetterConfsVec);
	asserta(SIZE(LetterConfsVec) == RefSeqCount);
	asserta(SIZE(LetterConfsVec[0]) == RefColCount);

	MSA ConfAln;
	ConfAln.Copy(Ref);

	const uint Threads = omp_in_parallel() ? 1u : GetRequestedThreadCount();
#pragma omp parallel for num_threads(Threads) if(Threads > 1 && RefSeqCount >= 64) schedule(static)
	for (int RefSeqIndex = 0; RefSeqIndex < (int) RefSeqCount; ++RefSeqIndex)
		{
		char *Row = ConfAln.m_szSeqs[RefSeqIndex];
		const vector<double> &Confs = LetterConfsVec[RefSeqIndex];
		for (uint RefColIndex = 0; RefColIndex < RefColCount; ++RefColIndex)
			{
			char c = Row[RefColIndex];
			if (isgap(c))
				continue;
			Row[RefColIndex] = ConfToChar_1(Confs[RefColIndex]);
			}
		}
	ConfAln.ToFASTAFile(opt(output));
	if (NeedPC)
		{
		WriteLetterConfHTML(opt(html), RefPC, ConfAln);
		WriteLetterConfJalView(opt(jalview), RefPC, ConfAln);
		}
	}

void cmd_addletterconfseq()
	{
	const string EnsembleFileName = g_Arg1;
	const string RefFileName = opt(ref);

	double MaxGapFract = optd(max_gap_fract, 1.0);

	string Name;
	GetBaseName(RefFileName.c_str(), Name);

	MSA Ref;
	MSA RefPC;
	Ref.FromFASTAFile(RefFileName);
	RefPC.FromFASTAFile_PreserveCase(RefFileName);
	const uint RefSeqCount = Ref.GetSeqCount();
	const uint RefColCount = Ref.GetColCount();

	Ensemble E;
	E.FromFile(EnsembleFileName);

	vector<vector<double> > LetterConfsVec;
	E.GetLetterConfsVec(Ref, MaxGapFract, LetterConfsVec);
	asserta(SIZE(LetterConfsVec) == RefSeqCount);
	asserta(SIZE(LetterConfsVec[0]) == RefColCount);

	string ConfRow;
	ConfRow.resize(RefColCount);
	const uint Threads = omp_in_parallel() ? 1u : GetRequestedThreadCount();
#pragma omp parallel for num_threads(Threads) if(Threads > 1 && RefColCount >= 256) schedule(static)
	for (int RefColIndex = 0; RefColIndex < (int) RefColCount; ++RefColIndex)
		{
		double SumConf = 0;
		for (uint RefSeqIndex = 0; RefSeqIndex < RefSeqCount; ++RefSeqIndex)
			SumConf += LetterConfsVec[RefSeqIndex][RefColIndex];
		double MeanConf = SumConf/RefSeqCount;
		ConfRow[RefColIndex] = ConfToChar_1(MeanConf);
		}

	FILE *fOut = CreateStdioFile(opt(output));
	SeqToFasta(fOut, ConfRow.c_str(), RefColCount, "_letterconf_");
	RefPC.ToFASTAFile(fOut);
	CloseStdioFile(fOut);
	}

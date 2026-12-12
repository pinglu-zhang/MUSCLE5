#include "muscle.h"
#include "pprog.h"
#include "hmmrolling.h"
#include "locallock.h"

PProg::PProg() = default;
PProg::~PProg() = default;

void PProg::PrepareWorkerScratch()
	{
#if MUSCLE_HMM_SIMD
	if (!Mega::m_Loaded && !m_WorkerScratch)
		m_WorkerScratch.reset(new ClusteringHmmScratch[GetRequestedThreadCount()]);
#endif
	}

float PProg::GetPostPairsAlignedFlat(const string &aProgressStr,
  const MultiSequence &MSA1, const MultiSequence &MSA2,
  const vector<uint> &SeqIndexes1, const vector<uint> &SeqIndexes2, 
  vector<MySparseMx *> &SparsePosts)
	{
	string ProgressStr = aProgressStr;
	if (SIZE(ProgressStr) > 20)
		ProgressStr = ProgressStr.substr(0, 20);

	const uint SeqCount1 = MSA1.GetSeqCount();
	const uint SeqCount2 = MSA2.GetSeqCount();
	const uint PairCount = SIZE(SeqIndexes1);
	const bool SoftenMatches = UseSmallProteinModel();
	asserta(SIZE(SeqIndexes2) == PairCount);
	asserta(SparsePosts.empty());

// Allocate here to avoid race condition with push_back() in loop
	SparsePosts.resize(PairCount);

	const bool ShowProgress = !omp_in_parallel();
	const uint ThreadCount = ShowProgress ? GetRequestedThreadCount() : 1u;
	const uint Min = min(SeqCount1, SeqCount2), Max = max(SeqCount1, SeqCount2);
	vector<float> EAs(PairCount);
#if MUSCLE_HMM_SIMD
	if (ShowProgress) PrepareWorkerScratch();
	// A serialized inner OpenMP region reports thread zero on every outer worker.
	const uint OuterWorker = omp_get_thread_num();
#endif
	int PairCounter = 0, LastProgress = -1;
	float SumEA = 0;
#pragma omp parallel for num_threads(ThreadCount) if(ThreadCount > 1) schedule(dynamic, 4)
	for (int PairIndex = 0; PairIndex < (int) PairCount; ++PairIndex)
		{
		if (ShowProgress)
			{
			int Done;
#pragma omp atomic capture
			Done = PairCounter++;
			if ((Done & 15) == 0 || Done+1 == (int) PairCount)
				{
				Lock();
				if (Done > LastProgress)
					{
					ProgressStep(Done, PairCount, "%s [%u x %u, %u pairs]", ProgressStr.c_str(), Min, Max, PairCount);
					LastProgress = Done;
					}
				Unlock();
				}
			}

		const uint SeqIndex1 = SeqIndexes1[PairIndex], SeqIndex2 = SeqIndexes2[PairIndex];
		asserta(SeqIndex1 < SeqCount1 && SeqIndex2 < SeqCount2);
		const Sequence &X = GetGlobalInputSeqByLabel(MSA1.GetLabelStr(SeqIndex1));
		const Sequence &Y = GetGlobalInputSeqByLabel(MSA2.GetLabelStr(SeqIndex2));
		MySparseMx *SparsePost = new MySparseMx;
		ClusteringHmmScratch *Scratch = nullptr;
#if MUSCLE_HMM_SIMD
		if (!Mega::m_Loaded)
			Scratch = m_WorkerScratch ? &m_WorkerScratch[ShowProgress ? omp_get_thread_num() : OuterWorker] :
			  &ThreadWorkspace<ClusteringHmmScratch>();
#endif
		EAs[PairIndex] = CalcProfileEA(X,Y,*SparsePost,Scratch);
		if (m_LargeScale && m_DomainPolicy.IsActive() &&
		  m_DomainPolicy.IsCrossDomainPair(X.GetLength(), Y.GetLength()) &&
		  SparsePost->m_LX > 0 && SparsePost->m_Offsets != 0)
			{
			uint out = 0;
			for (uint i = 0; i < SparsePost->m_LX; ++i)
				{
				const uint start = SparsePost->m_Offsets[i];
				const uint end = SparsePost->m_Offsets[i+1];
				SparsePost->m_Offsets[i] = out;
				for (uint k = start; k < end; ++k)
					{
					const float p = SparsePost->GetProb_Offset(k);
					if (p >= 0.08f)
						{
						if (out != k)
							{
							SparsePost->SetProb_Offset(out, p);
							SparsePost->SetCol_Offset(out, SparsePost->GetCol_Offset(k));
							}
						++out;
						}
					}
				}
			SparsePost->m_Offsets[SparsePost->m_LX] = out;
			SparsePost->m_VecSize = out;
			}
		// Profile pairs do not get the intra-cluster consistency passes.
		// Use p^(3/4) for decoding, leaving the pair's original EA intact.
		if (SoftenMatches && SparsePost->m_Offsets)
			{
			const uint Entries = SparsePost->m_Offsets[SparsePost->m_LX];
			for (uint k = 0; k < Entries; ++k)
				{
				const float p = SparsePost->GetProb_Offset(k);
				SparsePost->SetProb_Offset(k, sqrtf(p*sqrtf(p)));
				}
			}
		SparsePosts[PairIndex] = SparsePost;
		}
	for (float EA : EAs) SumEA += EA;
	return SumEA/PairCount;
	}

const PProg::SampledPairs &PProg::AugmentMultiDomainPairs(const MultiSequence &MSA1,
  const MultiSequence &MSA2, const SampledPairs &In, SampledPairs &Scratch) const
	{
	if (!m_LargeScale || !m_DomainPolicy.IsActive())
		return In;
	const uint N1 = MSA1.GetSeqCount(), N2 = MSA2.GetSeqCount();
	const uint Target = EffectiveTargetPairs(N1, N2);
	if (Target == UINT_MAX || uint64(N1)*N2 < uint64(Target)*3/2)
		return In;
	auto pickLong = [&](const MultiSequence &MSA, vector<uint> &Out)
		{
		const uint n = MSA.GetSeqCount(), med = m_DomainPolicy.MedLen();
		vector<pair<uint, uint>> cand;
		for (uint r = 0; r < n; ++r)
			{
			const uint L = GetSeqLengthByGSI(GetSeqGSI(*MSA.GetSequence(r)));
			if (ExceedsRatioStrict(L, med, 5, 4))
				cand.push_back({L, r});
			}
		if (cand.empty()) return;
		const size_t keep = min(size_t(8), cand.size());
		std::partial_sort(cand.begin(), cand.begin() + keep, cand.end(),
		  [](const pair<uint, uint> &a, const pair<uint, uint> &b)
			{ return a.first != b.first ? a.first > b.first : a.second < b.second; });
		Out.reserve(keep);
		for (size_t i = 0; i < keep; ++i) Out.push_back(cand[i].second);
		std::sort(Out.begin(), Out.end());
		};
	vector<uint> Long1, Long2;
	pickLong(MSA1, Long1);
	if (Long1.empty()) return In;
	pickLong(MSA2, Long2);
	if (Long2.empty()) return In;

	Scratch = In;
	for (uint r1 : Long1)
		for (uint r2 : Long2)
			{
			bool found = false;
			for (size_t k = 0; k < In.First.size(); ++k)
				if (In.First[k] == r1 && In.Second[k] == r2)
					{ found = true; break; }
			if (!found)
				{
				Scratch.First.push_back(r1);
				Scratch.Second.push_back(r2);
				}
			}
	return Scratch;
	}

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
		SparsePosts[PairIndex] = SparsePost;
		}
	for (float EA : EAs) SumEA += EA;
	return SumEA/PairCount;
	}

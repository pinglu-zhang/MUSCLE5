#pragma once

#include "tree.h"
#include <memory>

class ClusteringHmmScratch;

static const uint DEFAULT_TARGET_PAIR_COUNT = 2000;
static const uint DEFAULT_MAX_COARSE_SEQS = 500;
bool UseSmallProteinModel();

class PProg
	{
	struct SampledPairs { vector<uint> First, Second; };
	void SelectGuidePairs(const vector<uint> &Left, const vector<uint> &Right,
	  const vector<uint> &Counts, vector<SampledPairs> &Pairs) const;
	std::unique_ptr<ClusteringHmmScratch[]> m_WorkerScratch;
	void PrepareWorkerScratch();
	// The second pass owns its projected subalignments. The first pass
	// borrows its inputs from Super4.
	vector<std::unique_ptr<MultiSequence>> m_RefinementGroups;
	static void RefineProteinGroups(MultiSequence &MSA);
	void AlignSparseRows(const MultiSequence &MSA1, const MultiSequence &MSA2,
	  const vector<uint> &Indexes1, const vector<uint> &Indexes2,
	  vector<MySparseMx *> &SparseMxs, string &Path);
	void RunWavefront(const vector<uint> &Indexes1, const vector<uint> &Indexes2, uint Threads);
	void Join(uint j, uint Index1, uint Index2, const SampledPairs *Pairs);
	float AlignMSAsFlat(const string &ProgressStr, const MultiSequence &MSA1,
	  const MultiSequence &MSA2, const SampledPairs &Pairs, string &Path);
public:
	PProg();
	~PProg();
	uint m_InputMSACount = 0;
	uint m_JoinCount = 0;
	uint m_NodeCount = 0;
	uint m_TargetPairCount = DEFAULT_TARGET_PAIR_COUNT;
	bool m_ScaleSpinePairs = false;
	// Sparse protein guide distances, indexed by input MSA.
	vector<vector<pair<float, uint>>> m_GuideNeighbors;
	bool m_LargeScale = false;
	DomainLengthPolicy m_DomainPolicy;
	const SampledPairs &AugmentMultiDomainPairs(const MultiSequence &MSA1, const MultiSequence &MSA2,
	  const SampledPairs &In, SampledPairs &Scratch) const;
	uint EffectiveTargetPairs(uint N1, uint N2) const;
	uint m_MaxCoarseSeqs = DEFAULT_MAX_COARSE_SEQS;

	unordered_map<string, uint> m_MSALabelToIndex;
	vector<string> m_MSALabels;
	vector<const MultiSequence *> m_MSAs;

	vector<uint> m_Pending;
	vector<vector<float> > m_ScoreMx;
	vector<vector<string> > m_PathMx;
	uint m_JoinIndex = 0;

	vector<uint> m_JoinMSAIndexes1;
	vector<uint> m_JoinMSAIndexes2;

//// Members which know about HMM are virtual to
////  allow subclass override in PProg_mega.
//public:
//	virtual void CalcFwdFlat_PProg(uint GSI1, uint L1, 
//	  uint GSI2, uint L2, float *Flat);
//
//	virtual void CalcBwdFlat_PProg(uint GSI1, uint L1, 
//	  uint GSI2, uint L2, float *Flat);

public:
	float GetPostPairsAlignedFlat(const string &aProgressStr,
	  const MultiSequence &MSA1, const MultiSequence &MSA2,
	  const vector<uint> &SeqIndexes1, const vector<uint> &SeqIndexes2, 
	  vector<MySparseMx *> &SparsePosts);
	float AlignMSAsFlat(const string &ProgressStr,
	  const MultiSequence &MSA1, const MultiSequence &MSA2,
	  uint TargetPairCount, string &Path);
	float AlignMSAsFlat3(const string &ProgressStr,
	  const MultiSequence &MSA1, const MultiSequence &MSA2,
	  const vector<MySparseMx *> &SparseMxVec,
	  uint Index1, uint Index2,
	  uint TargetPairCount, string &Path);

	void LoadMSAs(const vector<string> &FileNames, bool &IsNucleo);
	void SetMSAs(const vector<const MultiSequence *> &MSAs,
	  const vector<string> &MSALabels);

	void Run();
	void RunGuideTree(const Tree &GuideTree);
	void Run2(const vector<uint> &Indexes1,
	  const vector<uint> &Indexes2);
	void DeleteIndexesFromPending(uint Index1, uint Index2);
	void FindBestPair(uint &BestIndex1, uint &BestIndex2) const;
	void AlignAllInputPairs();
	void AlignAndJoin(uint Index1, uint Index2);
	void Join_ByPrecomputedPath(uint Index1, uint Index2);
	void AlignNewToPending();
	void LogPending(const string &s) const;
	const MultiSequence &GetMSA(uint Index) const;
	const string &GetMSALabel(uint Index) const;
	void SetMSA(uint Index, const MultiSequence &MSA);
	void SetMSALabel(uint Index, const string &Label);
	const MultiSequence &GetFinalMSA() const;
	void TakeFinalMSA(MultiSequence &Dest);
	void WriteGuideTree(const string &FileName) const;
	};

// Pass ownership flags only for an intermediate child that will be consumed by this join.
void MoveOrAlignMSAsByPath(const MultiSequence &MSA1, const MultiSequence &MSA2,
  const string &Path, MultiSequence &MSA12, vector<bool> *Owners1, vector<bool> *Owners2);

void MakeGuideTreeFromJoinOrder(
  const vector<uint> &Indexes1, const vector<uint> &Indexes2,
  const unordered_map<string, uint> &LabelToIndex, Tree &GuideTree);

void ValidateJoinOrder(const vector<uint> &Indexes1,
  const vector<uint> &Indexes2);

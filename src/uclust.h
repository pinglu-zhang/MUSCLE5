#pragma once

#include "domain_policy.h"
#include "usorter.h"

void ComposePWPaths(const string &PathAB, const string &PathBC, uint LA, uint LC, string &PathAC);

class UClust
	{
	static constexpr uint MAX_REJECTS = 8;
	void ClusterShard(const vector<uint> &Queries, const vector<uint> &BandRank, uint MinBand,
	  uint First, uint Stride, float RoundMinEA, uint ScoreThreads, uint ParentMxcsr);

public:
	MultiSequence *m_InputSeqs = 0;
	float m_MinEA = 0.99f;
	bool m_MillionScale = false;
	DomainLengthPolicy m_DomainPolicy;
	USorter m_US;
	
	vector<uint> m_CentroidSeqIndexes;
	vector<uint> m_SeqIndexToCentroidSeqIndex;
	vector<string> m_SeqIndexToPath;

public:
	void Run(MultiSequence &InputSeqs, float MinEA, const vector<uint> *QueryOrder = nullptr);
	void RunStrided(MultiSequence &InputSeqs, float MinEA, const vector<uint> &Order);
	void ClusterFragments(const vector<uint> &FragIndexes);
	void RefineMemberPaths();
	uint Search(uint SeqIndex, string &Path);
	void AddSeqToIndex(uint SeqIndex);
	float AlignSeqPair(uint SeqIndex1, uint SeqIndex2, string &Path);
	void GetCentroidSeqs(MultiSequence &CentroidSeqs) const;
	void GetGSIs(
	  vector<uint> &CentroidGSIs,
	  vector<uint> &MemberGSIs,
	  vector<uint> &MemberCentroidGSIs,
	  vector<string> &GSIToMemberCentroidPath) const;
	};

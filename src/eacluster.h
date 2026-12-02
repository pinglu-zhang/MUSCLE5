#pragma once

#include "domain_policy.h"
#include "usorter.h"

class ClusteringHmmScratch;

class EACluster
	{
public:
	MultiSequence *m_InputSeqs = 0;
	USorter m_US;
	float m_MinEA = FLT_MAX;
	DomainLengthPolicy m_DomainPolicy;
	bool m_LargeScale = false;

	vector<uint> m_CentroidSeqIndexes;
	vector<vector<uint> > m_CentroidIndexToSeqIndexes;
	vector<uint> m_SeqIndexToCentroidIndex;
	vector<MultiSequence *> m_ClusterMFAs;

public:
	void Clear();
	void Run(MultiSequence &InputSeqs, float MinEA);
	void MakeClusterMFAs();
	uint GetBestCentroid(uint SeqIndex, float MinEA, float &BestEA);
	uint BestRankedCentroid(uint SeqIndex, float MinEA, float &BestEA,
	  const vector<uint> &TopSeqIndexes, const unordered_map<uint,float> *Cached);
	float AlignSeqPair(const string &Label1, const string &Label2, ClusteringHmmScratch *Scratch = nullptr);
	void WriteMFAs(const string &FileNamePattern) const;
	void GetClusterMFAs(vector<MultiSequence *> &MFAs) const;
	void Validate() const;
	};

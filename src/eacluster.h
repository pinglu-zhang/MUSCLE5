#pragma once

#include "usorter.h"

inline bool IsMultiDomPairIncomp(uint L1, uint L2, uint MedLen, bool TightRatio = false)
	{
	const uint MinU = min(L1, L2);
	const uint MaxU = max(L1, L2);
	if (TightRatio)
		{
		const uint MinDelta = max(24u, (MedLen * 3) / 10);
		return MaxU >= MedLen + MinDelta &&
		  uint64(MaxU) * 7 > uint64(MedLen) * 10 &&
		  uint64(MaxU) * 7 > uint64(MinU) * 10 &&
		  MaxU >= MinU + MinDelta;
		}
	return MaxU >= MedLen + 60 &&
	  uint64(MaxU) * 5 > uint64(MedLen) * 9 &&
	  uint64(MaxU) * 5 > uint64(MinU) * 8;
	}

inline float RescaleMultiDomEA(float EA, uint L1, uint L2, uint MedLen, bool TightRatio = false)
	{
	asserta(L1 > 0 && L2 > 0);
	if (!IsMultiDomPairIncomp(L1, L2, MedLen, TightRatio))
		return EA;
	const uint MinU = min(L1, L2);
	const uint MaxU = max(L1, L2);
	float Val = (EA * float(MinU)) / float(MaxU);
	if (Val < 0.0f)
		Val = 0.0f;
	if (Val > 1.0f)
		Val = 1.0f;
	return Val;
	}

class EACluster
	{
public:
	MultiSequence *m_InputSeqs = 0;
	USorter m_US;
	float m_MinEA = FLT_MAX;
	bool m_MultiDomNorm = false;
	bool m_TightMultiDom = false;
	uint m_MedSeqLen = 0;

	vector<uint> m_CentroidSeqIndexes;
	vector<vector<uint> > m_CentroidIndexToSeqIndexes;
	vector<uint> m_SeqIndexToCentroidIndex;
	vector<MultiSequence *> m_ClusterMFAs;

public:
	void Clear();
	void Run(MultiSequence &InputSeqs, float MinEA);
	void MakeClusterMFAs();
	uint GetBestCentroid(uint SeqIndex, float MinEA, float &BestEA);
	float AlignSeqPair(const string &Label1, const string &Input2);
	void WriteMFAs(const string &FileNamePattern) const;
	void GetClusterMFAs(vector<MultiSequence *> &MFAs) const;
	void Validate() const;
	};

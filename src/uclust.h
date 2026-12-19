#pragma once

#include "domain_policy.h"
#include "usorter.h"

static constexpr float DEFAULT_MIN_EA_SUPER5_PASS1 = 0.99f;

void ComposePWPaths(const string &PathAB, const string &PathBC, uint LA, uint LC, string &PathAC);

// Sortable inverse fixed-point overlap score and row index.
using OverlapHit = pair<uint, uint>;
vector<vector<OverlapHit>> GetOverlapNeighbors(const vector<vector<byte>> &Letters,
  uint K, uint Limit, uint MinPer16, uint MaxHits);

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
	void RunOverlaps(MultiSequence &InputSeqs, float MinEA, vector<uint> &Order, vector<uint> &Fragments);
	void ClusterFragments(const vector<uint> &FragIndexes);
	// Match the matrix budget of ClusteringHmmScratch for member tracebacks.
	static bool FitsMemberDP(uint x, uint y)
		{ return x && y && uint64(x)+1 <= (64ULL*1024*1024)/(uint64(y)+1); }
	void RefineMemberPaths();
	// A short domain can have high EA against an unrelated longer root.
	// In a wide core, compare roots across shards until the required
	// improvement would exceed the maximum normalized score of one.
	uint MemberCandidateCount() const { return m_DomainPolicy.HasWideCore() ? MAX_REJECTS : 3u; }
	// Only the shorter side needs a length correction. Form this ratio
	// once so a fixed query length cannot turn an EA tie into a win.
	static float MemberScore(float EA, uint QueryLength, uint RootLength)
		{
		const float Ratio = float(min(QueryLength, RootLength))/max(QueryLength, RootLength);
		return EA * (QueryLength < RootLength ? sqrtf(Ratio) : Ratio);
		}
	static float RequiredMemberScore(float Score) { return Score + 0.05f; }
	bool SearchMemberRoots(float Score) const
		{ return m_DomainPolicy.HasWideCore() ? RequiredMemberScore(Score) < 1.0f : Score < 0.75f; }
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

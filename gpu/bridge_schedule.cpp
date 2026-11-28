// Compile this file in place of consflat.cpp in the CUDA executable. This
// keeps the private CPU bridge plan, row types and budgets in one translation unit.
#include "../src/consflat.cpp"
#include "cuda_pairs.h"

static bool cudaTargetsFit(MPCFlat &M,uint X,uint Lo,uint Hi,uint MaxKeys)
	{
	const uint LX=M.GetSeqLength(X);
	// Dense or unusual inputs can use the existing pair kernel independently.
	size_t Bytes = (size_t(MaxKeys)*Lanes+7)*sizeof(float);
	for (uint Y = Lo; Y < Hi; ++Y)
		{
		const MySparseMx &XY = M.GetSparsePost(M.GetPairIndex(X,Y));
		const uint nnz = XY.m_Offsets ? XY.m_Offsets[LX] : XY.m_VecSize;
		Bytes += size_t(nnz)*(sizeof(SumRow)+sizeof(uint))
		  + size_t((LX+Lanes-1)/Lanes+1+XY.m_LY)*sizeof(uint);
		}
	return Bytes<=WorkerBudget;
	}

// Reproduce the CPU grouping because cross-block pairs have a different
// floating-point addition tree from pairs deferred to PooledPair.
bool BuildCudaBridgeSchedule(MPCFlat &m,unsigned iter,CudaBridgeSchedule &out)
	{
#if __GNUC__ != 9 || __GNUC_MINOR__ != 4 || defined(__clang__) || !defined(__AVX2__) || !defined(__FMA__)
	// GCC can reassociate the eight accumulators under -ffast-math. The
	// device reduction matches the specific tree emitted by GCC 9.4.
	return false;
#else
	const unsigned n=m.GetSeqCount();
	if (n<48 || n>1024 || GetRequestedThreadCount()<2 || omp_in_parallel()) return false;
	BridgePlan plan(m,iter);
	const unsigned blocks=(unsigned(plan.Active.size())+BridgeBlock-1)/BridgeBlock;
	vector<uint64> need(n);
	for (unsigned i=0;i<n;++i) need[i]=uint64(blocks)*(m.GetSeqLength(i)+1)*sizeof(uint);
	uint64 extra=0,bytes=0;
	for (unsigned k=0;k<m.m_Pairs.size();++k)
		{
		const auto &a=m.GetSparsePost(k);const auto ends=m.GetPair(k);
		if (!a.m_LX || !a.m_LY || max(a.m_LX,a.m_LY)>MaxSeqLength) return false;
		const uint64 used=uint64(a.m_VecSize)*sizeof(JoinedRows::Entry);
		if (plan.Weight[ends.second]) need[ends.first]+=used;
		if (plan.Weight[ends.first]) need[ends.second]+=used;
		bytes+=2*used;
		if (a.m_LY>a.m_LX) extra+=uint64(a.m_LY-a.m_LX)*sizeof(uint);
		}
	if (extra>min(uint64(64u<<20),max(uint64(16u<<20),bytes/50))) return false;
	unsigned keys=0,maxKeys=0;
	for (unsigned j=0;j<plan.Active.size();++j)
		{
		if (j%BridgeBlock==0) keys=0;
		keys+=m.GetSeqLength(plan.Active[j]);maxKeys=max(maxKeys,keys);
		}
	out.blocked.assign(n*n,0);
	for (unsigned hi=n;hi>1;)
		{
		unsigned lo=hi-1;uint64 used=need[lo];
		while (lo>1 && hi-lo<TargetBlock && used+need[lo-1]<=RowBudget) used+=need[--lo];
		if (used<=RowBudget)
			for (unsigned x=0;x<lo;++x)
				if (cudaTargetsFit(m,x,lo,hi,maxKeys))
					fill(out.blocked.begin()+x*n+lo,out.blocked.begin()+x*n+hi,1);
		hi=lo;
		}
	out.weight.swap(plan.Weight);out.mate.swap(plan.Mate);out.active.swap(plan.Active);
	return true;
#endif
	}

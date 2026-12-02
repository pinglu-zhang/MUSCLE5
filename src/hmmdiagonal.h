#pragma once
#include <cassert>
#include <memory>
#include <new>

// Independent cells on i+j=d use only diagonals d-1 and d-2 (or d+1 and d+2).
// Keep lanes in increasing column order. The two scalar axes use the original
// recurrences; padding belongs only to scratch, never to the returned posterior.
namespace diagonal_hmm {
using V = __m256;
const unsigned ShortLimit = 256;
const unsigned MediumLimit = 1024;
const unsigned LargeLimit = 16384;
enum { M, IX, IY, JX, JY, States };
template<class Row> struct Diagonal { Row s[States]; };
using Boundary = float[2][States];
inline V load(const float *p) { return _mm256_loadu_ps(p); }
inline void put(float *p, V x) { _mm256_storeu_ps(p,x); }
inline V splat(float x) { return _mm256_set1_ps(x); }
inline V rounded(V x) { asm("" : "+x"(x)); return x; }

inline V logadd(V x, V y)
	{
	V hi = _mm256_max_ps(y,x), lo = _mm256_min_ps(x,y);
	V delta = rounded(hi-lo);
	// LOG_ZERO is -2e20f. A finite live partner is separated from it by
	// more than the cutoff. With two sentinels, adding the d=0 correction
	// rounds back to LOG_ZERO in binary32.
	V skip = _mm256_cmp_ps(delta,splat(LOG_UNDERFLOW_THRESHOLD),_CMP_GE_OQ);
	V d = _mm256_min_ps(delta,splat(LOG_UNDERFLOW_THRESHOLD));
	auto gt = [d](float edge) { return _mm256_castps_si256(_mm256_cmp_ps(d,splat(edge),_CMP_GT_OQ)); };
	// The low two bits of 0, -1, -2, -3 select slots 0, 3, 2, 1.
	__m256i idx = _mm256_add_epi32(gt(1),_mm256_add_epi32(gt(2.5f),gt(4.5f)));
	auto coeff = [idx](float a,float b,float c,float e) {
		return _mm256_permutevar_ps(_mm256_setr_ps(a,e,c,b,a,e,c,b),idx); };
	V p = coeff(-0.009350833524763f,-0.014532321752540f,-0.004605031767994f,-0.000458661602210f);
	p = _mm256_fmadd_ps(p,d,coeff(0.130659527668286f,0.139942324101744f,0.063427417320019f,0.009695946122598f));
	p = _mm256_fmadd_ps(p,d,coeff(0.498799810682272f,0.495635523139337f,0.695956496475118f,0.930734667215156f));
	p = _mm256_fmadd_ps(p,d,coeff(0.693203116424741f,0.692140569840976f,0.514272634594009f,0.168037164329057f));
	return _mm256_blendv_ps(p+lo,hi,skip);
	}

template<class Indices, class Scores> struct Emissions
	{
	Indices x, y;
	Scores ex, ey;
	alignas(32) float compact[32*32];
	const float *table;
	void init(const byte *X,int nx,const byte *Y,int ny)
		{
		byte map[256] = {}, raw[256] = {};
		unsigned count = 1; // Include byte zero, also used for the SIMD tail.
		auto encode = [&](byte a) {
			if (a && !map[a])
				{ raw[count] = a; map[a] = byte(count++); }
			return int(map[a]);
			};
		for (int i=0;i<nx;++i)
			{ byte a=X[nx-1-i]; x[i]=encode(a)*32; ex[i]=PairHMM::m_InsScore[a]; }
		for (int j=0;j<ny;++j)
			{ byte a=Y[j]; y[j]=encode(a); ey[j]=PairHMM::m_InsScore[a]; }
		if (count <= 32)
			{
			for (unsigned r = 0; r < count; ++r)
				for (unsigned c = 0; c < count; ++c)
					compact[r*32+c] = PairHMM::m_MatchScore[raw[r]][raw[c]];
			table = compact;
			}
		else
			{
			for (int i = 0; i < nx; ++i) x[i] = int(X[nx-1-i])*256;
			for (int j = 0; j < ny; ++j) y[j] = Y[j];
			table = &PairHMM::m_MatchScore[0][0];
			}
		std::fill_n(x+nx,16,0);    std::fill_n(y+ny,16,0);
		std::fill_n(ex+nx,16,0.f); std::fill_n(ey+ny,16,0.f);
		}
	V match(int i,int j) const
		{
		const int *a = x+i, *b = y+j;
		return _mm256_setr_ps(table[a[0]+b[0]],table[a[1]+b[1]],table[a[2]+b[2]],table[a[3]+b[3]],
		  table[a[4]+b[4]],table[a[5]+b[5]],table[a[6]+b[6]],table[a[7]+b[7]]);
		}
	};

template<unsigned Capacity> struct Workspace
	{
	Emissions<int[Capacity+16], float[Capacity+16]> emissions;
	Diagonal<float[Capacity+16]> ring[3] = {};

	Workspace(const byte *x, int nx, const byte *y, int ny)
		{ emissions.init(x,nx,y,ny); }
	};

// Each worker keeps its largest allocation. Only the columns of this pair,
// including the inactive SIMD lanes, have to be initialized on reuse.
struct DynamicWorkspace
	{
	std::unique_ptr<int[]> indices;
	std::unique_ptr<float[]> scores;
	std::unique_ptr<Boundary[]> boundary;
	std::unique_ptr<float[]> fwdTape;
	size_t tapeCapacity = 0;
	unsigned pitch = 0, boundarySize = 0;
	Emissions<int *,float *> emissions;
	Diagonal<float *> ring[3];

	bool reserveTape(size_t count)
		{
		if (count <= tapeCapacity) return true;
		count = max(count, tapeCapacity + tapeCapacity/2);
		std::unique_ptr<float[]> tape(new (std::nothrow) float[count]);
		if (!tape) return false;
		fwdTape.swap(tape);
		tapeCapacity = count;
		return true;
		}

	void resetRing(unsigned ny)
		{
		float *rows = emissions.ey + pitch;
		const unsigned rowPitch = (ny+16+7) & ~7u;
		memset(rows,0,3*States*rowPitch*sizeof(float));
		for (auto &d : ring)
			for (auto &s : d.s)
				{ s = rows; rows += rowPitch; }
		}

	bool prepare(const byte *x,unsigned nx,const byte *y,unsigned ny,bool band)
		{
		const unsigned cap = (max(nx,ny)+63u) & ~63u;
		if (cap+16 > pitch)
			{
			const size_t p = cap+16;
			std::unique_ptr<int[]> ids(new (std::nothrow) int[2*p+7]);
			std::unique_ptr<float[]> values(new (std::nothrow) float[(2+3*States)*p+7]);
			if (!ids || !values) return false;
			indices.swap(ids);
			scores.swap(values);
			pitch = unsigned(p);
			}
		if (band && 2*cap+2 > boundarySize)
			{
			std::unique_ptr<Boundary[]> edges(new (std::nothrow) Boundary[2*cap+2]);
			if (!edges) return false;
			boundary.swap(edges);
			boundarySize = 2*cap+2;
			}
		int *ids = reinterpret_cast<int *>((uintptr_t(indices.get())+31) & ~uintptr_t(31));
		float *values = reinterpret_cast<float *>((uintptr_t(scores.get())+31) & ~uintptr_t(31));
		emissions.x = ids;     emissions.y = ids+pitch;
		emissions.ex = values; emissions.ey = values+pitch;
		emissions.init(x,nx,y,ny);
		resetRing(ny);
		return true;
		}
	};

template<class Row>
inline void zeroCell(Diagonal<Row> &a,int j)
	{ for (int k=0;k<States;++k) a.s[k][j]=LOG_ZERO; }

__attribute__((optimize("no-tree-vectorize","no-associative-math")))
static void decode(float *out, const float *matches, int d,int ny,int lo,int hi,float total)
	{
	for (int j=lo;j<=hi;++j)
		{
		float &v=out[(d-j-1)*ny+j-1];
		const float score=(v+matches[j])-total;
		v=score<MIN_SPARSE_SCORE ? 0 : (score>=LOG_ONE ? 1 : expf(score));
		}
	}

__attribute__((optimize("no-tree-vectorize","no-associative-math")))
static void decodeSparse(const float *fwd, const float *bwd, int d, int lo, int len,
  float total, alnrow::SparsePostBuf &sparse)
	{
	auto append = [&](int k, float score)
		{
		const int j = lo+k;
		const float prob = score >= LOG_ONE ? 1.0f : expf(score);
		sparse.revTriples.push_back({uint32_t(d-j-1), uint32_t(j-1), prob});
		};
	int k = 0;
	for (; len-k >= 8; k += 8)
		{
		const V sum = rounded(_mm256_add_ps(load(fwd+k), load(bwd+k)));
		const V sc = _mm256_sub_ps(sum, splat(total));
		unsigned keep = unsigned(_mm256_movemask_ps(_mm256_cmp_ps(sc,splat(MIN_SPARSE_SCORE),_CMP_GE_OQ)));
		if (keep)
			{
			alignas(32) float scores[8];
			_mm256_store_ps(scores, sc);
			do
				{
				const int bit = __builtin_ctz(keep);
				append(k+bit, scores[bit]);
				keep &= keep-1;
				}
			while (keep);
			}
		}
	for (; k < len; ++k)
		{
		volatile float sum = fwd[k]+bwd[k];
		const float score = sum-total;
		if (score >= MIN_SPARSE_SCORE) append(k, score);
		}
	}

template<int Radius, class Work>
static bool calculate(const byte *X,int nx,const byte *Y,int ny,float *out,
  Work &work, Boundary *boundary = nullptr, alnrow::RowSpan *spans = nullptr,
  alnrow::SparsePostBuf *sparse = nullptr, float *tape = nullptr)
	{
#include "hmmscores.h"
	const auto &e = work.emissions;
	auto *old = &work.ring[0], *prev = &work.ring[1], *cur = &work.ring[2];
	// Save the five forward scores on each artificial edge. A supported
	// escape through any match or insertion state retries the full matrix.
	auto center = [nx,ny](int d) { return (d*ny+(nx+ny)/2)/(nx+ny); };
	if (Radius)
		{
		if (sparse) sparse->revTriples.clear();
		else if (spans) std::fill_n(spans,nx,alnrow::RowSpan{uint32_t(ny),0});
		else std::fill_n(out,size_t(nx)*ny,0.0f);
		}
	zeroCell(*old,0);
	zeroCell(*prev,0);
	zeroCell(*prev,1);
	prev->s[IX][0]=tSI+InsScore[X[0]]; prev->s[JX][0]=tSJ+InsScore[X[0]];
	prev->s[IY][1]=tSI+InsScore[Y[0]]; prev->s[JY][1]=tSJ+InsScore[Y[0]];
	for (int d=2;d<=nx+ny;++d)
		{
		const int mid = Radius ? center(d) : 0;
		const int lo=Radius ? max(max(1,d-nx),mid-Radius) : max(1,d-nx);
		const int hi=Radius ? min(min(ny,d-1),mid+Radius) : min(ny,d-1);
		for (int j=lo;j<=hi;j+=8)
			{
			const int x=nx-(d-j), y=j-1;
			V sum=logadd(load(old->s[IY]+j-1)+splat(tIM),load(old->s[JY]+j-1)+splat(tJM));
			sum=logadd(load(old->s[JX]+j-1)+splat(tJM),sum);
			sum=logadd(load(old->s[IX]+j-1)+splat(tIM),sum);
			sum=logadd(load(old->s[M]+j-1)+splat(tMM),sum);
			put(cur->s[M]+j,sum+e.match(x,y));
			V above=load(prev->s[M]+j), left=load(prev->s[M]+j-1);
			V ex=load(e.ex+x), ey=load(e.ey+y);
			put(cur->s[IX]+j,logadd(load(prev->s[IX]+j)+splat(tII),above+splat(tMI))+ex);
			put(cur->s[JX]+j,logadd(load(prev->s[JX]+j)+splat(tJJ),above+splat(tMJ))+ex);
			put(cur->s[IY]+j,logadd(load(prev->s[IY]+j-1)+splat(tII),left+splat(tMI))+ey);
			put(cur->s[JY]+j,logadd(load(prev->s[JY]+j-1)+splat(tJJ),left+splat(tMJ))+ey);
			}
		if (d==2) cur->s[M][1]=tSM+MatchScore[X[0]][Y[0]];
		if (Radius && sparse)
			{
			const int len = hi-lo+1;
			std::memcpy(tape, cur->s[M]+lo, size_t(len)*sizeof(float));
			tape += len;
			}
		else
			for (int j=lo;j<=hi;++j) out[(d-j-1)*ny+j-1]=cur->s[M][j];
		if (d<=nx && (!Radius || mid<=Radius))
			{
			zeroCell(*cur,0);
			volatile float a=tII+InsScore[X[d-1]], b=tJJ+InsScore[X[d-1]];
			cur->s[IX][0]=a+prev->s[IX][0]; cur->s[JX][0]=b+prev->s[JX][0];
			}
		if (d<=ny && (!Radius || d<=mid+Radius))
			{
			zeroCell(*cur,d);
			volatile float a=tII+InsScore[Y[d-1]], b=tJJ+InsScore[Y[d-1]];
			cur->s[IY][d]=a+prev->s[IY][d-1]; cur->s[JY][d]=b+prev->s[JY][d-1];
			}
		if (Radius)
			{
			if (lo==mid-Radius)
				{
				zeroCell(*cur,lo-1);
				for (int k=0; k<States; ++k) boundary[d][0][k]=cur->s[k][lo];
				}
			if (hi==mid+Radius)
				{
				zeroCell(*cur,hi+1);
				for (int k=0; k<States; ++k) boundary[d][1][k]=cur->s[k][hi];
				}
			}
		std::swap(old,prev); std::swap(prev,cur);
		}
	float fend[States], bend[States];
	GetBwdEnd(bend);
	for (int k=0;k<States;++k) fend[k]=prev->s[k][ny];
	float total=CalcTotalProbFlat(fend,bend,0,0);
	for (int d=nx+ny;d>=2;--d)
		{
		const int mid = Radius ? center(d) : 0;
		const int lo=Radius ? max(max(1,d-nx),mid-Radius) : max(1,d-nx);
		const int hi=Radius ? min(min(ny,d-1),mid+Radius) : min(ny,d-1);
		const int innerLo=max(lo,d-nx+1), innerHi=min(hi,ny-1);
		for (int j=innerLo;j<=innerHi;j+=8)
			{
			const int x=nx-(d-j)-1,y=j;
			V next=rounded(load(old->s[M]+j+1)+e.match(x,y));
			V ex=load(e.ex+x), ey=load(e.ey+y);
			V ix=rounded(load(prev->s[IX]+j)+ex), jx=rounded(load(prev->s[JX]+j)+ex);
			V iy=rounded(load(prev->s[IY]+j+1)+ey), jy=rounded(load(prev->s[JY]+j+1)+ey);
			V sum=logadd(iy+splat(tMI),jy+splat(tMJ));
			sum=logadd(jx+splat(tMJ),sum);
			sum=logadd(ix+splat(tMI),sum);
			put(cur->s[M]+j,logadd(next+splat(tMM),sum));
			put(cur->s[IX]+j,logadd(ix+splat(tII),next+splat(tIM)));
			put(cur->s[IY]+j,logadd(iy+splat(tII),next+splat(tIM)));
			put(cur->s[JX]+j,logadd(jx+splat(tJJ),next+splat(tJM)));
			put(cur->s[JY]+j,logadd(jy+splat(tJJ),next+splat(tJM)));
			}
		if (d==nx+ny)
			for (int k=0;k<States;++k) cur->s[k][ny]=bend[k];
		else
			{
			int j=d-nx;
			if (j>=lo && j<=hi)
				{
				float iy=prev->s[IY][j+1]+InsScore[Y[j]], jy=prev->s[JY][j+1]+InsScore[Y[j]];
				zeroCell(*cur,j); cur->s[M][j]=LOG_ADD(tMI+iy,tMJ+jy);
				cur->s[IY][j]=tII+iy; cur->s[JY][j]=tJJ+jy;
				}
			int i=d-ny;
			if (i>=1 && hi==ny)
				{
				float ix=prev->s[IX][ny]+InsScore[X[i]], jx=prev->s[JX][ny]+InsScore[X[i]];
				zeroCell(*cur,ny); cur->s[M][ny]=LOG_ADD(tMI+ix,tMJ+jx);
				cur->s[IX][ny]=tII+ix; cur->s[JX][ny]=tJJ+jx;
				}
			}
		if (Radius)
			{
			auto supported = [&](int side,int col)
				{
				for (int k=0; k<States; ++k)
					if (boundary[d][side][k]+cur->s[k][col] >= total-18.0f)
						return true;
				return false;
				};
			if (lo==mid-Radius)
				{
				if (supported(0,lo)) return false;
				zeroCell(*cur,lo-1);
				}
			if (hi==mid+Radius)
				{
				if (supported(1,hi)) return false;
				zeroCell(*cur,hi+1);
				}
			}
		if (Radius && sparse)
			{
			const int len = hi-lo+1;
			tape -= len;
			decodeSparse(tape, cur->s[M]+lo, d, lo, len, total, *sparse);
			}
		else
			decode(out,cur->s[M],d,ny,lo,hi,total);
		if (Radius && spans)
			for (int j=lo;j<=hi;++j)
				{
				auto &span=spans[d-j-1];
				// For a fixed row the backward sweep visits descending,
				// consecutive columns. The first one is the exclusive end.
				assert(span.hi == 0 || span.lo == uint32_t(j));
				if (span.hi == 0) span.hi = uint32_t(j);
				span.lo = uint32_t(j-1);
				}
		std::swap(old,prev); std::swap(prev,cur);
		}
	return true;
	}

inline bool useBand(int nx,int ny)
	{
	const int shorter=min(nx,ny), longer=max(nx,ny);
	return shorter>=160 && 5*shorter>=3*longer;
	}

enum class Output { Unavailable, Dense, Banded };
enum class BandResult { Accepted, Escaped, Unavailable };

static DynamicWorkspace &dynamicWorkspace()
	{
	return ThreadWorkspace<DynamicWorkspace>();
	}

static Output calculateDense(const byte *x,unsigned nx,const byte *y,unsigned ny,float *out)
	{
	if (nx <= ShortLimit && ny <= ShortLimit)
		{
		Workspace<ShortLimit> work(x,nx,y,ny);
		calculate<0>(x,nx,y,ny,out,work);
		return Output::Dense;
		}
	auto &work = dynamicWorkspace();
	if (!work.prepare(x,nx,y,ny,false)) return Output::Unavailable;
	calculate<0>(x,nx,y,ny,out,work);
	return Output::Dense;
	}

inline bool eligible(unsigned nx, unsigned ny)
	{
	return (nx && ny && nx <= ShortLimit && ny <= ShortLimit) ||
	  (nx >= 32 && ny >= 32 && nx <= LargeLimit && ny <= LargeLimit);
	}

template<int Radius>
static BandResult tryBand(const byte *x,unsigned nx,const byte *y,unsigned ny,float *out,
  DynamicWorkspace &work, alnrow::RowSpan *spans, alnrow::SparsePostBuf *sparse)
	{
	if (sparse && !work.reserveTape((size_t(nx)+ny+1)*(2*Radius+1)))
		return BandResult::Unavailable;
	return calculate<Radius>(x,nx,y,ny,out,work,work.boundary.get(),spans,sparse,work.fwdTape.get())
	  ? BandResult::Accepted : BandResult::Escaped;
	}

// Both output layouts use the same artificial edges and radius retries.
static BandResult tryBands(const byte *x,unsigned nx,const byte *y,unsigned ny,float *out,
  alnrow::RowSpan *spans, alnrow::SparsePostBuf *sparse)
	{
	auto &work = dynamicWorkspace();
	if (!work.prepare(x,nx,y,ny,true)) return BandResult::Unavailable;
	const unsigned longest = max(nx,ny);
	if (longest <= MediumLimit)
		return tryBand<48>(x,nx,y,ny,out,work,spans,sparse);
	if (longest <= 2560)
		{
		const auto result = tryBand<96>(x,nx,y,ny,out,work,spans,sparse);
		if (result != BandResult::Escaped) return result;
		work.resetRing(ny);
		}
	const auto result = tryBand<256>(x,nx,y,ny,out,work,spans,sparse);
	if (result != BandResult::Escaped || longest <= 2560 || min(nx,ny) <= MediumLimit)
		return result;
	work.resetRing(ny);
	return tryBand<512>(x,nx,y,ny,out,work,spans,sparse);
	}

// The caller has checked eligible() and useBand(). Only an accepted attempt
// publishes CSR rows. A later attempt starts a fresh backward sweep.
static BandResult tryDiagonalBandedSparse(const byte *x,unsigned nx,const byte *y,unsigned ny,
  alnrow::SparsePostBuf &sparse)
	{
	try
		{
		const auto result = tryBands(x,nx,y,ny,nullptr,nullptr,&sparse);
		if (result == BandResult::Accepted)
			{
			sparse.BuildRows(nx);
			sparse.RowScratch.reserve(2*size_t(ny)+1);
			}
		return result;
		}
	catch (const std::bad_alloc &) { return BandResult::Unavailable; }
	}

// The caller has checked eligible().
static Output tryDiagonal(const byte *x,unsigned nx,const byte *y,unsigned ny,float *out,
  bool guarded, alnrow::RowSpan *spans = nullptr)
	{
	if (guarded && useBand(nx,ny))
		{
		const auto result = tryBands(x,nx,y,ny,out,spans,nullptr);
		if (result == BandResult::Accepted) return Output::Banded;
		if (result == BandResult::Unavailable) return Output::Unavailable;
		}
	return calculateDense(x,nx,y,ny,out);
	}
} // namespace diagonal_hmm

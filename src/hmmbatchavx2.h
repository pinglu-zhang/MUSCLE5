#pragma once
#include "hmmrolling.h"

inline bool BatchHmmEnabled(bool largeScale)
	{
#if MUSCLE_HMM_SIMD && defined(__AVX2__)
	return largeScale && !Mega::m_Loaded;
#else
	(void) largeScale;
	return false;
#endif
	}

#if MUSCLE_HMM_SIMD && defined(__AVX2__)
#include <memory>

struct BatchHmmPair
	{
	const byte *X;
	uint LX;
	const byte *Y;
	uint LY;
	};

namespace batch_hmm {
using hmm_simd::V;
using hmm_simd::splat;
using hmm_simd::logadd;
using hmm_simd::rounded;

// GCC's C++14 new[] need not honour the extended alignment of a YMM register.
template<class T> struct Buffer
	{
	struct Free { void operator()(T *p) const { _mm_free(p); } };
	std::unique_ptr<T, Free> data;
	size_t capacity = 0;
	bool reserve(size_t n)
		{
		if (n <= capacity) return true;
		n = max(n, capacity + capacity/2);
		T *p = static_cast<T *>(_mm_malloc(n*sizeof(T), 32));
		if (!p) return false;
		::new (p) T[n]; // Trivial row elements, with no value initialization.
		data.reset(p);
		capacity = n;
		return true;
		}
	};

// Nearest power of two, with ln(2) split for accurate range reduction.
// On each half of [-ln(2)/2, ln(2)/2], interpolate expm1(r)/r
// at five Chebyshev nodes, then reconstruct 1 + r*P4(r).
inline V expf8(V x)
	{
	const V k = _mm256_round_ps(x*splat(1.4426950408889634f),
	  _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
	V r = _mm256_fnmadd_ps(k, splat(0.693145751953125f), x);
	r = _mm256_fnmadd_ps(k, splat(1.4286068203094172e-6f), r);
	auto coeff = [r](float positive, float negative)
		{ return _mm256_blendv_ps(splat(positive), splat(negative), r); };
	V p = coeff(0.009639452321f, 0.007221378053f);
	p = _mm256_fmadd_ps(p, r, coeff(0.04126037704f, 0.04133805947f));
	p = _mm256_fmadd_ps(p, r, coeff(0.1667175303f, 0.1666264629f));
	p = _mm256_fmadd_ps(p, r, coeff(0.4999977852f, 0.4999982675f));
	p = _mm256_fmadd_ps(p, r, splat(1));
	p = _mm256_fmadd_ps(p, r, splat(1));
	const __m256i biased = _mm256_add_epi32(_mm256_cvttps_epi32(k), _mm256_set1_epi32(127));
	return p*_mm256_castsi256_ps(_mm256_slli_epi32(biased, 23));
	}

struct Cell { V m, ix, iy, jx, jy; };
struct Symbol { alignas(32) int id[8]; V ins; };
struct MatchVector { V value; };

struct Transitions
	{
	const V sm = splat(PairHMM::m_StartScore[HMMSTATE_M]);
	const V si = splat(PairHMM::m_StartScore[HMMSTATE_IX]);
	const V sj = splat(PairHMM::m_StartScore[HMMSTATE_JX]);
	const V mm = splat(PairHMM::m_TransScore[HMMSTATE_M][HMMSTATE_M]);
	const V mi = splat(PairHMM::m_TransScore[HMMSTATE_M][HMMSTATE_IX]);
	const V mj = splat(PairHMM::m_TransScore[HMMSTATE_M][HMMSTATE_JX]);
	const V ii = splat(PairHMM::m_TransScore[HMMSTATE_IX][HMMSTATE_IX]);
	const V im = splat(PairHMM::m_TransScore[HMMSTATE_IX][HMMSTATE_M]);
	const V jj = splat(PairHMM::m_TransScore[HMMSTATE_JX][HMMSTATE_JX]);
	const V jm = splat(PairHMM::m_TransScore[HMMSTATE_JX][HMMSTATE_M]);
	};
} // namespace batch_hmm

class BatchHmmScratch
	{
	using V = batch_hmm::V;
	using Cell = batch_hmm::Cell;
	using Symbol = batch_hmm::Symbol;
	using Transitions = batch_hmm::Transitions;
	batch_hmm::Buffer<batch_hmm::MatchVector> tape, aln;
	batch_hmm::Buffer<Cell> rows;
	batch_hmm::Buffer<Symbol> symbols;
	alignas(32) float compact[32*32];
	const float *table = nullptr;
	Symbol *x = nullptr, *y = nullptr;
	uint nx, ny, width;
	__m256i xl, yl;

	V match(uint i, uint j) const
		{
		const __m256i a = _mm256_load_si256(reinterpret_cast<const __m256i *>(x[i].id));
		const __m256i b = _mm256_load_si256(reinterpret_cast<const __m256i *>(y[j].id));
		return _mm256_i32gather_ps(table, _mm256_add_epi32(a,b), 4);
		}

	void encode(const BatchHmmPair *pairs, uint n)
		{
		byte map[256] = {}, raw[256] = {};
		uint count = 1; // Padding uses the valid table entry for byte zero.
		auto id = [&](byte a)
			{
			if (a && !map[a]) { raw[count] = a; map[a] = byte(count++); }
			return int(map[a]);
			};
		x = symbols.data.get();
		y = x + nx+2;
		std::fill_n(x, nx+ny+4, Symbol{});
		alignas(32) int lx[8] = {}, ly[8] = {};
		for (uint p = 0; p < n; ++p)
			{
			const auto &pair = pairs[p];
			lx[p] = pair.LX; ly[p] = pair.LY;
			for (uint i = 1; i <= pair.LX; ++i)
				{
				const byte a = pair.X[i-1];
				x[i].id[p] = id(a)*32;
				x[i].ins[p] = PairHMM::m_InsScore[a];
				}
			for (uint j = 1; j <= pair.LY; ++j)
				{
				const byte a = pair.Y[j-1];
				y[j].id[p] = id(a);
				y[j].ins[p] = PairHMM::m_InsScore[a];
				}
			}
		xl = _mm256_load_si256(reinterpret_cast<const __m256i *>(lx));
		yl = _mm256_load_si256(reinterpret_cast<const __m256i *>(ly));
		if (count <= 32)
			{
			for (uint i = 0; i < count; ++i)
				for (uint j = 0; j < count; ++j)
					compact[i*32+j] = PairHMM::m_MatchScore[raw[i]][raw[j]];
			table = compact;
			}
		else
			{
			table = &PairHMM::m_MatchScore[0][0];
			for (uint p = 0; p < n; ++p)
				{
				const auto &pair = pairs[p];
				for (uint i = 1; i <= pair.LX; ++i)
					x[i].id[p] = int(pair.X[i-1])*256;
				for (uint j = 1; j <= pair.LY; ++j)
					y[j].id[p] = pair.Y[j-1];
				}
			}
		}

	V forward(const BatchHmmPair *pairs, uint n, const Transitions &t, const Cell &empty)
		{
		using namespace batch_hmm;
		Cell *prev = rows.data.get(), *cur = prev + width;
		std::fill_n(prev, width, empty);
		for (uint j = 1; j <= ny; ++j)
			{
			const V ey = y[j].ins;
			prev[j].iy = j == 1 ? t.si + ey : rounded(t.ii + ey) + prev[j-1].iy;
			prev[j].jy = j == 1 ? t.sj + ey : rounded(t.jj + ey) + prev[j-1].jy;
			}
		alignas(32) float totals[8] = {};
		float end[HMMSTATE_COUNT];
		GetBwdEnd(end);
		for (uint i = 1; i <= nx; ++i)
			{
			const V ex = x[i].ins;
			cur[0] = empty;
			cur[0].ix = i == 1 ? t.si + ex : rounded(t.ii + ex) + prev[0].ix;
			cur[0].jx = i == 1 ? t.sj + ex : rounded(t.jj + ex) + prev[0].jx;
			Cell left = cur[0];
			auto *fwd = tape.data.get() + size_t(i)*width;
			for (uint j = 1; j <= ny; ++j)
				{
				const Cell &d = prev[j-1], &up = prev[j];
				Cell c;
				V sum = logadd(d.iy+t.im, d.jy+t.jm);
				sum = logadd(d.jx+t.jm, sum);
				sum = logadd(d.ix+t.im, sum);
				sum = logadd(d.m+t.mm, sum);
				c.m = (i == 1 && j == 1 ? t.sm : sum) + match(i,j);
				fwd[j].value = c.m;
				c.ix = logadd(up.ix+t.ii, up.m+t.mi) + ex;
				c.jx = logadd(up.jx+t.jj, up.m+t.mj) + ex;
				c.iy = logadd(left.iy+t.ii, left.m+t.mi) + y[j].ins;
				c.jy = logadd(left.jy+t.jj, left.m+t.mj) + y[j].ins;
				cur[j] = left = c;
				}
			// Read each terminal column once, while its row is still live.
			if (_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(xl, _mm256_set1_epi32(i)))))
				for (uint p = 0; p < n; ++p)
					if (i == pairs[p].LX)
						{
						const Cell &c = cur[pairs[p].LY];
						float f[] = {c.m[p], c.ix[p], c.iy[p], c.jx[p], c.jy[p]};
						totals[p] = CalcTotalProbFlat(f, end, 0, 0);
						}
			std::swap(prev, cur);
			}
		return _mm256_load_ps(totals);
		}

	template<bool WantSpan>
	void backward(const Transitions &t, const Cell &empty, V total, uint n, float *ea, AlnSpanStats *spans)
		{
		using namespace batch_hmm;
		Cell *below = rows.data.get(), *cur = below + width;
		std::fill_n(below, width, empty);
		cur[ny+1] = empty;
		// Reversing both axes preserves the monotone match chains. best[j]
		// holds the optimum below this cell until the current row replaces it.
		auto *best = aln.data.get();
		std::fill_n(best, width, MatchVector{});
		__m256i xLo = _mm256_set1_epi32(-1), yLo = xLo;
		__m256i xHi = _mm256_setzero_si256(), yHi = xHi;
		for (uint i = nx; i != 0; --i)
			{
			const __m256i row = _mm256_set1_epi32(i), xi = _mm256_set1_epi32(i-1);
			const __m256i endX = _mm256_cmpeq_epi32(row, xl);
			const bool endsHere = _mm256_movemask_ps(_mm256_castsi256_ps(endX)) != 0;
			const __m256i activeX = _mm256_cmpgt_epi32(xl, xi);
			const auto *fwd = tape.data.get() + size_t(i)*width;
			const V ex = x[i+1].ins;
			// Only the two horizontal insertion states cross a column boundary.
			V rightI = empty.iy, rightJ = empty.jy;
			V oldDown = _mm256_setzero_ps(), bestRight = oldDown;
			for (uint j = ny; j != 0; --j)
				{
				const V next = rounded(below[j+1].m + match(i+1,j+1));
				const V ey = y[j+1].ins;
				const V ix = rounded(below[j].ix + ex), jx = rounded(below[j].jx + ex);
				const V iy = rounded(rightI + ey), jy = rounded(rightJ + ey);
				Cell &c = cur[j];
				V sum = logadd(iy+t.mi, jy+t.mj);
				sum = logadd(jx+t.mj, sum);
				sum = logadd(ix+t.mi, sum);
				c.m = logadd(next+t.mm, sum);
				c.ix = logadd(ix+t.ii, next+t.im);
				rightI = logadd(iy+t.ii, next+t.im);
				c.jx = logadd(jx+t.jj, next+t.jm);
				rightJ = logadd(jy+t.jj, next+t.jm);
				// All successors outside a lane's rectangle are LOG_ZERO. Thus on
				// its bottom edge only IY/JY survive, and on its right only IX/JX.
				if (endsHere)
					{
					const V end = _mm256_castsi256_ps(_mm256_and_si256(endX,
					  _mm256_cmpeq_epi32(_mm256_set1_epi32(j), yl)));
					c.m = _mm256_blendv_ps(c.m, t.sm, end);
					c.ix = _mm256_blendv_ps(c.ix, t.si, end);
					rightI = _mm256_blendv_ps(rightI, t.si, end);
					c.jx = _mm256_blendv_ps(c.jx, t.sj, end);
					rightJ = _mm256_blendv_ps(rightJ, t.sj, end);
					}
				const __m256i yj = _mm256_set1_epi32(j-1);
				const V active = _mm256_castsi256_ps(_mm256_and_si256(activeX, _mm256_cmpgt_epi32(yl,yj)));
				const V score = rounded(fwd[j].value + c.m) - total;
				const V keep = _mm256_and_ps(active, _mm256_cmp_ps(score, splat(MIN_SPARSE_SCORE), _CMP_GE_OQ));
				V post = _mm256_setzero_ps();
				if (_mm256_movemask_ps(keep))
					{
					const V bounded = _mm256_min_ps(_mm256_setzero_ps(), _mm256_and_ps(score,keep));
					post = _mm256_and_ps(keep, expf8(bounded));
					if (WantSpan)
						{
						const __m256i hit = _mm256_castps_si256(_mm256_cmp_ps(post, splat(0.25f), _CMP_GE_OQ));
						xLo = _mm256_blendv_epi8(xLo, xi, hit); // Rows descend.
						yLo = _mm256_blendv_epi8(yLo, _mm256_min_epu32(yLo, yj), hit);
						xHi = _mm256_max_epu32(xHi, _mm256_and_si256(hit, xi));
						yHi = _mm256_max_epu32(yHi, _mm256_and_si256(hit, yj));
						}
					}
				// Padded suffixes have zero post and only zero successors. These
				// three values therefore stay zero until this lane's first live cell.
				const V down = best[j].value;
				bestRight = _mm256_max_ps(oldDown + post, _mm256_max_ps(down, bestRight));
				best[j].value = bestRight;
				oldDown = down;
				}
			std::swap(below, cur);
			}
		const V lengths = _mm256_cvtepi32_ps(_mm256_max_epi32(_mm256_set1_epi32(1), _mm256_min_epi32(xl,yl)));
		const V scores = _mm256_div_ps(best[1].value, lengths);
		alignas(32) uint loX[8], hiX[8], loY[8], hiY[8];
		if (WantSpan)
			{
			_mm256_store_si256(reinterpret_cast<__m256i *>(loX), xLo);
			_mm256_store_si256(reinterpret_cast<__m256i *>(hiX), xHi);
			_mm256_store_si256(reinterpret_cast<__m256i *>(loY), yLo);
			_mm256_store_si256(reinterpret_cast<__m256i *>(hiY), yHi);
			}
		for (uint p = 0; p < n; ++p)
			{
			ea[p] = scores[p];
			if (WantSpan) spans[p] = {loX[p],hiX[p],loY[p],hiY[p],loX[p] != UINT_MAX};
			}
		}

public:
	BatchHmmScratch() = default;
	BatchHmmScratch(const BatchHmmScratch &) = delete;
	BatchHmmScratch &operator=(const BatchHmmScratch &) = delete;
	static constexpr uint MaxLength = 1024;
	bool Score(const BatchHmmPair *pairs, uint n, float *ea, AlnSpanStats *spans = nullptr)
		{
		if (!n || n > 8) return false;
		nx = ny = 0;
		for (uint p = 0; p < n; ++p)
			{
			const auto &pair = pairs[p];
			if (!pair.LX || !pair.LY || max(pair.LX,pair.LY) > MaxLength) return false;
			nx = max(nx, pair.LX); ny = max(ny, pair.LY);
			}
		width = ny+2;
		if (!tape.reserve(size_t(nx+1)*width) || !rows.reserve(2*width) ||
		  !symbols.reserve(nx+ny+4) || !aln.reserve(width)) return false;
		encode(pairs,n);
		const Transitions t;
		const V z = batch_hmm::splat(LOG_ZERO);
		const Cell empty = {z,z,z,z,z};
		const V total = forward(pairs,n,t,empty);
		if (spans) backward<true>(t,empty,total,n,ea,spans);
		else backward<false>(t,empty,total,n,ea,nullptr);
		return true;
		}

	void Trim()
		{
		const size_t bytes = (tape.capacity+aln.capacity)*sizeof(V) +
		  rows.capacity*sizeof(Cell) + symbols.capacity*sizeof(Symbol) + sizeof(compact);
		if (bytes > 64u*1024*1024) { tape = {}; aln = {}; rows = {}; symbols = {}; }
		}
	};

// Tasks may be reordered for SIMD occupancy. The consumer always receives
// the original slot, including for the unbatched long-sequence tail.
struct BatchHmmTask
	{
	const Sequence *X, *Y;
	size_t slot;
	};

template<bool WantSpan, class Save>
void ScoreBatchHmmTasks(BatchHmmTask *tasks, size_t count, uint threads, Save save)
	{
	if (!count) return;
	auto lengths = [](const BatchHmmTask &t)
		{
		const uint x = t.X->GetLength(), y = t.Y->GetLength();
		return make_pair(max(x,y), min(x,y));
		};
	std::sort(tasks, tasks+count, [&](const BatchHmmTask &a, const BatchHmmTask &b)
		{
		const auto la = lengths(a), lb = lengths(b);
		return la != lb ? la < lb : a.slot < b.slot;
		});
	size_t eligible = 0;
	while (eligible < count && lengths(tasks[eligible]).first <= BatchHmmScratch::MaxLength)
		++eligible;
	const size_t packets = (eligible+7)/8, jobs = packets+(count-eligible);
	auto score = [&](size_t job)
		{
		const size_t first = job < packets ? job*8 : eligible+(job-packets);
		const uint n = job < packets ? uint(min(size_t(8), eligible-first)) : 1;
		BatchHmmPair pairs[8];
		AlnSpanStats spans[8];
		float ea[8];
		for (uint p = 0; p < n; ++p)
			{
			const auto &t = tasks[first+p];
			pairs[p] = {t.X->GetBytePtr(), t.X->GetLength(), t.Y->GetBytePtr(), t.Y->GetLength()};
			}
		bool scored = false;
		if (job < packets)
			{
			auto &batch = ThreadWorkspace<BatchHmmScratch>();
			scored = batch.Score(pairs,n,ea,WantSpan ? spans : nullptr);
			batch.Trim();
			}
		for (uint p = 0; p < n; ++p)
			{
			const auto &t = tasks[first+p];
			const auto &pair = pairs[p];
			if (!scored)
				ea[p] = CalcClusteringEA(*t.X,*t.Y,ClusteringGuardedHmmPolicy(pair.LX,pair.LY),
				  nullptr,WantSpan ? &spans[p] : nullptr);
			save(t.slot, ea[p], pair.LX, pair.LY, spans[p]);
			}
		};
	const uint team = uint(min(size_t(threads), jobs));
	if (team == 1)
		{
		for (size_t job = 0; job < jobs; ++job) score(job);
		return;
		}
	const uint mxcsr = CaptureMxcsr();
#pragma omp parallel num_threads(team)
		{
		SyncMxcsr(mxcsr);
#pragma omp for schedule(dynamic,1)
		for (int64_t job = 0; job < int64_t(jobs); ++job) score(size_t(job));
		}
	}
#endif

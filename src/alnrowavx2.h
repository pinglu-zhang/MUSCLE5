#pragma once

#ifdef __AVX2__
#include <immintrin.h>
#endif
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include "best3.h"

namespace alnrow
{
struct RowSpan { std::uint32_t lo, hi; }; // Zero-based, half-open posterior columns.

struct SparsePostBuf
	{
	struct Triple { std::uint32_t row, col; float prob; };
	std::vector<Triple> revTriples;
	std::vector<std::uint32_t> Offsets, Cols;
	std::vector<float> Probs, RowScratch;
	struct TraceSlice { unsigned lo, hi; size_t offset; };
	std::vector<TraceSlice> TraceSlices;

	void BuildRows(unsigned NX)
		{
		Offsets.assign(size_t(NX)+1, 0);
		for (const Triple &t : revTriples) ++Offsets[t.row+1];
		// Offsets[i+1] is first the write cursor for row i. Scattering
		// advances it to the exclusive end, giving the final CSR offsets.
		std::uint32_t start = 0;
		for (unsigned i = 0; i < NX; ++i)
			{
			const std::uint32_t count = Offsets[i+1];
			Offsets[i+1] = start;
			start += count;
			}
		Cols.resize(start);
		Probs.resize(start);
		// At fixed row, increasing anti-diagonal means increasing column.
		for (auto it = revTriples.rbegin(); it != revTriples.rend(); ++it)
			{
			const std::uint32_t k = Offsets[it->row+1]++;
			Cols[k] = it->col;
			Probs[k] = it->prob;
			}
		}
	};

// The finite posterior/profile scores are accumulated in exactly one diagonal
// addition per cell. All remaining horizontal dependencies are prefix maxima.
template<bool Trace, bool Zero>
inline void StepSegment(const float *Post, unsigned NY, float *Row, char *TB,
  float Old, float Best)
	{
	unsigned j = 0;
#ifdef __AVX2__
	const __m256i Shift = _mm256_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6);
	__m256 PrevUp = _mm256_set1_ps(Old);
	__m256 Left = _mm256_set1_ps(Best);
	for (; NY - j >= 8; j += 8)
		{
		const __m256 Up = _mm256_loadu_ps(Row + j + 1);
		const __m256 Previous = _mm256_blend_ps(_mm256_permutevar8x32_ps(Up, Shift), PrevUp, 1);
		PrevUp = _mm256_permutevar8x32_ps(Up, _mm256_set1_epi32(7));
		const __m256 Diag = Zero ? Previous : _mm256_add_ps(Previous, _mm256_loadu_ps(Post + j));
		__m256 V = _mm256_max_ps(Diag, Up);
		V = _mm256_max_ps(V, _mm256_permute_ps(V, _MM_SHUFFLE(2,1,0,0)));
		V = _mm256_max_ps(V, _mm256_permute_ps(V, _MM_SHUFFLE(1,0,0,0)));
		const __m256 Half = _mm256_permutevar8x32_ps(V, _mm256_set1_epi32(3));
		V = _mm256_blend_ps(V, _mm256_max_ps(V, Half), 0xf0);
		V = _mm256_max_ps(V, Left);
		Left = _mm256_permutevar8x32_ps(V, _mm256_set1_epi32(7));
		_mm256_storeu_ps(Row + j + 1, V);
		if (Trace)
			{
			// Best3 resolves equal scores in diagonal, up, left order.
			__m256i Dir = _mm256_blendv_epi8(_mm256_set1_epi32('Y'), _mm256_set1_epi32('X'),
			  _mm256_castps_si256(_mm256_cmp_ps(Up, V, _CMP_EQ_OQ)));
			Dir = _mm256_blendv_epi8(Dir, _mm256_set1_epi32('B'),
			  _mm256_castps_si256(_mm256_cmp_ps(Diag, V, _CMP_EQ_OQ)));
			const __m128i Shorts = _mm_packs_epi32(_mm256_castsi256_si128(Dir), _mm256_extracti128_si256(Dir, 1));
			_mm_storel_epi64((__m128i *)(TB + j + 1), _mm_packus_epi16(Shorts, Shorts));
			}
		}
	Old = _mm_cvtss_f32(_mm256_castps256_ps128(PrevUp));
	Best = _mm_cvtss_f32(_mm256_castps256_ps128(Left));
#endif
	for (; j < NY; ++j)
		{
		const float Up = Row[j+1];
		const float Diag = Zero ? Old : Old + Post[j];
		if (Trace)
			Best3(Diag, Up, Best, 'B', 'X', 'Y', &Best, TB + j + 1);
		else
			Best3(Diag, Up, Best, &Best);
		Row[j+1] = Best;
		Old = Up;
		}
	}

template<bool Trace>
inline void StepRow(const float *Post, unsigned NY, float *Row, char *TB, float Initial = 0.0f)
	{
	if (Trace) TB[0] = 'X';
	StepSegment<Trace,false>(Post, NY, Row, TB, Initial, Initial);
	}

template<bool Trace>
inline void StepZeroRow(unsigned NY, float *Row, char *TB, float Initial = 0.0f)
	{
	StepSegment<Trace,true>(nullptr, NY, Row, TB, Initial, Row[0]);
	}

template<bool Trace>
inline float Score(const float *Post, unsigned NX, unsigned NY, float *Row, char *TB)
	{
	const size_t Width = size_t(NY) + 1;
	std::fill(Row, Row + Width, 0.0f);
	if (Trace) std::memset(TB, 'Y', Width);
	for (unsigned i = 0; i < NX; ++i, Post += NY)
		{
		if (Trace) TB += Width;
		StepRow<Trace>(Post,NY,Row,TB);
		}
	return Row[NY];
	}

inline float ScoreBanded(const float *Post, unsigned NX, unsigned NY,
  const RowSpan *Spans, float *Row)
	{
	std::fill_n(Row, size_t(NY)+1, 0.0f);
	for (unsigned i = 0; i < NX; ++i, Post += NY)
		{
		const RowSpan span = Spans[i];
		if (span.lo >= span.hi) continue;
		// The old row is nondecreasing. Zero columns before lo leave it intact.
		StepRow<false>(Post+span.lo, span.hi-span.lo, Row+span.lo, nullptr, Row[span.lo]);
		// After hi only the new left maximum can improve the old row.
		const float best = Row[span.hi];
		for (unsigned j = span.hi; j < NY && Row[j+1] < best; ++j)
			Row[j+1] = best;
		}
	return Row[NY];
	}

inline float ScoreWithTraceBanded(const float *Post, unsigned NX, unsigned NY,
  const RowSpan *Spans, float *Row, char *TB)
	{
	const size_t Width = size_t(NY)+1;
	std::fill_n(Row, Width, 0.0f);
	std::memset(TB, 'Y', Width);
	for (unsigned i = 0; i < NX; ++i, Post += NY)
		{
		TB += Width;
		TB[0] = 'X';
		const RowSpan span = Spans[i];
		if (span.lo >= span.hi)
			{
			StepZeroRow<true>(NY, Row, TB);
			continue;
			}
		// Each segment inherits the old upper-left score and the new left score.
		// Save both upper-left values before the preceding segment updates them.
		const float oldLo = Row[span.lo], oldHi = Row[span.hi];
		StepZeroRow<true>(span.lo, Row, TB);
		StepSegment<true,false>(Post+span.lo, span.hi-span.lo, Row+span.lo,
		  TB+span.lo, oldLo, Row[span.lo]);
		StepZeroRow<true>(NY-span.hi, Row+span.hi, TB+span.hi, oldHi);
		}
	return Row[NY];
	}

inline float ScoreSparse(unsigned NX, unsigned NY, SparsePostBuf &Buf)
	{
	const size_t Width = size_t(NY)+1;
	Buf.RowScratch.resize(Width+NY);
	float *Tree = Buf.RowScratch.data(), *DiagCand = Tree+Width;
	std::fill_n(Tree, Width, 0.0f);
	// Row[0] is always zero. A hit in column c raises point c+1.
	auto prefixMax = [Tree](size_t u) {
		float best = 0;
		for (; u; u &= u-1) best = std::max(best,Tree[u]);
		return best;
		};
	for (unsigned i = 0; i < NX; ++i)
		{
		const auto begin = Buf.Offsets[i], end = Buf.Offsets[i+1];
		// Query the entire old row before publishing any hit on this row.
		for (auto k = begin; k < end; ++k)
			DiagCand[k-begin] = prefixMax(Buf.Cols[k]) + Buf.Probs[k];
		for (auto k = begin; k < end; ++k)
			{
			const float cand = DiagCand[k-begin];
			// Each ancestor contains this bucket and dominates its maximum.
			for (size_t u = size_t(Buf.Cols[k])+1; u < Width && Tree[u] < cand; u += u & -u)
				Tree[u] = cand;
			}
		}
	return prefixMax(NY);
	}

// TB[1..hi-lo] corresponds to the cells with posterior columns [lo,hi).
inline void StepSparseTrace(const SparsePostBuf &Buf, unsigned i, unsigned lo, unsigned hi,
  float *Row, float *PostRow, char *TB)
	{
	const auto begin = Buf.Offsets[i], end = Buf.Offsets[i+1];
	if (begin == end)
		{
		StepZeroRow<true>(hi-lo, Row+lo, TB, Row[lo]);
		return;
		}
	const unsigned first = Buf.Cols[begin], last = Buf.Cols[end-1]+1;
	for (auto k = begin; k < end; ++k) PostRow[Buf.Cols[k]] = Buf.Probs[k];
	const float oldFirst = Row[first], oldLast = Row[last];
	StepZeroRow<true>(first-lo, Row+lo, TB, Row[lo]);
	StepSegment<true,false>(PostRow+first, last-first, Row+first, TB+(first-lo), oldFirst, Row[first]);
	StepZeroRow<true>(hi-last, Row+last, TB+(last-lo), oldLast);
	for (auto k = begin; k < end; ++k) PostRow[Buf.Cols[k]] = 0.0f;
	}

inline float ScoreWithTraceSparse(unsigned NX, unsigned NY, SparsePostBuf &Buf, char *TB)
	{
	const size_t Width = size_t(NY)+1;
	// Trace uses the candidate workspace as a zero-filled posterior row.
	Buf.RowScratch.assign(Width+NY, 0.0f);
	float *Row = Buf.RowScratch.data(), *PostRow = Row+Width;
	std::memset(TB, 'Y', Width);
	for (unsigned i = 0; i < NX; ++i)
		{
		TB += Width;
		TB[0] = 'X';
		StepSparseTrace(Buf,i,0,NY,Row,PostRow,TB);
		}
	return Row[NY];
	}

inline bool TryScoreWithTraceSparseBanded(unsigned NX, unsigned NY, SparsePostBuf &Buf,
  std::vector<char> &CompactTB, std::string &Path)
	{
	if (!NX || !NY) return false;
	auto center = [=](unsigned i) { return unsigned((uint64_t(i)*NY+NX/2)/NX); };
	unsigned radius = 128;
	for (unsigned i = 0; i < NX; ++i)
		{
		const auto begin = Buf.Offsets[i], end = Buf.Offsets[i+1];
		if (begin == end) continue;
		// CSR columns are sorted. The endpoints bound every hit in this row.
		const unsigned mid = center(i), first = Buf.Cols[begin], last = Buf.Cols[end-1];
		const unsigned dist = std::max(mid-std::min(mid,first), std::max(mid,last)-mid);
		if (dist > 264) return false;
		if (dist > 104) radius = 288;
		}
	Buf.TraceSlices.resize(NX);
	size_t cells = 0;
	for (unsigned i = 0; i < NX; ++i)
		{
		const unsigned mid = center(i);
		const unsigned lo = mid - std::min(mid,radius);
		const unsigned hi = i+1 == NX ? NY : mid + std::min(NY-mid,radius+1);
		Buf.TraceSlices[i] = {lo,hi,cells};
		cells += hi-lo;
		}
	// One leading byte keeps the first segment's 1-based TB pointer in bounds.
	CompactTB.resize(cells+1);
	const size_t width = size_t(NY)+1;
	Buf.RowScratch.assign(width+NY,0.0f);
	float *Row = Buf.RowScratch.data(), *PostRow = Row+width;
	unsigned validHi = 0;
	for (unsigned i = 0; i < NX; ++i)
		{
		const auto &slice = Buf.TraceSlices[i];
		// Both edges advance monotonically. The unmaterialized right tail
		// is constant and zero columns before lo leave the old row intact.
		std::fill(Row+validHi+1,Row+slice.hi+1,Row[validHi]);
		validHi = slice.hi;
		StepSparseTrace(Buf,i,slice.lo,slice.hi,Row,PostRow,CompactTB.data()+slice.offset);
		}
	Path.clear();
	unsigned i = NX, j = NY;
	while (i && j)
		{
		const auto &slice = Buf.TraceSlices[i-1];
		const unsigned c = j-1;
		if (c < slice.lo || c >= slice.hi || (slice.lo && c == slice.lo) ||
		  (slice.hi < NY && j == slice.hi))
			{ Path.clear(); return false; }
		const char dir = CompactTB[slice.offset+1+(c-slice.lo)];
		Path.push_back(dir);
		if (dir != 'Y') --i;
		if (dir != 'X') --j;
		}
	Path.append(i,'X');
	Path.append(j,'Y');
	std::reverse(Path.begin(),Path.end());
	return true;
	}

inline void ZeroOutsideSpans(float *Post, unsigned NX, unsigned NY, const RowSpan *Spans)
	{
	for (unsigned i = 0; i < NX; ++i, Post += NY)
		{
		const RowSpan span = Spans[i];
		if (span.lo >= span.hi)
			std::fill_n(Post, NY, 0.0f);
		else
			{
			std::fill(Post, Post+span.lo, 0.0f);
			std::fill(Post+span.hi, Post+NY, 0.0f);
			}
		}
	}
}

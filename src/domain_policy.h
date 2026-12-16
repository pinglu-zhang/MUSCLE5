#pragma once

#include "myutils.h"
#include "multisequence.h"
#include <algorithm>
#include <cstdint>
#include <vector>

// lhs/rhs compared with num/den, including equality only in AtLeastRatio.
// Each product of two 32-bit operands fits in 64 bits.
constexpr bool ExceedsRatioStrict(std::uint32_t lhs, std::uint32_t rhs,
  std::uint32_t num, std::uint32_t den)
	{
	return std::uint64_t(lhs) * den > std::uint64_t(rhs) * num;
	}

constexpr bool AtLeastRatio(std::uint32_t lhs, std::uint32_t rhs,
  std::uint32_t num, std::uint32_t den)
	{
	return std::uint64_t(lhs) * den >= std::uint64_t(rhs) * num;
	}

enum class DomainRegime : std::uint8_t
	{
	SingleDomain = 0,
	WideMultiDomain = 1,
	TightCoreMultiDomain = 2
	};

// Inclusive, zero-based bounds of posterior matches with probability >= 0.25.
struct AlnSpanStats
	{
	std::uint32_t xLo = UINT32_MAX, xHi = 0, yLo = UINT32_MAX, yHi = 0;
	bool hasMatch = false;

	void Include(std::uint32_t x, std::uint32_t y)
		{
		xLo = std::min(xLo, x); xHi = std::max(xHi, x);
		yLo = std::min(yLo, y); yHi = std::max(yHi, y);
		hasMatch = true;
		}

	void FromPost(const float *post, uint lx, uint ly);
	uint SpanX() const { return xHi - xLo + 1; }
	uint SpanY() const { return yHi - yLo + 1; }
	uint LongerSpan(uint lx, uint ly) const { return lx >= ly ? SpanX() : SpanY(); }

	uint ShorterSpan(uint lx, uint ly) const { return lx >= ly ? SpanY() : SpanX(); }

	uint OpposingOverhang(uint lx, uint ly) const
		{
		const uint lX = xLo, rX = lx - 1 - xHi;
		const uint lY = yLo, rY = ly - 1 - yHi;
		const uint shiftXY = std::min(lX > lY ? lX - lY : 0u, rY > rX ? rY - rX : 0u);
		const uint shiftYX = std::min(lY > lX ? lY - lX : 0u, rX > rY ? rX - rY : 0u);
		return std::max(shiftXY, shiftYX);
		}

	bool HasExtraDomain(uint lx, uint ly) const
		{
		const uint lX = xLo, rX = lx - 1 - xHi;
		const uint lY = yLo, rY = ly - 1 - yHi;
		const uint overX = std::max(lX > lY ? lX - lY : 0u, rX > rY ? rY - rX : 0u);
		const uint overY = std::max(lY > lX ? lY - lX : 0u, rY > rX ? rY - rX : 0u);
		const uint ext = lx >= ly ? overX : overY;
		return ext >= std::max(55u, std::min(lx, ly)*2/5);
		}
	};

struct DomainLengthPolicy
	{
	DomainRegime m_Regime = DomainRegime::SingleDomain;
	std::uint32_t m_MedLen = 0;
	bool m_LargeScale = false;
	std::uint32_t m_CoreP10 = 0, m_CoreP90 = 0;

	// Filter the full EA candidate list only if at least 16 of the top 21 fail.
	static constexpr unsigned kIncompProbeCount = 21;
	static constexpr unsigned kIncompFilterMinHits = 16;

	bool IsActive() const { return m_Regime != DomainRegime::SingleDomain && m_MedLen > 0; }
	bool IsTight() const { return m_Regime == DomainRegime::TightCoreMultiDomain; }
	bool HasWideCore() const { return ExceedsRatioStrict(m_CoreP90, m_CoreP10, 2, 1); }
	std::uint32_t MedLen() const { return m_MedLen; }

	DomainLengthPolicy WithMedian(std::uint32_t medLen) const
		{
		if (!m_LargeScale && (!IsActive() || medLen == 0))
			return {};
		return {m_Regime, medLen, m_LargeScale, m_CoreP10, m_CoreP90};
		}

	DomainLengthPolicy Disabled() const
		{
		return {DomainRegime::SingleDomain, m_MedLen, m_LargeScale, m_CoreP10, m_CoreP90};
		}

	static std::uint32_t MedianLength(const MultiSequence &seqs)
		{
		auto lengths = GetLengths(seqs);
		if (lengths.empty())
			return 0;
		auto mid = lengths.begin() + lengths.size() / 2;
		std::nth_element(lengths.begin(), mid, lengths.end());
		return *mid;
		}

	static DomainLengthPolicy Analyze(const MultiSequence &inputSeqs, bool superfamMode)
		{
		constexpr unsigned kMinCore = 32, kMinTightCore = 256, kMinTail = 2;
		auto lengths = GetLengths(inputSeqs);
		const unsigned n = inputSeqs.GetSeqCount();
		if (n == 0)
			return {};
		std::sort(lengths.begin(), lengths.end());
		const auto med = lengths[n / 2];
		if (med == 0)
			return {};

		const auto percentile = [&](unsigned p) { return lengths[(n * p) / 100]; };
		const auto p95 = percentile(95);
		const auto delta185 = std::max(25u, med / 2);
		const auto delta143 = TightTailDelta(med);
		unsigned shortCount = 0, doubleCount = 0, count185 = 0, rightTail = 0;
		for (auto len : lengths)
			{
			if (len <= med)
				++shortCount;
			if (AtLeastRatio(len, med, 2, 1) && len >= std::uint64_t(med) + kWideGap)
				++doubleCount;
			if (!superfamMode)
				continue;
			if (AtLeastRatio(len, med, 37, 20) && len >= std::uint64_t(med) + delta185)
				++count185;
			if (ExceedsRatioStrict(len, med, 10, 7) && AtLeastRatio(len, p95, 5, 4) &&
			  len >= std::uint64_t(med) + delta143)
				++rightTail;
			}

		// A wide tail starts at 2x the median, or 37/20 = 1.85x in a superfamily.
		bool active = shortCount >= kMinCore && (doubleCount >= kMinTail || count185 >= kMinTail);
		if (superfamMode)
			{
			// Tight core: P10 >= 0.5x and P90 <= 6/5 = 1.20x the median.
			// Its discrete tail exceeds 10/7 (~1.4286x) and reaches 5/4 = 1.25x P95.
			const bool tightCore = AtLeastRatio(percentile(10), med, 1, 2) &&
			  !ExceedsRatioStrict(percentile(90), med, 6, 5);
			const bool razorCore = !ExceedsRatioStrict(percentile(99), med, 23, 20); // 1.15x
			if (tightCore && shortCount >= kMinTightCore && rightTail >= kMinTail &&
			  (AtLeastRatio(rightTail, n, 1, 500) || razorCore))
				active = true;
			if (active && tightCore)
				return {DomainRegime::TightCoreMultiDomain, med};
			}
		return {active ? DomainRegime::WideMultiDomain : DomainRegime::SingleDomain, med};
		}

	static unsigned FragmentFloor(const MultiSequence &uniqueSeqs)
		{
		auto lengths = GetLengths(uniqueSeqs);
		if (lengths.empty()) return 0;
		std::sort(lengths.begin(), lengths.end());
		const auto med = lengths[lengths.size()/2];
		const auto p75 = lengths[std::uint64_t(lengths.size())*75/100];
		return std::min(140u, std::min(unsigned(std::uint64_t(p75)*65/100),
		  std::max(30u, unsigned(std::uint64_t(med)*60/100))));
		}

	static DomainLengthPolicy AnalyzeLargeScale(const MultiSequence &coreSeqs)
		{
		auto lengths = GetLengths(coreSeqs);
		if (lengths.empty()) return {DomainRegime::SingleDomain, 0, true};
		std::sort(lengths.begin(), lengths.end());
		const unsigned n = coreSeqs.GetSeqCount();
		auto percentile = [&](unsigned p) { return lengths[std::uint64_t(n)*p/100]; };
		const unsigned p10 = percentile(10), med = percentile(50), p90 = percentile(90);
		const unsigned p95 = percentile(95), p99 = percentile(99);
		const unsigned delta = std::max(25u, unsigned(std::uint64_t(med)*3/10));
		Log("Large-scale core (%u seqs) P10/50/90/95/99 = %u/%u/%u/%u/%u\n",
		  n, p10, med, p90, p95, p99);
		// Require >=64 core sequences up to the median, plus either a bulk right tail
		// (>= max(4, n/2000) exceeding 10/7x) or >=2 discrete multi-domain sequences
		// jumping >=1.25x above P99 or reaching >=1.85x the core median.
		if (!med || n < 64 || lengths[63] > med)
			return {DomainRegime::SingleDomain, med, true, p10, p90};
		const unsigned tBulk = lengths[n - std::max(4u, n/2000)];
		const unsigned t2 = lengths[n - 2];
		const bool bulkTail = ExceedsRatioStrict(tBulk, med, 10, 7) &&
		  tBulk >= std::uint64_t(med) + delta;
		const bool discreteTail = ExceedsRatioStrict(t2, med, 10, 7) &&
		  t2 >= std::uint64_t(med) + delta &&
		  (!ExceedsRatioStrict(p99, med, 23, 20) || AtLeastRatio(t2, p99, 5, 4) ||
		   AtLeastRatio(t2, med, 37, 20));
		if (!bulkTail && !discreteTail)
			return {DomainRegime::SingleDomain, med, true, p10, p90};
		const bool tight = AtLeastRatio(p10, med, 1, 2) && !ExceedsRatioStrict(p90, med, 6, 5);
		return {tight ? DomainRegime::TightCoreMultiDomain : DomainRegime::WideMultiDomain, med, true, p10, p90};
		}

	// Irreversible greedy star-cluster absorption allows linker slack (+20/+25 aa).
	bool RejectCentroidAbsorption(std::uint32_t queryLen, std::uint32_t centroidLen) const
		{
		if (!IsActive())
			return false;
		if (m_LargeScale)
			return ExceedsRatioStrict(centroidLen, m_MedLen, 27, 20) &&
			  ExceedsRatioStrict(centroidLen, queryLen, 5, 4) && centroidLen >= std::uint64_t(queryLen) + 25;
		if (!IsTight())
			return IsWideTail(queryLen, centroidLen);
		if (!ExceedsRatioStrict(centroidLen, m_MedLen, 27, 20)) // 1.35x
			return false;
		if (AtLeastRatio(queryLen, m_MedLen, 3, 4))
			return centroidLen >= std::uint64_t(queryLen) + 20 && ExceedsRatioStrict(centroidLen, queryLen, 5, 4);
		return centroidLen >= std::uint64_t(m_MedLen) + 25 && ExceedsRatioStrict(centroidLen, m_MedLen, 5, 4);
		}

	// Pairwise posterior expected accuracy uses a symmetric, soft length penalty.
	bool IsCrossDomainPair(std::uint32_t len1, std::uint32_t len2) const
		{
		const auto lo = std::min(len1, len2), hi = std::max(len1, len2);
		if (m_LargeScale)
			{
			if (IsActive() && ExceedsRatioStrict(hi, m_MedLen, 9, 5) &&
			  ExceedsRatioStrict(hi, lo, 5, 4) && hi >= std::uint64_t(lo) + 28)
				return true;
			if (!ExceedsRatioStrict(hi, lo, 10, 7)) return false;
			if (!AtLeastRatio(lo, m_MedLen, 13, 20) && hi >= std::uint64_t(lo) + 25)
				return true;
			const auto delta = std::max(28u, unsigned(std::uint64_t(lo)*3/10));
			return IsActive() && ExceedsRatioStrict(hi, m_MedLen, 27, 20) && hi >= std::uint64_t(lo) + delta;
			}
		if (!IsActive())
			return false;
		if (!IsTight())
			return IsWideTail(lo, hi);
		const auto delta = TightTailDelta(m_MedLen);
		return hi >= std::uint64_t(m_MedLen) + delta && ExceedsRatioStrict(hi, m_MedLen, 10, 7) &&
		  ExceedsRatioStrict(hi, lo, 10, 7) && hi >= std::uint64_t(lo) + delta;
		}

	bool FailsPairEAFilter(std::uint32_t len1, std::uint32_t len2, float minEA) const
		{
		return IsCrossDomainPair(len1, len2) &&
		  float(std::min(len1, len2)) <= minEA * float(std::max(len1, len2));
		}

	float RescalePairEA(float ea, std::uint32_t len1, std::uint32_t len2) const
		{
		if (!IsActive() && !m_LargeScale)
			return ea;
		asserta(len1 > 0 && len2 > 0);
		if (!IsCrossDomainPair(len1, len2))
			return ea;
		float val = (ea * float(std::min(len1, len2))) / float(std::max(len1, len2));
		if (val < 0.0f)
			val = 0.0f;
		if (val > 1.0f)
			val = 1.0f;
		return val;
		}

	bool HasExtraDomain(std::uint32_t lx, std::uint32_t ly, const AlnSpanStats &span) const
		{
		return IsActive() && span.hasMatch &&
		  ExceedsRatioStrict(std::max(lx, ly), m_MedLen, 27, 20) &&
		  span.HasExtraDomain(lx, ly);
		}

	float RescalePairEAWithSpan(float ea, std::uint32_t lx, std::uint32_t ly, const AlnSpanStats *span) const
		{
		ea = RescalePairEA(ea, lx, ly);
		if (!m_LargeScale || ea <= 0 || !span || !span->hasMatch) return ea;
		const auto hi = std::max(lx, ly);
		const auto opposing = span->OpposingOverhang(lx, ly);
		if (opposing >= 35)
			{
			const auto overlap = std::min(span->SpanX(), span->SpanY());
			ea *= float(overlap) / float(hi);
			if (opposing >= 45)
				ea *= float(overlap) / float(std::uint64_t(lx) + ly - overlap);
			}
		if (!IsCrossDomainPair(lx, ly) && HasExtraDomain(lx, ly, *span))
			ea *= float(span->LongerSpan(lx, ly)) / float(hi);
		return std::min(1.0f, ea);
		}

	// Micro-shards enter an all-pairs MPCFlat sub-MSA directly, bypassing the
	// progressive profile merge. Their lengths must agree to within 20%.
	static bool AllowSubfamilyCoalesce(std::uint32_t len1, std::uint32_t len2)
		{
		return len1 > 0 && len2 > 0 &&
		  !ExceedsRatioStrict(std::max(len1, len2), std::min(len1, len2), 6, 5);
		}

private:
	static constexpr unsigned kWideGap = 60;

	static std::vector<std::uint32_t> GetLengths(const MultiSequence &seqs)
		{
		std::vector<std::uint32_t> lengths(seqs.GetSeqCount());
		for (unsigned i = 0; i < lengths.size(); ++i)
			lengths[i] = seqs.GetSeqLength(i);
		return lengths;
		}

	static std::uint32_t TightTailDelta(std::uint32_t med)
		{
		return std::max(24u, std::uint32_t(std::uint64_t(med) * 3 / 10));
		}

	bool IsWideTail(std::uint32_t shorter, std::uint32_t longer) const
		{
		// The longer sequence must exceed both 9/5 = 1.80x the median and
		// 8/5 = 1.60x the other sequence.
		return longer >= std::uint64_t(m_MedLen) + kWideGap &&
		  ExceedsRatioStrict(longer, m_MedLen, 9, 5) && ExceedsRatioStrict(longer, shorter, 8, 5);
		}
	};

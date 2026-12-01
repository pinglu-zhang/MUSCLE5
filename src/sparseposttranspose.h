#pragma once

// A transposed sparse matrix needs one offset per target residue and a
// final sentinel. Its row count is fixed while the buffer is in use.
inline void ReserveSparseRows(MySparseMx &Mx, uint Rows)
	{
	if (Rows <= Mx.m_MaxLX)
		return;
	uint *Offsets = myalloc(uint, size_t(Rows)+1);
	myfree(Mx.m_Offsets);
	Mx.m_Offsets = Offsets;
	Mx.m_MaxLX = Rows;
	}

// The caller reserves the row and value arrays before parallel transposition.
inline void TransposeSparsePost(const MySparseMx &From, MySparseMx &To)
	{
	const uint NX = From.GetLX(), NY = From.GetLY();
	const uint Count = From.m_Offsets[NX];
	uint *Offsets = To.m_Offsets;
	std::fill(Offsets, Offsets + NY, 0u);
	for (uint k = 0; k < Count; ++k)
		++Offsets[From.GetCol_Offset(k)];
	uint End = 0;
	for (uint j = 0; j < NY; ++j)
		{
		End += Offsets[j];
		Offsets[j] = End;
		}
	Offsets[NY] = Count;
	// Insert backwards from each row's end. After the last insertion each
	// cursor is the row start and the entries are in increasing X order.
	for (uint i = NX; i-- > 0;)
		for (uint k = From.m_Offsets[i+1]; k > From.m_Offsets[i]; --k)
			{
			const uint At = --Offsets[From.GetCol_Offset(k-1)];
			To.SetCol_Offset(At, i);
			To.SetProb_Offset(At, From.GetProb_Offset(k-1));
			}
	To.m_LX = NY;
	To.m_LY = NX;
	To.m_VecSize = Count;
	To.m_X = From.m_Y;
	To.m_Y = From.m_X;
	}

#if defined(__GNUC__) && !defined(__clang__) && defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>

namespace cons_exact {
constexpr uint Lanes = 8;

inline float *AlignedRows(vector<float> &Storage, uint Longest)
	{
	Storage.resize((size_t(Longest)+1)*Lanes+7);
	return reinterpret_cast<float *>((uintptr_t(Storage.data())+31) & ~uintptr_t(31));
	}

// Each lane belongs to one X residue. A missing (x,z) entry contributes +0.
inline void Scatter(const MySparseMx &A, uint Base, uint End, float *ByZ, uint &Low, uint &High)
	{
	Low = A.m_LY;
	High = 0;
	for (uint x = Base; x < End; ++x)
		{
		const uint First = A.m_Offsets[x], Last = A.m_Offsets[x+1];
		if (First == Last) continue;
		Low = min(Low,A.GetCol_Offset(First));
		High = max(High,A.GetCol_Offset(Last-1)+1);
		for (uint k = First; k < Last; ++k)
			ByZ[size_t(A.GetCol_Offset(k))*Lanes+(x-Base)] = A.GetProb_Offset(k);
		}
	}

inline void Accumulate(float *Sums, uint Column, const MySparseMx &B, const float *ByZ)
	{
	__m256 Sum = _mm256_loadu_ps(Sums);
	for (uint k = B.m_Offsets[Column]; k < B.m_Offsets[Column+1]; ++k)
		{
		const __m256 Left = _mm256_load_ps(ByZ+size_t(B.GetCol_Offset(k))*Lanes);
		const __m256 Right = _mm256_set1_ps(B.GetProb_Offset(k));
		Sum += Left*Right;
		asm("" : "+x"(Sum));
		}
	_mm256_storeu_ps(Sums,Sum);
	}

inline void Clear(const MySparseMx &A, uint Base, uint End, float *ByZ, uint Low, uint High)
	{
	if (High-Low <= 2u*size_t(A.m_Offsets[End]-A.m_Offsets[Base]))
		std::fill(ByZ+size_t(Low)*Lanes,ByZ+size_t(High)*Lanes,0.0f);
	else
		for (uint x = Base; x < End; ++x)
			for (uint k = A.m_Offsets[x]; k < A.m_Offsets[x+1]; ++k)
				ByZ[size_t(A.GetCol_Offset(k))*Lanes+(x-Base)] = 0.0f;
	}
} // namespace cons_exact
#endif

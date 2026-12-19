#include "muscle.h"

uint64 GetFBSize(uint LX, uint LY)
	{
	uint64 Size64 = (uint64(LX) + 1)*(uint64(LY) + 1)*HMMSTATE_COUNT;
	return Size64;
	}

static size_t MatrixElements(uint64 Rows, uint64 Columns, size_t ElementSize)
	{
	if (Rows && Columns > SIZE_MAX/ElementSize/Rows)
		Die("Flat alignment matrix exceeds addressable memory");
	return size_t(Rows*Columns);
	}

uint64 GetPostSize(uint LX, uint LY)
	{
	return MatrixElements(LX,LY,sizeof(float));
	}

uint64 GetDPRowsSize(uint LX, uint LY)
	{
	return MatrixElements(2,uint64(LY)+1,sizeof(float));
	}

uint64 GetTBSize(uint LX, uint LY)
	{
	return MatrixElements(uint64(LX)+1,uint64(LY)+1,sizeof(char));
	}

float *AllocFB(uint LX, uint LY)
	{
	if (double(LX)*double(LY)*5 + 100 > double(INT_MAX))
		Die("Sequences length %u, %u overflow HMM buffers", LX, LY);

	const size_t Cells = MatrixElements(uint64(LX) + 1, uint64(LY) + 1,
	  sizeof(float) * size_t(HMMSTATE_COUNT));
	return myalloc(float, Cells * size_t(HMMSTATE_COUNT));
	}

float *AllocPost(uint LX, uint LY)
	{
	return myalloc(float, GetPostSize(LX, LY));
	}

float *AllocDPRows(uint LX, uint LY)
	{
	return myalloc(float, GetDPRowsSize(LX, LY));
	}

char *AllocTB(uint LX, uint LY)
	{
	return myalloc(char, GetTBSize(LX, LY));
	}

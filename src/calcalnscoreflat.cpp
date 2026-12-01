#include "muscle.h"
#include "alnrowavx2.h"

float CalcAlnScoreFlat(const float *Post, uint LX, uint LY, float *DPRows)
	{
	return alnrow::Score<false>(Post, LX, LY, DPRows, nullptr);
	}

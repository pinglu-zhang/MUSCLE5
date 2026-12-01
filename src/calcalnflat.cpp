#include "muscle.h"
#include "alnrowavx2.h"

float CalcAlnFlat(const float *Post, uint LX, uint LY,
  float *DPRows, char *TB, string &Path)
	{
	const float Score = alnrow::Score<true>(Post, LX, LY, DPRows, TB);
	TraceBackFlat(TB, LX, LY, Path);
	return Score;
	}

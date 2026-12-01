#include "muscle.h"

void TraceBackFlat(const char *TB, uint LX, uint LY, string &Path)
	{
	Path.clear();
	int64_t i = LX, j = LY;
	for (;;)
		{
		if (i == 0 && j == 0)
			break;
		if (i < 0 || j < 0)
			{
			Warning("TraceBackFlat i=%" PRId64 " j=%" PRId64, i, j);
			return;
			}
		char TBChar = TB[size_t(i)*(size_t(LY)+1) + size_t(j)];
		Path.push_back(TBChar);

		switch (TBChar)
			{
		case 'B':
			--i;
			--j;
			break;

		case 'X':
			--i;
			break;

		case 'Y':
			--j;
			break;
			}
		}
	reverse(Path.begin(), Path.end());
	}

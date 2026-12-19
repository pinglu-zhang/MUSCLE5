#include "muscle.h"

void Usage(FILE *f)
	{
	PrintBanner(f);
	fputs(
#include "help.h"
	, f);
	fputs(
	"\n"
	"CUDA GPU acceleration:\n"
	"    Not enabled in this CPU_ONLY build (rebuild with CUDA Toolkit to enable -gpu).\n"
	, f);
	}

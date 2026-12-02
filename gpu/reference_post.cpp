// The optional device verifier needs the file-local CPU recurrence, including
// its guarded Super5 policy. Compile the original implementation exactly once.
#include "../src/calcpost.cpp"
#include "cuda_pairs.h"

void CalcCudaReferencePost(const byte *x, unsigned lx, const byte *y, unsigned ly,
    float *work, bool guarded)
{
    CalcRollingPostInPlaceGuarded(x, lx, y, ly, work, guarded);
}

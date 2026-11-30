#pragma once
#include "muscle.h"
#include "cuda_pairs.h"
#include "cuda_usorter.h"

extern bool g_UseCudaBackend;
bool ActivateCudaRuntime();

void ParseBackendOptions(int argc, char **argv);
void FinishBackendOptions(bool all);
void LoadBackendInput(MultiSequence &sequences);

bool DispatchCudaMpc(MPCFlat &model, vector<byte> &done, unsigned &completed);
bool DispatchCudaProfile(const string &progress, const MultiSequence &left,
    const MultiSequence &right, const vector<unsigned> &rows,
    const vector<unsigned> &columns, vector<MySparseMx *> &posts,
    vector<byte> &done, int &completed, float &sumEA);

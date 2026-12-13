#pragma once
#include <cstdio>
#include <string>
#include <vector>

class MultiSequence;
class TransAln;
class Super5;

void CudaReleaseTransAln();

bool CudaTransAlnMakeExtendedMSA(TransAln &ta,
    const MultiSequence &msa,
    const MultiSequence &freshSeqs,
    const std::vector<unsigned> &freshIndexToMSAIndex,
    const std::vector<std::string> &pwPaths);

bool CudaSuper5AlignMembers(Super5 &s5);

void CudaAssertSeqsEqInput(const char *file, unsigned line, const MultiSequence &ms);

void CudaWriteMFAFast(const MultiSequence &ms, FILE *f);
void CudaWriteMFAFileFast(const MultiSequence &ms, const std::string &fileName);

bool CudaWriteProjectedMFA(FILE *file, const Super5 &s5, const TransAln &projection,
    const std::vector<unsigned> &order, const std::vector<unsigned> &rows, std::size_t batchBytes);

void CudaPlaceResidues(const TransAln &ta, unsigned row, char *wrapped);

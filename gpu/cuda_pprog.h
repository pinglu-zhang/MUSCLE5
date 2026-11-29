#pragma once
#include <cstdint>
#include <string>
#include <vector>

class MPCFlat;
class MultiSequence;

namespace gpu_pairs {
struct Entry;
struct PProgPairDesc {
    unsigned u1;
    unsigned u2;
    unsigned rowBase;
    unsigned entryBase;
};

void launchAccumPosteriorFlat3(
    unsigned cols1, unsigned cols2,
    unsigned u1Count, unsigned stridePos2,
    unsigned pairCount,
    const std::int16_t *col1ToPos1,
    const std::uint32_t *pos2ToCol2,
    const PProgPairDesc *pairs,
    const unsigned *csrRows,
    const Entry *csrEntries,
    float *d_post);

void launchWavefrontAlnFlat(
    const float *d_post,
    unsigned lx, unsigned ly,
    float *d_bottomEdge,
    float *d_rightEdge,
    float *d_corners,
    std::uint64_t *d_tbPacked,
    char *d_revPath,
    unsigned *d_pathLen,
    float *d_score);

void launchCrossScores(
    const float *d_post,
    unsigned lx, unsigned ly,
    const char *d_oldPath, unsigned oldLen,
    const char *d_revNewPath, const unsigned *d_newLen,
    double *d_outBeforeAfter);
} // namespace gpu_pairs

bool CudaBuildAndAlignAlns(MPCFlat &m, const MultiSequence &msa1, const MultiSequence &msa2,
    bool useRowPosts, const std::string *oldPath, double *outGain,
    float &outScore, std::string &outPath);

bool CudaAlignMSAsFlat(const std::string &progressStr,
    const MultiSequence &msa1, const MultiSequence &msa2,
    const std::vector<unsigned> &seqIndexes1,
    const std::vector<unsigned> &seqIndexes2,
    std::string &outPath, float &outAvgEA);

bool CudaCalcEADistMx(const MultiSequence &sequences,
    const std::vector<unsigned> &seqIndexes1,
    const std::vector<unsigned> &seqIndexes2,
    std::vector<std::vector<float>> &distMx,
    bool multiDomNorm = false, unsigned medSeqLen = 0, bool tightMultiDom = false);

void CudaNotePreparedRowPosts(const MPCFlat *m, bool ready);
bool CudaHasPreparedRowPosts(const MPCFlat *m);

void CudaAlignMSAsByPathFast(const MultiSequence &msa1, const MultiSequence &msa2,
    const std::string &path, MultiSequence &msa12);
void CudaVerifyJoinInvariants(const char *file, unsigned line,
    const MultiSequence &msa1, const MultiSequence &msa2, const MultiSequence &msa12);

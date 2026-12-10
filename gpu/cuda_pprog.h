#pragma once
#include <cstdint>
#include <string>
#include <vector>

class MPCFlat;
class MultiSequence;
class PProg;

namespace gpu_pairs {
struct Entry;
struct PProgPairDesc {
    unsigned u1;
    unsigned u2;
    const unsigned *rows;
    const Entry *entries;
    float minProb;
};

// One bit per MSA column, low bit first. The two maps are expanded on device.
unsigned packProfileRow(const char *chars, unsigned cols, unsigned *masks);
void launchProfileMaps(const unsigned *masks, unsigned n1, unsigned n2, unsigned cols1,
    unsigned cols2, unsigned stridePos2, std::int16_t *left, std::uint32_t *right, unsigned *leftInverse = nullptr);

void launchAccumPosteriorFlat3(
    unsigned cols1, unsigned cols2,
    unsigned u1Count, unsigned stridePos2,
    unsigned pairCount,
    const std::int16_t *col1ToPos1,
    const std::uint32_t *pos2ToCol2,
    const PProgPairDesc *pairs,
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

bool CudaAlignMSAsFlat(PProg &pp, const std::string &progress,
    const MultiSequence &msa1, const MultiSequence &msa2,
    const std::vector<unsigned> &seqIndexes1, const std::vector<unsigned> &seqIndexes2,
    std::string &outPath, float &avgEA);

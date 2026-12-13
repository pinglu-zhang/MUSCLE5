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
    bool soften;
};

struct ProfileJoin {
    unsigned lx, ly, firstPair, pairCount;
    unsigned post, tiles, path;
};

void launchProfileBatch(const ProfileJoin *jobs, unsigned count, unsigned maxRows,
    const std::int16_t *left, const std::uint32_t *right, const PProgPairDesc *pairs,
    float *post, float *bottom, float *edge, float *corners, std::uint64_t *tb,
    char *output, bool splitUnsupported);

// One bit per MSA column, low bit first. The two maps are expanded on device.
unsigned packProfileRow(const char *chars, unsigned cols, unsigned *masks);
void profileColumns(const char *chars, unsigned cols, std::vector<unsigned> &columns);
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

void markUnsupported(const float *post, unsigned lx, unsigned ly, char *revPath, const unsigned *length);
void launchWavefrontAlnFlat(
    const float *d_post,
    unsigned lx, unsigned ly,
    float *d_bottomEdge,
    float *d_rightEdge,
    float *d_corners,
    std::uint64_t *d_tbPacked,
    char *d_revPath,
    unsigned *d_pathLen,
    float *d_score, const char *oldPath, unsigned oldLen, double *cross);
} // namespace gpu_pairs

struct CudaProfileTask {
    const MultiSequence *left, *right;
    const std::vector<unsigned> *first, *second;
    std::string path;
};

void CudaAlignProfileBatch(PProg &pp, std::vector<CudaProfileTask> &batch, bool splitUnsupported);

void CudaMergeProfiles(const MultiSequence &a, const MultiSequence &b, const std::string &path,
    MultiSequence &out, std::vector<bool> *ownersA, std::vector<bool> *ownersB, bool verify);

bool CudaBuildAndAlignAlns(MPCFlat &m, const MultiSequence &msa1, const MultiSequence &msa2,
    bool useRowPosts, const std::string *oldPath, double *outGain,
    float &outScore, std::string &outPath);

bool CudaAlignMSAsFlat(PProg &pp, const std::string &progress,
    const MultiSequence &msa1, const MultiSequence &msa2,
    const std::vector<unsigned> &seqIndexes1, const std::vector<unsigned> &seqIndexes2,
    std::string &outPath, float &avgEA, bool splitUnsupported);

struct CudaProfileTerm {
    unsigned Column;
    float Prob;
};

void CudaSparseProfileTrace(unsigned nx, unsigned ny, const std::vector<std::size_t> &offsets,
    const std::vector<CudaProfileTerm> &terms, std::string &path);

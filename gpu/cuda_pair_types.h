#pragma once
#include <cstddef>

// Plain data shared by the GCC host adapter and CUDA kernels.
namespace gpu_pairs {
struct Edge {
    float fI, fJ;           // Forward insertion states on either leading axis.
    float bM, bI, bJ;       // Backward states on the opposite terminal axis.
};
struct Model {
    float sm, si, sj, mm, mi, mj, im, ii, jm, jj, cutoff;
    float ins[256], match[256][256];
};
struct Job {
    int x, y, nx, ny;       // Offsets into the concatenated sequence array.
    unsigned cells, rows;   // Per-batch offsets in tiled match and CSR storage.
    unsigned boundary;
    bool band;
    unsigned pathOffset;
};
struct Result {
    float score;
    unsigned start, nnz, retry, bandRetry, pathLength;
};
struct Entry {float p; unsigned col;};
struct DeviceBatch {
    const Model *model;
    const unsigned char *sequences;
    const Edge *edges;
    const float *expTable;
    const Job *jobs;
    float *matrix;
    unsigned *rows, *used;
    Result *results;
    Entry *entries;
    float *boundary;
    char *paths;
};
constexpr int ExpScale = 65536;
constexpr int Tile = 32;
inline unsigned tiles(int n) {return unsigned(n + Tile-1)/Tile;}
void launchPosterior(DeviceBatch, int jobs, int threads, int maxRows, bool band, bool trace, bool sparse = true);
void launchRollingPosterior(DeviceBatch, int jobs, int maxY, bool band, bool trace, bool sparse = true);
void launchPack(DeviceBatch, int jobs);
}

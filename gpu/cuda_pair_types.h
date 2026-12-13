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
    unsigned radius;        // First guarded attempt, zero for a dense job.
    unsigned pathOffset;
};
struct Result {
    float score;
    unsigned start, nnz, retry, bandRetry, pathLength;
    unsigned xLo, xHi, yLo, yHi; // Inclusive 0-based bounds at posterior >= 0.25.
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
// Short pairs can differ by a single float ULP at a log likelihood of 8.
constexpr int ExpScale = 1 << 20;
constexpr int Tile = 32;
inline unsigned tiles(int n) {return unsigned(n + Tile-1)/Tile;}
void launchInputEdges(const Model *model, const unsigned char *letters,
    const unsigned *starts, unsigned count, Edge *edges);
void launchPosterior(DeviceBatch, int jobs, int threads, int maxRows, int guarded, bool trace, bool sparse = true);
void launchRollingPosterior(DeviceBatch, int jobs, int maxY, unsigned radius, bool trace, bool sparse = true);
void launchBatchScores(DeviceBatch, int jobs, int maxY, bool spans);
void launchTraceBatchPaths(DeviceBatch, unsigned jobs);
void launchPackPaths(DeviceBatch, unsigned count, const unsigned *offsets, char *packed);
void launchSpans(DeviceBatch, int jobs);
void launchPack(DeviceBatch, int jobs, unsigned capacity = ~0u);
}

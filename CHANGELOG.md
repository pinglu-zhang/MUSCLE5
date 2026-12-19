# Changelog

All notable changes to **SuperMUSCLE** are documented in this file.

SuperMUSCLE is a derivative work continuing development of [MUSCLE5](https://github.com/rcedgar/muscle) by Robert C. Edgar (branched from upstream commit [`29aa067`](https://github.com/rcedgar/muscle/commit/29aa0671d0e46c862457749c7f2d87f29007b8eb)), distributed under the GNU General Public License v3.0 (GPL-3.0).

## [1.0.0] - 2026-12-19

### Added
- **Unified CPU + Optional CUDA GPU Executable (`bin/supermuscle` + `bin/muscle` symlink)**:
  - Opt-in `-gpu` and `-gpu_device N` acceleration across NVIDIA architectures (`sm_75` through `sm_120`, with `PORTABLE=1` multi-arch fatbin + `-march=x86-64-v3`).
  - Zero CUDA driver/runtime dependency for default CPU runs (`libcudart_static` deferred via `gpu/on_demand.ld`).
  - Hardware-adaptive runtime planning scaling tiles, worker concurrency, and memory budgets to live SM count, L2 cache, and free VRAM.
  - Bit-for-bit (`SHA-256` identical) CPU/GPU reproducibility on reference Linux x86_64 GCC AVX2/FMA builds across `-align` and `-super5` (protein & `-nt` nucleotide).
- **Million-Scale Sparse Homology-Graph Alignment (`-super5`)**:
  - Length-normalized k-mer retrieval, bounded sparse star/overlap-forest clustering, wide-core guide tree linkage, shared-column refinement, member re-homing, and annotation-free multi-domain length safeguards.
- **High-Throughput CPU & Ensemble Optimizations**:
  - SIMD/AVX2 rolling Pair-HMM with guarded diagonal banding, transposed/blocked sparse consistency, wavefront progressive joins, and lossless streaming FASTA projection (`TransAln`).
  - Parallel EFA loading, bounded-memory streaming `-maxcc` (positive BLOSUM62-weighted pairwise consensus over EFA or replicate path lists), and atomic `-letterconf`.
- **Release Packaging & CI**:
  - Updated `SuperMUSCLE` startup banner, `-version`, and `-h` documentation (while preserving upstream MUSCLE5 copyright attribution).
  - Portable `PORTABLE=1` build target (`-march=x86-64-v3`), `Dockerfile`, and GitHub Actions Linux x86_64 CI build + smoke tests.

# Unified CPU + CUDA Backend Architecture (`gpu/`)

`gpu/` builds a single `bin/muscle` Linux x86_64 executable containing both the SIMD/OpenMP CPU baseline and opt-in CUDA acceleration, while keeping all tracked upstream sources in `src/` unmodified.

## Build Targets & Variables

All three Make entry points (the repository root `Makefile`, `gpu/Makefile`, and `src/Makefile.cuda`) invoke the same build rules and produce `bin/muscle`:

```bash
# Build unified CPU + CUDA binary (embeds sm_80 SASS + compute_80 PTX)
make -j16 CUDA_HOME=/usr/local/cuda CUDA_ARCH=80

# Build pure CPU binary when CUDA Toolkit is unavailable
make -j16 CPU_ONLY=1

# Install / clean / inspect build options
make install PREFIX=/usr/local DESTDIR=/staging/dir
make clean
make help
```

| Variable | Default | Description |
| :--- | :--- | :--- |
| `CUDA_HOME` | Auto-detected from `nvcc` or `/usr/local/cuda` | Path to CUDA Toolkit installation |
| `CUDA_ARCH` | `80` | Target compute capability (`sm_$(CUDA_ARCH)` + PTX `compute_$(CUDA_ARCH)`) |
| `CPU_ONLY` | `0` | Set to `1` to build a pure CPU binary without `nvcc` or `libcudart_static` |
| `TARGET` | `bin/muscle` | Output executable path |
| `BUILD` | `obj/muscle` | Build directory for objects and patched integration sources |
| `PREFIX` | `/usr/local` | Installation prefix used by `make install` |

---

## Command-Line Options

CPU execution is always the default, even when GPUs are present. A CPU run does not initialize the CUDA runtime or require NVIDIA drivers.

- `-gpu`: Enable bit-identical CUDA GPU acceleration for `-align` and `-super5` (supports protein, `-nt` nucleotide, `-perturb`, `-perm`, `-stratified`, `-diversified`, `-replicates`, and `-hmmin`).
- `-gpu_device N`: Select CUDA device index `N` (default `0`; validated against `cudaGetDeviceCount`).

---

## Source & Integration Layout

Tracked files in `src/` are never edited in place by the GPU backend. During a unified build, `gpu/Makefile` strips CR line endings and applies strict zero-fuzz patches (`patch --fuzz=0`) from `gpu/integration/*.patch` into private copies under `obj/muscle/integration/`:

- **Runtime Dispatch & Deferred Initialization**:
  - `dispatch.{h,cpp}`, `integration/myopts.h`, `integration/usage.patch`: Adds `-gpu` / `-gpu_device`, estimates input DP cell workload in `LoadBackendInput`, and gates cold-start activation so tiny/short-sequence inputs run directly on CPU with zero CUDA overhead.
  - `on_demand.ld`, `on_demand.cpp`: Isolates `gpu/*.o` and `libcudart_static.a` `.init_array`/`.fini_array` sections so fatbin registration and CUDA teardown only execute when `-gpu` activates the backend.
- **Pair-HMM Forward-Backward & Sparse Posteriors**:
  - `cuda_posteriors.cu`, `cuda_pairs.{h,cpp}`, `cuda_pair_types.h`, `reference_post.cpp`: Batched 32-wide diagonal wavefront and rolling-buffer pair-HMM kernels (protein and nucleotide), live HMM parameter sync for `-perturb`, `SeqTableCache`, and per-batch cell gating.
- **Sparse Probability Consistency & Large-Scale Streaming**:
  - `cuda_consistency.cu`, `cuda_consistency_index.cu`, `bridge_schedule.cpp`: Direct and CSR-indexed GPU consistency passes with VRAM retention (`CachedBuildPost`) calibrated by cluster sequence length.
  - `large_consistency.{h,cu,inc}`, `large_buildpost.{h,cu,inc}`: Double-buffered multi-stream consistency and GPU sparse transpose/accumulation for large alignments (`n > 1024`).
- **Super5 Clustering, Progressive Joins, & Transitive Alignment**:
  - `cuda_usorter.{h,cu}`, `cuda_clustering.{h,cpp}`: Batched GPU k-mer counting/extraction (3-mer amino `8,000` words and 8-mer nucleotide `65,536` words) and `UClust` / `EACluster` acceleration with multi-domain length-guard and `RescaleMultiDomEA` parity.
  - `cuda_small_clusters.{h,inc}`: Fused multi-cluster pair-HMM + consistency batching for small `Super4` subclusters (`2 <= n < 48`).
  - `cuda_pprog.{h,cu,inc}`: GPU `AlignMSAsFlat`, `CalcEADistMx` (with multi-domain rescaling), and anti-diagonal wavefront `CalcAlnFlat` + refinement cross-scoring.
  - `cuda_transaln.{h,cu}`: Double-buffered GPU transitive alignment (`TransAln` and `Super5::AlignMembers`) plus parallel buffered FASTA output.

---

## Developer Verification & Diagnostics

Set these environment variables alongside `-gpu` to audit bit-exactness and stage timings:

- `MUSCLE_CUDA_VERIFY=1`: Forces GPU execution across all eligible kernels (bypassing workload cost gates) and cross-checks every GPU posterior matrix, k-mer ranking, consistency pass, profile accumulation, wavefront alignment, and transitive expansion against the CPU reference implementation.
- `MUSCLE_CUDA_VERIFY_CONS=1`: Enables per-iteration CPU vs. GPU sparse consistency verification only.
- `MUSCLE_CUDA_TIMING=1`: Prints per-batch pair-HMM kernel, pack/transfer, and host installation timings to `stderr`.

Example end-to-end exactness check comparing CPU, `-gpu`, and `MUSCLE_CUDA_VERIFY=1` runs:

```bash
CUDA_VISIBLE_DEVICES=0 python3 test_scripts/check_cuda_protein.py ./bin/muscle ./bin/muscle align test.fa --threads 32 --require-device-work
```

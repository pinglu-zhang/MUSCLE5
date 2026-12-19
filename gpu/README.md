# SuperMUSCLE Unified CPU + CUDA Backend Architecture (`gpu/`)

`gpu/` builds a single `bin/supermuscle` Linux x86_64 executable (alongside a `bin/muscle` compatibility symlink) containing both the SIMD/OpenMP CPU baseline and opt-in CUDA acceleration, while keeping all tracked sources in `src/` unmodified.

## Build Targets & Variables

All three Make entry points (the repository root `Makefile`, `gpu/Makefile`, and `src/Makefile.cuda`) invoke the same build rules and produce `bin/supermuscle` (plus a `bin/muscle` symlink):

```bash
# Build for the first GPU reported by nvidia-smi (headless default 80)
make -j16 CUDA_HOME=/usr/local/cuda

# Build a distributable fatbin, or specify the set of compute capabilities
make -j16 PORTABLE=1
make -j16 CUDA_ARCHS="75 80 86 89 90 120"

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
| `CUDA_ARCH` | Local compute capability | Single native target plus PTX, e.g. `CUDA_ARCH=80` or `CUDA_ARCH=120` |
| `CUDA_ARCHS` | Empty | Space-separated list of native targets. Takes precedence over `CUDA_ARCH` and `PORTABLE` |
| `PORTABLE` | `0` | With `1`, sets `ARCH_FLAGS=-march=x86-64-v3` (portable AVX2/FMA) and requests CUDA targets `75 80 86 89 90 100 120` |
| `ARCH_FLAGS` | `-march=native` (`-march=x86-64-v3` if `PORTABLE=1`) | Host CPU microarchitecture compiler flags |
| `CPU_ONLY` | `0` | Set to `1` to build a pure CPU binary without `nvcc` or `libcudart_static` |
| `TARGET` | `bin/supermuscle` | Output executable path (also creates `bin/muscle` symlink when default) |
| `BUILD` | `obj/supermuscle` | Build directory for objects and patched integration sources |
| `PREFIX` | `/usr/local` | Installation prefix used by `make install` |

Multi-architecture builds embed SASS for the requested targets supported by `nvcc --list-gpu-code` and PTX for the highest included target. Automatic detection uses the highest supported compute capability at or below the local GPU when the toolkit predates it. Changing targets rebuilds the CUDA objects.

---

## Command-Line Options & Runtime Feedback

CPU execution is always the default, even when GPUs are present. A CPU run does not initialize the CUDA runtime or require NVIDIA drivers.

- `-gpu`: Enable CUDA GPU acceleration matching the GCC AVX2/FMA fast-math Linux x86-64 CPU reference build for `-align` and `-super5` (supports protein, `-nt` nucleotide, `-perturb`, `-perm`, `-hmmin`, and `-align` ensemble options `-stratified`, `-diversified`, `-replicates`).
- Use `-gpu_device N` to select CUDA device index `N` (default `0`). Device validation runs when the input activates GPU execution.

When `-gpu` is requested (unless `-quiet` is set), SuperMUSCLE prints a single startup status line to `stderr` (and `-log`) indicating either the active CUDA device (`GPU: CUDA device 0 (...)`) or the reason GPU offload was skipped (such as small/short-sequence inputs where SIMD/OpenMP CPU is faster). After activation, the backend reads the selected device's SM, cache and memory limits. The planners use live free memory for workspace and worker budgets. Consistency sizes bridge slices to three quarters of L2. Cluster workers reuse their admitted pair-HMM workspace for the dense lookup panel. An execution-stage failure falls back to CPU with a once-per-stage `GPU warning:` diagnostic, and `-log` records per-stage GPU execution counts and `H2D`/`D2H` transfer totals.

---

## Three-Layer Module Layout

Tracked files in `src/` are never edited in place by the GPU backend. During a unified build, `gpu/Makefile` strips CR line endings and applies strict zero-fuzz patches (`patch --fuzz=0`) from `gpu/integration/*.patch` into private copies under `obj/supermuscle/integration/`. The `gpu/` sources are organized into three decoupled layers:

1. **CLI Dispatch & On-Demand Runtime Initialization (`obj/supermuscle/cli/`)**:
   - `dispatch.{h,cpp}`, `integration/myopts.h`, `integration/usage.patch`: Parses `-gpu` / `-gpu_device`, evaluates input DP cell workload once in `LoadBackendInput`, and routes eligible alignments to the GPU backend while leaving small inputs on zero-overhead CPU.
   - `on_demand.ld`, `on_demand.cpp`: Isolates `gpu/*.o` and `libcudart_static.a` `.init_array`/`.fini_array` sections so fatbin registration and CUDA teardown only execute when `-gpu` activates the backend.
2. **CUDA Runtime Core & Host Orchestration (`obj/supermuscle/gpu/*_host.o` / `cuda_*.o`)**:
   - `cuda_core.{h,cpp}`: Device selection and validation, async context warmup, unified `DeviceBuffer<T>` / `PinnedHostBuffer<T>` wrappers, unload-safe CUDA resource helpers, fallback warnings, and `ReportCudaPairs()` summary logging.
   - `cuda_hmm_shared.h`, `cuda_pairs.{h,cpp}`, `reference_post.cpp`, `bridge_schedule.cpp`: Batched pair-HMM scheduling, `SeqTableCache`, per-batch cell cost gating, and direct/blocked/CSR-indexed consistency orchestration.
   - `large_consistency_host.cpp`, `large_buildpost_host.cpp`: Multi-stream host slab orchestration for large consistency (`n > 1024`) and GPU sparse posterior caching/accumulation (`CachedBuildPost`).
   - `cuda_usorter_host.cpp`, `cuda_clustering.{h,cpp}`: Host k-mer encoding/registry for `USorter` and GPU-accelerated `UClust` / `EACluster` with multi-domain length-guard and `RescaleMultiDomEA` parity.
   - `cuda_small_clusters.{h,cpp}`, `cuda_pprog_host.cpp`, `cuda_transaln_host.cpp`: Multi-cluster `Super4` batching, progressive `AlignMSAsFlat` / `CalcEADistMx` / wavefront `AlnFlat` host drivers, transitive MSA expansion, and parallel buffered FASTA output.
3. **Pure Device Kernels (`gpu/*.cu`, compiled without `-Isrc`)**:
   - `cuda_posteriors.cu`, `cuda_pair_types.h`: 32-wide diagonal wavefront and rolling-buffer pair-HMM forward-backward + sparse packing kernels.
   - `cuda_consistency.{h,cu}`, `cuda_consistency_index.cu`, `large_consistency.{h,cu}`: Direct, CSR-indexed, and CUB radix-sorted large-slab consistency kernels.
   - `large_buildpost.{h,cu}`, `cuda_pprog.{h,cu}`: Sparse CSR transpose, dense posterior accumulation, and anti-diagonal wavefront DP + refinement cross-scoring kernels.
   - `cuda_usorter.{h,cu}`, `cuda_transaln_kernels.h`, `cuda_transaln.cu`: Batched word-table scatter/counting/candidate-extraction and double-buffered transitive alignment kernels.

---

## Developer Verification & Diagnostics

Set these environment variables alongside `-gpu` to audit bit-exactness and stage timings:

- `MUSCLE_CUDA_VERIFY=1`: Forces GPU execution across size/length-eligible kernels (bypassing workload cost gates; unset or `=0` disables) and cross-checks GPU posterior matrices, k-mer rankings, consistency passes, profile accumulations, and wavefront alignments against the host reference implementation.
- `MUSCLE_CUDA_VERIFY_CONS=1`: Enables per-iteration CPU vs. GPU sparse consistency verification only (unset or `=0` disables).
- `MUSCLE_CUDA_TIMING=1`: Logs per-batch pair-HMM kernel, pack/transfer, and host installation timings via `ProgressLog` (unset or `=0` disables).
- `MUSCLE_CUDA_VRAM_CAP_MIB=8192`: Limits the capacity used for GPU memory planning. Live allocations and other device users reduce the available budget. This setting leaves physical capacity, SM count and L2 properties as reported by CUDA.
- `MUSCLE_CUDA_FORCE_CLUST=1` / `MUSCLE_CUDA_FORCE_BUILDPOST=1`: Developer-only overrides that force GPU clustering or profile `BuildPost` kernels on small inputs during regression testing (not needed for normal runs).

Example end-to-end exactness check comparing an independent `CPU_ONLY=1` executable, `-gpu`, and `MUSCLE_CUDA_VERIFY=1` runs:

```bash
CUDA_VISIBLE_DEVICES=0 python3 test_scripts/check_cuda_protein.py ./bin/supermuscle_cpuonly ./bin/supermuscle align test.fa --threads 32 --require-device-work
```

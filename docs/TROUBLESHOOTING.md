# Troubleshooting & FAQ

---

## Common Issues & Fixes

### 1. `Illegal instruction (core dumped)` on another Linux server or HPC node
- **Cause**: The binary was compiled with the default `-march=native` on a newer CPU (e.g., AVX-512) and moved to a node that only supports AVX2.
- **Fix**: Rebuild with `PORTABLE=1` (sets `-march=x86-64-v3` + portable CUDA fatbin):
  ```bash
  make clean && make -j16 PORTABLE=1
  # or pure CPU:
  make clean && make -j16 CPU_ONLY=1 PORTABLE=1
  ```

### 2. `CUDA compiler not found at '/usr/local/cuda/bin/nvcc'`
- **Cause**: CUDA Toolkit is either not installed or installed in a non-default location (common with HPC `module load cuda`).
- **Fix**:
  - If you have CUDA: pass `CUDA_HOME=$(dirname $(dirname $(which nvcc)))` to `make`.
  - If you only need CPU execution: build with `make -j16 CPU_ONLY=1`.

### 3. `GPU: skipped (workload below GPU threshold, using CPU)`
- **Cause**: Not an error! On small alignments (few sequences or short total DP cells), CPU AVX2+OpenMP finishes faster than initializing a CUDA context.
- **Fix**: No action needed—your output is identical. If you are benchmarking or testing GPU kernels on small inputs, set `MUSCLE_CUDA_VERIFY=1`.

### 4. `Invalid -gpu_device N (available CUDA devices: M)`
- **Cause**: Device index `N` is out of range (remember CUDA device indices are `0`-based and re-indexed if `CUDA_VISIBLE_DEVICES` is set!).
- **Fix**: Check `nvidia-smi` and pass a valid index (`0 .. M-1`), or if `CUDA_VISIBLE_DEVICES=2` is already set, use `-gpu_device 0` (the first visible GPU).

### 5. `Duplicate label >...` in `-super5`
- **Cause**: Input FASTA contains two or more sequences with the exact same sequence ID (first whitespace-delimited token after `>`).
- **Fix**: Deduplicate or rename duplicate FASTA headers before aligning (or run via `SuperPhylo`, which automatically detects and reversibly sanitizes duplicate/unsafe IDs).

### 6. `-maxcc` fails with `Cannot open >seq_name, errno=2 No such file or directory`
- **Cause**: `-maxcc` received a single plain `.afa` FASTA file instead of either (a) an `.efa` ensemble file (whose replicate headers begin with `<`), or (b) a text file containing one `.afa` filename per line.
- **Fix**: Ensure your ensemble has at least 2 replicates (`-align ... -stratified` with default `-replicates >= 2`), or pass a plain text list of `.afa` paths (`ls reps/*.afa > list.txt && supermuscle -maxcc list.txt -output maxcc.afa`).

### 7. High Memory Warning (`WARNING: ... GB memory allocated (>90% of physical RAM)`)
- **Cause**: Running all-pairs `-align` on too many sequences, or using excessive `-threads` on a very large dataset.
- **Fix**:
  - Switch from `-align` to `-super5` for inputs with `> 500` sequences.
  - Reduce `-threads` (e.g., `16` or `32`) to lower per-thread scratch memory.

---

## Frequently Asked Questions (FAQ)

### Are CPU and `-gpu` outputs really identical?
Yes. On reference Linux x86_64 GCC AVX2/FMA builds, SuperMUSCLE's CUDA backend is engineered and verified to produce **byte-for-byte (`SHA-256`) identical** aligned FASTA files to the `CPU_ONLY=1` executable across `-align` and `-super5` (protein and `-nt` nucleotide). Note that changing host compilers (e.g., Clang vs GCC) or disabling FMA/AVX2 can change floating-point rounding slightly on CPU itself.

### Does the unified CUDA binary work on machines without NVIDIA GPUs?
Yes. Unless you pass `-gpu`, SuperMUSCLE never loads the NVIDIA driver or initializes CUDA (`gpu/on_demand.ld`). A single `PORTABLE=1` binary can be shared across both CPU-only and GPU nodes on an HPC cluster.

### Why is a `bin/muscle` symlink created next to `bin/supermuscle`?
Purely for drop-in compatibility with existing pipelines and scripts that invoke `muscle`. Both names execute the exact same `supermuscle` binary.

### What about Windows or macOS?
SuperMUSCLE currently targets **Linux x86_64** (AVX2/FMA + optional NVIDIA CUDA). On Windows, you can build and run SuperMUSCLE inside **WSL2 (Ubuntu)** or Docker.

### How does SuperMUSCLE relate to SuperPhylo?
- **SuperMUSCLE** is the standalone, ultra-fast multiple sequence alignment engine.
- **[SuperPhylo](https://github.com/pinglu-zhang/SuperPhylo)** orchestrates end-to-end perturbation-ensemble phylogenetics (`SuperMUSCLE` → streaming trimming → `SuperFastTree` → `SuperMRE` consensus → depth-stratified `EBC` diagnostics & iTOL export).

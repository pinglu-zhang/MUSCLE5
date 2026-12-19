# SuperMUSCLE — Million-Scale High-Accuracy Multiple Sequence Alignment

**SuperMUSCLE** continues development of [MUSCLE5](https://github.com/rcedgar/muscle) by Robert C. Edgar ([upstream starting commit](https://github.com/rcedgar/muscle/commit/29aa0671d0e46c862457749c7f2d87f29007b8eb)). It brings **million-scale sparse homology-graph progressive alignment**, SIMD/OpenMP CPU and streaming ensemble optimizations, and an opt-in, **bit-for-bit identical (`SHA-256` exact)** hardware-adaptive CUDA GPU backend into a single Linux executable.

## Key Features

- **Million-Scale `-super5` Accuracy & Scalability**: Combines length-normalized k-mer retrieval, bounded sparse star/overlap-forest clustering, scale-adaptive protein guide linkage, shared-column refinement, member re-homing, and annotation-free multi-domain length safeguards.
- **High-Throughput CPU Core & Streaming Ensembles**: Rolling AVX2/FMA Pair-HMM with guarded diagonal banding, blocked sparse probability consistency, wavefront progressive joins, lossless streaming FASTA projection, and bounded-memory streaming `-maxcc` (positive BLOSUM62-weighted pairwise consensus) / atomic `-letterconf`.
- **Single Unified Executable (`bin/supermuscle`, with `bin/muscle` symlink)**: Runs on CPU by default with **zero NVIDIA driver or CUDA runtime dependencies** (`libcudart_static` is linked statically and deferred via `gpu/on_demand.ld`). Pass `-gpu` to enable hardware-adaptive CUDA acceleration across NVIDIA GPUs (`sm_75` through `sm_120`).
- **Bit-for-Bit CPU/GPU Reproducibility**: On reference Linux x86_64 GCC AVX2/FMA builds, all GPU-accelerated stages—Pair-HMM posteriors, sparse consistency, k-mer indexing, clustering, sparse guide scoring, profile wavefront alignment, member refinement, and streaming projection—produce **SHA-256 identical** FASTA output to the CPU path.
- **Full Workflow & Alphabet Coverage**:
  - **Algorithms**: `-align` (all-pairs ProbCons consistency + iterative refinement) and `-super5` (large- and million-scale stratified clustering + progressive alignment + streaming projection).
  - **Alphabets**: Protein (`ALPHA_Amino`) and nucleotide (`-nt`).
  - **Perturbation Ensembles**: `-align` supports `-stratified`, `-diversified`, `-replicates`, `-perm`, `-perturb`, and `-hmmin`; `-super5` supports `-perm` (including `-perm all` with `@`), `-perturb`, and `-hmmin`, with streaming `-maxcc` over replicate path lists or EFA files.

---

## Building from Source (Linux x86_64)

### Requirements

- **OS / CPU**: Linux x86_64 with `AVX2` and `FMA` support
- **Host Toolchain**: `GCC` (tested with GCC 9.4+), `GNU Make`, `GNU ld`, `GNU patch`, `sed`
- **CUDA Toolchain** *(optional, for unified CPU+GPU binary)*: CUDA Toolkit 12.x (`nvcc` and `libcudart_static`)

### Build Commands

```bash
# Unified CPU + GPU executable (auto-detects local GPU arch via nvidia-smi)
make -j16 CUDA_HOME=/usr/local/cuda

# Distributable multi-architecture build (portable AVX2/FMA -march=x86-64-v3 + sm_75..sm_120 + PTX)
make -j16 PORTABLE=1

# Pure CPU executable (no CUDA Toolkit required; add PORTABLE=1 for generic AVX2 machines)
make -j16 CPU_ONLY=1

# Install bin/supermuscle (and bin/muscle compatibility symlink) to /usr/local/bin
make install PREFIX=/usr/local

# Clean build artifacts
make clean
```

A multi-stage [`Dockerfile`](Dockerfile) is also provided for containerized CPU or CUDA builds.

---

## Quick Test (Built-in Sample Data)

Verify your build immediately on the bundled test datasets (`test_data/`):

```bash
# Check version and help
./bin/supermuscle -version
./bin/supermuscle -h

# 1. Small protein benchmark (-align)
./bin/supermuscle -align test_data/fa/BB11001 -threads 8 -output bb11001.afa

# 2. Larger protein family (-super5, CPU vs optional -gpu)
./bin/supermuscle -super5 test_data/rdrp/rdrp.fa -threads 16 -output rdrp_cpu.afa
./bin/supermuscle -super5 test_data/rdrp/rdrp.fa -threads 16 -gpu -output rdrp_gpu.afa
sha256sum rdrp_cpu.afa rdrp_gpu.afa   # identical on reference GCC AVX2/FMA builds
```

---

## Usage

CPU execution is always the default; add `-gpu` (and optionally `-gpu_device N`) to offload eligible stages to CUDA:

```bash
# Standard alignment (-align)
supermuscle -align proteins.fa -threads 32 -output aligned.afa
supermuscle -align proteins.fa -threads 32 -gpu -output aligned.afa

# Large- and million-scale superfamily alignment (-super5)
supermuscle -super5 superfamily.fa -threads 32 -gpu -output aligned.afa

# Stratified -super5 perturbation replicates (generates 4 guide-tree permutations per seed)
supermuscle -super5 superfamily.fa -perm all -perturb 1 -threads 32 -gpu -output reps/aln_@.afa

# Nucleotide alignment (-nt) with explicit GPU selection (-gpu_device)
supermuscle -super5 sequences_nt.fa -nt -threads 32 -gpu -gpu_device 0 -output aligned_nt.afa

# Alignment ensembles (-align EFA) and streaming MaxCC / LetterConf
supermuscle -align proteins.fa -stratified -threads 32 -gpu -output ensemble.efa
supermuscle -maxcc ensemble.efa -threads 32 -output maxcc.afa
supermuscle -maxcc replicate_paths.txt -threads 32 -output maxcc.afa
supermuscle -letterconf ensemble.efa -ref maxcc.afa -threads 32 -output letterconf.afa
```

A `bin/muscle` compatibility symlink pointing to `supermuscle` is created automatically for existing scripts. Run `supermuscle -h` for the full CLI summary.

## Documentation

Full guides live in [`docs/`](docs/README.md):

- [**Installation & Build Guide**](docs/INSTALLATION.md) — Linux source builds (`PORTABLE=1`, `CPU_ONLY=1`, CUDA), `make install`, Docker, and verification
- [**User Guide**](docs/USER_GUIDE.md) — `-align` vs `-super5`, protein & `-nt` nucleotide recipes, input/output rules, and CLI option reference
- [**Perturbation Ensembles & MaxCC**](docs/ENSEMBLES.md) — Stratified/diversified ensembles, 25-replicate `-super5` scripts, streaming `-maxcc`, `-letterconf`, and `SuperPhylo` integration
- [**CUDA GPU Guide**](docs/GPU_GUIDE.md) — `-gpu` / `-gpu_device`, multi-GPU parallelism, adaptive VRAM planning, logs, and SHA-256 bit-exact verification
- [**Troubleshooting & FAQ**](docs/TROUBLESHOOTING.md) — HPC portability, RAM/thread tuning, and common errors
- [**GPU Backend Architecture**](gpu/README.md) — Low-level CUDA kernel layout and developer verification flags
- Upstream reference: [MUSCLE5 manual](https://drive5.com/muscle5/manual)

### Optional Post-Alignment Refinement Tools

Experimental Python utilities for guide-based column refinement on small-to-medium alignments (e.g., merging compatible `-super5` columns with an `-align` or MAFFT L-INS-i guide) live in [`tools/super5_quality/`](tools/super5_quality/README.md). They are optional post-processing tools and are not required for standard large-scale `-super5` runs.

### Ecosystem

- **[SuperPhylo](https://github.com/pinglu-zhang/SuperPhylo)**: End-to-end ultra-large-scale perturbation-ensemble phylogenetics (`SuperMUSCLE` + `SuperFastTree` + `SuperMRE` + depth-stratified `EBC` diagnostics).

---

## License & Citation

This software is distributed under the **GNU General Public License v3.0** (see [`LICENSE`](LICENSE) and [`CHANGELOG.md`](CHANGELOG.md)).

SuperMUSCLE builds upon upstream MUSCLE5. If you use SuperMUSCLE in your research, please cite MUSCLE5 (and the forthcoming SuperMUSCLE manuscript):

> Edgar, R. C. (2022). Muscle5: High-accuracy alignment ensembles enable unbiased assessments of sequence homology and phylogeny. *Nature Communications*, **13**, 6968. https://doi.org/10.1038/s41467-022-34630-w

# MUSCLE5-GPU — CPU & CUDA-Accelerated Multiple Sequence Alignment

**This project continues development of [MUSCLE5](https://github.com/rcedgar/muscle), the multiple sequence alignment software by Robert C. Edgar ([upstream starting commit](https://github.com/rcedgar/muscle/commit/29aa0671d0e46c862457749c7f2d87f29007b8eb)).** It combines SIMD/OpenMP CPU optimizations with an opt-in, **bit-for-bit identical (`SHA-256` exact)** CUDA GPU backend packaged into a single Linux executable.

## Key Features

- **Single Unified Executable (`bin/muscle`)**: Runs on CPU by default with zero NVIDIA driver or CUDA toolkit runtime dependencies (`libcudart_static` is linked statically and deferred via `gpu/on_demand.ld`). Pass `-gpu` to enable CUDA acceleration on NVIDIA GPUs (`sm_80` A100 native SASS + PTX forward compatibility for newer architectures such as Ada/Hopper/Blackwell).
- **100% Byte-for-Byte Reproducibility**: Every GPU kernel—pair-HMM posteriors, sparse probability consistency, k-mer indexing, centroid clustering, profile-profile wavefront alignment, and transitive alignment—reproduces the AVX2/FMA CPU reference result bit-for-bit (`SHA-256` identical FASTA output).
- **Full Workflow & Alphabet Coverage**:
  - **Algorithms**: `-align` (all-pairs ProbCons consistency + iterative refinement) and `-super5` (large-scale `Derep` -> `UClust` -> `EACluster` -> subcluster `MPCFlat` -> progressive profile joins -> `TransAln`, including multi-domain superfamily length-guard and EA rescaling).
  - **Alphabets**: Protein (`ALPHA_Amino`) and nucleotide (`-nt`, 8-mer GPU `USorter` + nucleotide PairHMM).
  - **Ensembles & Perturbations**: Full support for `-perturb`, `-perm`, `-stratified`, `-diversified`, `-replicates`, and `-hmmin`.
- **Adaptive Workload Gating**: Automatically estimates dynamic-programming cell workload before initializing the CUDA context, avoiding cold-start and micro-batch launch overhead on small or ultra-short inputs.

---

## Building from Source (Linux x86_64)

### Requirements

- **OS / CPU**: Linux x86_64 with `AVX2` and `FMA` instruction support
- **Host Toolchain**: `GCC` (tested with GCC 9.4+), `GNU Make`, `GNU ld`, `GNU patch`, `sed`
- **CUDA Toolchain** *(optional, for unified CPU+GPU binary)*: CUDA Toolkit 12.x (`nvcc` and `libcudart_static`)

### Build Commands

```bash
# Unified CPU + GPU executable (auto-detects nvcc on PATH or /usr/local/cuda)
make -j16 CUDA_HOME=/usr/local/cuda CUDA_ARCH=80

# Pure CPU executable (no CUDA Toolkit required)
make -j16 CPU_ONLY=1

# Install to /usr/local/bin (customizable via PREFIX and DESTDIR)
make install PREFIX=/usr/local

# Clean build artifacts
make clean
```

---

## Usage

### Protein & Nucleotide Alignment

CPU execution is the default; add `-gpu` (and optionally `-gpu_device N`) to offload eligible stages to CUDA:

```bash
# Standard alignment (-align)
./bin/muscle -align proteins.fa -threads 32 -output aligned.afa
./bin/muscle -align proteins.fa -threads 32 -gpu -output aligned.afa

# Large superfamily alignment (-super5)
./bin/muscle -super5 superfamily.fa -threads 32 -gpu -output aligned.afa

# Nucleotide alignment (-nt) and multi-GPU device selection (-gpu_device)
./bin/muscle -super5 sequences_nt.fa -nt -threads 32 -gpu -gpu_device 0 -output aligned_nt.afa

# Stratified / diversified alignment ensembles
./bin/muscle -align proteins.fa -stratified -threads 32 -gpu -output ensemble.efa
```

Run `./bin/muscle -h` for the full command-line summary, or see [`gpu/README.md`](gpu/README.md) for GPU architecture details and verification options. [MUSCLE5 manual](https://drive5.com/muscle5/manual)

### Verified Benchmark Summary (32-Thread CPU vs. Single NVIDIA A100-80GB)

- **BaliFam-10000** (all 36 families, 361,354 sequences total): **36 / 36 `SHA-256` byte-identical**, `1.58x` overall end-to-end speedup across all families (`1.78x` average and up to **`2.07x`** on medium/long families `Med >= 200`, with zero short-sequence regressions).
- **Nucleotide (`-nt`) & Ensemble (`-stratified` / `-perturb`)**: **100% `SHA-256` byte-identical**, **`2.03x–2.28x`** end-to-end speedup on single A100-80GB.

---

## Optional Super5 Refinement

The Python tool can merge compatible Super5 columns using a second alignment of the same sequences as a guide. Its default policy keeps every existing residue pair. Run it with a Super5 output and an ordinary `-align` output.

```bash
python3 tools/super5_quality/super5_quality.py --base super5.afa --guide align.afa --output refined.afa
```

The `--policy pair` option also evaluates disagreement blocks in additional Super5 runs. Pass one `--alternative file.afa` per run. Each affected sequence pair must retain or increase its agreement with the guide. This check uses sequence alignments only. Reference Q and TC can be measured separately on a benchmark.

For the default preserving workflow, supply raw FASTA with `--input`, `--muscle` and `--threads`. When every adjacent pair of Super5 columns is ordered by residues in at least one sequence, the tool can write that alignment directly. The same shortcut applies to the pair policy when all supplied alternatives are byte-identical to Super5.

An optional second refinement uses MAFFT L-INS-i as an independent guide. It combines two columns only if they can be merged without separating any existing residue pair and MAFFT supports **every** new pair. It runs MAFFT only for alignments whose residue order leaves room for a merge. Use `--mode align` or `--mode super5`. The latter starts with the preserving Super5 workflow.

```bash
python3 tools/super5_quality/independent_columns.py --input proteins.fa --mode super5 --muscle /path/to/muscle --threads 32 --output refined.afa
```

To refine a saved alignment, replace `--mode super5` with `--base saved.afa`. Supplying the original `--input` reproduces its sequence order during guide generation. Existing guide alignments can also be used with `refine.py base.afa guide.afa output.afa --unanimous`. Each additional `--witness other.afa` requires every new pair to agree in that guide too.

---

## License & Citation

This software is distributed under the **GNU General Public License v3.0** (see [`LICENSE`](LICENSE)).

If you use MUSCLE5 in your research, please cite:

> Edgar, R. C. (2022). Muscle5: High-accuracy alignment ensembles enable unbiased assessments of sequence homology and phylogeny. *Nature Communications*, **13**, 6968. https://doi.org/10.1038/s41467-022-34630-w

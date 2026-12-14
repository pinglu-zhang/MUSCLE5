# SuperMUSCLE — Million-Scale High-Accuracy Multiple Sequence Alignment

**SuperMUSCLE continues development of [MUSCLE5](https://github.com/rcedgar/muscle), the multiple sequence alignment software by Robert C. Edgar ([upstream starting commit](https://github.com/rcedgar/muscle/commit/29aa0671d0e46c862457749c7f2d87f29007b8eb)).** It combines **sparse homology-graph-guided progressive alignment**, SIMD/OpenMP CPU and streaming ensemble optimizations, and an opt-in, **bit-for-bit identical (`SHA-256` exact)** hardware-adaptive CUDA GPU backend packaged into a single Linux executable.

## Key Features

- **Sparse Homology-Graph-Guided Alignment (`src/`)**: Unifies length-normalized self-excluding k-mer retrieval (`USorter::SearchSeqTopKNormalizedExcludeSelf`), bounded sparse star clustering (`Super4::ClusterSparseStars`), dual-regime sparse guide trees with sparse biased UPGMA (`MakeSparseGuideTree` / `RunSparseBiasedUPGMA`), graph-guided progressive pair selection (`PProg::SelectGuidePairs`), shared-column refinement (`PProg::RefineProteinGroups`), two-stage member re-homing (`UClust::RefineMemberPaths`), and annotation-free multi-domain length safeguards.
- **High-Throughput CPU Core & Ensemble Engine**: Features rolling/SIMD-vectorized Pair-HMM with guarded diagonal banding, transposed and AVX2-blocked sparse consistency, wavefront progressive joins, lossless streaming FASTA projection, and parallel EFA loading / streaming `-maxcc` / atomic `-letterconf`.
- **Single Unified Executable (`bin/supermuscle`, with `bin/muscle` compatibility symlink)**: Runs on CPU by default with zero NVIDIA driver or CUDA toolkit runtime dependencies (`libcudart_static` is linked statically and deferred via `gpu/on_demand.ld`). Pass `-gpu` to enable hardware-adaptive CUDA acceleration across NVIDIA GPUs (`sm_75` through `sm_120`, auto-detected locally or built via `PORTABLE=1`).
- **100% Byte-for-Byte CPU/GPU Reproducibility**: Every GPU kernel—pair-HMM posteriors, sparse probability consistency, k-mer indexing, centroid/star clustering, sparse guide scoring, profile-profile wavefront alignment, member refinement, and streaming transitive projection (including FUSE-safe ordered fallback)—reproduces the CPU reference result bit-for-bit (`SHA-256` identical FASTA output).
- **Full Workflow & Alphabet Coverage**:
  - **Algorithms**: `-align` (all-pairs ProbCons consistency + iterative refinement) and `-super5` (large- and million-scale stratified clustering + progressive alignment + streaming `TransAln`).
  - **Alphabets**: Protein (`ALPHA_Amino`) and nucleotide (`-nt`, 8-mer `USorter` + nucleotide PairHMM).
  - **Ensembles & Perturbations**: Full support for `-perturb`, `-perm`, `-stratified`, `-diversified`, `-replicates`, `-hmmin`, `-maxcc`, and `-letterconf`.
- **Adaptive Workload & Hardware Planning**: Automatically estimates dynamic-programming cell workload before initializing the CUDA context, and queries live device SM count, L2 cache, and free VRAM to scale tiling, worker concurrency, and memory budgets continuously across workstation and datacenter GPUs.

---

## Building from Source (Linux x86_64)

### Requirements

- **OS / CPU**: Linux x86_64 with `AVX2` and `FMA` instruction support
- **Host Toolchain**: `GCC` (tested with GCC 9.4+), `GNU Make`, `GNU ld`, `GNU patch`, `sed`
- **CUDA Toolchain** *(optional, for unified CPU+GPU binary)*: CUDA Toolkit 12.x (`nvcc` and `libcudart_static`)

### Build Commands

```bash
# Unified CPU + GPU executable (auto-detects local GPU arch via nvidia-smi)
make -j16 CUDA_HOME=/usr/local/cuda

# Distributable multi-architecture fatbin (sm_75 through sm_120 + PTX)
make -j16 PORTABLE=1

# Pure CPU executable (no CUDA Toolkit required)
make -j16 CPU_ONLY=1

# Install bin/supermuscle (and muscle compatibility symlink) to /usr/local/bin
make install PREFIX=/usr/local

# Clean build artifacts
make clean
```

---

## Usage

### Protein, Nucleotide, and Ensemble Alignment

CPU execution is the default; add `-gpu` (and optionally `-gpu_device N`) to offload eligible stages to CUDA:

```bash
# Standard alignment (-align)
./bin/supermuscle -align proteins.fa -threads 32 -output aligned.afa
./bin/supermuscle -align proteins.fa -threads 32 -gpu -output aligned.afa

# Large- and million-scale superfamily alignment (-super5)
./bin/supermuscle -super5 superfamily.fa -threads 32 -gpu -output aligned.afa

# Nucleotide alignment (-nt) and multi-GPU device selection (-gpu_device)
./bin/supermuscle -super5 sequences_nt.fa -nt -threads 32 -gpu -gpu_device 0 -output aligned_nt.afa

# Stratified / diversified alignment ensembles and streaming MaxCC / LetterConf
./bin/supermuscle -align proteins.fa -stratified -threads 32 -gpu -output ensemble.efa
./bin/supermuscle -maxcc ensemble.efa -threads 32 -output maxcc.afa
./bin/supermuscle -letterconf ensemble.efa -threads 32 -output letterconf.afa
```

A `./bin/muscle` compatibility symlink pointing to `supermuscle` is created automatically for existing scripts and pipelines. Run `./bin/supermuscle -h` for the full command-line summary, or see [`gpu/README.md`](gpu/README.md) for GPU architecture details, multi-arch builds, and verification options. Upstream reference documentation: [MUSCLE5 manual](https://drive5.com/muscle5/manual).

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
python3 tools/super5_quality/independent_columns.py --input proteins.fa --mode super5 --muscle /path/to/supermuscle --threads 32 --output refined.afa
```

To refine a saved alignment, replace `--mode super5` with `--base saved.afa`. Supplying the original `--input` reproduces its sequence order during guide generation. Existing guide alignments can also be used with `refine.py base.afa guide.afa output.afa --unanimous`. Each additional `--witness other.afa` requires every new pair to agree in that guide too.

---

## License & Citation

This software is distributed under the **GNU General Public License v3.0** (see [`LICENSE`](LICENSE)).

SuperMUSCLE builds upon upstream MUSCLE5. If you use SuperMUSCLE in your research, please cite MUSCLE5 (and the forthcoming SuperMUSCLE manuscript):

> Edgar, R. C. (2022). Muscle5: High-accuracy alignment ensembles enable unbiased assessments of sequence homology and phylogeny. *Nature Communications*, **13**, 6968. https://doi.org/10.1038/s41467-022-34630-w

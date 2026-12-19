# User Guide

This guide covers everyday usage of **SuperMUSCLE** from small gene families (`~10` sequences) to million-scale protein/nucleotide superfamilies (`1,000,000+` sequences).

---

## 1. Choosing Between `-align` and `-super5`

SuperMUSCLE provides two core alignment algorithms:

| Algorithm | Best Input Size | How It Works | Typical Use Case |
| :--- | :--- | :--- | :--- |
| **`-align`** | `2` to `~500` sequences (up to `~1,000` with GPU) | All-pairs Pair-HMM posteriors + ProbCons consistency + iterative refinement | Maximum accuracy on small/medium alignments, structural benchmarks, single-gene families |
| **`-super5`** | `~500` to `1,000,000+` sequences | Stratified sparse homology-graph clustering + progressive cluster alignment + streaming projection | Viral/bacterial superfamilies (e.g., RdRp, Pfam, 16S), ultra-large phylogenetic datasets |

> **Tip**: You can also let `-align` switch automatically to `-super5` above a threshold with `-minsuper N` (e.g., `-align input.fa -minsuper 500 -output aln.afa`).

---

## 2. Core Alignment Recipes

### Standard Alignment (`-align`)

```bash
# CPU (default)
supermuscle -align proteins.fa -threads 16 -output aligned.afa

# With CUDA GPU acceleration
supermuscle -align proteins.fa -threads 16 -gpu -output aligned.afa
```

### Large- & Million-Scale Alignment (`-super5`)

```bash
# CPU (10k–1M+ sequences)
supermuscle -super5 superfamily.fa -threads 32 -output aligned.afa

# With CUDA GPU acceleration (recommended for >= 5,000 sequences)
supermuscle -super5 superfamily.fa -threads 32 -gpu -output aligned.afa

# Select a specific GPU on a multi-GPU server
supermuscle -super5 superfamily.fa -threads 32 -gpu -gpu_device 1 -output aligned.afa
```

### Nucleotide Sequences (`-nt`)

SuperMUSCLE automatically detects protein sequences by default. For DNA/RNA inputs, explicitly pass `-nt`:

```bash
supermuscle -align dna.fa -nt -threads 16 -output dna_aligned.afa
supermuscle -super5 rna_16s.fa -nt -threads 32 -gpu -output rna_16s_aligned.afa
```

### Quiet Mode & Detailed Run Logs (`-quiet`, `-log`)

```bash
# Suppress progress bar and banner on stderr, write full stats to run.log
supermuscle -super5 superfamily.fa -threads 32 -gpu -quiet -log run.log -output aligned.afa
```

---

## 3. Input & Output Guidelines

### Input FASTA Requirements
- Standard multi-FASTA format (`>seq_id optional description` followed by sequence lines).
- **Unique sequence IDs**: `-super5` requires unique sequence labels (`Duplicate label` triggers a fatal error). Ensure all FASTA headers have unique first tokens before aligning.
- **Uncompressed FASTA**: SuperMUSCLE reads plain FASTA directly. If your input is `.gz` or `.zst`, decompress it first (or pipe via process substitution / temporary file).
- **Exact duplicate sequences**: Automatically dereplicated internally during alignment and cleanly re-inserted into the final aligned FASTA (`Derep X uniques, Y dupes`).

### Output Format
- Aligned FASTA (`.afa`): Every sequence has identical aligned length, with `-` representing gaps.
- Sequence order defaults to tree/cluster order unless `-input_order` is requested where supported.
- All runtime progress and warnings go to `stderr` (never polluting `stdout` or the `-output` file).

---

## 4. Key Command-Line Options Reference

### Main Commands

| Option | Description |
| :--- | :--- |
| `-align <FASTA>` | High-accuracy all-pairs consistency alignment (small/medium inputs) |
| `-super5 <FASTA>` | Scalable sparse-graph clustering + progressive alignment (large/million-scale inputs) |
| `-maxcc <EFA \| LIST>` | Extract highest expected pairwise consensus replicate (positive BLOSUM62-weighted) |
| `-letterconf <EFA>` | Compute per-letter confidence (`0`–`9`) against `-ref <AFA>` |
| `-disperse <EFA>` | Measure dispersion across an alignment ensemble |
| `-resample <EFA>` | Resample columns with replacement from an EFA ensemble |
| `-addconfseq <EFA>` | Append 2-row column confidence digits (`00`–`++`) to each EFA replicate |
| `-efa_explode <EFA>` | Split an EFA file into individual `.afa` files |
| `-fa2efa <LIST>` | Combine `.afa` filenames listed in `<LIST>` into one `.efa` file |
| `-version` | Print SuperMUSCLE version and build timestamp |
| `-h`, `--help` | Print command-line usage summary |

### Common Alignment & Runtime Options

| Option | Default | Description |
| :--- | :--- | :--- |
| `-output <FILE>` | *(required)* | Output aligned FASTA (`.afa`) or Ensemble FASTA (`.efa`); supports `@` placeholder for per-replicate output |
| `-threads <N>` | All cores | OpenMP CPU worker thread count |
| `-gpu` | Off (CPU) | Enable bit-exact CUDA GPU acceleration (`-align` and `-super5`) |
| `-gpu_device <ID>` | `0` | CUDA GPU device index (0-based) |
| `-nt` / `-amino` | Auto (protein) | Force nucleotide (`-nt`) or amino acid (`-amino`) alphabet |
| `-perm <PERM>` | `none` | Guide-tree joining permutation: `none`, `abc`, `acb`, `bca`, or `all` (with `@` in `-output`) |
| `-perturb <SEED>` | `0` | HMM parameter perturbation seed (`0` = unperturbed default; `1, 2, ...` = perturbed) |
| `-hmmin <FILE>` | Built-in | Custom Pair-HMM parameter file |
| `-stratified` | Off | (`-align`) Generate stratified ensemble (`4 × replicates`, one per guide-tree permutation) |
| `-diversified` | Off | (`-align`) Generate diversified ensemble (random permutations & HMM perturbations) |
| `-replicates <N>` | `4` / `100` | (`-align`) Replicate count for `-stratified` (per perm) or `-diversified` |
| `-consiters <N>` | `2` / `3` | Number of consistency iterations |
| `-refineiters <N>` | `100` | Maximum iterative refinement steps |
| `-log <FILE>` | None | Write detailed runtime, memory, and GPU transfer telemetry log |
| `-quiet` | Off | Suppress banner, progress bar, and non-fatal stderr output |

---

## 5. Performance Tips

- **Threads on CPU**: Use `-threads 16` to `-threads 64` depending on physical cores. On very large multi-socket servers (e.g., 128–256 cores), `32`–`64` threads often yields higher throughput than saturating all hyperthreads due to NUMA/memory bandwidth.
- **Threads with `-gpu`**: Pair `-gpu` with `16`–`32` CPU threads (`-threads 16` or `32`) so host-side clustering, traceback, and streaming FASTA writing keep pace with the GPU.
- **Running Multiple Replicates**: When generating a 25-replicate `-super5` ensemble on a multi-GPU node, run **1 replicate per GPU in parallel** rather than running sequentially (see [Perturbation Ensembles](ENSEMBLES.md) and [CUDA GPU Guide](GPU_GUIDE.md)).

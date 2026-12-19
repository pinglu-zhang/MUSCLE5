# Perturbation Ensembles, MaxCC & Downstream Phylogenetics

A single multiple sequence alignment can mask deep alignment uncertainty and induce falsely overconfident phylogenetic splits. Like MUSCLE5, **SuperMUSCLE** generates **stratified perturbation ensembles** by systematically varying:

1. **Guide-tree joining permutations (`-perm`)**: `none`, `abc`, `acb`, `bca`
2. **Pair-HMM parameter perturbation seeds (`-perturb`)**: `0` (unperturbed), `1, 2, 3, ...`

---

## 1. Generating Ensembles with `-align` (Small to Medium Datasets)

### Stratified Ensemble (Default: `4 × 4 = 16` Replicates)

```bash
# Single combined Ensemble FASTA (.efa) file
supermuscle -align proteins.fa -stratified -threads 16 -gpu -output ensemble.efa

# Custom replicate count per permutation (e.g. 4 × 6 = 24 replicates)
supermuscle -align proteins.fa -stratified -replicates 6 -threads 16 -gpu -output ensemble_24.efa

# Write separate per-replicate .afa files using the '@' placeholder
supermuscle -align proteins.fa -stratified -threads 16 -gpu -output reps/aln_@.afa
```

### Diversified Ensemble (Default: `100` Replicates)

```bash
supermuscle -align proteins.fa -diversified -replicates 100 -threads 16 -gpu -output diversified.efa
```

---

## 2. Generating Ensembles with `-super5` (10k–1M+ Sequences)

`-super5` writes individual `.afa` files rather than `.efa` archives (keeping memory bounded on ultra-large datasets).

### Using `-perm all` (4 Replicates per Seed)

```bash
# Produces reps/aln_none.1.afa, aln_abc.1.afa, aln_acb.1.afa, aln_bca.1.afa
mkdir -p reps
supermuscle -super5 superfamily.fa -perm all -perturb 1 -threads 32 -gpu -output reps/aln_@.afa
```

### Standard 25-Replicate Stratified Ensemble (`p25`)

The standard 25-replicate stratified ensemble used in large-scale phylogenetic uncertainty audits consists of `none.0` (unperturbed) plus 4 permutations (`none`, `abc`, `acb`, `bca`) × 6 HMM seeds (`1..6`):

```bash
#!/usr/bin/env bash
set -euo pipefail
mkdir -p reps

# 1. Unperturbed baseline (none_0)
supermuscle -super5 superfamily.fa -perm none -perturb 0 -threads 32 -gpu -output reps/none_0.afa

# 2. 6 perturbation seeds × 4 guide-tree permutations = 24 replicates
for seed in 1 2 3 4 5 6; do
    supermuscle -super5 superfamily.fa -perm all -perturb "$seed" \
        -threads 32 -gpu -output "reps/@.afa"
done

# Record all 25 alignment paths for streaming -maxcc or SuperPhylo
ls reps/*.afa > replicate_paths.txt
```

> **Tip**: On a multi-GPU node, launch different seeds concurrently across GPUs with `-gpu_device 0`, `-gpu_device 1`, etc. (see [CUDA GPU Guide](GPU_GUIDE.md)).

---

## 3. Selecting the Best Alignment (`-maxcc`)

SuperMUSCLE implements **bounded-memory streaming `-maxcc`** using positive BLOSUM62-weighted expected pairwise consensus (CC). It accepts either an `.efa` file **or a plain text file listing one `.afa` path per line** (ideal for large `-super5` ensembles):

```bash
# From an .efa archive (from -align)
supermuscle -maxcc ensemble.efa -threads 32 -output maxcc.afa

# From a file list of .afa paths (from -super5)
supermuscle -maxcc replicate_paths.txt -threads 32 -output maxcc.afa
```

Example terminal summary:

```text
CC min 0.9697, avg 0.9728, max 0.9744, best none.0
```

> **Note**: `-maxcc` expects at least 2 replicates in an EFA file (starting with `<replicate_name`) or a text file containing one `.afa` path per line. Passing a single plain `.afa` file will fail because it is parsed as a path list.

---

## 4. Evaluating Ensemble Uncertainty & Confidence

```bash
# Measure overall alignment dispersion across an EFA ensemble
supermuscle -disperse ensemble.efa

# Compute per-letter confidence (0..9) for a reference alignment against an EFA ensemble
supermuscle -letterconf ensemble.efa -ref maxcc.afa -threads 32 -output letterconf.afa

# Export color-coded HTML or Jalview feature annotations
supermuscle -letterconf ensemble.efa -ref maxcc.afa -html aln_lc.html -jalview aln_lc.features

# Add two column-confidence digit rows (00..++) to every replicate in an EFA
supermuscle -addconfseq ensemble.efa -output ensemble_cc.efa

# Resample columns with replacement (bootstrap-style ensemble)
supermuscle -resample ensemble.efa -maxgapfract 0.5 -minconf 0.5 -output resampled.efa

# Convert between per-file FASTA and combined EFA
supermuscle -fa2efa replicate_paths.txt -output combined.efa
supermuscle -efa_explode ensemble.efa
```

---

## 5. Connecting to Downstream Phylogenetics (`SuperPhylo`)

For large-scale phylogenetic reconstruction (`1,000` to `500,000+` sequences), **[SuperPhylo](https://github.com/pinglu-zhang/SuperPhylo)** automates the entire perturbation workflow around SuperMUSCLE:

```bash
# End-to-end: FASTA -> 25x SuperMUSCLE -> streaming gap90 trim -> SuperFastTree -> SuperMRE (Proj20) -> EBC diagnostics & iTOL
superphylo run -i superfamily.fa -o phylo_out --gpus 0,1,2 -t 16 --tax taxonomy.tsv
```

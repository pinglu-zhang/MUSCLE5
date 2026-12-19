# Optional Super5 Column Refinement Tools

The Python scripts in this directory are optional post-processing utilities for small-to-medium alignments. They merge compatible `-super5` columns using an independent guide alignment (such as `-align` or MAFFT L-INS-i) while preserving existing residue pairs by default.

> **Note**: These tools are **not** part of the standard large-scale `-super5` pipeline and are intended only for datasets small enough to run an `-align` or MAFFT guide alignment.

## Usage

### 1. Guide-Preserving Super5 Refinement (`super5_quality.py`)

Merge compatible Super5 columns guided by a standard `-align` output on the same sequences:

```bash
python3 tools/super5_quality/super5_quality.py \
  --base super5.afa \
  --guide align.afa \
  --output refined.afa
```

The `--policy pair` option additionally evaluates disagreement blocks across extra Super5 replicates passed via `--alternative file.afa`, retaining only merges that maintain or increase agreement with the guide. Supply raw FASTA with `--input`, `--muscle`, and `--threads` to generate alignments automatically.

### 2. Independent MAFFT-Guided Refinement (`independent_columns.py`)

Uses MAFFT L-INS-i as an independent guide and merges two columns only if no existing residue pair is separated and MAFFT supports every new pair:

```bash
python3 tools/super5_quality/independent_columns.py \
  --input proteins.fa \
  --mode super5 \
  --muscle /path/to/supermuscle \
  --threads 32 \
  --output refined.afa
```

To refine a saved alignment, replace `--mode super5` with `--base saved.afa`. Existing guides can also be applied directly with `refine.py base.afa guide.afa output.afa --unanimous` (optionally adding `--witness other.afa`).

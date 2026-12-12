# Super5 ensemble quality check

`ensemble_quality.py` consumes four or more full-length alignments of the same
input and writes a corrected MSA plus paired tree inputs. It uses Python 3
and NumPy on the CPU. No change to the single-run Super5 interface is needed.

## Input contract

Run `python3 ensemble_quality.py OUTPUT REFERENCE REPLICATE1 REPLICATE2 REPLICATE3`
with a new output directory. The first file supplies the starting alignment
and participates once in the vote. It must be a prediction. No benchmark
truth, annotations or tree should be supplied. Each FASTA header must be
unique, and the label sets and ungapped rows must match across files. The
program accepts dots and dashes as input gaps, outputs uppercase residues
and uses the original row order. Repeated identical predictions effectively
give that placement extra weight. Check for repeated outputs before running.

## Method

Each alternate column nominates a reference column with the highest Dice
overlap of residue identities, where identity means row label and ungapped
offset. A tie abstains. For each residue, the original column receives one
vote, and each nomination contributes its overlap score. A dynamic program
maximizes the sum of these weights within each row under strict column order.
The original path remains feasible. In columns with less than 10% occupancy,
a residue sharing that column with others is separated if no alternate
alignment places it with any of those same residues. This can increase width.
Strict single-column accuracy can be strongly influenced by singletons.

For both the initial and corrected MSA, the same unmodified input panel
supplies residue confidence. A residue receives a vote if its column mates
map to a strict majority column in a panel alignment and the residue itself
maps there. The denominator includes the residue itself. Each test alignment
contributes at most one vote. The corrected MSA is never added as an extra
vote. With four inputs, LC30 requires at least two votes. With sixteen, it
requires five. These two panel sizes need separate validation.

## Outputs

- `alignment.afa` contains the complete corrected MSA. Use this file to check
  residue conservation, Q and TC.
- `baseline/gap90.afa` and `consensus/gap90.afa` retain columns occupied by
  at least 10% of rows in the starting and corrected alignment respectively.
- `baseline/lc30_gap90.afa` and `consensus/lc30_gap90.afa` mask individual
  residues below 30% confidence before applying the same column rule.
- `summary.json` records alignment sizes and moved residues. Check
  `empty_rows` for each tree input before comparing trees on a fixed leaf
  set. Tree inference and scoring are separate from this tool.

Column intersections are stored sparsely. The placement step retains state
proportional to the number of residues times the panel size. Its transition
cost is quadratic in panel size. Large panels may require substantial RAM.

Run `python3 -m unittest test_ensemble_quality` from this directory. Set
`MUSCLE_BIN` to an absolute CPU binary path to compare per-residue confidence
symbols against the native implementation.

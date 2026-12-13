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
The original path remains feasible.

A second pass preserves the first placement in sparse columns and in
columns that already pass the LC30 and Gap90 filters. Within the remaining
well-covered columns it reweights alternate votes by the square root of
their Dice scores and repeats the ordered placement. This reduces the
disadvantage of partial overlap in columns with conflicting predictions.
The first-pass path is always available. Confidence is recomputed after
refinement, so additional columns can qualify for the filtered tree input.

A local pass considers only disagreements that the ordered passes
left in their original reference positions. Both the current and proposed
columns must have at least 10% coverage and be outside the current LC30
plus Gap90 backbone. A strict majority of the alternate alignments must
nominate the new position. For each candidate, count its matching column
mates across those alternates, excluding the residue itself. Only a strict
increase warrants a move. Staying inside the original neighbours makes
each move reversible. Revert conflicting moves and then recheck any
changes to column eligibility until the filtered backbone is preserved.

One further pass checks consecutive positions in covered columns.
It groups residues that share a column in every alternate and looks for
a destination holding a strict majority of each group. A move needs at
least one current partner in an alternate. Each alternate must predict
both more partners and a larger fraction of partners at the destination.
Only maximal consecutive runs in a row with at least one blocked single
move are eligible. The destinations must increase strictly and lie between
the two outside neighbours. A run is reversed as a unit if it changes
the coverage boundary or the positions retained by LC30 plus Gap90.
Recheck after every batch of reversals. This pass can change Gap90 alone.

For columns with less than 10% occupancy, collect residues that share a
column in every alternate. If a strict majority of this group already sits
at one sparse position in the current alignment, consider moving the
outliers there. Require at least one existing link to a current column mate
and a strict increase in both the count and fraction of supported mates
in each alternate. Count current mates without the residue itself. Reject
crossings and moves that could raise occupancy to 10%.

With three or more alternates, some outliers have no proposed change
because one alternate places a member elsewhere. For these residues,
repeat the nomination while leaving out one alternate at a time. All
proposals for a different site must name the same destination. The
destination must already form one group under the partition rules below.
Check for existing links and improved support using all alternates,
including the one left out of the nomination.

Within each sparse column, connect residues that share a column in any
alternate. Start with the resulting connected components. A single link
can bridge two otherwise distinct groups. Split a component further only
when one of two tests succeeds. In the first, a strict majority of alternates
must reproduce both its entire partition and the same complete
multi-residue subgroup. For example, if two of
three alternate predictions group AB and CD separately, an ABCD bridge
in the third prediction need not override them. If they agree on AB but
disagree on the remaining members, keep the connected component intact.

The second test applies only if every member maps to a sparse column
in every alternate. A strict majority must reproduce the same entire
partition, which must include a group with at least two members.
Each multi-member group must cover more than half of its alternate
column in a prediction supporting that partition. Different predictions
may supply the evidence for different groups. A singleton needs a
strict majority of all alternates that both place it alone in a whole
column and support the same partition.

Group labels depend on the first member in row order, so different
column numbers in a replicate do not change this test.

Before writing the final groups, recheck the sparse moves with
partners counted inside these groups. Consider only moves between two
different columns that both split. A move must still pass the alternate
support checks. Project each proposed move back onto the original column
indices and recheck order, crossings and the 10% coverage boundary.
Rebuild the sparse groups after each set of moves. A new separation may
expose a move that was blocked by an unrelated group in the previous pass.
During this recheck each residue may move only once. Stop when no unused
move is available. Each pass recomputes the groups and checks all sparse
positions, so a long chain of dependencies can increase running time.

Place the resulting groups next to one another by decreasing size, using
original row order to resolve ties. This can increase alignment width.

Check once for missed links between intact multi-member groups. A
strict majority of alternates must place the entire pair in one sparse
column, where it must account for more than half of the members.
Only accept a unique legal partner in both directions. Move the smaller
group to the larger one if the original neighbouring positions allow
it, keeping the earlier column for ties. If necessary try moving the
other group. Reject both moves when two simultaneous placements cross.
This can reduce the width. A group must contribute more than a quarter
of a supporting column for it to be the larger partner, so at most three
possible larger partners need comparison per alternate column.

Finally, look for an entry assigned to the wrong sparse group. Moving
it must leave two groups with at least two members each before counting
the moved entry. A strict majority of the alternates must reproduce the
entire destination with its new member and no others. At least one of
those same alignments must also reproduce the exact source remainder.
The destination must stay sparse. Apply only order-preserving moves
between uncontested columns and withdraw any that cross in the same row.
This pass preserves the width but may change the number of aligned pairs.

Report exact multi-residue columns separately to assess how much of a
TC gain comes from singletons. The sparse pass preserves both filtered
tree inputs relative to the start of that pass. A later topology analysis
using gap runs in the full MSA must still be repeated on the new alignment.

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
- `summary.json` counts moves before splitting columns and records sizes. Check
  `empty_rows` for each tree input before comparing trees on a fixed leaf
  set. Tree inference and scoring are separate from this tool.

Column intersections are stored sparsely. Each placement pass retains state
proportional to the number of residues times the panel size. Its transition
cost is quadratic in panel size. The local pass can add confidence
evaluations. Each rollback removes at least one move. The sparse pass
stores only links between consecutive members of a sorted group, avoiding
a dense all-pairs graph. Comparing partitions takes time linear in sparse
positions per pair of alternates after grouping. Large panels may require
substantial RAM.

Run `python3 -m unittest test_ensemble_quality` from this directory. Set
`MUSCLE_BIN` to an absolute CPU binary path to compare per-residue confidence
symbols against the native implementation.

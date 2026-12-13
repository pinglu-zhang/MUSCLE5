# Reconciling two unrooted trees with a complete alignment

Run the CPU ensemble correction first. Use the two filtered alignments in
the same output's `consensus` directory. Build the primary tree from
`lc30_gap90.afa` and the second tree from `gap90.afa` using identical
model, support and precision settings. Retain both original trees.

With Python 3.10 or newer, put the two trees in one text file, one
complete Newick per line, primary first. The second input is the
complete, unmasked `alignment.afa` from the same ensemble correction.
The input order matters. For example, if both tree files are single
lines, the following commands create the pair and a proposed topology.

```bash
printf '%s\n' "$(cat primary.nwk)" "$(cat gap.nwk)" > trees.nwk
python3 tree_consensus.py trees.nwk alignment.afa topology.nwk
```

The interface now takes the tree pair and the alignment together.
Previously each tree occupied one file argument. For Python callers,
use `reconcile((primary_text, secondary_text), occupancy(alignment_path))`
where `alignment_path` is a `pathlib.Path`. The same return value from `occupancy`
can be reused across tree searches on this exact alignment.

Both trees must be fully resolved and unrooted, with a three-way root,
distinct leaf labels, matching leaf sets and a numeric support value
in [0, 1] on each internal edge. The parser handles
the standard VeryFastTree format, including quoted labels, and rejects
comments, multifurcations and trees without support. The destination must
be a new file. There are no fitted parameters or reference trees.

The alignment reader uses complete FASTA headers as leaf names. It
expects one row per leaf, equal widths, letters and gaps (`-` or `.`).
Rows may wrap or appear in any order.

## Support comparisons

The program keeps all shared splits. These splits partition the remaining
disagreements into regions with matching boundaries and equal numbers of
internal edges. First choose one resolution of each region. Sort its local supports.
To start with the secondary resolution, its support must be at least as
high at every rank and strictly higher at some rank.

The ranking alone does not tell us whether support shifted away from
splits separating many groups. Collapse each shared subtree bordering the
region to one terminal. A binary region with m internal splits has k = m + 3
terminals, counting the group outside the region. For a split separating
s terminals from the remaining k - s, there are s × (k - s) terminal
pairs on opposite sides. Weight that split's support by this count and
divide the sum by the total weight for that resolution. This gives each
boundary group equal status regardless of the number of leaves it contains.
A pair can cross several splits.

Use the primary resolution when the secondary weighted mean is lower
or the rank check fails. Otherwise start with the secondary resolution.

Then check individual edges once against this initial topology. There
are two possible alternative connections among the four subtrees around
an internal edge. Look up both alternatives in the other input tree.
Replace the edge only if an alternative occurs with strictly higher
support. A fully resolved tree can contain at most one of the two.
For a single disagreement, equal support keeps the primary connection.

Two adjacent edges can also block each other's replacement. Collapse
the branches around the pair to five terminals. There are two ways to
pair the four end terminals across the middle so that each new split
conflicts with both current ones. Test these pairs against the other
tree. A joint replacement requires all of the following.

- At least one of the two current supports is reported as zero.
- Both alternative splits occur in the other tree with positive support.
- The larger of the two alternative supports is at least as large as the
  larger current support.

In a second pattern, the first alternative conflicts with just one
old split, while the second alternative conflicts with both. Check the
two orders separately. Again at least one old support must be zero
and both alternatives must have positive support. If the first
replacement already wins on its own, require the second to improve
on the other old split. Otherwise the second must match or exceed
the larger original support. This permits two dependent changes when
neither would qualify on its own.

These conditions apply only to local two-edge proposals. A zero is a
reported numerical value. Rounding and the support estimator can both
affect its interpretation.

Evaluate single and paired replacements against the same initial
topology. Within each region, alternatives come from one tree and are
mutually compatible. A single replacement may also start a paired change.
Count each removed and introduced split once and verify that both
sets have the same size. Shared boundaries stay fixed. There are a constant
number of local alternatives per edge. The procedure does not iterate
after applying the replacements.

The two sets of local support values can have different calibration.
Retain the two input trees as controls. These support comparisons do not
provide a new measure of branch confidence.

## Evidence from gap intervals

For each remaining conflict, consider the two ways to reconnect the
four subtrees around one internal edge. A proposed replacement must
occur with positive support in the other input tree. Shared splits
are fixed.

For this step, every column of the complete alignment is a binary
character. Only presence or absence matters. Use the Fitch rule within
each of the four subtrees. At a join take the intersection of state
sets if it is nonempty, otherwise take their union. A column can support
a resolution only if the four resulting sets are unambiguous, two
present and two absent. It supports the split grouping equal states.
A consecutive run of the same four states counts once. Reversing
which pair is present starts a new run. Ambiguous positions interrupt
a run.

A proposed split needs more runs than the other two resolutions
combined. Retain the current edge if it has any supporting run or if
the new majority would disappear after removing one supporting run.
Also retain both edges whenever two proposals touch the same internal
node. This adjacency check includes proposals vetoed by evidence for
the old edge. All decisions use the same starting topology.

## Checking observed characters

A gap-based exchange must also pass a check of the letters in the complete
alignment. In this check a gap is missing data, each letter is a separate
state, and case is ignored. A column with fewer than four observed entries
cannot favor a unique pairing of four sides and is skipped. For each side
compute Fitch sets. Combine sets by intersection when they overlap, or
by union with a cost of one change when they do not. For each of the three
resolutions count changes at the three joins connecting the four sets.
One column votes if a single resolution requires strictly fewer changes
than both others. Ties do not vote. Keep the old edge if either the
current resolution or the third resolution receives more votes than
the other two combined. A third resolution with majority support
contradicts the proposed exchange. It does not supply a new split.
Ties leave the gap decision unchanged.

A second use of the same votes concerns edges
with no confirming interval for the current split. When there are no gap
witnesses for any resolution or the alternative leads by exactly one
run, a strict majority of the informative character columns can support
that alternative. It must still occur in the other tree with positive
support. With no gap witnesses, all four boundary groups
must be present in both input trees. The internal structure within
a boundary group can differ. An adjacent gap proposal blocks the extra exchange. Reject both
when two new character proposals are adjacent.

A separate tie occurs when both trees report zero support for different
resolutions of the same four boundary groups. Both splits must actually
be present in their respective inputs. Use the strict majority of the
informative character votes to break that tie. The gap intervals cannot
break it. When neither competing edge wins the vote, retain the current
connection. This test does not admit a zero score against a positive one.

Use the original object returned by `occupancy` when calling `reconcile`.
A plain dictionary of integer presence masks has no observed letters and
can only exercise the gap check. The loader stores one 32-bit lane per
row and site with at least four observations for the character pass. This
can use substantially more memory and time than checking gap runs alone.

The implementation represents states as bit masks and discards
subtree messages outside paths to eligible conflicts. Memory for
the gap masks grows with the number of rows times the full alignment
width in bits. Long runs can contain correlated positions, and gap
patterns can reflect alignment error. The two supporting trees and the
complete alignment are related observations.

A change in the complete alignment can alter the proposed topology
even when both filtered matrices and both original trees are identical.
Recompute the local check whenever the complete alignment changes.
The printed `local` count is the number of exchanges made by this
interval check. The `changed` count compares the final topology with
the original primary tree. The `replaced` count refers to the regions
changed by the earlier support comparison.

## Output and verification

The output records topology only. Re-estimate branch lengths and supports
from the primary alignment if they are needed. In the tested VeryFastTree
build, use the original model, precision and thread settings with
`-intree topology.nwk -nome -mllen` and a new output file. Compare the
result's leaf set and nontrivial splits with the proposed topology before
using any branch lengths. Re-estimating lengths adds work beyond the two
initial tree searches. Changes in support or topology across repetitions
should be reported separately.

Run `python3 -m unittest test_tree_consensus` from this directory for
parser, compatibility, support, interval and topology tests.

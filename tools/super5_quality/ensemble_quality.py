"""Correct a Super5 ensemble and prepare paired Gap90 and LC30 + Gap90 alignments.

The first alignment supplies the reference coordinate system. Include it
exactly once in the panel. Replicates may order the same labels differently.
Requires Python 3 and NumPy. No reference truth or tree is used.
"""
import argparse
import json
from pathlib import Path

import numpy as np


class Alignment:
    """Store one column number per residue, indexed by label and residue offset."""

    def __init__(self, labels, sequences, columns, width):
        self.labels = labels
        self.sequences = sequences
        self.columns = columns
        self.width = width
        self.offsets = np.cumsum([0] + [len(s) for s in sequences])
        self.occupancy = np.bincount(columns, minlength=width)

    @classmethod
    def read(cls, path, reference=None):
        rows = {}
        width = None

        def save(name, row):
            nonlocal width
            if width is None:
                width = len(row)
            if not name or name in rows or len(row) != width:
                raise ValueError(f"Missing label, duplicate label or unequal widths in {path}")
            seq = row.translate(None, b"-.").upper()
            if not seq or not seq.isalpha():
                raise ValueError(f"Empty or invalid ungapped row {name!r} in {path}")
            vec = np.frombuffer(row, np.uint8)
            cols = np.flatnonzero((vec != 45) & (vec != 46))
            rows[name] = (bytes(seq), cols.astype(np.int32))

        name = None
        row = bytearray()
        with path.open("rb") as stream:
            for line in stream:
                if line.startswith(b">"):
                    if name is not None:
                        save(name, row)
                    name = line[1:].strip()
                    row = bytearray()
                elif line.strip():
                    if name is None:
                        raise ValueError(f"Missing FASTA header in {path}")
                    row.extend(b"".join(line.split()))
        if name is None:
            raise ValueError(f"Empty alignment {path}")
        save(name, row)
        labels = list(rows) if reference is None else reference.labels
        if reference is not None and rows.keys() != set(labels):
            raise ValueError(f"Different row labels in {path}")
        sequences = [rows[k][0] for k in labels]
        if reference is not None and sequences != reference.sequences:
            raise ValueError(f"Ungapped sequence mismatch in {path}")
        columns = np.concatenate([rows[k][1] for k in labels])
        return cls(labels, sequences, columns, width)

    def write(self, path, keep, mask=None):
        lookup = np.full(self.width, -1, np.int32)
        width = int(keep.sum())
        if not width:
            raise ValueError(f"No surviving columns for {path}")
        lookup[keep] = np.arange(width)
        empty = 0
        total = 0
        with path.open("xb") as out:
            for i, (name, seq) in enumerate(zip(self.labels, self.sequences)):
                part = slice(self.offsets[i], self.offsets[i+1])
                dest = lookup[self.columns[part]]
                selected = dest >= 0
                if mask is not None:
                    selected &= mask[part]
                used = int(selected.sum())
                empty += used == 0
                total += used
                row = np.full(width, 45, np.uint8)
                row[dest[selected]] = np.frombuffer(seq, np.uint8)[selected]
                out.write(b">" + name + b"\n" + row.tobytes() + b"\n")
        return dict(columns=width, residues=total, empty_rows=empty)


def intersections(ref, test):
    # Count exact intersections without allocating a width x width table.
    key = ref.columns.astype(np.int64) * test.width + test.columns
    cells, index, counts = np.unique(key, return_inverse=True, return_counts=True)
    left, right = np.divmod(cells, test.width)
    return left, right, index.ravel(), counts


def votes_for(ref, test):
    """Reproduce QScorer's strict majority rule for every aligned residue."""
    left, _, index, counts = intersections(ref, test)
    return (2 * counts > ref.occupancy[left])[index]


def prepare(ref, panel, dest):
    if not panel:
        raise ValueError("No alignments in the confidence panel")
    votes = np.zeros(len(ref.columns), np.int32)
    for other in panel:
        votes += votes_for(ref, other)
    # Integer comparisons retain exact 0.30 and 0.90 boundary cases.
    trusted = 10 * votes >= 3 * len(panel)
    surviving = np.bincount(ref.columns[trusted], minlength=ref.width)
    stats = dict(rows=len(ref.labels), replicates=len(panel), width=ref.width,
                 residues=len(votes), votes=np.bincount(votes, minlength=len(panel)+1).tolist())
    dest.mkdir(parents=True)
    for name, occupancy, mask in [("gap90", ref.occupancy, None),
                                  ("lc30_gap90", surviving, trusted)]:
        keep = 10 * occupancy >= len(ref.labels)
        stats[name] = ref.write(dest / (name + ".afa"), keep, mask)
    (dest / "counts.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


def propose(ref, other):
    # Each column in another MSA nominates the original column with most
    # shared residues, weighted by their Dice agreement. Ignore ambiguous ties.
    left, right, _, hits = intersections(ref, other)
    strength = 2 * hits / (ref.occupancy[left] + other.occupancy[right])
    best = np.zeros(other.width)
    np.maximum.at(best, right, strength)
    winners = strength == best[right]
    targets = right[winners]
    unique = np.bincount(targets, minlength=other.width) == 1
    dest = np.full(other.width, -1, np.int32)
    dest[targets] = left[winners]
    best[~unique] = 0
    dest[~unique] = -1
    return dest[other.columns], best[other.columns]


def ordered_path(offsets, targets, scores):
    """Highest scoring strictly increasing placement for every row.

    State 0 is the original placement. It always gives a complete path,
    including for rows where no candidate shift is supported.
    """
    n = len(targets)
    lengths = np.diff(offsets)
    previous = np.zeros(targets.shape, dtype=np.int32)
    values = scores.copy()
    # Batch rows at the same ungapped offset. An active row contributes
    # one residue per step. Sum of active batch sizes is O(residues).
    active = np.arange(len(lengths))
    for pos in range(1, lengths.max()):
        active = active[lengths[active] > pos]
        i = offsets[active] + pos
        allowed = targets[i, :, None] > targets[i-1, None, :]
        choices = np.where(allowed, values[i-1, None, :], -np.inf)
        previous[i] = choices.argmax(axis=2)
        values[i] += choices.max(axis=2)
    state = np.zeros(n, np.int32)
    end = offsets[1:] - 1
    if not np.isfinite(values[end].max(axis=1)).all():
        raise ValueError("No legal alignment path")
    state[end] = values[end].argmax(axis=1)
    active = np.arange(len(lengths))
    for pos in range(1, lengths.max()):
        active = active[lengths[active] > pos]
        i = end[active] - pos
        state[i] = previous[i+1, state[i+1]]
    return targets[np.arange(n), state]


def _refine_unresolved(ref, others):
    """Place each residue at its original column or an ensemble-supported alternative."""
    proposals = [propose(ref, other) for other in others]
    targets = np.column_stack([ref.columns] + [t for t, _ in proposals])
    scores = (ref.columns[:, None] == targets).astype(float)
    for target, weight in proposals:
        scores += (target[:, None] == targets) * weight[:, None]
    scores[targets < 0] = -np.inf
    initial = ordered_path(ref.offsets, targets, scores)
    # Only compare alternatives within the already established backbone.
    # Retain the first-pass trajectory as a feasible fallback for each row.
    occupied = np.bincount(initial, minlength=ref.width)
    # Preserve columns that already pass the ensemble confidence filter.
    # Compare alternate placements only in the unresolved, well-covered part.
    anchor = Alignment(ref.labels, ref.sequences, initial, ref.width)
    panel = [ref, *others]
    count = np.zeros(len(initial), np.int32)
    for member in panel:
        count += votes_for(anchor, member)
    supported = 10 * count >= 3 * len(panel)
    trusted_count = np.bincount(initial[supported], minlength=ref.width)
    dense = (10 * occupied >= len(ref.labels)) & (10 * trusted_count < len(ref.labels))
    allowed = (targets == initial[:, None]) | (
        dense[initial, None] & (targets >= 0) & dense[targets])
    votes = (ref.columns[:, None] == targets).astype(float)
    for target, weight in proposals:
        votes += (target[:, None] == targets) * np.sqrt(weight[:, None])
    votes[~allowed] = -np.inf
    new = ordered_path(ref.offsets, targets, votes)
    stable = Alignment(ref.labels, ref.sequences, new, ref.width)
    return polish(stable, panel, targets)


def _revisit_groups(a, others):
    """Recheck support after removing unrelated partners, in the original frame."""
    parts = _separate(a, others)
    if parts.width == a.width:
        return a
    proposed = regroup_sparse(parts, others)
    moved = np.flatnonzero(proposed.columns != parts.columns)
    if not len(moved):
        return a
    # Map each occupied child back to its parent column. A coordinate
    # change within one parent is irrelevant. Every destination was
    # occupied before the move.
    parent = np.full(parts.width, -1, dtype=np.int64)
    parent[parts.columns] = a.columns
    dest = parent[proposed.columns[moved]]
    rows = a.columns[moved]
    divided = np.bincount(parent[parent >= 0], minlength=a.width) > 1
    take = (rows != dest) & divided[rows] & divided[dest]
    # Neighbours in distinct children of the same parent would coincide
    # after projection. Enforce order and coverage again in this frame.
    legal, _, _ = _linked_runs(a, moved, dest)
    take &= legal
    maximum = a.occupancy + np.bincount(dest[take], minlength=a.width)
    take &= 10 * maximum[dest] < len(a.labels)
    result = a.columns.copy()
    result[moved[take]] = dest[take]
    conflict = result[1:] <= result[:-1]
    conflict[a.offsets[1:-1] - 1] = False
    left = np.flatnonzero(conflict)
    result[left] = a.columns[left]
    result[left+1] = a.columns[left+1]
    return Alignment(a.labels, a.sequences, result, a.width)


def _resolve_groups(a, others):
    """Follow newly exposed proposals, moving each position at most once."""
    used = np.zeros(len(a.columns), dtype=bool)
    while True:
        trial = _revisit_groups(a, others)
        take = ~used & (trial.columns != a.columns)
        if not take.any():
            return a
        # Every move already fits between its original neighbours. A
        # subset remains ordered and cannot exceed the occupancy bound
        # checked without subtracting any departures.
        result = a.columns.copy()
        result[take] = trial.columns[take]
        used |= take
        a = Alignment(a.labels, a.sequences, result, a.width)


def refine(ref, others):
    """Apply ordered placement first, then check recurring groups across columns."""
    corrected = _refine_unresolved(ref, others)
    grouped = regroup_sparse(regroup_covered(corrected, [ref, *others]), others)
    return _resolve_groups(grouped, others)


def _backbone_membership(a, panel):
    votes = sum(votes_for(a, member).astype(np.int32) for member in panel)
    trusted = 10 * votes >= 3 * len(panel)
    retained = np.bincount(a.columns[trusted], minlength=a.width)
    keep = 10 * retained >= len(a.labels)
    return keep, trusted & keep[a.columns]


def backbone(a, panel):
    return _backbone_membership(a, panel)[0]


def polish(stable, panel, targets):
    """Revisit disagreements only within columns outside the trusted backbone."""
    keep = backbone(stable, panel)
    original = stable.columns
    n = len(stable.labels)
    usable = (10 * stable.occupancy >= n) & ~keep
    # Restrict moves to the open interval between the current neighbours.
    # Each move can then be reverted independently without reordering a row.
    lo = np.roll(original, 1)
    hi = np.roll(original, -1)
    lo[stable.offsets[:-1]] = -1
    hi[stable.offsets[1:] - 1] = stable.width
    valid = (usable[original, None] & (targets > lo[:, None]) &
             (targets < hi[:, None]) & (targets != original[:, None]) & usable[targets])
    # A residue previously repositioned by the ordered ensemble is fixed.
    # Require a new destination to win a majority of independent nominations.
    valid &= (original == panel[0].columns)[:, None]
    support = np.zeros_like(targets)
    for dest in targets[:, 1:].T:
        support += targets == dest[:, None]
    valid &= 2 * support > len(panel) - 1
    rows = np.flatnonzero(valid.any(axis=1))
    if not len(rows):
        return stable
    options = np.column_stack((original[rows], targets[rows]))
    scores = np.zeros(options.shape, np.int64)
    pool = np.flatnonzero(usable[original])
    # Each proposed position gets the number of other residues there
    # that align with this residue across the non-reference predictions.
    for member in panel[1:]:
        key = original[pool].astype(np.int64) * member.width + member.columns[pool]
        cells, hits = np.unique(key, return_counts=True)
        query = options.astype(np.int64) * member.width + member.columns[rows, None]
        loc = np.minimum(np.searchsorted(cells, query), len(cells) - 1)
        scores += np.where(cells[loc] == query, hits[loc], 0)
    scores[:, 0] -= len(panel) - 1
    scores[:, 1:][~valid[rows]] = -1
    result = original.copy()
    result[rows] = options[np.arange(len(rows)), scores.argmax(axis=1)]
    conflict = result[1:] <= result[:-1]
    conflict[stable.offsets[1:-1] - 1] = False
    left = np.flatnonzero(conflict)
    result[left] = original[left]
    result[left+1] = original[left+1]
    # Revert moves incident to columns that crossed a filter. Recheck
    # neighbours after each batch. Each retry removes at least one move.
    active = np.flatnonzero(result != original)
    while len(active):
        trial = Alignment(stable.labels, stable.sequences, result, stable.width)
        affected = (backbone(trial, panel) != keep) | (usable & (10 * trial.occupancy < n))
        undo = affected[original[active]] | affected[result[active]]
        if not undo.any():
            break
        result[active[undo]] = original[active[undo]]
        active = active[~undo]
    return Alignment(stable.labels, stable.sequences, result, stable.width)


def _majority_sites(a, others, ix):
    """For each signature find its strict majority location, if any."""
    if not len(ix) or not others:
        return np.full(len(ix), -1, dtype=np.int64)
    here = a.columns[ix]
    # Equal signatures mean that every alternate places these entries
    # together. Refine a compact integer key without a product of widths.
    group = np.zeros(len(ix), dtype=np.int64)
    for member in others:
        key = group * member.width + member.columns[ix]
        group = np.unique(key, return_inverse=True)[1].ravel()
    cells, counts = np.unique(group * a.width + here, return_counts=True)
    bucket, col = np.divmod(cells, a.width)
    majority = 2 * counts > np.bincount(group)[bucket]
    winner = np.full(group.max() + 1, -1, dtype=np.int64)
    winner[bucket[majority]] = col[majority]
    return winner[group]


def _better_supported(a, others, ix, target):
    """Check every proposed move against all alternate alignments."""
    original = a.columns
    here = original[ix]
    eligible = (target >= 0) & (target != here)
    rows, dest = ix[eligible], target[eligible]
    if not len(rows):
        return rows, dest

    # Every alternate must support more neighbours at the destination.
    improve = np.ones(len(rows), dtype=bool)
    linked = np.zeros(len(rows), dtype=bool)
    before_size = a.occupancy[original[rows]] - 1
    after_size = a.occupancy[dest]
    for member in others:
        key = here.astype(np.int64) * member.width + member.columns[ix]
        occupied, hits = np.unique(key, return_counts=True)
        prior = original[rows].astype(np.int64) * member.width + member.columns[rows]
        after = dest * member.width + member.columns[rows]
        old = hits[np.searchsorted(occupied, prior)] - 1
        # A proposal can be missing from one panel. Its support is zero.
        loc = np.minimum(np.searchsorted(occupied, after), len(occupied)-1)
        new = np.where(occupied[loc] == after, hits[loc], 0)
        linked |= old > 0
        improve &= (new > old) & (new * before_size > old * after_size)
    # Leave isolated entries alone. Without any current partner there
    # is no evidence for relative agreement at the original position.
    improve &= linked
    return rows[improve], dest[improve]


def _group_targets(a, others, ix):
    """Find unanimous groups with strictly better support at a majority site."""
    return _better_supported(a, others, ix, _majority_sites(a, others, ix))


def _sparse_targets(a, others, ix):
    """Allow one alternate to miss a group, but require support in all of them."""
    target = _majority_sites(a, others, ix)
    if len(others) >= 3 and len(ix):
        here = a.columns[ix]
        missing = (target < 0) | (target == here)
        candidate = np.full(len(ix), -1, dtype=np.int64)
        conflict = np.zeros(len(ix), dtype=bool)
        for i in range(len(others)):
            panel = others[:i] + others[i+1:]
            option = _majority_sites(a, panel, ix)
            vote = missing & (option >= 0) & (option != here)
            conflict |= vote & (candidate >= 0) & (candidate != option)
            candidate[vote] = option[vote]
        take = missing & ~conflict & (candidate >= 0)
        # Do not let one outlier bridge separate groups of destination
        # entries. A target with several independent groups is ambiguous
        # when the proposal omitted an alternate.
        if take.any():
            pos, roots = components(a, others)
            roots = _supported_partitions(roots, pos, others)
            first = pos[roots == np.arange(len(pos))]
            blocks = np.bincount(a.columns[first], minlength=a.width)
            use = np.flatnonzero(take)
            take[use] &= blocks[candidate[use]] == 1
        target[take] = candidate[take]
    return _better_supported(a, others, ix, target)


def _linked_runs(a, rows, dest):
    """Identify maximal ordered moves that need a neighbour to move too."""
    original = a.columns
    lo = np.roll(original, 1)
    hi = np.roll(original, -1)
    lo[a.offsets[:-1]] = -1
    hi[a.offsets[1:] - 1] = a.width
    independent = (dest > lo[rows]) & (dest < hi[rows])
    if not len(rows):
        return independent, rows, rows
    # Never join across a row boundary. Every run must fit between its
    # original outside neighbours and be strictly ordered internally.
    boundary = (np.diff(rows) != 1) | (lo[rows[1:]] < 0)
    start = np.r_[0, np.flatnonzero(boundary) + 1]
    end = np.r_[start[1:], len(rows)] - 1
    ordered = np.r_[boundary | (np.diff(dest) > 0), True]
    joint = ((end > start) & (dest[start] > lo[rows[start]]) &
             (dest[end] < hi[rows[end]]) &
             np.logical_and.reduceat(ordered, start) &
             np.logical_or.reduceat(~independent, start))
    lengths = end - start + 1
    return independent, np.flatnonzero(np.repeat(joint, lengths)), np.repeat(
        np.arange(len(start))[joint], lengths[joint])


def regroup_covered(a, panel):
    """Correct ordered shifts invisible to confidence-filtered observations."""
    n = len(a.labels)
    usable = 10 * a.occupancy >= n
    ix = np.flatnonzero(usable[a.columns])
    rows, dest = _group_targets(a, panel[1:], ix)
    _, members, runs = _linked_runs(a, rows, dest)
    if not len(members):
        return a
    keep, observed = _backbone_membership(a, panel)
    result = a.columns.copy()
    result[rows[members]] = dest[members]
    # A changed mask can affect an entry that did not move. Revert all
    # runs touching those columns together, then check again.
    while len(members):
        trial = Alignment(a.labels, a.sequences, result, a.width)
        after, included = _backbone_membership(trial, panel)
        changed = (keep != after) | (usable & (10 * trial.occupancy < n))
        affected = (observed != included) | (observed & (result != a.columns))
        changed[a.columns[affected]] = True
        changed[result[affected]] = True
        moved = rows[members]
        bad = changed[a.columns[moved]] | changed[result[moved]]
        if not bad.any():
            return trial
        undo = np.bincount(runs[bad], minlength=runs[-1] + 1)[runs] > 0
        result[moved[undo]] = a.columns[moved[undo]]
        members, runs = members[~undo], runs[~undo]
    return a


def regroup_sparse(a, others):
    """Move outlying entries toward an independently supported sparse group."""
    n = len(a.labels)
    original = a.columns
    ix = np.flatnonzero(10 * a.occupancy[original] < n)
    rows, dest = _sparse_targets(a, others, ix)
    if not len(rows):
        return a
    independent, _, _ = _linked_runs(a, rows, dest)
    result = original.copy()
    result[rows[independent]] = dest[independent]
    conflict = result[1:] <= result[:-1]
    conflict[a.offsets[1:-1] - 1] = False
    left = np.flatnonzero(conflict)
    result[left] = original[left]
    result[left+1] = original[left+1]
    # Conservatively bound occupancy without assuming anyone moves out.
    moved = np.flatnonzero(result != original)
    maximum = a.occupancy + np.bincount(result[moved], minlength=a.width)
    undo = moved[10 * maximum[result[moved]] >= n]
    result[undo] = original[undo]
    return Alignment(a.labels, a.sequences, result, a.width)


def components(ref, others):
    """Label components of sparse column mates linked by another alignment."""
    n = len(ref.labels)
    size = ref.occupancy[ref.columns]
    ix = np.flatnonzero((size > 1) & (10 * size < n))
    col = ref.columns[ix].astype(np.int64)
    roots = np.arange(len(ix))
    edges = []
    for test in others:
        key = col * test.width + test.columns[ix]
        order = np.argsort(key, kind="stable")
        shared = np.flatnonzero(np.diff(key[order]) == 0)
        edges.append((order[shared], order[shared + 1]))
    # Each adjacent pair links a whole run of equal keys. Repeatedly hook
    # the larger root under the smaller and compress all paths.
    while True:
        merged = roots.copy()
        for i, j in edges:
            a, b = roots[i], roots[j]
            np.minimum.at(merged, np.maximum(a, b), np.minimum(a, b))
        if np.array_equal(roots, merged):
            return ix, roots
        while not np.array_equal(merged, merged[merged]):
            merged = merged[merged]
        roots = merged


def _supported_partitions(roots, ix, others):
    """Require agreement on a whole connected component before cutting a link."""
    if not len(ix):
        return roots
    proposals = []
    sizes = np.bincount(roots)
    covered = np.zeros(len(sizes), dtype=bool)
    for member in others:
        alt = member.columns[ix]
        # Canonical subgroup identifier = its first member in row order.
        # This is invariant to column numbering in the alternate alignment.
        key = roots * member.width + alt
        _, first, inverse, counts = np.unique(
            key, return_index=True, return_inverse=True, return_counts=True)
        inverse = inverse.ravel()
        size = counts[inverse]
        whole = ((size > 1) & (size < sizes[roots]) &
                 (size == member.occupancy[alt]))
        # A larger alternate column can be informative when every group
        # still owns a strict majority of the column it maps to.
        occupied = member.occupancy[alt]
        dense = 10 * occupied >= len(member.labels)
        covered[roots[dense]] = True
        clear = (size > 1) & (2 * size > occupied)
        proposals.append((first[inverse], whole, clear, occupied == 1))

    result = roots.copy()
    for part, whole, clear, _ in proposals:
        if not whole.any() and not clear.any():
            continue
        # A vote must reproduce the partition of the entire component
        # and contain the same complete, non-singleton alternate column.
        votes = np.zeros(len(ix), dtype=np.intp)
        common = np.zeros(len(sizes), dtype=np.intp)
        witnessed = np.zeros(len(ix), dtype=bool)
        isolated = np.zeros(len(ix), dtype=np.intp)
        for other, exact, aligned, alone in proposals:
            conflict = np.bincount(roots[part != other], minlength=len(sizes))
            votes += exact & (conflict[roots] == 0)
            common += conflict == 0
            witnessed |= aligned & (conflict[roots] == 0)
            isolated += alone & (conflict[roots] == 0)
        supported = roots[whole & (2 * votes > len(others))]
        use = np.bincount(supported, minlength=len(sizes))[roots] > 0
        # An alternate in the covered region can bridge genuinely
        # related groups. Keep it protected by the original rule.
        # Every block needs a witness in a panel voting for this entire
        # partition. The witnesses need not come from the same panel.
        # A singleton needs a strict majority of complete, isolated
        # columns among the votes for this partition. At least one
        # non-singleton group must still supply an independent anchor.
        anchor = np.bincount(roots[witnessed], minlength=len(sizes)) > 0
        confirmed = witnessed | (2 * isolated > len(others))
        missing = np.bincount(roots[~confirmed], minlength=len(sizes))
        complete = ~covered & anchor & (missing == 0) & (2 * common > len(others))
        use |= complete[roots]
        result[use] = part[use]
    return result


def _separate(ref, others):
    """Place independently supported groups of sparse column mates separately."""
    ix, roots = components(ref, others)
    roots = _supported_partitions(roots, ix, others)
    first = np.flatnonzero(roots == np.arange(len(ix)))
    col = ref.columns[ix[first]]
    sizes = np.bincount(roots, minlength=len(ix))
    order = np.lexsort((first, -sizes[first], col))
    extra = np.maximum(0, np.bincount(col, minlength=ref.width) - 1)
    offsets = np.cumsum(extra) - extra
    start = np.arange(ref.width) + offsets
    within = np.zeros(len(ix), dtype=np.int64)
    rank = np.arange(len(first))
    begin = np.r_[True, np.diff(col[order]) != 0][:len(first)]
    within[first[order]] = rank - np.maximum.accumulate(np.where(begin, rank, 0))
    updated = start[ref.columns]
    updated[ix] += within[roots]
    return Alignment(ref.labels, ref.sequences, updated, ref.width + int(extra.sum()))


def _join_groups(a, others):
    """Reunite intact sparse blocks only when a clear majority owns the union."""
    n = len(a.labels)
    size = a.occupancy
    sparse = (size > 1) & (10 * size < n)
    ids = np.flatnonzero(sparse[a.columns])
    if not len(ids):
        return a
    src = a.columns[ids]
    votes = {}
    for alt in others:
        lo = np.full(a.width, alt.width, dtype=np.int64)
        hi = np.full(a.width, -1, dtype=np.int64)
        np.minimum.at(lo, src, alt.columns[ids])
        np.maximum.at(hi, src, alt.columns[ids])
        whole = np.flatnonzero(lo == hi)
        order = whole[np.argsort(lo[whole], kind="stable")]
        # To own more than half of a column together, one partner
        # must cover more than a quarter. At most three can do so.
        values = lo[order]
        counts = alt.occupancy[values]
        starts = np.flatnonzero((4 * size[order] > counts) & (10 * counts < n))
        left = np.searchsorted(values, values[starts])
        right = np.searchsorted(values, values[starts], side="right")
        for k in np.flatnonzero(right - left > 1):
            p = starts[k]
            x = order[p]
            for y in order[left[k]:right[k]]:
                if size[y] > size[x] or (size[y] == size[x] and y <= x):
                    continue
                if 2 * (size[x] + size[y]) > counts[p]:
                    pair = x, y
                    votes[pair] = votes.get(pair, 0) + 1
    pairs = [pair for pair, hits in votes.items() if 2 * hits > len(others)]
    if not pairs:
        return a

    # Preserve open intervals on the original rows. Reject ambiguous
    # partners and retract both whole moves if final placements cross.
    lo = np.roll(a.columns, 1)
    hi = np.roll(a.columns, -1)
    lo[a.offsets[:-1]] = -1
    hi[a.offsets[1:] - 1] = a.width
    lower = np.full(a.width, -1, dtype=np.int64)
    upper = np.full(a.width, a.width, dtype=np.int64)
    np.maximum.at(lower, src, lo[ids])
    np.minimum.at(upper, src, hi[ids])
    moves = []
    for x, y in pairs:
        if lower[y] < x < upper[y]:
            moves.append((y, x))
        elif lower[x] < y < upper[x]:
            moves.append((x, y))
    count = np.bincount([k for pair in moves for k in pair], minlength=a.width)
    dest = np.arange(a.width, dtype=a.columns.dtype)
    for x, y in moves:
        if count[x] == count[y] == 1:
            dest[x] = y
    trial = dest[a.columns]
    conflict = trial[1:] <= trial[:-1]
    conflict[a.offsets[1:-1] - 1] = False
    bad = np.flatnonzero(conflict)
    revert = a.columns[np.r_[bad, bad+1]]
    dest[revert] = revert
    return Alignment(a.labels, a.sequences, dest[a.columns], a.width)


def _restore_columns(a, others):
    """Correct one entry when both resulting groups recur intact."""
    n = len(a.labels)
    pos = np.flatnonzero(10 * a.occupancy[a.columns] < n)
    if not len(pos):
        return a
    here = a.columns[pos].astype(np.int64)
    votes = {}
    witnessed = set()
    for member in others:
        alt = member.columns[pos]
        keys, counts = np.unique(here * member.width + alt, return_counts=True)
        src, col = np.divmod(keys, member.width)
        size = member.occupancy[col]
        # The source without the departing entry is a full alternate
        # column. It has at least two members, so this remainder is unique.
        minus = (counts + 1 == a.occupancy[src]) & (counts == size) & (counts >= 2)
        remainder = np.full(a.width, -1, dtype=np.int64)
        remainder[src[minus]] = col[minus]
        # The destination plus this entry also fills an alternate column.
        plus = ((counts == a.occupancy[src]) & (counts + 1 == size) &
                (counts >= 2) & (10 * size < n))
        owner = np.full(member.width, -1, dtype=np.int64)
        owner[col[plus]] = src[plus]
        dest = owner[alt]
        for j in np.flatnonzero((dest >= 0) & (here != dest) & (a.occupancy[here] >= 3)):
            key = pos[j], dest[j]
            votes[key] = votes.get(key, 0) + 1
            if remainder[here[j]] >= 0 and remainder[here[j]] != alt[j]:
                witnessed.add(key)

    proposals = sorted(k for k in witnessed if 2 * votes[k] > len(others))
    if not proposals:
        return a
    rows, dest = np.array(proposals).T
    legal = _linked_runs(a, rows, dest)[0]
    rows, dest = rows[legal], dest[legal]
    # No column may participate in two corrections. Retract both
    # placements if two otherwise legal moves cross in one row.
    degree = np.bincount(np.r_[a.columns[rows], dest], minlength=a.width)
    keep = (degree[a.columns[rows]] == 1) & (degree[dest] == 1)
    out = a.columns.copy()
    out[rows[keep]] = dest[keep]
    conflict = out[1:] <= out[:-1]
    conflict[a.offsets[1:-1] - 1] = False
    left = np.flatnonzero(conflict)
    out[left] = a.columns[left]
    out[left + 1] = a.columns[left + 1]
    return Alignment(a.labels, a.sequences, out, a.width)


def split(ref, others):
    """Resolve supported subdivisions before checking intact group unions."""
    grouped = _join_groups(_separate(ref, others), others)
    return _restore_columns(grouped, others)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new output directory")
    parser.add_argument("alignments", type=Path, nargs="+", help="reference first, then replicates")
    args = parser.parse_args()
    files = args.alignments
    if len(files) < 4 or len(set(p.resolve() for p in files)) != len(files):
        parser.error("Provide the reference and at least three separate replicate files")
    ref = Alignment.read(files[0])
    panel = [ref] + [Alignment.read(f, ref) for f in files[1:]]
    shifted = refine(ref, panel[1:])
    result = split(shifted, panel[1:])
    args.output.mkdir(parents=True)
    full = args.output / "alignment.afa"
    stats = result.write(full, result.occupancy > 0)
    verified = Alignment.read(full, ref)
    stats["moved"] = int(np.count_nonzero(shifted.columns != ref.columns))
    stats["inputs"] = [str(f) for f in files]
    stats["baseline"] = prepare(ref, panel, args.output / "baseline")
    stats["consensus"] = prepare(verified, panel, args.output / "consensus")
    (args.output / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()

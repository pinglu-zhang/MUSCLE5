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


def refine(ref, others):
    """Place each residue at its original column or an ensemble-supported alternative."""
    proposals = [propose(ref, other) for other in others]
    targets = np.column_stack([ref.columns] + [t for t, _ in proposals])
    scores = (ref.columns[:, None] == targets).astype(float)
    for target, weight in proposals:
        scores += (target[:, None] == targets) * weight[:, None]
    scores[targets < 0] = -np.inf
    new = ordered_path(ref.offsets, targets, scores)
    return Alignment(ref.labels, ref.sequences, new, ref.width)


def split(ref, others):
    """Separate a sparse match only if no other MSA pairs it with any column mate."""
    size = ref.occupancy[ref.columns]
    isolated = (size > 1) & (10 * size < len(ref.labels))
    for test in others:
        _, _, index, hits = intersections(ref, test)
        isolated &= hits[index] == 1
    # Allocate one new position for each unsupported residue, after the
    # original column. Unused original columns are discarded at write time.
    added = np.bincount(ref.columns[isolated], minlength=ref.width)
    first = np.cumsum(added + 1) - added - 1
    updated = first[ref.columns]
    pos = np.flatnonzero(isolated)
    ix = pos[np.argsort(ref.columns[pos], kind="stable")]
    updated[ix] = np.arange(len(pos)) + ref.columns[ix] + 1
    return Alignment(ref.labels, ref.sequences, updated, ref.width + len(pos))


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

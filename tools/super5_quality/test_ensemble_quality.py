"""Unit tests, with an optional byte-wise MUSCLE reference comparison."""
import os
import random
import subprocess
import tempfile
import unittest
from collections import Counter
from itertools import combinations, product
from pathlib import Path

import numpy as np

from ensemble_quality import (Alignment, prepare, votes_for, ordered_path, refine,
                              regroup_sparse, split, _linked_runs, _revisit_groups, _resolve_groups,
                              _separate, _join_groups)


class TestFilters(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.d = Path(temp.name)

    def read(self, name, data, ref=None):
        p = self.d / name
        p.write_bytes(data)
        return Alignment.read(p, ref)

    def test_tie(self):
        ref = self.read("ref", b">A\nAC\n>B\nAC\n")
        other = self.read("alt", b">B\n-AC\n>A\nA.C\n", ref)
        self.assertEqual(votes_for(ref, other).tolist(), [False, True, False, True])
        with self.assertRaises(ValueError):
            self.read("wrong", b">A\nAC\n>B\nAT\n", ref)
        with self.assertRaises(ValueError):
            self.read("missing", b">B\nAC\n", ref)
        with self.assertRaises(ValueError):
            self.read("dup", b">B\nAC\n>B\nAC\n")

    def test_boundary(self):
        # One residue in 10 at col 0, two in 10 at col 1. Split col 1
        # across two test columns so its tied letters receive no votes.
        def build(split):
            seqs = [b"A-CG", b"-A-G", b"--AG" if split else b"-A-G"] + [b"---G"]*7
            return b"".join(b">%d\n%s\n" % (i, s) for i, s in enumerate(seqs))
        ref = self.read("ref", build(False))
        other = self.read("alt", build(True), ref)
        for k in (2, 3):
            stats = prepare(ref, [ref]*k + [other]*(10-k), self.d / str(k))
            self.assertEqual(stats["gap90"]["columns"], 4)
            self.assertEqual(stats["lc30_gap90"]["columns"], 3 if k == 2 else 4)

    @unittest.skipUnless(os.getenv("MUSCLE_BIN"), "set MUSCLE_BIN for native comparison")
    def test_native(self):
        rng = random.Random(1007)
        for n in (4, 16):
            ref = None
            panel = []
            with (self.d / "all.efa").open("wb") as stream:
                for k in range(n):
                    names = list(range(40))
                    if k:
                        rng.shuffle(names)
                    lines = []
                    for i in names:
                        row = bytearray(b"-" * 35)
                        for j, c in zip(sorted(rng.sample(range(35), 27)), b"ACDLKTIVP"*3):
                            row[j] = c
                        lines.append(b">id%d\n%s\n" % (i, row))
                    data = b"".join(lines)
                    a = self.read(str(k), data, ref)
                    panel.append(a)
                    if not k:
                        ref = a
                    stream.write(b"<sample%d\n" % k + data)
            subprocess.run([os.environ["MUSCLE_BIN"], "-letterconf", "all.efa",
                            "-ref", "0", "-output", "conf"], cwd=self.d,
                           check=True, timeout=45, capture_output=True)
            actual = b"".join(s for s in (self.d / "conf").read_bytes().splitlines()
                              if not s.startswith(b">")).replace(b"-", b"")
            votes = sum(votes_for(ref, a).astype(int) for a in panel)
            expected = bytes(b"___.,/:=@*^"[10*k//n] for k in votes)
            self.assertEqual(actual, expected)
            self.assertEqual(len(actual), 1080)


class TestConsensus(unittest.TestCase):
    def test_unresolved_columns_only(self):
        from ensemble_quality import propose, _refine_unresolved, backbone

        # Deterministic synthetic rows with a shared first and last column.
        rng = np.random.default_rng(13)
        n, width = 40, 24
        seqs = [b"ACDEFGHIKLMNPQRS"] * n

        def make_alignment():
            paths = [[0, *sorted(rng.choice(np.arange(1, width-1), len(s)-2,
                                            replace=False)), width-1] for s in seqs]
            return Alignment(list(range(n)), seqs, np.array(paths).ravel(), width)

        changes = 0
        for _ in range(12):
            ref, *others = [make_alignment() for _ in range(4)]
            panel = [ref, *others]
            nominations = [propose(ref, a) for a in others]
            targets = np.column_stack([ref.columns] + [t for t, _ in nominations])
            weights = (targets == ref.columns[:, None]).astype(float)
            for t, strength in nominations:
                weights += (targets == t[:, None]) * strength[:, None]
            weights[targets < 0] = -np.inf
            first = ordered_path(ref.offsets, targets, weights)
            anchor = Alignment(ref.labels, seqs, first, width)
            trusted = sum(votes_for(anchor, a).astype(int) for a in panel) >= 2
            keep = 10 * np.bincount(first[trusted], minlength=width) >= n
            fixed = keep | (10 * anchor.occupancy < n)
            # The ordered and local proposal stages retain all protected columns.
            corrected = _refine_unresolved(ref, others)
            new = corrected.columns
            moved = new != first
            changes += int(moved.sum())
            self.assertFalse(fixed[first[moved]].any())
            self.assertFalse(fixed[new[moved]].any())
            self.assertTrue((np.diff(new.reshape(n, -1), axis=1) > 0).all())
            # The subsequent unanimous-group rule may change entries, but
            # never which columns pass the two filters or the order of a row.
            final = refine(ref, others)
            np.testing.assert_array_equal(backbone(final, panel), backbone(corrected, panel))
            np.testing.assert_array_equal(10 * final.occupancy >= n, 10 * corrected.occupancy >= n)
            self.assertTrue((np.diff(final.columns.reshape(n, -1), axis=1) > 0).all())
        self.assertGreater(changes, 0)

    def test_hidden_polish(self):
        self.check_hidden_polish(36, 3)

    def test_hidden_polish_wide(self):
        self.check_hidden_polish(240, 3)

    def test_even_alternate_count(self):
        self.check_hidden_polish(90, 4)

    def check_hidden_polish(self, n, alternatives):
        from ensemble_quality import polish, backbone
        rng = np.random.default_rng(6551)
        changes = 0
        for _ in range(20):
            width = 18
            labels = list(range(n))
            seqs = [b"ACDEF"] * n

            def generate():
                cols = [[0, *sorted(rng.choice(np.arange(1, width-1), 3, replace=False)),
                         width-1] for _ in labels]
                return Alignment(labels, seqs, np.asarray(cols).ravel(), width)

            initial = generate()
            panel = [initial] + [generate() for _ in range(alternatives)]
            targets = np.stack([m.columns for m in panel], axis=1)
            new = polish(initial, panel, targets)
            keep = backbone(initial, panel)
            np.testing.assert_array_equal(keep, backbone(new, panel))
            moved = new.columns != initial.columns
            changes += int(moved.sum())
            votes = np.sum(targets[moved, 1:] == new.columns[moved, None], axis=1)
            self.assertTrue((2 * votes > alternatives).all())
            self.assertFalse(keep[initial.columns[moved]].any())
            self.assertFalse(keep[new.columns[moved]].any())
            self.assertTrue((np.diff(new.columns.reshape(n, -1), axis=1) > 0).all())
        self.assertGreater(changes, 0)

    def test_random_paths(self):
        rng = np.random.default_rng(76)
        for _ in range(20):
            lengths = [1, 4, 7, 2]
            starts = np.cumsum([0] + lengths)
            t = rng.integers(0, 12, size=(starts[-1], 3))
            t[:,0] = np.concatenate([np.arange(k) for k in lengths])
            w = rng.random(t.shape)
            cols = ordered_path(starts, t, w)
            for lo, hi in zip(starts, starts[1:]):
                rows = np.arange(lo, hi)
                candidates = np.asarray(list(product(range(3), repeat=len(rows))))
                paths = t[rows, candidates]
                ok = (np.diff(paths) > 0).all(axis=1)
                j = np.argmax(np.where(ok, w[rows, candidates].sum(axis=1), -np.inf))
                np.testing.assert_array_equal(cols[lo:hi], paths[j])

    def test_majority(self):
        with tempfile.TemporaryDirectory() as folder:
            ref = Path(folder) / "in.afa"
            alt = Path(folder) / "other.afa"
            ref.write_bytes(b">A\nAC-G\n>B\nAC-G\n>C\nA-CG\n")
            alt.write_bytes(b">B\nACG\n>C\nACG\n>A\nACG\n")
            a = Alignment.read(ref)
            b = Alignment.read(alt, a)
            m = refine(a, [b,b])
            np.testing.assert_array_equal(m.columns, [0,1,3]*3)
            self.assertEqual(m.sequences, a.sequences)
            out = Path(folder) / "out.afa"
            m.write(out, m.occupancy > 0)
            self.assertEqual(Alignment.read(out,a).width, 3)
            np.testing.assert_array_equal(refine(a,[b]).columns, a.columns)

    def test_ordered_moves(self):
        def linked(cols, dest):
            a = Alignment([0, 1], [b"AAAA", b"AA"], np.array(cols), 10)
            rows = np.flatnonzero(np.array(cols) != dest)
            return _linked_runs(a, rows, np.array(dest)[rows])

        # Any attempt to move the first item alone would collide with its
        # successor. A distinct run in the following row moves left.
        cols = [1, 2, 3, 8, 4, 6]
        single, which, runs = linked(cols, [2, 3, 4, 8, 2, 4])
        np.testing.assert_array_equal(single, [False, False, True, True, False])
        np.testing.assert_array_equal(which, np.arange(5))
        np.testing.assert_array_equal(runs, [0, 0, 0, 1, 1])
        for dest in [[2, 1, 3, 8, 4, 6], [2, 3, 3, 8, 4, 6],
                     [2, 2, 3, 8, 4, 6], [1, 2, 3, 9, 3, 6]]:
            self.assertEqual(len(linked(cols, dest)[1]), 0)

    def test_covered_shift(self):
        from ensemble_quality import regroup_covered, _backbone_membership

        def make(head, n):
            rows = [b"AA"] * 22 + [b"A"] * (n - 22)
            return Alignment(list(range(n)), rows, np.array(head + [50]*(n - 22)), 51)

        for n in [100, 110]:
            ref = make([0, 1] + [1, 2]*3 + [0, 1]*10 + [1, 2]*8, n)
            b = make([0, 1]*5 + list(range(10, 44)), n)
            c = make([0, 1]*4 + list(range(8, 44)), n)
            panel = [ref, b, c, c]
            result = regroup_covered(ref, panel)
            # The first source would drop below the boundary at n=110.
            expected = [1, 2] if n == 100 else [0, 1]
            np.testing.assert_array_equal(result.columns[:2], expected)
            np.testing.assert_array_equal(result.columns[2:], ref.columns[2:])
            before = _backbone_membership(ref, panel)
            after = _backbone_membership(result, panel)
            for x, y in zip(before, after):
                np.testing.assert_array_equal(x, y)
            # Promoting either destination to the primary matrix cancels
            # the entire shift, even when the row is still in order.
            matched = make([0, 1]*4 + list(range(8, 28)) + [0, 1]*8, n)
            guarded = regroup_covered(ref, [ref, b, matched, matched])
            np.testing.assert_array_equal(guarded.columns, ref.columns)
            np.testing.assert_array_equal(regroup_covered(ref, [ref, c, c, b]).columns,
                                          result.columns)

    def test_agreeing_sparse_group(self):
        def make(pos, n=60):
            return Alignment(list(range(n)), [b"A"]*n, np.array(pos+[7]*(n-len(pos))), 8)

        a = make([0, 3, 3, 0, 0])
        b = make([1, 1, 1, 1, 4])
        c = make([3, 3, 3, 5, 6])
        expected = make([3, 3, 3, 0, 0])
        np.testing.assert_array_equal(regroup_sparse(a, [b, c, c]).columns, expected.columns)
        np.testing.assert_array_equal(regroup_sparse(a, [c, c, b]).columns, expected.columns)
        np.testing.assert_array_equal(regroup_sparse(a, [a, b, c]).columns, a.columns)
        # All alternates support a move, but this entry has no current link.
        isolated = make([0, 3, 3, 2, 2])
        np.testing.assert_array_equal(regroup_sparse(isolated, [b, c, c]).columns, isolated.columns)
        # Two matching partners out of four do not improve one out of two.
        wide = make([0, 3, 3, 0, 0, 3, 3])
        w1 = make([1, 1, 1, 1, 4, 5, 6])
        w2 = make([3, 3, 3, 5, 6, 1, 2])
        np.testing.assert_array_equal(regroup_sparse(wide, [w1,w2,w2]).columns, wide.columns)
        tie = make([1, 2, 3, 1, 1])
        np.testing.assert_array_equal(regroup_sparse(tie, [b, c, c]).columns, tie.columns)

    def test_sparse_support_with_one_missing_group(self):
        def make(x):
            return Alignment(list(range(80)), [b"A"]*80, np.array(x+[9]*(80-len(x))), 10)

        ref = make([0, 0, 0, 0, 3, 3, 3, 3])
        a = make([1, 1, 2, 3, 1, 1, 4, 5])
        b = make([1, 6, 2, 3, 1, 1, 1, 5])
        disconnected = make([1, 6, 2, 3, 1, 1, 4, 5])
        c = make([1, 6, 2, 3, 4, 5, 1, 1])
        # Two panels group the first entry together with rows 4 and 5.
        # The last one groups it with other partners at the same site.
        expected = ref.columns.copy()
        expected[0] = 3
        for panel in [[a, b, c], [c, a, b], [b, c, a]]:
            np.testing.assert_array_equal(regroup_sparse(ref, panel).columns, expected)
        # If this entry would connect two separate destination groups,
        # keep it in its original position.
        rejected = regroup_sparse(ref, [a, disconnected, c])
        np.testing.assert_array_equal(rejected.columns, ref.columns)
        absent = make([8, 6, 2, 3, 4, 5, 1, 1])
        for panel in [[a, b, absent], [a, c], [ref, a, b, c]]:
            np.testing.assert_array_equal(regroup_sparse(ref, panel).columns, ref.columns)

    def test_sparse_boundary(self):
        def make(ids):
            return Alignment(list(range(40)), [b"A"] * 40, np.array(ids + [7] * 34), 8)

        a = make([0, 3, 3, 0, 0, 3])
        b = make([1, 1, 1, 1, 4, 5])
        c = make([3, 3, 3, 5, 6, 2])
        # A supported transfer would raise occupancy from 3/40 to 4/40.
        np.testing.assert_array_equal(regroup_sparse(a, [b, c, c]).columns, a.columns)

    def test_preserve_sparse_order(self):
        seqs = [b"AA"] + [b"A"]*49
        a = Alignment(list(range(50)), seqs, np.array([0, 3, 4, 4]+[7]*47), 8)
        b = Alignment(a.labels, seqs, np.array([0, 1, 0, 0]+[7]*47), 8)
        np.testing.assert_array_equal(regroup_sparse(a, [b]*3).columns, a.columns)

    def test_recurring_subgroup(self):
        def make(ids):
            return Alignment(list(range(60)), [b"A"]*60, np.array(ids+[6]*55), 7)

        a = make([0, 0, 0, 0, 0])
        b = make([1, 1, 2, 2, 2])
        c = make([4, 4, 2, 2, 2])
        joined = make([0, 0, 0, 0, 0])
        new = split(a, [b, c, joined])
        np.testing.assert_array_equal(new.columns[:5], [1, 1, 0, 0, 0])
        np.testing.assert_array_equal(split(a, [joined, c, b]).columns, new.columns)
        np.testing.assert_array_equal(split(a, [joined, c]).columns, a.columns)
        # Sharing a column with an additional entry is not an exact vote.
        partial = make([0, 0, 0, 3, 4])
        np.testing.assert_array_equal(split(a, [b, partial, joined]).columns, a.columns)
        single = make([0, 1, 2, 3, 4])
        np.testing.assert_array_equal(split(a, [single, single, joined]).columns, a.columns)

    def test_partition_must_include_complement(self):
        def make(ids):
            return Alignment(list(range(60)), [b"A"] * 60, np.array(ids + [6] * 55), 7)

        a = make([0, 0, 0, 0, 0])
        b = make([0, 0, 1, 1, 1])
        c = make([0, 0, 1, 2, 1])
        # A complete recurring pair is insufficient if its complement
        # remains unresolved. A singleton in that complement is allowed.
        np.testing.assert_array_equal(split(a, [a, b, c]).columns, a.columns)
        d = make([2, 2, 1, 0, 1])
        split1 = split(a, [a, c, d])
        np.testing.assert_array_equal(split1.columns[:5], [0, 0, 1, 2, 1])
        np.testing.assert_array_equal(split(split1, [a, d, c]).columns, split1.columns)
        np.testing.assert_array_equal(split(a, [a, b, c, d]).columns, a.columns)

    def test_sparse_components(self):
        # AB and BC are supported in different predictions. DE is separate.
        # The last column belongs to the dense backbone and must not split.
        labels = list(range(60))
        sequences = [b"AC"] * 5 + [b"C"] * 55

        def materialize(groups):
            columns = [v for j in groups for v in (j, 5)] + [5] * 55
            return Alignment(labels, sequences, np.array(columns), 6)

        ref = materialize([0, 0, 0, 0, 0])
        a = materialize([0, 0, 1, 2, 2])
        b = materialize([0, 1, 1, 2, 2])
        new = split(ref, [a, b])
        np.testing.assert_array_equal(new.columns[:10:2], [0, 0, 0, 1, 1])
        self.assertEqual(new.occupancy[-1], 60)
        self.assertEqual(new.width, 7)
        np.testing.assert_array_equal(split(ref, [b, a]).columns, new.columns)
        np.testing.assert_array_equal(split(new, [a, b]).columns, new.columns)
        dense = Alignment(labels, [b"C"] * 60, np.zeros(60, dtype=int), 1)
        np.testing.assert_array_equal(split(dense, [dense]).columns, dense.columns)

    def test_resolve_repeated_groups(self):
        from unittest.mock import patch

        def make(cols):
            return Alignment([0, 1, 2], [b"A"]*3, np.array(cols), 4)

        a = make([0, 1, 1])
        # Position zero tries to return. A newly exposed move at
        # position one must survive. Both are locked on the last pass.
        with patch("ensemble_quality._revisit_groups", side_effect=[
                make([2, 1, 1]), make([0, 3, 1]), make([0, 1, 1])]) as calls:
            out = _resolve_groups(a, [])
            np.testing.assert_array_equal(out.columns, [2, 3, 1])
            np.testing.assert_array_equal(a.columns, [0, 1, 1])
            self.assertEqual(calls.call_count, 3)

    def test_two_divided_columns(self):
        def make(cols):
            n = 100
            return Alignment(list(range(n)), [b"A"]*n,
                             np.array(cols + [9]*(n-len(cols))), 10)

        # Position zero has one partner in one panel, and would find two
        # everywhere at the destination. The original six-person column
        # hides that they form a separate pair.
        a = make([0,0,0,0,1,1,1,1,1,1])
        b = make([1,1,2,3,1,1,4,4,4,4])
        c = make([1,2,2,3,1,1,4,4,4,4])
        d = make([1,2,5,3,1,1,4,4,4,4])
        panel = [b,c,d]
        # Repeating c instead makes positions one and two a majority
        # exact subcolumn. Position zero then has no current partner.
        np.testing.assert_array_equal(_revisit_groups(a, [b,c,c]).columns,
                                      a.columns)
        np.testing.assert_array_equal(regroup_sparse(a, panel).columns, a.columns)
        out = _revisit_groups(a, panel)
        self.assertEqual(out.width, a.width)
        self.assertEqual(out.columns[0], 1)
        np.testing.assert_array_equal(out.columns[1:], a.columns[1:])
        np.testing.assert_array_equal(_revisit_groups(a, panel[::-1]).columns,
                                      out.columns)
        intact = make([0,0,0,2,1,1,1,1,1,1])
        np.testing.assert_array_equal(_revisit_groups(intact, panel).columns,
                                      intact.columns)

    def test_two_intact_columns(self):
        from ensemble_quality import _restore_columns
        def make(cols):
            return Alignment(list(range(80)), [b"A"]*80,
                             np.array(cols + [9]*(80-len(cols))), 10)
        ref = make([0,0,0,2,2])
        both = make([2,0,0,2,2])
        confirm = make([2,0,4,2,2])
        for panel in ([both, confirm, ref], [ref, confirm, both]):
            out = _restore_columns(ref, panel)
            np.testing.assert_array_equal(out.columns, both.columns)
        # No simultaneous witness, no destination majority, and a tie.
        for panel in ([ref, confirm, confirm], [ref, ref, both],
                      [ref, ref, both, confirm]):
            np.testing.assert_array_equal(_restore_columns(ref, panel).columns,
                                          ref.columns)

    def test_sparse_protection(self):
        labels = list(range(30))
        rows = [b"AC", b"AC"] + [b"C"] * 28
        a = Alignment(labels, rows, np.array([0, 2, 0, 2] + [2] * 28), 3)
        b = Alignment(labels, rows, np.array([0, 2, 1, 2] + [2] * 28), 3)
        np.testing.assert_array_equal(refine(a, [b]*3).columns, a.columns)
        np.testing.assert_array_equal(split(a, [b, b, a]).columns, a.columns)
        isolated = split(a, [b]*3)
        self.assertEqual(isolated.occupancy.max(), 30)
        self.assertEqual((isolated.occupancy == 1).sum(), 2)
        self.assertEqual(isolated.columns[1], isolated.columns[-1])


class RunTests(unittest.TestCase):
    def test_enumerate_runs(self):
        from ensemble_quality import _linked_runs
        rng = np.random.default_rng(4107)
        activated = 0
        for _ in range(180):
            lengths = rng.integers(1, 10, size=10)
            paths = [np.sort(rng.choice(18, length, replace=False)) for length in lengths]
            a = Alignment(list(range(len(lengths))), [b"A" * n for n in lengths],
                          np.concatenate(paths), 18)
            dest = a.columns + rng.integers(-3, 4, len(a.columns))
            ids = np.flatnonzero((dest >= 0) & (dest < a.width) & (dest != a.columns))
            single, selected, runs = _linked_runs(a, ids, dest[ids])
            eligible = set(ids)
            independent = []
            blocks = []
            for begin, end in zip(a.offsets[:-1], a.offsets[1:]):
                start = begin
                while start < end:
                    if start not in eligible:
                        start += 1
                        continue
                    stop = start + 1
                    while stop < end and stop in eligible:
                        stop += 1
                    original = a.columns[begin:end]
                    block = original.copy()
                    block[start-begin:stop-begin] = dest[start:stop]
                    free = []
                    for i in range(start, stop):
                        trial = original.copy()
                        trial[i-begin] = dest[i]
                        free.append(bool(np.all(np.diff(trial) > 0)))
                    independent.extend(free)
                    if not all(free) and np.all(np.diff(block) > 0):
                        blocks.append(list(range(start, stop)))
                    start = stop
            np.testing.assert_array_equal(independent, single)
            actual = [ids[selected[runs == k]].tolist() for k in np.unique(runs)]
            self.assertEqual(blocks, actual)
            activated += len(blocks)
        self.assertGreater(activated, 0)

    def test_supported_moves_against_sets(self):
        from ensemble_quality import _group_targets
        rng = np.random.default_rng(9301)
        triggered = 0
        for members in [2, 3, 5]:
            for _ in range(40):
                def make(cols):
                    return Alignment(list(range(60)), [b"A"]*60, np.array(cols), 7)

                base = make(rng.integers(0, 7, size=60))
                model = rng.integers(0, 5, size=60)
                panel = [make(np.where(rng.random(60) < 0.8, model,
                                       rng.integers(0, 7, size=60))) for _ in range(members)]
                ids = np.flatnonzero(base.columns != 6)
                expected = {}
                for i in ids:
                    group = [j for j in ids if all(x.columns[j] == x.columns[i] for x in panel)]
                    votes = Counter(base.columns[j] for j in group)
                    dest, count = votes.most_common(1)[0]
                    if 2*count <= len(group) or dest == base.columns[i]:
                        continue
                    old = set(np.flatnonzero(base.columns == base.columns[i])) - {i}
                    new = set(np.flatnonzero(base.columns == dest))
                    mates = [set(np.flatnonzero(x.columns == x.columns[i])) for x in panel]
                    if not any(m & old for m in mates):
                        continue
                    if all(len(m & new) > len(m & old) and
                           len(m & new)*len(old) > len(m & old)*len(new) for m in mates):
                        expected[i] = dest
                rows, targets = _group_targets(base, panel, ids)
                self.assertEqual(expected, dict(zip(rows, targets)))
                triggered += len(expected)
        self.assertGreater(triggered, 0)


class ComponentTests(unittest.TestCase):
    @staticmethod
    def expected_partition(group, panel):
        # Derive the vote from explicit sets with no integer encoding.
        votes = Counter()
        for other in panel:
            blocks = {}
            for x in group:
                blocks.setdefault(other.columns[x], set()).add(x)
            part = frozenset(frozenset(b) for b in blocks.values())
            for key, ids in blocks.items():
                if 1 < len(ids) < len(group) and other.occupancy[key] == len(ids):
                    votes[part, frozenset(ids)] += 1
        for (part, block), count in votes.items():
            if 2 * count > len(panel):
                return part
        votes = Counter()
        witnessed = {}
        isolated = Counter()
        for other in panel:
            blocks = {}
            for i in group:
                col = other.columns[i]
                if 10 * other.occupancy[col] >= len(other.labels):
                    return frozenset([frozenset(group)])
                blocks.setdefault(col, set()).add(i)
            part = frozenset(frozenset(b) for b in blocks.values())
            votes[part] += 1
            subset = witnessed.setdefault(part, set())
            for k, b in blocks.items():
                if len(b) > 1 and 2*len(b) > other.occupancy[k]:
                    subset.update(b)
                if other.occupancy[k] == 1:
                    isolated[part, next(iter(b))] += 1
        for part, n in votes.items():
            covered = witnessed[part]
            lost = set(group) - covered
            if (2*n > len(panel) and covered and
                    all(2*isolated[part, i] > len(panel) for i in lost)):
                return part
        return frozenset([frozenset(group)])

    def test_isolation_requires_a_shared_group(self):
        def make(cols):
            return Alignment(list(range(100)), [b"A"]*100,
                             np.array(cols + [9]*(100-len(cols))), 10)

        ref = make([0,0,0,1,2])
        a = make([0,0,1,0,2])
        b = make([3,3,4,2,3])
        # Two of three inputs isolate the last member globally.
        # Each pair has a third, different outside neighbour.
        out = split(ref, [ref, a, b])
        np.testing.assert_array_equal(out.columns[:3], [0,0,1])
        np.testing.assert_array_equal(split(out, [b, a, ref]).columns, out.columns)
        joint = make([3,3,4,3,4])
        alone = make([0,1,2,3,4])
        # A singleton inside the original column alone is insufficient.
        # Neither is a partition consisting of only isolated entries.
        for panel in [[ref, a, joint], [ref, alone, alone], [a, b, ref, ref]]:
            np.testing.assert_array_equal(split(ref, panel).columns, ref.columns)

    def test_join_intact_groups(self):
        def make(cols):
            return Alignment(list(range(100)), [b"A"]*100,
                             np.array(cols + [9]*(100-len(cols))), 10)

        ref = make([0,0,2,2,4,5,6,7])
        left = make([0,0,0,0,0,1,2,3])
        right = make([3,3,3,3,1,3,2,4])
        tied = make([0]*8)
        dense = make([0]*10)
        panel = [ref, left, right]
        out = _join_groups(ref, panel)
        np.testing.assert_array_equal(out.columns[:4], [0]*4)
        np.testing.assert_array_equal(split(ref, panel[::-1]).columns, out.columns)
        for other in [[ref, left, tied], [ref, dense, dense], [ref, left, right, ref]]:
            np.testing.assert_array_equal(_join_groups(ref, other).columns, ref.columns)
        # Pairs competing for a common partner are ambiguous.
        many = make([0,0,2,2,4,4])
        linked = make([0]*6)
        np.testing.assert_array_equal(_join_groups(many, [linked]*3).columns, many.columns)

    def test_join_does_not_fold_a_row(self):
        seq = [b"AA"] + [b"A"]*99
        ref = Alignment(list(range(100)), seq, np.array([0,2,0,2]+[9]*97), 10)
        alt = Alignment(list(range(100)), seq, np.array([1,2,1,2]+[9]*97), 10)
        np.testing.assert_array_equal(_join_groups(ref, [alt]*3).columns, ref.columns)
        singleton = Alignment(list(range(100)), [b"A"]*100, np.array([0,1,1]+[9]*97), 10)
        joined = Alignment(list(range(100)), [b"A"]*100, np.array([0]*3+[9]*97), 10)
        np.testing.assert_array_equal(_join_groups(singleton, [joined]*3).columns, singleton.columns)

    def test_reciprocal_groups(self):
        def make(ids):
            cols = ids + [8]*(80-len(ids))
            return Alignment(list(range(80)), [b"A"]*80, np.array(cols), 9)

        ref = make([0, 0, 0, 0, 1, 2])
        b = make([1, 1, 2, 2, 1, 2])
        c = make([3, 3, 4, 4, 3, 4])
        # Both groups cover 2 out of 3 members in their respective
        # alternate columns. Neither alternate column is exact.
        result = split(ref, [ref, b, c])
        np.testing.assert_array_equal(result.columns[:4], [0, 0, 1, 1])
        np.testing.assert_array_equal(split(result, [c, ref, b]).columns, result.columns)
        tie = make([3, 3, 4, 4, 3, 3])
        dense = make([0]*8)
        reverse = make([1, 1, 2, 2, 2, 2])
        # The two alternates provide evidence for different groups.
        crossed = split(ref, [ref, reverse, tie])
        np.testing.assert_array_equal(crossed.columns[:4], [0, 0, 1, 1])
        # The second group in tie is a whole alternate column. Its
        # exact repetition must still satisfy the earlier whole-column rule.
        old = split(ref, [ref, tie, tie])
        np.testing.assert_array_equal(old.columns[:4], [0, 0, 1, 1])
        # Now the first group ties and the second has an outside member.
        partial = make([3, 3, 4, 4, 3, 3, 4])
        for panel in [[ref, partial, partial], [ref, ref, b, c], [dense, b, c]]:
            np.testing.assert_array_equal(split(ref, panel).columns, ref.columns)

    def test_shared_partitions(self):
        rng = np.random.default_rng(365)
        for count in (3, 4, 5):
            for _ in range(40):
                size = int(rng.integers(3, 10))

                def make(cols):
                    tail = [9] * (100 - len(cols))
                    return Alignment(list(range(100)), [b"A"] * 100,
                                     np.array(list(cols) + tail), 10)

                ref = make([0] * size)
                ids = np.arange(size)
                # A bridge joins the whole component in one input.
                panel = [ref]
                model = rng.integers(0, 3, size)
                for i in range(count - 1):
                    choice = model if i <= count // 2 else rng.integers(0, 3, size)
                    label = rng.permutation(4)[choice]
                    # An outside row can prevent a complete column vote.
                    panel.append(make(np.r_[label, rng.integers(0, 5)]))
                expected = self.expected_partition(ids, panel)
                output = split(ref, panel)
                packed = output.columns[:size]
                actual = frozenset(frozenset(ids[packed == col]) for col in set(packed))
                self.assertEqual(actual, expected)
                np.testing.assert_array_equal(split(ref, panel[::-1]).columns, output.columns)
                np.testing.assert_array_equal(split(output, panel).columns, output.columns)

    def test_independent_labeling(self):
        rng = np.random.default_rng(9840)
        separated = 0
        for _ in range(60):
            n = int(rng.integers(45, 110))
            lengths = rng.integers(1, 8, n)
            labels = list(range(n))
            seqs = [b"A" * x for x in lengths]

            def make(width):
                cols = [np.sort(rng.choice(width - 1, int(length) - 1, replace=False))
                        for length in lengths]
                data = np.concatenate([np.r_[x, width - 1] for x in cols])
                return Alignment(labels, seqs, data, width)

            ref = make(90)
            panel = [make(int(rng.integers(20, 90))) for _ in range(3)]
            out = _separate(ref, panel)
            self.assertEqual(out.sequences, ref.sequences)
            self.assertEqual(out.labels, ref.labels)
            for i, j in zip(out.offsets[:-1], out.offsets[1:]):
                self.assertTrue(np.all(np.diff(out.columns[i:j]) > 0))
            last = -1
            for col in np.unique(ref.columns):
                ids = np.flatnonzero(ref.columns == col)
                dest = out.columns[ids]
                self.assertGreater(int(dest.min()), last)
                last = int(dest.max())
                if len(ids) * 10 >= n:
                    self.assertEqual(len(set(dest)), 1)
                    continue
                # Exhaustively build edges on the current column.
                roots = {i: {i} for i in ids}
                for a, b in combinations(ids, 2):
                    if any(member.columns[a] == member.columns[b] for member in panel):
                        group = roots[a] | roots[b]
                        for member in group:
                            roots[member] = group
                expected = {}
                for a in ids:
                    if a not in expected:
                        for block in self.expected_partition(roots[a], panel):
                            expected.update((i, block) for i in block)
                    actual = set(ids[dest == out.columns[a]])
                    self.assertEqual(actual, expected[a])
                    separated += len(actual) < len(ids)
            again = _separate(out, panel)
            np.testing.assert_array_equal(out.columns, again.columns)
            self.assertEqual(out.width, again.width)
        self.assertGreater(separated, 0)


if __name__ == "__main__":
    unittest.main()

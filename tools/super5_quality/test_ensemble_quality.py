"""Unit tests, with an optional byte-wise MUSCLE reference comparison."""
import os
import random
import subprocess
import tempfile
import unittest
from itertools import product
from pathlib import Path

import numpy as np

from ensemble_quality import Alignment, prepare, votes_for, ordered_path, refine, split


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


if __name__ == "__main__":
    unittest.main()

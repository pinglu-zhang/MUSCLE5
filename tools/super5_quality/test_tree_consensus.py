"""Check topology, leaves and local decision rules on anonymous trees."""
from fractions import Fraction
import random
import unittest

from tree_consensus import _pair_support, _regions, _single_changes, _structure, reconcile, splits


def by_support(primary, secondary):
    labels = splits(primary)[0]
    return reconcile((primary, secondary), dict.fromkeys(labels, 1))


def groups(tree):
    return set(splits(tree)[1])


class TestConsensus(unittest.TestCase):

    def test_occupancy_file(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from tree_consensus import occupancy
        with TemporaryDirectory() as folder:
            p = Path(folder) / "alignment.afa"
            p.write_bytes(b">row a\nA-.\nC\n>b\n-Y.\n-\n")
            self.assertEqual(occupancy(p), {"row a": 9, "b": 4})
            for raw in (b"", b"\n--", b">x\n..\n", b">x\nA\n>x\nY\n", b">a\nAB\n>b\nA\n",
                        b">x\nA?\n", b">a\nC\n>\nC\n"):
                p.write_bytes(raw)
                with self.assertRaises(ValueError):
                    occupancy(p)

    def test_paired_cli(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import subprocess
        import sys
        tool = Path(__file__).with_name("tree_consensus.py")
        with TemporaryDirectory() as folder:
            p = Path(folder)
            pair, matrix, result = p / "pair.nwk", p / "full.afa", p / "out.nwk"
            pair.write_text("((A,B)0.8,C,D);\n((A,C)0.6,B,D);\n")
            matrix.write_text(">D\n-Y-\n>C\nX-Y\n>B\n-Q-\n>A\nP-S\n")
            cmd = [sys.executable, "-B", tool, pair, matrix, result]
            run = subprocess.run(cmd, capture_output=True, check=True, timeout=15)
            self.assertIn(b"'local': 1", run.stdout)
            original = result.read_bytes()
            self.assertEqual(groups(result.read_text()), groups("((A,C),B,D);"))
            again = subprocess.run(cmd, capture_output=True, timeout=15)
            self.assertNotEqual(again.returncode, 0)
            self.assertEqual(result.read_bytes(), original)

    def test_character_votes(self):
        from tree_consensus import _States
        from itertools import product
        # Exhaust all nonempty sets on three states. Compare with an
        # independent search over the states on the two internal nodes.
        sets = [set(i for i in range(3) if mask & (1 << i)) for mask in range(1, 8)]
        samples = list(product(sets, repeat=4))
        def encode(items):
            return sum(sum(1 << k for k in s) << (32*i) for i, s in enumerate(items))
        def cost(a, b, c, d):
            return min((i not in a)+(i not in b)+(j not in c)+(j not in d)+(i != j)
                       for i in range(3) for j in range(3))
        ops = _States(len(samples))
        expected = [0, 0, 0]
        for a, b, c, d in samples:
            scores = [cost(a,b,c,d), cost(a,c,b,d), cost(a,d,b,c)]
            if scores.count(min(scores)) == 1:
                expected[scores.index(min(scores))] += 1
        x, y, z, w = map(encode, zip(*samples))
        self.assertEqual(ops.votes(x, y, z, w), tuple(expected))
        self.assertEqual(ops.combine(x, y), encode(a & b or a | b for a,b,_,_ in samples))
        self.assertEqual(ops.changes(x, y, z, w),
                         sum(cost(*s) << (32*i) for i, s in enumerate(samples)))
        self.assertEqual(_States(0).votes(0, 0, 0, 0), (0, 0, 0))

    def test_character_only_requires_shared_sides(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from tree_consensus import occupancy
        # AC replaces AB, but the last tree omits the DEF group
        # bordering the old edge. No gap pattern favors either resolution.
        a = "((A,B)0.9,C,((D,E)0.9,F)0.9);"
        b = "((A,C)0.6,B,((D,F)0.6,E)0.9);"
        # The outer group DEF is shared. Internal disagreement inside
        # that group alone must not bar the AC proposal.
        c = "((A,C)0.6,(B,D)0.6,(E,F)0.6);"
        with TemporaryDirectory() as folder:
            p = Path(folder) / "m.afa"
            p.write_text(">A\nA\n>B\nZ\n>C\nA\n>D\nZ\n>E\nZ\n>F\nZ\n")
            m = occupancy(p)
            self.assertEqual(reconcile((a, b), m)[1]["local"], 1)
            self.assertEqual(reconcile((a, c), m)[1]["local"], 0)

    def test_character_resolution(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from tree_consensus import occupancy
        trees = ["((A,B)0.8,C,D);", "((A,C)0.6,B,D);"]
        # First two columns favor AC. Suffixes encode no interval, a
        # single weak witness, direct opposition, or a tie with AD.
        with TemporaryDirectory() as folder:
            p = Path(folder) / "m.afa"
            for suffix, changed in [([""]*4, True), (["X","-","X","-"], True),
                                    (["X","X","-","-"], False),
                                    (["XX","--","X-","-X"], False)]:
                p.write_text("".join(f">{k}\n{s}{t}\n" for k,s,t in
                                     zip("ABCD", ["AA","ZZ","AA","ZZ"], suffix)))
                result, stats = reconcile(trees, occupancy(p))
                self.assertEqual(groups(result), groups(trees[int(changed)]))
                self.assertEqual(stats["local"], int(changed))
            # One vote each for AB and AC. The single gap run is insufficient.
            p.write_text(">A\nAAX\n>B\nZA-\n>C\nAZX\n>D\nZZ-\n")
            self.assertEqual(groups(reconcile(trees, occupancy(p))[0]), groups(trees[0]))

    def test_two_reported_zeros(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from tree_consensus import occupancy
        a = "((A,B)0,C,D);"
        b = "((A,C)0,B,D);"
        with TemporaryDirectory() as folder:
            p = Path(folder) / "m.afa"
            # The final interval favors AB. Positions with observed
            # symbols distinguish AC from AB independently.
            p.write_text(">A\nAAX\n>B\nZZX\n>C\nAA-\n>D\nZZ-\n")
            data = occupancy(p)
            result, stats = reconcile((a, b), data)
            self.assertEqual(groups(result), groups(b))
            self.assertEqual(stats["local"], 1)
            self.assertEqual(groups(reconcile((b, a), data)[0]), groups(b))
            for primary in (a.replace(")0,", ")0.1,"), a.replace(")0,", ")1,")):
                self.assertEqual(groups(reconcile((primary, b), data)[0]), groups(a))
            self.assertEqual(groups(reconcile((a, b), dict(data))[0]), groups(a))
            p.write_text(">A\nAA\n>B\nZA\n>C\nAZ\n>D\nZZ\n")
            self.assertEqual(groups(reconcile((a, b), occupancy(p))[0]), groups(a))
            # A competing edge with a different boundary cannot use the vote.
            p.write_text(">A\nA\n>B\nZ\n>C\nA\n>D\nZ\n>E\nZ\n>F\nZ\n")
            first = "((A,B)0,C,((D,E)1,F)1);"
            second = "((A,C)0,(B,D)0,(E,F)0);"
            self.assertEqual(reconcile((first, second), occupancy(p))[1]["local"], 0)

    def test_unobserved_resolution_veto(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from tree_consensus import occupancy
        trees = ["((A,B)0.8,C,D);", "((A,C)0.6,B,D);"]
        # Two separate intervals favour AC. A column voting for AD is
        # a veto only if AD beats the combined support for both inputs.
        ad = ["A", "Q", "Q", "A"]
        ac = ["A", "Q", "A", "Q"]
        ab = ["A", "A", "Q", "Q"]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "letters.afa"
            for votes, changed in [([ad], False), ([ad, ac], True),
                                   ([ad, ad, ac, ab], True),
                                   ([ad, ad, ad, ac, ab], False)]:
                rows = zip("ABCD", ["A-A", "-Z-", "A-A", "-Z-"], *votes)
                path.write_text("".join(f">{k}\n{base}{''.join(tail)}\n"
                                        for k, base, *tail in rows))
                result, stats = reconcile(trees, occupancy(path))
                self.assertEqual(groups(result), groups(trees[int(changed)]))
                self.assertEqual(stats["local"], int(changed))

    def test_character_veto(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from tree_consensus import occupancy
        trees = ["((A,B)0.8,C,D);", "((A,C)0.6,B,D);"]
        with TemporaryDirectory() as folder:
            p = Path(folder) / "m.afa"
            for suffix, keep in [(["a","A","Z","Z"], True),
                                 (["A","Z","A","Z"], False),
                                 (["AA","AZ","ZA","ZZ"], False),
                                 (["a","a","z","."], False)]:
                base = ["A-A","-Z-","A-A","-Z-"]
                p.write_text("".join(f">{k}\n{s}{t}\n" for k,s,t in zip("ABCD",base,suffix)))
                m = occupancy(p)
                result, stats = reconcile(trees, m)
                self.assertEqual(groups(result), groups(trees[0 if keep else 1]))
                self.assertEqual(stats["local"], int(not keep))
                self.assertEqual(occupancy(p).symbols, m.symbols)

    def test_requires_a_pair(self):
        a = "(A,B,C);"
        for wrong in [a, [a], [a, a, a]]:
            with self.assertRaises(ValueError):
                reconcile(wrong, dict(A=1, B=1, C=1))

    def test_intervals_against_columns(self):
        from tree_consensus import _paired_runs
        rng = random.Random(314159)
        for _ in range(200):
            cols = [[rng.randrange(3) for _ in range(37)] for _ in range(4)]
            # 0/1 are definite. 2 denotes ambiguity.
            masks = [(sum((x == 1) << j for j, x in enumerate(row)),
                      sum((x != 0) << j for j, x in enumerate(row))) for row in cols]
            count = 0
            previous = None
            for col in zip(*cols):
                if col in [(1, 1, 0, 0), (0, 0, 1, 1)] and col != previous:
                    count += 1
                previous = col
            self.assertEqual(_paired_runs(*masks), count)

    def test_fitch_combine(self):
        from itertools import product
        from tree_consensus import _combine
        states = {(0, 0): {0}, (1, 1): {1}, (0, 1): {0, 1}}
        for a, b in product(states, repeat=2):
            expected = states[a] & states[b] or states[a] | states[b]
            self.assertEqual(states[_combine(a, b)], expected)

    def test_paired_runs(self):
        from tree_consensus import _paired_runs, _intervals
        self.assertEqual(_intervals(0b110111001), 3)
        a = (0b110101, 0b110111)
        b = (0b110101, 0b110101)
        c = (0b001010, 0b001010)
        self.assertEqual(_paired_runs(a, b, c, c), 4)
        self.assertEqual(_paired_runs(c, c, b, a), 4)

    def test_single_witness_does_not_decide(self):
        a, b = "((A,B)0.8,C,D);", "((A,C)0.6,B,D);"
        result, info = reconcile((a, b), dict(A=3, B=0, C=3, D=0))
        self.assertEqual(groups(result), groups(a))
        self.assertEqual(info["local"], 0)

    def test_opposing_runs(self):
        a = "((A,B)0.8,C,D);"
        b = "((A,C)0.6,B,D);"
        # AC has two independent witnesses. AB has one, so keep AB.
        matrix = dict(A=7, B=2, C=5, D=0)
        chosen, stats = reconcile((a, b), matrix)
        self.assertEqual(groups(chosen), groups(a))
        self.assertEqual(stats["local"], 0)

    def test_local_gap_topology(self):
        a = "((A,B)0.8,C,D);"
        b = "((A,C)0.6,B,D);"
        for first in "ABCD":
            def orient(t):
                return t.replace(first, "0_" + first)
            rows = {orient(x): (5 if x in "AC" else 2) for x in "ABCD"}
            out, n = reconcile([orient(a), orient(b)], rows)
            self.assertEqual(groups(out), groups(orient(b)))
            self.assertEqual(n["local"], 1)
            out, n = reconcile([orient(a), orient(a)], rows)
            self.assertEqual(groups(out), groups(orient(a)))
            self.assertEqual(n["local"], 0)
            with self.assertRaises(ValueError):
                reconcile([orient(a), orient(b)], {})

    def test_coupled_changes(self):
        from tree_consensus import _coupled_changes
        a = "((A,B)0.8,E,(C,D)0);"
        b = "((A,E)0.3,D,(B,C)0.85);"
        names, values = splits(a)
        _, other = splits(b)
        children, parent = _structure(len(names), values)
        result = _coupled_changes(values, values, other, children, parent)
        self.assertEqual(result, (set(values), set(other)))
        # The first move is not justified by itself. A weak second
        # split, a zero alternative or two positive old scores must fail.
        for old, new in ((a, b.replace("0.85", "0.75")),
                         (a, b.replace("0.3", "0")),
                         (a.replace("D)0", "D)0.01"), b)):
            old_values = splits(old)[1]
            alt = splits(new)[1]
            self.assertEqual(_coupled_changes(old_values, old_values, alt, children, parent),
                             (set(), set()))

    def test_coupled_orientation(self):
        from tree_consensus import _coupled_changes
        for letter in "ABCDE":
            def rename(s):
                return s.replace(letter, "0_"+letter)
            a = rename("((A,B)0,E,(C,D)0.5);")
            b = rename("((A,E)0.35,D,(B,C)0.6);")
            names, values = splits(a)
            _, alt = splits(b)
            children, parent = _structure(len(names), values)
            self.assertEqual(_coupled_changes(values, values, alt, children, parent),
                             (set(values), set(alt)))
            # Only the first replacement would be justified at a tie.
            alt = splits(b.replace("0.6", "0.5"))[1]
            self.assertEqual(_coupled_changes(values, values, alt, children, parent),
                             (set(), set()))

    def test_single_resolution(self):
        a = "((A:1.0,B:2e-5)0.20:4,C,D);"
        b = "((A,C)0.80,B,D);"
        new, stats = by_support(a, b)
        self.assertEqual(stats, dict(leaves=4, shared=0, conflicts=1, compared=1, replaced=1, changed=1, local=0))
        self.assertEqual(groups(new), groups(b))
        self.assertNotIn(":", new)
        self.assertEqual(groups(by_support(b, a)[0]), groups(b))

    def test_tie(self):
        a = "((A,B)0.8,C,D);"
        new, info = by_support(a, "((A,C)0.8,B,D);")
        self.assertEqual(info['changed'], 0)
        self.assertEqual(groups(new), groups(a))

    def test_reoriented_tree(self):
        a = "((A,B)0.2,C,(D,E)0.7);"
        b = "(E,D,(C,(A,B)0.2)0.7);"
        self.assertEqual(splits(a), splits(b))
        new, info = by_support(a, b)
        self.assertEqual(info['shared'], 2)
        self.assertEqual(groups(new), groups(b))

    def test_local_dominance(self):
        a = "((A,B)0.3,C,(D,E)0.8);"
        b = "((A,D)0.9,C,(B,E)0.6);"
        new, info = by_support(a, b)
        self.assertEqual(info['compared'], 1)
        self.assertEqual(info['changed'], 2)
        self.assertEqual(groups(new), groups(b))

    def test_tradeoff_rejected(self):
        a = "((A,B)0.3,C,(D,E)0.8);"
        b = "((A,D)0.7,C,(B,E)0.7);"
        new, info = by_support(a, b)
        self.assertEqual(info['changed'], 0)
        self.assertEqual(groups(new), groups(a))

    def test_support_on_wider_splits(self):
        # In the alternative the strongest support shifts from a 3|3
        # split to a 2|4 split. The sorted values alone favor that tree.
        a = "((A,B)0.1,C,(D,(E,F)0.2)0.95);"
        b = "((A,C)0.951,E,(B,(D,F)0.201)0.1);"
        new, info = by_support(a, b)
        # Keep the central split, but recover the stronger end splits.
        self.assertEqual(info["changed"], 2)
        self.assertEqual(groups(new), groups("((A,C),B,(E,(D,F)));"))
        improved = "((A,C)0.201,E,(B,(D,F)0.1)0.951);"
        self.assertEqual(groups(by_support(a, improved)[0]), groups(b))

    def test_pair_weights_are_unrooted(self):
        a = {15: 0.15, 7: 0.55, 3: 0.20}
        widths = {x: x.bit_count() for x in a}
        reverse = {x: 6 - w for x, w in widths.items()}
        self.assertEqual(_pair_support(a, a, widths), Fraction(8*35 + 9*55, 25*100))
        self.assertEqual(_pair_support(a, a, widths), _pair_support(a, a, reverse))

    def test_shared_subtrees_count_once(self):
        a = "((A,B)0.1,C,(D,(E,F)0.2)0.95);"
        b = "((A,C)0.951,E,(B,(D,F)0.201)0.1);"
        for leaf in "ABCDEF":
            with self.subTest(leaf=leaf):
                cluster = f"({leaf},(G,(H,I)0.8)0.7)0.9"
                aa, bb = (x.replace(leaf, cluster) for x in (a, b))
                names, left = splits(aa)
                right = splits(bb)[1]
                common = left.keys() & right.keys()
                regions, widths = _regions(len(names), left, common)
                self.assertEqual(len(regions), 1)
                self.assertEqual(sorted(min(s, 6-s) for s in widths.values()), [2, 2, 3])
                expected = "((A,C),B,(E,(D,F)));".replace(leaf, cluster)
                self.assertEqual(groups(by_support(aa, bb)[0]), groups(expected))

    def test_single_change_is_local(self):
        a = "((A,B)0.9,C,(D,E)0.1);"
        b = "((A,C)0.6,D,(B,E)0.95);"
        # The alternative wins by rank. Restore the stronger AB only
        # if that replacement is compatible with the other end.
        new, info = by_support(a, b)
        self.assertEqual(info["changed"], 2)
        self.assertEqual(groups(new), groups(b))
        left = "((A,B)0.3,C,(D,E)0.9);"
        right = "((A,C)0.8,D,(B,E)0.6);"
        mixed, info = by_support(left, right)
        self.assertEqual(groups(mixed), groups("((A,C),B,(D,E));"))
        self.assertEqual(info["changed"], 1)

    def test_paired_conflicts(self):
        from tree_consensus import _double_changes

        for order in ("A", "B", "C", "D", "E"):
            # Vary which leaf supplies the anchor without changing the example.
            def relabel(value):
                return value.replace(order, "0")

            first = relabel("((A,B)0,C,(D,E)0.8);")
            second = relabel("((A,D)0.9,C,(B,E)0.6);")
            a, b = splits(first)[1], splits(second)[1]
            changed = _double_changes(a, a, b, *_structure(5, a))
            self.assertEqual(changed, (set(a), set(b)))
            self.assertFalse(_single_changes(a, a, b, *_structure(5, a)))
            supported = splits(relabel("((A,B)0.01,C,(D,E)0.8);"))[1]
            self.assertEqual(_double_changes(supported, supported, b, *_structure(5, supported)),
                             (set(), set()))
            tied_zero = splits(relabel("((A,D)0.9,C,(B,E)0);"))[1]
            self.assertEqual(_double_changes(a, a, tied_zero, *_structure(5, a)),
                             (set(), set()))
            weak = splits(relabel("((A,D)0.7,C,(B,E)0.7);"))[1]
            self.assertEqual(_double_changes(a, a, weak, *_structure(5, a)), (set(), set()))

    def test_neighbour_search_matches_exhaustive_conflicts(self):
        from tree_consensus import _double_changes

        rng = random.Random(553)
        checked = 0

        def random_tree(n):
            items = [f"t{k}" for k in range(n)]
            while len(items) > 3:
                x = items.pop(rng.randrange(len(items)))
                y = items.pop(rng.randrange(len(items)))
                items.append(f"({x},{y}){rng.randrange(5)/4}")
            return splits("(" + ",".join(items) + ");")[1]

        for n in range(4, 30):
            for _ in range(8):
                a, b = random_tree(n), random_tree(n)
                exclusive = a.keys() - b.keys()
                expected = {}
                pairs = {}
                for y in b.keys() - a.keys():
                    bad = [x for x in exclusive if x & y and x & ~y and y & ~x]
                    if len(bad) == 2:
                        pairs.setdefault(frozenset(bad), []).append(y)
                    if len(bad) == 1 and b[y] > a[bad[0]]:
                        expected[bad[0]] = y
                result = _single_changes(exclusive, a, b, *_structure(n, a))
                self.assertEqual(result, expected)
                removed, added = set(), set()
                for past, new in pairs.items():
                    if len(new) != 2:
                        continue
                    u = sorted(a[x] for x in past)
                    v = sorted(b[x] for x in new)
                    if u[0] == 0 and v[0] > 0 and v[1] >= u[1]:
                        removed.update(past)
                        added.update(new)
                self.assertEqual(_double_changes(exclusive, a, b, *_structure(n, a)),
                                 (removed, added))
                self.assertFalse(removed.intersection(result))
                checked += len(result)
        self.assertGreater(checked, 0)

    def test_separate_conflicts(self):
        a = "((A,B)0.3,C,(D,(E,F)0.9)0.5);"
        b = "((A,C)0.6,B,(F,(D,E)0.4)0.7);"
        new, info = by_support(a, b)
        self.assertEqual(info['compared'], 2)
        self.assertEqual(info['changed'], 1)
        self.assertEqual(groups(new), groups("((A,C),B,(D,(E,F)));"))

    def test_shared_subtree(self):
        a = "((A,B)0.4,C,(D,E)0.2);"
        b = "((A,C)0.7,B,(D,E)0.1);"
        new, info = by_support(a, b)
        self.assertEqual(info['changed'], 1)
        self.assertEqual(groups(new), groups(b))

    def test_names(self):
        a = "(('A, (1)',B)0.2,'a''s',D);"
        new, _ = by_support(a, a)
        self.assertEqual(splits(new)[0], ["A, (1)", "B", "D", "a's"])
        self.assertEqual(groups(new), groups(a))
        self.assertEqual(by_support("(C,A,B);", "(B,A,C);")[0], "(A,B,C);")

    def test_invalid(self):
        a = "((A,B)0.9,C,D);"
        for b in ["((A,B),C,D);", "((A,B)0.9,C,E);", "(A,C,C);",
                  "(A,B,C,D);", "((A,B)1.5,C,D);", "((A,B)nan,C,D);",
                  "((A,B)0.1,C,D)", "((A,B)0.2,(C,D)0.3);", "(A,B,C);(A,B,C);"]:
            with self.subTest(tree=b):
                with self.assertRaises(ValueError):
                    by_support(a, b)

    def test_random_topologies(self):
        rng = random.Random(73)
        bits = random.Random(939)

        def generate(n):
            trees = [f"leaf{i}" for i in range(n)]
            while len(trees) > 3:
                x = trees.pop(rng.randrange(len(trees)))
                y = trees.pop(rng.randrange(len(trees)))
                trees.append(f"({x},{y}){rng.random():.3f}")
            return "(" + ",".join(trees) + ");"

        replacements = 0
        for n in range(4, 44):
            for _ in range(6):
                a, b = generate(n), generate(n)
                new, stats = by_support(a, b)
                old, alt, result = groups(a), groups(b), groups(new)
                self.assertEqual(len(result), n-3)
                self.assertLessEqual(old & alt, result)
                self.assertLessEqual(result, old | alt)
                self.assertEqual(len(old - result), stats["changed"])
                self.assertEqual(by_support(a, b)[0], new)
                masks = {k: bits.getrandbits(12) for k in splits(a)[0]}
                tree, info = reconcile((a, b), masks)
                chosen = groups(tree)
                self.assertLessEqual(old & alt, chosen)
                self.assertLessEqual(chosen, old | alt)
                self.assertEqual(len(old - chosen), info["changed"])
                self.assertEqual(len(chosen - result), info["local"])
                replacements += stats["changed"]
        self.assertGreater(replacements, 0)


if __name__ == "__main__":
    unittest.main()

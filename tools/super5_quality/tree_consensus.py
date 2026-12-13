"""Resolve local conflicts between two supported trees using the full alignment.

The output contains topology only. Branch lengths and support annotations
of the inputs are specific to their alignments and cannot be transferred.
"""
import argparse
from array import array
from struct import pack_into
from fractions import Fraction
from math import isfinite
from pathlib import Path
import re

_TOKEN = re.compile(r"'(?:[^']|'')*'|[(),:;]|[^\s'(),:;\[\]]+")


def _tokens(text):
    end = 0
    for match in _TOKEN.finditer(text):
        if text[end:match.start()].strip():
            raise ValueError("Unsupported Newick annotation")
        yield match.group()
        end = match.end()
    if text[end:].strip():
        raise ValueError("Malformed Newick input")


def _number(token):
    value = float(token)
    if not isfinite(value):
        raise ValueError("Non-finite branch value")
    return value


def _parse(text):
    """Read the unrooted binary Newick emitted by VeryFastTree."""
    stream = iter(_tokens(text))
    token = next(stream, None)
    stack = []
    postorder = []
    leaves = set()
    while True:
        if token == "(":
            stack.append([])
            token = next(stream, None)
            continue
        if not token or token in ",:;)" or not stack:
            raise ValueError("Expected a non-empty leaf label")
        label = token[1:-1].replace("''", "'") if token.startswith("'") else token
        if not label or label in leaves:
            raise ValueError("Empty or duplicate leaf label")
        leaves.add(label)
        node = label
        token = next(stream, None)
        confidence = None
        while True:
            if token == ":":
                length = next(stream, None)
                if length is None:
                    raise ValueError("Missing branch length")
                _number(length)
                token = next(stream, None)
            position = len(postorder)
            postorder.append((node, confidence))
            if not stack:
                if token != ";" or next(stream, None) is not None:
                    raise ValueError("Expected one complete Newick tree")
                return sorted(leaves), postorder
            stack[-1].append(position)
            if token == ",":
                token = next(stream, None)
                break
            if token != ")":
                raise ValueError("Expected a separator or closing parenthesis")
            node = stack.pop()
            if len(node) != (2 if stack else 3):
                raise ValueError("Expected an unrooted, fully bifurcating tree")
            token = next(stream, None)
            confidence = None
            if token is not None and token not in (":", ",", ")", ";"):
                confidence = _number(token)
                if not 0.0 <= confidence <= 1.0:
                    raise ValueError("Expected support in the range [0, 1]")
                token = next(stream, None)


def splits(text):
    """Orient each nontrivial bipartition away from the first sorted leaf."""
    labels, nodes = _parse(text)
    index = {label: i for i, label in enumerate(labels)}
    universe = (1 << len(labels)) - 1
    bits = []
    support = {}
    for node, value in nodes:
        if isinstance(node, str):
            group = 1 << index[node]
        else:
            group = 0
            for child in node:
                group |= bits[child]
            if group != universe:
                key = universe ^ group if group & 1 else group
                support[key] = value
        bits.append(group)
    if len(support) != len(labels) - 3 or bits[-1] != universe:
        raise ValueError("Invalid split set")
    return labels, support


def _structure(n, edges):
    """Build a hierarchy from compatible clades, deepest first."""
    top = {1 << i: 1 << i for i in range(1, n)}
    available = set(top)
    children, parent = {}, {}
    root = (1 << n) - 2
    for group in sorted([*edges, root], key=int.bit_count):
        first = group & -group
        left = top.get(first)
        right = group ^ left if left else 0
        if left not in available or right not in available or left & right:
            raise ValueError("Incompatible or unresolved split set")
        children[group] = left, right
        parent[left] = parent[right] = group
        available.remove(left)
        available.remove(right)
        available.add(group)
        top[first] = group
    if available != {root}:
        raise ValueError("Incomplete topology")
    return children, parent


def _regions(n, edges, common):
    """Group disagreements by the nearest containing shared split."""
    children, parent = _structure(n, edges)
    root = (1 << n) - 2
    boundary = {root: root}
    regions = {}
    ordered = sorted(edges, key=int.bit_count)
    widths = {}
    for edge in ordered:
        if edge not in common:
            # Each shared subtree is one terminal at this boundary.
            left, right = children[edge]
            widths[edge] = widths.get(left, 1) + widths.get(right, 1)
    for edge in reversed(ordered):
        if edge in common:
            boundary[edge] = edge
        else:
            group = boundary[parent[edge]]
            boundary[edge] = group
            regions.setdefault(group, []).append(edge)
    return regions, widths


def _format(labels, edges):
    children, _ = _structure(len(labels), edges)
    root = (1 << len(labels)) - 2
    left, right = children[root]
    stack = [");", right, ",", left, ",", 1, "("]
    parts = []
    while stack:
        part = stack.pop()
        if isinstance(part, str):
            parts.append(part)
        elif part in children:
            left, right = children[part]
            stack.extend((")", right, ",", left, "("))
        else:
            name = labels[part.bit_length() - 1]
            if re.search(r"[\s'(),:;\[\]]", name):
                name = "'" + name.replace("'", "''") + "'"
            parts.append(name)
    return "".join(parts)


def _pair_support(edges, values, widths):
    """Mean support weighted by pairs of boundary groups crossing each split."""
    # A binary region with m internal edges has m + 3 terminals, including
    # the complement of the containing split (the anchor for the root).
    n = len(edges) + 3
    total = 0
    weighted = 0
    for edge in edges:
        size = widths[edge]
        pairs = size * (n - size)
        # Exact arithmetic makes comparisons independent of traversal order.
        weighted += pairs * Fraction(str(values[edge]))
        total += pairs
    return weighted / total


def _single_changes(chosen, values, other, children, parent):
    """Enumerate the two possible replacements of each internal edge."""
    replacements = {}
    for edge in chosen:
        # Around an internal edge, the four subtrees are its two children,
        # its sibling and the outside (which contains the anchor). Only
        # two other bipartitions preserve every surrounding edge.
        sibling = parent[edge] ^ edge
        for child in children[edge]:
            candidate = sibling | child
            if candidate in other and other[candidate] > values[edge]:
                replacements[edge] = candidate
                break
    return replacements


def _double_changes(chosen, values, other, children, parent):
    """Look for two alternatives that each conflict with both neighbouring splits."""
    available = set(chosen)
    removed, added = set(), set()

    def consider(x, y, alternatives):
        before = sorted((values[x], values[y]))
        # Both alternatives contradict both old splits. Do not discard
        # two positive supports together on the strength of ranks alone.
        if before[0] > 0:
            return
        for left, right in alternatives:
            if left not in other or right not in other:
                continue
            after = sorted((other[left], other[right]))
            if after[0] > 0 and after[1] >= before[1]:
                removed.update((x, y))
                added.update((left, right))

    for x in available:
        # Collapse the surrounding subtrees into five terminals. Each of
        # the two replacements must pair one terminal from each end.
        a, b = children[x]
        up = parent[x]
        sibling = up ^ x
        if sibling in available and x < sibling:
            c, d = children[sibling]
            consider(x, sibling, ((a | c, b | d), (a | d, b | c)))
        if up in available:
            # One end contains the anchor, so represent its pair by
            # the complementary clade, oriented away from the anchor.
            outside = parent[up]
            c = outside ^ up
            consider(x, up, ((a | c, outside ^ b), (b | c, outside ^ a)))
    return removed, added


def _coupled_changes(chosen, values, other, children, parent):
    """Find a one-edge alternative that unlocks a second adjacent edge."""
    available = set(chosen)
    removed, added = set(), set()

    def join(a, b):
        # A negative mask denotes the side containing the anchor. The
        # complement of the union is then the split's canonical side.
        group = a | b
        return ~group if group < 0 else group

    def try_order(x, y, ends, far, middle):
        # The five subtrees form a path: two at each end, one at the
        # middle node. Join a near end to the middle, leaving its mate
        # free to join one of the far ends in the alternative tree.
        for near, mate in (ends, ends[::-1]):
            first = join(near, middle)
            if other.get(first, 0) <= 0:
                continue
            for tip in far:
                second = join(mate, tip)
                if other.get(second, 0) <= 0:
                    continue
                if other[first] > values[x]:
                    # The single-edge rule already adopts the first split.
                    # Require a further gain over that partial solution.
                    if other[second] <= values[y]:
                        continue
                elif other[second] < values[x]:
                    # Without an independent gain the second split must
                    # cover the strongest old score, the other is zero.
                    continue
                removed.update((x, y))
                added.update((first, second))

    def visit(x, y, ends, far, middle):
        if min(values[x], values[y]) > 0:
            return
        try_order(x, y, ends, far, middle)
        try_order(y, x, far, ends, middle)

    for x in available:
        up = parent[x]
        sibling = up ^ x
        if sibling in available and x < sibling:
            visit(x, sibling, children[x], children[sibling], ~up)
        if up in available:
            outside = parent[up]
            visit(x, up, children[x], (outside ^ up, ~outside), sibling)
    return removed, added


def _resolve_supported(primary, secondary):
    """Compare support in each region bounded by shared splits, keeping ties."""
    labels, a = splits(primary)
    second_labels, b = splits(secondary)
    if labels != second_labels:
        raise ValueError("The two trees have different leaves")
    if None in a.values() or None in b.values():
        raise ValueError("Both trees must have internal branch support")
    shared = a.keys() & b.keys()
    primary_regions, primary_widths = _regions(len(labels), a, shared)
    other_regions, other_widths = _regions(len(labels), b, shared)
    if primary_regions.keys() != other_regions.keys():
        raise ValueError("Inconsistent disagreement regions")
    chosen = set(shared)
    regions = []
    for boundary, first in primary_regions.items():
        second = other_regions[boundary]
        if len(first) != len(second):
            raise ValueError("Inconsistent region size")
        # Rank comparisons ignore how many boundary pairs each split affects.
        # Reject a resolution if it lowers support weighted by pair counts.
        before = sorted(a[x] for x in first)
        after = sorted(b[x] for x in second)
        if (before != after and all(y >= x for x, y in zip(before, after))
                and _pair_support(second, b, other_widths) >= _pair_support(first, a, primary_widths)):
            selected, values, other = second, b, a
        else:
            selected, values, other = first, a, b
        chosen.update(selected)
        regions.append((first, selected, values, other))

    # Evaluate all swaps against the same topology. Within each region
    # they come from one compatible alternative. Other regions retain
    # the shared boundaries, so there is no cross-region interference.
    children, parent = _structure(len(labels), chosen)
    changed = replaced = 0
    for first, selected, values, other in regions:
        swaps = _single_changes(selected, values, other, children, parent)
        removed, added = _double_changes(selected, values, other, children, parent)
        # In a resolved alternative tree these exchanges cannot overlap.
        # Otherwise adding their compatible splits would overfill the tree.
        if len(removed) != len(added) or removed.intersection(swaps):
            raise ValueError("Overlapping local changes")
        unlocked, proposed = _coupled_changes(selected, values, other, children, parent)
        # Several changes may use the same first step. Count it once.
        removed.update(swaps)
        removed.update(unlocked)
        added.update(swaps.values())
        added.update(proposed)
        if len(removed) != len(added):
            raise ValueError("Inconsistent coupled changes")
        chosen.difference_update(removed)
        chosen.update(added)
        count = sum(edge not in chosen for edge in first)
        changed += count
        replaced += int(count > 0)
    stats = dict(leaves=len(labels), shared=len(shared), conflicts=len(a) - len(shared),
                 compared=len(primary_regions), replaced=replaced, changed=changed)
    return labels, chosen, (a, b), stats


def _combine(left, right):
    """Fitch sets as two bit masks: definitely present and possibly present."""
    x, u = left
    y, v = right
    return (x & v) | (y & u), (u & v) | x | y


def _intervals(bits):
    return (bits & ~(bits << 1)).bit_count()


def _paired_runs(a, b, c, d):
    """Count contiguous witnesses for AB|CD, in both polarities."""
    return (_intervals(a[0] & b[0] & ~(c[1] | d[1])) +
            _intervals(c[0] & d[0] & ~(a[1] | b[1])))


class _Observations(dict):
    """Gap masks with packed categorical observations for informative sites."""

    def pack(self, coordinates, width):
        # An unknown leaf permits every state. Fewer than four observed
        # leaves cannot distinguish the three resolutions of a quartet.
        once = twice = three = four = 0
        for mask in self.values():
            four |= three & mask
            three |= twice & mask
            twice |= once & mask
            once |= mask
        sites = [i for i, bit in enumerate(format(four, f"0{width}b")) if bit == "1"]
        positions = {i: j * 4 for j, i in enumerate(sites)}
        self.symbols = {}
        self.states = _States(len(sites))
        unknown = ((1 << 26) - 1).to_bytes(4, "little") * len(sites)
        for name, (indices, symbols) in coordinates.items():
            row = bytearray(unknown)
            for col, symbol in zip(indices, symbols):
                offset = positions.get(col)
                if offset is not None:
                    pack_into("<I", row, offset, 1 << (symbol - 65))
            self.symbols[name] = int.from_bytes(row, "little")


class _States:
    """One 32-bit lane per site. Lower 26 bits encode the possible letters."""

    def __init__(self, count):
        self.unit = int.from_bytes(b"\x01\x00\x00\x00" * count, "little")
        self.high = self.unit << 31
        self.low = self.high - self.unit

    def empty(self, states):
        # A nonzero lane carries into its guard bit but never into
        # the next lane. Return a zero or one at each lane's low bit.
        return self.unit ^ (((states + self.low) & self.high) >> 31)

    def combine(self, a, b):
        shared = a & b
        missing = self.empty(shared) * ((1 << 26) - 1)
        return shared | ((a | b) & missing)

    def changes(self, a, b, c, d):
        # Only the three joins vary between resolutions. Subtree costs
        # are common to all three and can be omitted.
        left = self.combine(a, b)
        right = self.combine(c, d)
        return self.empty(a & b) + self.empty(c & d) + self.empty(left & right)

    def votes(self, a, b, c, d):
        x = self.changes(a, b, c, d)
        y = self.changes(a, c, b, d)
        z = self.changes(a, d, b, c)

        def best(i, j, k):
            # The guard survives precisely when j > i and k > i.
            cut = i + self.unit
            return (((self.high | j) - cut) &
                    ((self.high | k) - cut) & self.high).bit_count()

        return best(x, y, z), best(y, x, z), best(z, x, y)


def _quartets(labels, children, parent, candidates, states, combine):
    """Reroot messages only along the paths to queried edges."""
    root = (1 << len(labels)) - 2
    active = set(candidates)
    below = {1 << i: states[k] for i, k in enumerate(labels)}
    for group, (a, b) in children.items():
        below[group] = combine(below[a], below[b])
        if group not in active:
            del below[a], below[b]
        elif group != root:
            active.add(parent[group])

    outside = {root: below[1]}
    for group in reversed(children):
        if group not in active:
            continue
        above = outside.pop(group)
        a, b = children[group]
        for edge, sibling in ((a, b), (b, a)):
            if edge not in active:
                continue
            outside[edge] = combine(above, below[sibling])
            if edge not in candidates:
                continue
            left = candidates[edge]
            right = edge ^ left
            border = left, right, sibling, group
            yield edge, border, (below[left], below[right], below[sibling], above)
        del below[a], below[b]


def _review_local(labels, selected, pair, matrix):
    """Check gap evidence and protect edges supported by observed states."""
    if set(labels) != set(matrix):
        raise ValueError("Matrix rows must match the leaf set")
    first, second = pair
    children, parent = _structure(len(labels), selected)
    candidates = {}
    unsupported = set()
    for edge in selected:
        if edge in first and edge in second:
            continue
        own, other = (first, second) if edge in first else (second, first)
        sibling = parent[edge] ^ edge
        for left in children[edge]:
            support = other.get(left | sibling)
            if support is None:
                continue
            # Zero support is different from a missing split. Resolve a
            # double zero only by character votes on common boundaries.
            if support > 0:
                candidates[edge] = left
            elif own[edge] == 0:
                unsupported.add(edge)
                candidates[edge] = left
            break
    if not candidates:
        return set(selected), 0

    presence = {k: (mask, mask) for k, mask in matrix.items()}
    options = {}
    weak = {}
    defended = set()
    for edge, border, (x, y, z, above) in _quartets(
            labels, children, parent, candidates, presence, _combine):
        if edge in unsupported:
            if all(k.bit_count() == 1 or k == (1 << len(labels)) - 2
                   or (k in first and k in second) for k in border):
                left, _, sibling, _ = border
                weak[edge] = (left | sibling, border)
            continue
        current = _paired_runs(x, y, z, above)
        alternative = _paired_runs(x, z, y, above)
        third = _paired_runs(y, z, x, above)
        if alternative > current + third:
            left, _, sibling, _ = border
            options[edge] = (left | sibling, border)
            if current or alternative - 1 <= third:
                defended.add(edge)
        # With no evidence for the current edge, the character states
        # can resolve a one-run margin or a complete lack of witnesses.
        if not current and alternative == third + 1:
            left, _, sibling, _ = border
            weak[edge] = (left | sibling, border)
        elif not (current or alternative or third):
            # With no gap evidence, require the same four boundary
            # groups in both input trees. Leaves are always shared.
            if all(x.bit_count() == 1 or x == (1 << len(labels)) - 2
                   or (x in first and x in second) for x in border):
                left, _, sibling, _ = border
                weak[edge] = (left | sibling, border)

    # Retain an edge with any confirming interval. Keep it in the
    # conflict check so that a neighbouring proposal is not unlocked.
    keep = {x: y for x, (y, border) in options.items()
            if x not in defended and not any(edge in options for edge in border)}
    # Preserve the original adjacency decisions. Extra proposals cannot
    # displace an existing one or unlock its neighbours after a veto.
    pending = {x: item for x, item in weak.items()
               if not any(edge in options for edge in item[1])}
    if (keep or pending) and isinstance(matrix, _Observations) and matrix.states.unit:
        checks = {e: candidates[e] for e in keep.keys() | pending.keys()}
        extra = {}
        for edge, _, sides in _quartets(labels, children, parent, checks,
                                        matrix.symbols, matrix.states.combine):
            current, alternative, third = matrix.states.votes(*sides)
            if edge in keep:
                # A strict majority for either rival contradicts the
                # proposed exchange. The third resolution is absent
                # from both input trees and cannot replace the edge.
                if current > alternative + third or third > current + alternative:
                    del keep[edge]
            elif alternative > current + third:
                extra[edge] = pending[edge]
        keep.update({x: y for x, (y, border) in extra.items()
                     if not any(edge in extra for edge in border)})
    result = (set(selected) - keep.keys()) | set(keep.values())
    if len(result) != len(selected):
        raise ValueError("Incompatible local proposals")
    return result, len(keep)


def occupancy(path):
    """Read row gap masks and observed letters in alignment order."""
    table = bytearray(b"1" * 256)
    table[45] = table[46] = 48
    rows = _Observations()
    coordinates = {}
    name = None
    width = None

    def save():
        nonlocal width
        if name is None:
            return
        if not row or name in rows or not name:
            raise ValueError("Missing or duplicate row")
        if width is None:
            width = len(row)
        if len(row) != width:
            raise ValueError("Unequal row lengths")
        symbols = row.translate(None, b"-.").upper()
        if not symbols.isalpha():
            raise ValueError("Invalid or empty ungapped row")
        rows[name] = int(row.translate(table), 2)
        indices = array("Q", (m.start() for m in re.finditer(rb"[A-Za-z]", row)))
        coordinates[name] = indices, symbols

    with path.open("rb") as stream:
        for raw in stream:
            if raw.startswith(b">"):
                save()
                name = raw[1:].strip().decode("utf-8")
                row = bytearray()
            elif raw.strip():
                if name is None:
                    raise ValueError("Expected a row label")
                row.extend(b"".join(raw.split()))
    save()
    if not rows:
        raise ValueError("Empty matrix")
    rows.pack(coordinates, width)
    return rows


def reconcile(trees, matrix):
    """Resolve a pair of supported Newick trees with full-alignment occupancy."""
    if isinstance(trees, (str, bytes)) or len(trees) != 2:
        raise ValueError("Expected primary and secondary Newick trees")
    labels, chosen, pair, stats = _resolve_supported(*trees)
    final, count = _review_local(labels, chosen, pair, matrix)
    stats.update(local=count, changed=len(pair[0].keys() - final))
    return _format(labels, final), stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trees", type=Path, help="Two Newick trees, primary first, one per line")
    parser.add_argument("alignment", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pair = [t for t in args.trees.read_text(encoding="utf-8").splitlines() if t.strip()]
    tree, stats = reconcile(pair, occupancy(args.alignment))
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(tree + "\n")
    print(stats)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Exact check of an upper limit for the two-copy cloning game.

    python3 check.py certificate.npz [processes] [--table file]

The proof is in PROOF.md. This program needs only rules.py and numpy, and it uses whole numbers only. Matrix products
run in float64 for speed, but on whole numbers, and a bound checked at run time keeps every partial sum below 2^53.
So nothing is rounded. A bad certificate can only make the printed limit worse, never too good.

--table keeps the list of moments in a file, to repeat quick trials. Leave it out for a full check.
"""
import os
import sys
from fractions import Fraction
from multiprocessing import Pool

import numpy as np

import rules

DIGIT = 13                  # the certificate entries are cut into digits of 13 bits
DIGITS = 4
EXACT = 2 ** 53             # whole numbers below this are exact in float64
KINDS = (('t', 't'), ('s', 's'), ('e', 'e'), ('t', 's'), ('t', 'e'), ('s', 'e'))


def say(*words):
    print(*words, flush=True)


def need(condition, reason):
    if not condition:
        raise SystemExit('REJECTED: ' + reason)


# ---- symmetry types: integer matrices for the group of order 144

def direct_sum(p, q):
    return np.block([[p, np.zeros((len(p), len(q)), int)], [np.zeros((len(q), len(p)), int), q]])


def symmetry_types():
    """The 18 types as (name, matrices of the six symmetries in rules.row_symmetries, positive form that they keep)."""
    one = np.eye(1, dtype=int)
    # The three types of the group that permutes X, Y, Z: matrices of the two swaps, and the form.
    small = {'t': (one, one, one), 's': (-one, -one, one),
             'e': (np.array([[-1, 1], [0, 1]]), np.array([[1, 0], [1, -1]]), np.array([[2, -1], [-1, 2]]))}
    types = []
    for first, second in KINDS:
        p, q = small[first], small[second]
        ep, eq = np.eye(len(p[2]), dtype=int), np.eye(len(q[2]), dtype=int)
        n = len(ep) * len(eq)
        for copies in ((1, -1) if first == second else (0,)):
            for players in (1, -1):
                if first == second:
                    form = np.kron(p[2], q[2])
                    matrices = [np.kron(p[0], eq), np.kron(p[1], eq), np.kron(ep, q[0]), np.kron(ep, q[1])]
                    swap = np.zeros((n, n), int)
                    for i in range(len(ep)):
                        for j in range(len(ep)):
                            swap[j * len(ep) + i, i * len(ep) + j] = 1
                    matrices.append(copies * swap)
                else:                           # two halves: (first, second) and the same with the copies exchanged
                    form = direct_sum(np.kron(p[2], q[2]), np.kron(p[2], q[2]))
                    on_p = [np.kron(p[i], eq) for i in (0, 1)]
                    on_q = [np.kron(ep, q[i]) for i in (0, 1)]
                    matrices = [direct_sum(on_p[i], on_q[i]) for i in (0, 1)] + [direct_sum(on_q[i], on_p[i]) for i in (0, 1)]
                    matrices.append(np.roll(np.eye(2 * n, dtype=int), n, 0))
                matrices.append(players * np.eye(len(form), dtype=int))
                name = first + second + {1: '+', -1: '-', 0: ''}[copies] + {1: 'P', -1: 'M'}[players]
                types.append((name, matrices, form))
    return types


def all_rows(representatives):
    """Every row that the symmetries reach from the representatives."""
    found, todo = set(representatives), list(representatives)
    symmetries = rules.row_symmetries()
    while todo:
        row = todo.pop()
        for symmetry in symmetries:
            image = symmetry(row)[0]
            if image not in found:
                found.add(image)
                todo.append(image)
    return sorted(found)


def group_elements(rows, types):
    """All 144 elements as (images of the rows, signs, one matrix per type).

    Every product of an element and a generator is formed. So this also proves that the matrices belong to the
    elements and multiply as they do.
    """
    index = {row: i for i, row in enumerate(rows)}
    generators = []
    for h, symmetry in enumerate(rules.row_symmetries()):
        images = [symmetry(row) for row in rows]
        need(all(row in index for row, _ in images), 'the row list is not closed under the symmetries')
        generators.append((np.array([index[row] for row, _ in images]), np.array([sign for _, sign in images]),
                           [t[1][h] for t in types]))
    for _, matrices, form in types:
        need((form == form.T).all() and all(round(np.linalg.det(form[:i, :i])) > 0 for i in range(1, len(form) + 1)),
             'a form is not positive')
        need(all((m.T @ form @ m == form).all() for m in matrices), 'a form is not kept')

    def label(images, signs):
        return images.tobytes() + signs.tobytes()

    start = (np.arange(len(rows)), np.ones(len(rows), int), [np.eye(len(t[2]), dtype=int) for t in types])
    elements, known = [start], {label(*start[:2]): 0}
    for images, signs, matrices in elements:                    # the list grows while it is read
        for g_images, g_signs, g_matrices in generators:
            new = g_images[images], g_signs[images] * signs, [g @ m for g, m in zip(g_matrices, matrices)]
            key = label(*new[:2])
            if key in known:
                need(all((p == q).all() for p, q in zip(elements[known[key]][2], new[2])), 'the matrices do not match the group')
            else:
                known[key] = len(elements)
                elements.append(new)
                need(len(elements) <= 144, 'the group is too large')
    need(len(elements) == 144, 'the group does not have 144 elements')
    return elements


# ---- moments of all pairs (representative, row)

_rows = None


def _start_worker(rows):
    global _rows
    _rows = rows


def _moments_of(left):
    found = [rules.pair(left, right) for right in _rows]
    return np.array([code for code, _ in found], np.int64), np.array([sign for _, sign in found], np.int8)


def moment_table(representatives, rows, processes, file):
    if file and os.path.exists(file):
        say('WARNING: moments read from', file, '(quick trial, not a full check)')
        stored = np.load(file)
        codes, signs = stored['codes'], stored['signs']
    else:
        with Pool(processes, _start_worker, (rows,)) as pool:
            found = pool.map(_moments_of, representatives, chunksize=2)
        codes, signs = np.array([f[0] for f in found]), np.array([f[1] for f in found])
        say('word rules applied to', codes.size, 'pairs of rows')
        if file:
            np.savez(file, codes=codes, signs=signs)
    need(codes.shape == (len(representatives), len(rows)) and ((codes == 0) == (signs == 0)).all(), 'moment table')
    return codes, signs.astype(np.int64)


def check_moved_pairs(rows, elements, rng, trials=4000):
    """The rules must give the same moment when both rows are moved by a symmetry."""
    for _ in range(trials):
        i, j = rng.integers(len(rows), size=2)
        images, signs, _ = elements[rng.integers(144)]
        code, sign = rules.pair(rows[i], rows[j])
        moved_code, moved_sign = rules.pair(rows[images[i]], rows[images[j]])
        need(moved_code == code and moved_sign == sign * signs[i] * signs[j], 'a moment changes under a symmetry')


# ---- the certificate

class Block:
    """One symmetry type of the certificate: a triangular integer matrix Z, and for each of its rows an integer vector u."""

    def __init__(self, data, k, kind, n, elements):
        self.name, _, self.form = kind
        d = self.d = len(self.form)
        self.vectors = data['U%d' % k].astype(np.int64)                 # one column u per row of Z
        self.owner = data['O%d' % k].astype(np.int64)                   # the representative that u belongs to
        entries = data['Z%d' % k].astype(np.int64)
        m = self.m = len(self.owner)
        need(m > 0 and entries.shape == (m * (m + 1) // 2,) and self.vectors.shape == (d, m), 'shape of block ' + self.name)
        need((np.diff(self.owner) >= 0).all() and 0 <= self.owner.min() and self.owner.max() < n, 'row owners of block ' + self.name)
        need(np.abs(entries).max() < 2 ** (DIGIT * DIGITS - 2), 'size of block ' + self.name)
        self.Z = np.zeros((m, m), np.int64)
        self.Z[np.tril_indices(m)] = entries
        self.digits = self._cut(self.Z)
        place = self.owner * d + np.arange(d)[:, None], np.arange(m)
        self.right, self.left = np.zeros((n * d, m)), np.zeros((n * d, m))
        self.right[place] = self.vectors
        self.left[place] = self.form @ self.vectors
        self.matrices = d * np.array([e[2][k].ravel() for e in elements]).T.astype(float)

    @staticmethod
    def _cut(Z):
        """Z as a sum of digits[i] * 2^(13 i), with small digits of both signs."""
        half, rest, digits = 2 ** (DIGIT - 1), Z, []
        for _ in range(DIGITS - 1):
            low = (rest + half & 2 ** DIGIT - 1) - half
            digits.append(low.astype(float))
            rest = rest - low >> DIGIT
        digits.append(rest.astype(float))
        need((sum(d.astype(np.int64) << DIGIT * i for i, d in enumerate(digits)) == Z).all(), 'digits')
        return digits

    def part(self, power):
        """The coefficient of 2^(13 power) in d * u' C (Z Z') w, for all pairs of representatives, summed against the matrices."""
        square, size = np.zeros((self.m, self.m)), 0.
        for i in range(DIGITS):
            if 0 <= power - i < DIGITS:
                p, q = self.digits[i], self.digits[power - i]
                size += self.m * np.abs(p).max() * np.abs(q).max()
                need(size < EXACT, 'a product leaves the exact range')
                square += p @ q.T
        need(np.abs(square).max() * np.abs(self.right).sum(1).max() * np.abs(self.left).sum(1).max() < EXACT,
             'a table leaves the exact range')
        table = self.left @ square @ self.right.T
        size = np.abs(table).max() * np.abs(self.matrices).sum(0).max()
        need(size < EXACT, 'a pairing leaves the exact range')
        n, d = len(table) // self.d, self.d
        return table.reshape(n, d, n, d).transpose(0, 2, 1, 3).reshape(n * n, d * d) @ self.matrices, size

    def plain(self, r, s, g, elements, k):
        """The same number for one pair and one group element, in plain Python integers and straight from the definition."""
        result = 0
        for a in np.flatnonzero(self.owner == r):
            for b in np.flatnonzero(self.owner == s):
                weight = int(self.vectors[:, a] @ self.form @ elements[g][2][k] @ self.vectors[:, b])
                result += self.d * weight * sum(int(p) * int(q) for p, q in zip(self.Z[a], self.Z[b]))
        return result


def coefficients(blocks, elements, images, group_signs, codes, signs, rng):
    """The exact coefficient of every moment in  sum_k d_k <Z_k Z_k', L_k>."""
    n, count = codes.shape
    names, where = np.unique(codes.ravel(), return_inverse=True)
    where = where.reshape(n, count)
    order = np.argsort(images.ravel(), kind='stable')           # collects the pairs (representative, element) by row
    ordered = images.ravel()[order]
    starts = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])
    need(len(starts) == count, 'some rows are not reached')
    trials = [tuple(int(rng.integers(v)) for v in (n, n, 144)) for _ in range(40)]
    seen, result = [0] * len(trials), [0] * len(names)
    for power in range(2 * DIGITS - 1):
        table, size = np.zeros((n * n, 144)), 0.
        for block in blocks:
            part, bound = block.part(power)
            table += part
            size += bound
            need(size < EXACT and size * 144 < 2 ** 62, 'a sum leaves the exact range')
        seen = [v + (int(table[r * n + s, g]) << DIGIT * power) for v, (r, s, g) in zip(seen, trials)]
        high, low = np.zeros(len(names), np.int64), np.zeros(len(names), np.int64)
        for r in range(n):
            by_row = np.add.reduceat((table[r * n:(r + 1) * n].astype(np.int64) * group_signs).ravel()[order], starts) * signs[r]
            np.add.at(high, where[r], by_row >> 30)             # at most 2^25 terms, each below 2^32 and 2^30
            np.add.at(low, where[r], by_row & 2 ** 30 - 1)
        result = [v + ((h << 30) + l << DIGIT * power) for v, h, l in zip(result, high.tolist(), low.tolist())]
    for v, (r, s, g) in zip(seen, trials):
        need(v == sum(b.plain(r, s, g, elements, k) for k, b in enumerate(blocks)), 'a fast product differs from plain integers')
    say('fast products equal plain Python integers at', len(trials), 'random places')
    return {int(name): value for name, value in zip(names, result)}


def read_representatives(data):
    rows, width = data['reps'].tolist(), (data['reps'].shape[1] - 3) // 2
    result = [(r[0], tuple(r[3:3 + r[1]]), tuple(r[3 + width:3 + width + r[2]])) for r in rows]
    need(all(rules.is_row(row) for row in result), 'a row uses a forbidden letter')
    return result


def main(file, processes=8, table=None):
    data, rng, types = np.load(file, allow_pickle=False), np.random.default_rng(3), symmetry_types()
    unit = 1 << 2 * int(data['bits'])                           # Z is in units of 2^-bits
    representatives = read_representatives(data)
    rows = all_rows(representatives)
    elements = group_elements(rows, types)
    index = {row: i for i, row in enumerate(rows)}
    position = np.array([index[row] for row in representatives])
    images = np.array([e[0][position] for e in elements]).T
    group_signs = np.array([e[1][position] for e in elements]).T
    say(len(representatives), 'groups,', len(rows), 'rows; the 144 symmetries match their integer matrices')

    codes, signs = moment_table(representatives, rows, processes, table)
    check_moved_pairs(rows, elements, rng)
    blocks = [Block(data, k, kind, len(representatives), elements) for k, kind in enumerate(types)]
    say(len(blocks), 'blocks of size', ' '.join(str(b.m) for b in blocks))
    f = coefficients(blocks, elements, images, group_signs, codes, signs, rng)
    f.pop(0, None)                                              # name 0 marks pairs whose moment is zero

    for x in range(4):                                          # add |g_0 + g_1 + g_2 + g_3|^2
        for y in range(4):
            code, sign = rules.moment(x, y, (), ())
            if sign:
                f[code] = f.get(code, 0) + sign * unit
    equal = [f.pop(rules.moment(x, x, (), ())[0]) for x in (0, 1)]
    rest = sum(abs(value) for value in f.values())
    limit = Fraction(max(equal) + rest, 8 * unit)
    say(len(f) + 2, 'different moments; equal-question weights %.12f %.12f; all others together %.3e'
        % (equal[0] / unit, equal[1] / unit, rest / unit))
    up = -(-limit.numerator * 10 ** 12 // limit.denominator)
    say('PROVED UPPER LIMIT 0.%012d   (rounded up from an exact fraction with denominator 2^%d)'
        % (up, limit.denominator.bit_length() - 1))
    return limit, equal[0] / unit, equal[1] / unit


if __name__ == '__main__':
    args = sys.argv[1:]
    keep = None
    if '--table' in args:
        at = args.index('--table')
        keep = args[at + 1]
        del args[at:at + 2]
    main(args[0], int(args[1]) if len(args) > 1 else os.cpu_count(), keep)

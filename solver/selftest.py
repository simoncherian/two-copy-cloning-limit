"""Checks the word rules in core.cpp and the reduction to symmetry blocks.      python3 selftest.py"""
import os
import sys
from setup import *
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import rules


def names(P, O):
    """Match the names of ../rules.py with the moments of the solver, over all pairs."""
    match, bad = {}, 0
    for i, (r, s) in enumerate(zip(P.pr, P.ps)):
        for g, (row, moved) in enumerate(O[s][1]):
            code, sign = rules.pair(O[r][0], row)
            mine = int(P.idx[144 * i + g])
            if sign == 0 or mine == 0:
                bad += sign != 0 or mine != 0
            else:
                bad += match.setdefault(code, sign * moved * mine) != sign * moved * mine
    return match, bad + len(match) - len({abs(v) for v in match.values()})


rng = np.random.default_rng(1)
for level in (1, 2):
    O = [o for n in range(level + 1) for o in orbits(n)]
    P = Problem(O)
    match, bad = names(P, O)
    print('level', level, ':', P.m, 'moments, names or signs that differ from rules.py:', bad)
    assert bad == 0
    y, B = rng.normal(size=P.m), rng.normal(size=P.nB)
    for k in range(len(P.names)):
        b = P.blk(B, k)
        b += b.T.copy()
    adjoint = abs((P.w * P.L(y) * B).sum() / (y * P.Lt(B)).sum() - 1)
    normal = abs(P.Lt(P.L(y)) / (P.D * y) - 1).max()
    print('   adjoint map off by %.1e, normal matrix off by %.1e' % (adjoint, normal))
    assert adjoint < 1e-9 and normal < 1e-9
    if level == 1:                              # the blocks must have the eigenvalues of the full table of all rows
        rows = sorted({v for _, im in O for v, _ in im})
        full = np.zeros((len(rows), len(rows)))
        for i, u in enumerate(rows):
            for j, v in enumerate(rows):
                code, sign = rules.pair(u, v)
                if sign:
                    full[i, j] = sign * np.sign(match[code]) * y[abs(match[code]) - 1]
        blocks = np.concatenate([np.repeat(np.linalg.eigvalsh(P.blk(P.L(y), k)), P.d[k]) for k in range(len(P.names)) if P.n[k]])
        off = abs(np.linalg.eigvalsh(full) - np.sort(blocks)).max()
        print('   eigenvalues of the full table of', len(rows), 'rows and of the blocks differ by %.1e' % off)
        assert off < 1e-9
print('SELF TEST PASSED')

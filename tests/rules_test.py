"""Tests rules.py against the real game.      python3 tests/rules_test.py

Random strategies are played with matrices. The inner products of many rows are averaged over the 144 symmetries.
Pairs with the same name must have the same value up to the stated sign, and pairs named zero must vanish.
"""
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import check
import play
import rules


def random_row(length):
    """A random row in which neighbours belong to different questions."""
    while True:
        x, split = random.randrange(4), random.randint(0, length)
        letters = [random.randrange(64) for _ in range(length)]
        a, b = tuple(letters[:split]), tuple(letters[split:])
        if rules.is_row((x, a, b)) and rules.shorten(a) == a and rules.shorten(b) == b:
            return x, a, b


def main():
    random.seed(5)
    rng = np.random.default_rng(5)
    chosen = [(0, (), ()), (1, (), ())] + [random_row(n) for n in (1, 2, 3) for _ in range(9)]
    rows = check.all_rows(chosen)
    elements = check.group_elements(rows, check.symmetry_types())
    index = {row: i for i, row in enumerate(rows)}
    named = [[rules.pair(left, right) for right in rows] for left in chosen]
    codes, signs = np.array([[n[0] for n in line] for line in named]), np.array([[n[1] for n in line] for line in named])
    names, where, count = np.unique(codes, return_inverse=True, return_counts=True)
    where = where.reshape(codes.shape)
    print(len(rows), 'rows,', codes.size, 'pairs,', int((codes == 0).sum()), 'named zero,', len(names) - 1, 'other names,',
          int((count > 1).sum()), 'of them shared', flush=True)
    worst = 0.
    for a, b in ((1, 1), (2, 1), (1, 3), (2, 2)):
        v = play.random_strategy(rng, a, b).real_vectors(rows)
        values = np.zeros(codes.shape)
        for images, moved, _ in elements:
            left = [images[index[row]] for row in chosen]
            values += moved[[index[row] for row in chosen]][:, None] * moved * (v[left] @ v[images].T) / 144
        zero = np.abs(values[codes == 0]).max()
        signed = values * signs
        mean = np.bincount(where.ravel(), signed.ravel()) / count
        spread = np.abs(signed - mean[where])[codes != 0].max()
        print('private dimensions %d and %d: zeros up to %.1e, spread within a name %.1e, typical value %.1e'
              % (a, b, zero, spread, np.abs(values[codes != 0]).mean()), flush=True)
        worst = max(worst, zero, spread)
    assert worst < 1e-12, 'a word rule is wrong'
    print('ALL WORD RULES HOLD, largest error %.1e' % worst)


if __name__ == '__main__':
    main()

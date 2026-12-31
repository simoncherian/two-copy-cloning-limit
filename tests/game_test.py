"""Tests the certificate against the real game.      python3 tests/game_test.py certificate.npz f0 f1

For any strategy, |g_0 + g_1 + g_2 + g_3|^2 must equal the priced side minus the squares, up to rounding.
f0 and f1 are the two equal-question weights printed by check.py.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import check
import play


def main(file, *f):
    data, types = np.load(file), check.symmetry_types()
    representatives = check.read_representatives(data)
    rows = check.all_rows(representatives)
    elements = check.group_elements(rows, types)
    index = {row: i for i, row in enumerate(rows)}
    position = np.array([index[row] for row in representatives])
    blocks = []
    for k, (_, _, form) in enumerate(types):
        owner = data['O%d' % k].astype(int)
        Z = np.zeros((len(owner), len(owner)))
        Z[np.tril_indices(len(owner))] = data['Z%d' % k] / 2. ** int(data['bits'])
        blocks.append((form.astype(float), owner, Z, data['U%d' % k].astype(float), k))

    def squares(v):
        """sum_k d_k <Z_k Z_k', L_k> for the vectors v of all rows, written as a sum of squares."""
        result = 0.
        for form, owner, Z, vectors, k in blocks:
            e = np.zeros((len(form), len(owner), v.shape[1]))
            for images, signs, matrices in elements:
                at = position[owner]
                e += (matrices[k] @ vectors)[:, :, None] * (signs[at, None] * v[images[at]])[None]
            e = np.array([Z.T @ part for part in e])
            result += len(form) / 144 * np.einsum('ij,iab,jab->', form, e, e, optimize=True)
        return result

    rng = np.random.default_rng(11)
    strategies = [('random, private %d and %d' % s, play.random_strategy(rng, *s)) for s in ((1, 1), (2, 1), (1, 2), (2, 2))]
    strategies.append(('best strategy known', play.best_known_strategy(os.path.join(HERE, 'best_strategy.npz'), rng)))
    worst = 0.
    for name, s in strategies:
        total = np.linalg.norm(sum(s.g)) ** 2
        priced = f[0] * (s.share[0] + s.share[3]) / 2 + f[1] * (s.share[1] + s.share[2]) / 2
        other = priced - squares(s.real_vectors(rows))
        worst = max(worst, abs(total - other))
        print('%-26s score %.10f <= %.10f ; certificate side %.10f ; mismatch %.1e'
              % (name, s.score, total / 4, other / 4, abs(total - other) / 4), flush=True)
    assert worst < 1e-9, 'the certificate does not match the game'
    print('THE CERTIFICATE MATCHES THE GAME, largest mismatch %.1e' % worst)


if __name__ == '__main__':
    main(sys.argv[1], float(sys.argv[2]), float(sys.argv[3]))

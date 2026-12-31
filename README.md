# An upper limit for the two-copy quantum cloning game

For the unrestricted two-player quantum cloning game with two copies (Naig and Fenner, [arXiv:2608.00930](https://arxiv.org/abs/2608.00930)), every strategy satisfies

    score ≤ 0.574850656971.

The best known score is 0.574815156…, so 0.0000355 remains open. The limit has a certificate of whole numbers and a checker that does no rounding.
This folder also has the solver that found it.

**Status:** computer-assisted proof. Not formalized in Lean. No outside review yet. The exact value is still unknown.

## Check it

You need Linux, Python 3.10 or newer, numpy and about 4 GB of memory. This runs every check, in about four minutes on a laptop:

```
bash run_checks.sh
```

The exact check alone is `python3 check.py certificate.npz`. Its last line is

```
PROVED UPPER LIMIT 0.574850656971   (rounded up from an exact fraction with denominator 2^102)
```

## What to read

| File | Content |
|---|---|
| [PROOF.md](PROOF.md) | The complete argument, with every word rule derived from the game |
| [rules.py](rules.py) | The word rules |
| [check.py](check.py) | The exact checker. It needs only `rules.py` and numpy |
| `certificate.npz` | The whole numbers of the certificate |
| [tests/rules_test.py](tests/rules_test.py) | Compares the word rules with random strategies played with matrices |
| [tests/game_test.py](tests/game_test.py) | Compares both sides of the certificate identity in the real game |
| [tests/tamper_test.py](tests/tamper_test.py) | Damages the certificate in five ways. The checker must reject it or print a worse limit |
| `tests/best_strategy.npz` | A strategy with the best known score, in floating point |
| [solver/](solver/README.md) | The solver. The proof does not depend on it |

To trust the result, read `PROOF.md`, `rules.py` and `check.py`.

## Credit

- The game and the open question: Eli Coe Naig and Stephen A. Fenner.
- The best known score: [Xiang](https://doi.org/10.5281/zenodo.25004547) and [Patel](https://github.com/ronak14p/two-copy-quantum-cloning-bound), 9 December 2026.
- The setting of accepted vectors, the word rules and the averaging over axes follow Nazeeh Abdul-Hadi's
  [certificates](https://github.com/nazeeh111/open-physics/tree/main/problems/two-copy-cloning). Theirs was the lowest public limit we found on
  31 December 2026, 0.57488966429732551. The code here is our own. During development its rules were compared with theirs on all
  19,574,738 pairs, without a difference.
- Xiang's certificates also use exact sums of squares with a symmetry reduction.

The code and text were written with the help of an AI system (Claude).

## Licence

MIT, see [LICENSE](LICENSE). Found an error? Please open an issue.

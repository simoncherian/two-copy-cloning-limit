# The solver

It looks for the certificate. The proof does not depend on it, because `../check.py` accepts any whole numbers and prints a valid limit.

| File | What it does |
|---|---|
| `words.py`, `core.cpp`, `setup.py` | Rows, symmetries, word rules in C++, and the reduction to 18 kinds of blocks |
| `admm.py`, `big.py` | Splitting method with Anderson acceleration, and long runs with checkpoints |
| `tighten.py` | Fixes a target limit and searches for positive blocks that meet every equation |
| `make_certificate.py` | Rounds a solution to whole numbers |
| `real.py` | Moments of explicit strategies |
| `selftest.py`, `compare_rules.py` | Tests against `../rules.py` |

This is research code: short names, few comments. Compile and test it first (clang++, about a minute):

```
bash build.sh
python3 selftest.py
```

A small run with words of up to two letters takes a minute and ends near 0.5753:

```
NT=8 OPENBLAS_NUM_THREADS=1 python3 big.py name=small lev=2 sec=60 every=500 flat=0
```

These steps lead to the certificate. The first ran for an evening and a night on a laptop with 14 cores, the others for less than an hour each:

```
export NT=9 OPENBLAS_NUM_THREADS=1
python3 big.py name=w3 lev=3 sec=36000 mem=20 every=100
python3 tighten.py ck=w3.npz target=0.574850 out=tight sec=3600
python3 make_certificate.py tight.npz new.npz 50
python3 ../check.py new.npz
```

`NT` is the number of threads. A new run gives slightly different numbers, and `check.py` prints the limit that they prove.
The printed limits of `big.py` and `tighten.py` are floating point values, not proofs.

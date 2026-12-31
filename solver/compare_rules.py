"""Compares the two separate codes for the word rules, ../rules.py and core.cpp, on every pair that the certificate uses.

python3 compare_rules.py table.npz ../certificate.npz        table.npz comes from  check.py --table table.npz
The codes name moments differently. So the names must match one to one, with one fixed sign per moment.
"""
import sys
from setup import *

table, data = np.load(sys.argv[1]), np.load(sys.argv[2])
codes, signs = table['codes'], table['signs']
width = (data['reps'].shape[1] - 3) // 2
reps = [(r[0], tuple(r[3:3 + r[1]]), tuple(r[3 + width:3 + width + r[2]])) for r in data['reps'].tolist()]
rows = sorted({act(k, r)[0] for r in reps for k in range(144)})
assert codes.shape == (len(reps), len(rows))

left = np.frombuffer(b''.join(map(enc, reps)), np.uint8).copy()
right = np.frombuffer(b''.join(map(enc, rows)), np.uint8).copy().reshape(-1, 12)
pad = -len(rows) % 144                                              # core.cpp works in groups of 144 rows
right = np.concatenate([right, right[:pad]])
groups = len(right) // 144
pr, ps = [v.ravel().astype(np.int32).copy() for v in np.meshgrid(np.arange(len(reps)), np.arange(groups), indexing='ij')]
key, sign = np.empty(len(pr) * 144, np.uint64), np.empty(len(pr) * 144, np.int8)
right, ones = right.ravel().copy(), np.ones(groups * 144, np.int8)
lib.entries(ptr(left), ptr(right), ptr(ones), C.c_int64(len(pr)), ptr(pr), ptr(ps), ptr(key), ptr(sign), NT)
key, sign = [v.reshape(len(reps), -1)[:, :len(rows)] for v in (key, sign)]


def differences(names, others, relative):
    """How many pairs with the same name have a different other name, or a different relative sign."""
    order = np.argsort(names, kind='stable')
    names, others, relative = names[order], others[order], relative[order]
    new = np.r_[True, names[1:] != names[:-1]]
    first = np.maximum.accumulate(np.where(new, np.arange(len(names)), 0))
    return int(new.sum()), int((others != others[first]).sum()), int((relative != relative[first]).sum())


zeros = int(((sign == 0) != (signs == 0)).sum())
used = signs != 0
relative = (sign[used] * signs[used]).astype(np.int8)
one, two = differences(codes[used], key[used], relative), differences(key[used], codes[used], relative)
print('pairs', codes.size, '; zero in one code only', zeros)
print('moments %d and %d ; pairs named differently %d and %d ; pairs with a different sign %d and %d'
      % (one[0], two[0], one[1], two[1], one[2], two[2]))
assert zeros == 0 and one[0] == two[0] and not any(one[1:] + two[1:]), 'the two codes differ'

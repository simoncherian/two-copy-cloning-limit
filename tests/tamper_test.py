"""Damages the certificate on purpose. The checker must reject it or print a worse limit, never a better one.

python3 tests/tamper_test.py certificate.npz table.npz case        table.npz comes from  check.py --table table.npz
"""
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import check

CASES = {
    'entry': 'one matrix entry changed by 2 percent',
    'vector': 'one sign changed in an integer vector',
    'order': 'two rows of a block exchanged',
    'shrink': 'all squares made slightly smaller',
    'rule': 'one sign wrong among all word rules',
}


def damage(case, data, table):
    if case == 'entry':
        i = int(np.abs(data['Z14']).argmax())
        data['Z14'][i] += data['Z14'][i] // 50
    if case == 'vector':
        i = np.flatnonzero(data['U14'][:, 300])[0]
        data['U14'][i, 300] *= -1
    if case == 'order':
        data['O0'][[5, 6]] = data['O0'][[6, 5]]
    if case == 'shrink':
        for k in range(18):
            data['Z%d' % k] = (data['Z%d' % k] * .9999).astype(np.int64)
    if case == 'rule':
        i = np.flatnonzero(table['signs'][400])[777]
        table['signs'][400, i] *= -1


def main(file, table_file, case):
    true = 0.574850656971
    data, table = dict(np.load(file)), dict(np.load(table_file))
    damage(case, data, table)
    with tempfile.TemporaryDirectory() as folder:
        paths = os.path.join(folder, 'certificate.npz'), os.path.join(folder, 'table.npz')
        np.savez(paths[0], **data)
        np.savez(paths[1], **table)
        try:
            limit = float(check.main(paths[0], 1, paths[1])[0])
        except SystemExit as stop:
            print('CASE %s (%s): %s' % (case, CASES[case], stop))
            return
    print('CASE %s (%s): limit %.12f, true %.12f, %s' % (case, CASES[case], limit, true, 'worse, as it must be' if limit > true else 'BETTER'))
    assert limit > true, 'the checker accepted a false limit'


if __name__ == '__main__':
    main(*sys.argv[1:4])

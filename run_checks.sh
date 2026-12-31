#!/bin/bash
# Runs every check of the result: file hash, word rules, exact limit, damaged certificates, real game.
# Needs Python 3.10 or newer, numpy, and about 4 GB of memory.      bash run_checks.sh [processes]
set -eo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}" PYTHONDONTWRITEBYTECODE=1
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
echo "== files"; sha256sum -c SHA256SUMS
echo "== word rules against the real game"; python3 tests/rules_test.py
echo "== exact limit"; python3 check.py certificate.npz "${1:-$(nproc)}" --table "$work/table.npz" | tee "$work/out.txt"
echo "== damaged certificates"
for case in entry vector order shrink rule; do python3 tests/tamper_test.py certificate.npz "$work/table.npz" $case | grep CASE; done
echo "== certificate against the real game"
python3 tests/game_test.py certificate.npz $(sed -n 's/.*equal-question weights \([0-9.]*\) \([0-9.]*\);.*/\1 \2/p' "$work/out.txt")
echo "ALL CHECKS PASSED"

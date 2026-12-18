#!/usr/bin/env python3
"""Does the Fisher step of step 3 depend on where b2 sits in the reference point?

The step-3 Fisher reference fit (cosmology at the truth, IA and b2 fitted) puts b2 of lens bin 8 at its bound, +5,
while the minimizer ends at b2_8 = 1.2 (3x2pt NLA, K0 = 0.15: Fisher max shift 0.292, minimizer 0.326). This runs
the same --fisher-only fit (fisher_minimize.py, same arguments) with the b2 given here held at fixed values in the
reference fit only. Every b2 stays free in the Fisher matrix and the Gauss-Newton step, so only the point the
linear step starts from changes.

    bash ../gbias_ia_test/cocoa_python.sh $PWD/b2_start.py B2_8=1.215[,B2_7=...] <a --fisher-only line, own --out>

In --fisher-only mode fisher_minimize.solve is called only for the reference fit (NLA has no trend restart and
no extra starts), so the patch below touches nothing else.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import fisher_minimize as FM                       # noqa: E402

HOLD = {f"roman_{kv.split('=')[0]}": float(kv.split("=")[1]) for kv in sys.argv.pop(1).split(",")}
assert all(p in FM.B2 for p in HOLD), HOLD
assert "--fisher-only" in sys.argv and "--oneloop" in sys.argv and "--out" in sys.argv
_solve = FM.solve
_setup = FM.Setup


def solve(S, th0, free):
    """The reference fit with the HOLD parameters set and taken out of the free list."""
    th0 = th0.copy()
    idx = [S.names.index(p) for p in HOLD]
    th0[idx] = list(HOLD.values())
    keep = np.array([i for i in free if i not in idx], dtype=int)
    th, c2, r = _solve(S, th0, keep)
    print(f"reference with {', '.join(f'{p} = {v:+.3f}' for p, v in HOLD.items())} held: chi2 {c2:.3f}; b2 "
          + " ".join(f"{th[S.names.index(p)]:+.2f}" for p in FM.B2), flush=True)
    return th, c2, r


FM.solve = solve
FM.main()

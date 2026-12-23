#!/usr/bin/env python3
"""Checks one projection run on the machine that will run it, before any chain starts.

    python preflight.py RUN YAML        the filled cobaya yaml of RUN: the emulators and
                                        cosmolike load, and chi2 at the run's check point
                                        (truth for A and C, the ladder reference for B)
                                        equals the Mac's value in runs.json
    python preflight.py --fm            fisher_minimize's emulator Setup (what the B
                                        minimizers use) gives the same chi2 for B_3x2

Exit code 0 only if every check passes. Run from Cocoa's root (run_task.sh does).
"""
import json
import os
import sys
import time

import numpy as np
import yaml
from cobaya.model import get_model

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOL = 0.02          # chi2; the emulators' float32 networks may differ slightly across CPUs
MAX_EVAL_S = 3.0    # a cosmology step takes 0.5 s on a Puma core (profile, 2026-12-21): slower means a bad
                    # allocation (an 8-task job ran 11 to 16 s), so no chain is started
META = json.load(open(os.path.join(PROJ, "runs.json")))


def check_yaml(run, path):
    m = META["runs"][run]
    info = yaml.safe_load(open(path))
    for k in ("sampler", "output", "resume"):
        info.pop(k, None)
    lik, = info["likelihood"]          # cosmic_shear for the cs runs, combo_3x2pt for the others
    t = time.time()
    M = get_model(info)
    print(f"[{run}] model loaded in {time.time() - t:.1f} s; theories: {sorted(M.theory)}")
    pt = dict(zip(m["names"], m["check_point"]))
    t = time.time()
    chi2 = -2*M.loglikes(pt, as_dict=True)[0][lik]
    dt = time.time() - t
    pt2 = dict(pt, omegam=pt["omegam"] + 0.002)     # a step that moves the cosmology
    t = time.time()
    M.loglikes(pt2)
    dt2 = time.time() - t
    ok = abs(chi2 - m["chi2_check"]) < TOL
    fast = dt2 < MAX_EVAL_S
    if not fast:
        print(f"[{run}] cosmology step took {dt2:.1f} s (limit {MAX_EVAL_S} s): this allocation is too slow")
    ok = ok and fast
    print(f"[{run}] chi2 at the check point {chi2:.5f} (Mac {m['chi2_check']:.5f}); "
          f"evaluations {dt:.2f} s, {dt2:.2f} s (Mac {m['eval_seconds_mac']:.2f} s, 1 thread): "
          f"{'OK' if ok else 'FAILED'}")
    return ok


def check_fm():
    sys.path.insert(0, os.path.dirname(PROJ))
    import fisher_minimize as FM
    FM.NONLIMBER = True
    FM.MM, FM.PRIOR = [], {p: FM.PRIOR[p] for p in FM.DZ}
    FM.B1_TRUE = list(FM.B1_FLAM)
    FM.DATA = os.path.join(os.path.dirname(PROJ), "ladder_camb_nonlimber", "data", "fid_dv_step2.npz")
    S = FM.Setup("TATT", 0.2, "FLAMlinbEB", "3x2", cmb=True, gt=0.2, wc=0.2, w8=0.15)
    m = META["runs"]["B_3x2"]
    assert S.names == m["names"]
    v, _ = S.vector(np.array(m["check_point"]))
    r = S.Lw @ (S.d - v)[S.mask]
    ok = abs(r @ r - m["chi2_check"]) < TOL
    print(f"[fm] fisher_minimize emulator Setup, B_3x2 chi2 {r @ r:.5f} (Mac {m['chi2_check']:.5f}): "
          f"{'OK' if ok else 'FAILED'}")
    return ok


if __name__ == "__main__":
    a = sys.argv[1:]
    ok = check_fm() if a == ["--fm"] else check_yaml(a[0], a[1])
    print("PREFLIGHT", "PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)

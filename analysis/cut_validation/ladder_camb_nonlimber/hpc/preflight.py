#!/usr/bin/env python3
"""Checks that a machine reproduces the non-Limber ladder's inputs before any fit runs on it.

    python preflight.py          (inside the cocoa environment, from Cocoa's root folder)

1. every input file of the fits exists (data vectors, masks, covariances, yaml, templates);
2. file locking works in RUN_ROOT (fisher_minimize writes its results under flock);
3. the step-1 3x2pt data vector (cosmolike's TATT, non-Limber, CAMB) is recomputed here and compared
   with data/fid_dv_step1.npz, made on the Mac: chi2 of the difference inside the 3x2pt cuts at
   K0 = 0.2 must be below 1e-3 (a different cosmolike, CAMB or non-Limber setting gives far more);
4. the same for the IA-off base vector of steps 2 and 3;
5. the wall time of one model evaluation.
Exit code 0 if every check passes. Prints one line per check.
"""
import fcntl
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CV = os.environ.get("CV") or os.path.dirname(os.path.dirname(HERE))
RUN_ROOT = os.environ.get("RUN_ROOT") or os.path.join(CV, "ladder_camb_nonlimber", "runs", "preflight")
sys.path.insert(0, CV)
import fisher_minimize as FM                       # noqa: E402

DATA = os.path.join(CV, "ladder_camb_nonlimber", "data")
IA_TRUE = [2.0, 0.8, 1.0, 0.8, 1.0]
ok = True


def check(name, good, msg):
    global ok
    ok &= bool(good)
    print(f"[{'ok' if good else 'FAIL'}] {name}: {msg}", flush=True)


def main():
    need = [os.path.join(DATA, f"fid_dv_step{s}.npz") for s in (1, 2, 3)] + [
        os.path.join(FM.RD, "v9", "ia_base_3x2_common.npz"),
        os.path.join(FM.RD, "cocoa", "analysis", "cov_example1_xi.npy"),
        os.path.join(CV, "cs_s1d", "data", "masks_lowk.npz"),
        os.path.join(CV, "gbias_ia_test", "data", "masks_3x2_lowk.npz"),
        os.path.join(CV, "NLA_on_flam_k0p2.yaml"),
        os.path.join(CV, "hm_templates_cs_prod.npz"),
        os.path.join(os.getcwd(), "projects", "roman_real", "data", "cutval_3x2_ones.dataset"),
        os.path.join(os.getcwd(), "projects", "roman_real", "data", "ones.dataset")]
    miss = [f for f in need if not os.path.exists(f)]
    check("inputs", not miss, "all present" if not miss else "missing " + ", ".join(miss))
    os.makedirs(RUN_ROOT, exist_ok=True)
    try:
        with open(os.path.join(RUN_ROOT, ".flocktest"), "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            fcntl.flock(lk, fcntl.LOCK_UN)
        check("flock", True, f"works in {RUN_ROOT}")
    except OSError as e:
        check("flock", False, f"{e} in {RUN_ROOT}")
    if miss:
        return
    FM.CAMB, FM.NONLIMBER = True, True
    FM.MM, FM.PRIOR = [], {p: FM.PRIOR[p] for p in FM.DZ}
    FM.B1_TRUE = list(FM.B1_FLAM)
    # as every job (--data): the data vector from the file, so no other truth file is read
    FM.DATA = os.path.join(DATA, "fid_dv_step1.npz")
    t0 = time.time()
    S = FM.Setup("TATT", 0.3, "S1D", "3x2")
    t_init = time.time() - t0
    v1, _ = S.vector(S.theta(FM.FID, {}, IA_TRUE))
    t1 = time.time()
    v0, _ = S.vector(S.theta(FM.FID, {}, IA_TRUE, zero_ia=True))
    th = S.theta(FM.FID, {}, IA_TRUE)
    th[0] *= 1.001
    t2 = time.time()
    S.vector(th)
    t_eval = time.time() - t2
    c = FM.common_masks_3x2()
    mask = np.concatenate([c["xi|0.2"], FM.gt_mask(c, 0.2) & c["behind"], FM.w_mask(c, 0.2, 0.15)]).astype(bool)
    icov = np.linalg.inv(c["cov"][np.ix_(mask, mask)])
    for name, mine, ref in (("step-1 data (TATT, non-Limber)", v1, np.load(os.path.join(DATA, "fid_dv_step1.npz"))["3x2"]),
                            ("steps 2-3 base (IA off, non-Limber)", v0, np.load(os.path.join(DATA, "fid_dv_step2.npz"))["base_3x2"])):
        d = (mine - ref)[mask]
        chi2 = float(d @ icov @ d)
        big = np.abs(ref) > 1e-6*np.abs(ref).max()
        rel = np.abs(mine[big]/ref[big] - 1).max()
        check(name, chi2 < 1e-3, f"chi2 of the difference {chi2:.2e} inside the K0 0.2 cuts, max rel diff {rel:.1e}")
    check("timing", True, f"set-up {t_init:.0f} s, one evaluation at a new cosmology {t_eval:.1f} s "
          f"with {os.environ.get('OMP_NUM_THREADS', '?')} threads")


if __name__ == "__main__":
    main()
    print("PREFLIGHT " + ("PASSED" if ok else "FAILED"), flush=True)
    sys.exit(0 if ok else 1)

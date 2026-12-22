#!/usr/bin/env python3
"""Responses and residuals of the redesigned IA tolerance tests, on a grid of k and z cells.

Partition of unity: linear tents B_i in ln k (nodes KN, 6 per decade from 0.01 to 10 h/Mpc,
the end tents held at 1 beyond the ends) times linear tents Z_j in z (nodes ZN). Sums over all
cells give the whole spectrum exactly (cosmolike interpolates its tables bilinearly).
    resp_X[i, j]     proj(B_i Z_j T_X), X = gi, ee, bb (bb with xi_- flipped): the change of the
                     3x2pt vector for a unit fractional error of the distinct-pair truth spectrum
    resid_X[i, j]    proj(B_i Z_j (T_X - M_X)): the actual truth-minus-model error of a fit
The compact pairs are never windowed (their pieces cancel exactly; notes/ks01_error_budget): their
whole vector is in cancel/truth_pieces.npz. The model tables M_X on (ZD, KW) are saved too.
Output: tolerance/resp.npz, tolerance/resid_<probe>_<model>_<K0>.npz.

    bash ../gbias_ia_test/cocoa_python.sh $PWD/tol_tables.py [probe model K0 ...]
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cancel_tables as CT                                      # noqa: E402
import build_truth as BTR                                       # noqa: E402
import fit_tatt_flamingo as FTF                                 # noqa: E402

OUTD = os.path.join(HERE, "tolerance")
CT.TAB = os.path.join(HERE, "tables", "tolerance")
KN = 10**(-2 + np.arange(19)/6)
ZN = np.array([0, 0.3, 0.6, 1.0, 1.5, 2.0, 3.0, 4.0])


def tents(x, nodes):
    """(n, len(x)): linear tents, the end ones held at 1 outside the nodes."""
    return np.array([np.interp(x, nodes, e) for e in np.eye(len(nodes))])


def project(P, T, KW):
    """{X: (nk, nz, ndata)} of the three tables."""
    B, Z = tents(np.log(KW), np.log(KN)), tents(BTR.ZD, ZN)
    out = {}
    for X in ("gi", "ee", "bb"):
        o = []
        for b in B:
            for z in Z:
                W = T[X]*np.outer(z, b)
                v = P.run("w", W, 0*W, KW) if X == "gi" else P.run("w", 0*W, W, KW)
                o.append(BTR.flip_b(v) if X == "bb" else v)
        out[X] = np.array(o).reshape(len(KN), len(ZN), -1)
    return out


def main():
    os.makedirs(CT.TAB, exist_ok=True)
    t = np.load(os.path.join(HERE, "data", "truth_tables.npz"))
    KW = t["KW"]
    P = CT.Projector()
    P.zero(KW)
    T = {q: t[f"T_dense_{q}"] for q in ("gi", "ee", "bb")}
    full = dict(np.load(os.path.join(HERE, "cancel", "truth_pieces.npz")))
    f = os.path.join(OUTD, "resp.npz")
    if not os.path.exists(f):
        t0 = time.time()
        R = project(P, T, KW)
        for X in R:
            ref = sum(full[f"{X}|{r}"] for r in ("0|0.06", "0.06|0.3", "0.3|inf"))
            print(f"RESP {X}: sum of cells against the whole, {np.abs(R[X].sum((0, 1)) - ref).max()/np.abs(ref).max():.1e}", flush=True)
        np.savez(f, KN=KN, ZN=ZN, **R, about=__doc__)
        print(f"RESP done [{time.time() - t0:.0f} s]", flush=True)
    tm = FTF.TATTModel(halofit="takahashi")
    a = sys.argv[1:]
    for i in range(0, len(a), 3):
        t0 = time.time()
        probe, mdl, K0 = a[i], a[i + 1], float(a[i + 2])
        key, row = CT.find_key(probe, mdl, K0)
        M = CT.model_tables(P, tm, mdl, row["ref"], KW)
        R = project(P, {q: T[q] - M[s] for s, q in enumerate(("gi", "ee", "bb"))}, KW)
        p = np.load(os.path.join(HERE, "cancel", f"pieces_{probe}_{mdl}_{K0:g}.npz"))
        for X in R:
            ref = sum(full[f"{X}|{r}"] - p[f"{X}|{r}"] for r in ("0|0.06", "0.06|0.3", "0.3|inf"))
            print(f"RESID {key} {X}: sum of cells {np.abs(R[X].sum((0, 1)) - ref).max()/np.abs(ref).max():.1e}", flush=True)
        np.savez(os.path.join(OUTD, f"resid_{probe}_{mdl}_{K0:g}.npz"), KN=KN, ZN=ZN, **R,
                 M=M, KW=KW, ZD=BTR.ZD, key=key, about=__doc__)
        print(f"RESID {key} done [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()

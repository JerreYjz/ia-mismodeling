#!/usr/bin/env python3
"""Do the ladder's shifts depend on the derivative steps? For a step-2 fit, the Jacobian at its
reference with the ladder's steps (fisher_minimize.STEP), and its two least stable columns
(As, Omega_m: the audit in ia_review/budget) again at 0.5 and 2 times the step. The map M and the
shift M E are rebuilt for each. Saves tolerance/jac_<probe>_<model>_<K0>.npz (used by the refits).

    bash ../gbias_ia_test/cocoa_python.sh $PWD/tol_steps.py probe model K0 [...]
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cancel_maps as CM                                        # noqa: E402
FM = CM.FM
OUTD = os.path.join(HERE, "tolerance")


def setup(probe, mdl, K0):
    """The ladder's Setup and reference of a step-2 fit."""
    CM.setup_globals()
    runs = json.load(open(CM.RES))["runs"]
    row = [v for k, v in runs.items() if k.startswith(f"{probe}+cmb|{mdl}|{K0:g}|FLAMlinbEB|")][0]
    S = FM.Setup(mdl, K0, "FLAMlinbEB", probe, True, row["gt"] if probe == "3x2" else 0.3, row["wc"], None, False, row["w8"])
    w = np.where(np.isfinite(S.lo), np.sqrt(12)/(S.hi - S.lo), 0.0)
    for q in ("ns", "H0", "omegab"):
        w[S.names.index(q)] = 0.0
    return S, np.array([row["ref"][q] for q in S.names]), w, row


def linmap(S, J, g, w):
    """(M, sigma): (Omega_m, S8)/sigma = M @ E[mask]; the flat priors as Gaussian rows w."""
    G = np.zeros((2, len(w)))
    G[0, S.names.index("omegam")] = 1.0
    G[1] = g
    U = G @ np.linalg.pinv(np.vstack([J, np.diag(w)]))
    s = np.linalg.norm(U, axis=1)
    return -(U[:, :int(S.mask.sum())] @ S.Lw)/s[:, None], s


def main():
    a = sys.argv[1:]
    for i in range(0, len(a), 3):
        t0 = time.time()
        probe, mdl, K0 = a[i], a[i + 1], float(a[i + 2])
        S, ref, w, row = setup(probe, mdl, K0)
        J, g = S.jac(ref)
        E = (S.d - S.vector(ref)[0])[S.mask]
        h0, res = S.h.copy(), {"1": linmap(S, J, g, w)}
        cols = [S.names.index(q) for q in ("As_1e9", "omegam")]
        for f in (0.5, 2.0):
            S.h = h0*f
            Jf, gf = S.jac(ref, cols)
            J2, g2 = J.copy(), g.copy()
            J2[:, cols], g2[cols] = Jf[:, cols], gf[cols]
            res[f"{f:g}"] = linmap(S, J2, g2, w)
        S.h = h0
        M1 = res["1"][0]
        for f, (M, s) in res.items():
            print(f"STEP {row['probe']} {mdl} {K0:g} x{f}: mu {np.round(M @ E, 4)} (ladder "
                  f"{np.round(row['flatprior']['mu_mean_linear'], 4)}), sigma {np.round(s, 5)}, "
                  f"dM/M {np.linalg.norm(M - M1)/np.linalg.norm(M1):.3f} [{time.time() - t0:.0f} s]", flush=True)
        np.savez(os.path.join(OUTD, f"jac_{probe}_{mdl}_{K0:g}.npz"), J=J, g=g, w=w, ref=ref, names=S.names, E=E,
                 mask=S.mask, **{f"M_{f}": v[0] for f, v in res.items()}, sig=res["1"][1], about=__doc__)


if __name__ == "__main__":
    main()

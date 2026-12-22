#!/usr/bin/env python3
"""Does the no-cut budget (tol_nocut_band.py) hold in a real fit? The data are the fit's own model at its
no-cut reference plus an IA error drawn from the budget (checked_nocut_draws.npz), so the only bias is that
error. All parameters are refitted by Gauss-Newton, the Jacobian recomputed at every step, and the shift
is compared with the linear one, M err. Also the rms shift of 400 draws through a map rebuilt with half
the derivative steps ("half").
Writes tolerance/checked_nocut_refit_<probe>_<model>.json.

    bash ../gbias_ia_test/cocoa_python.sh $PWD/tol_nocut_refit.py probe model ndraws [half]
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tol_steps as TS                                          # noqa: E402
CM, FM = TS.CM, TS.FM


def setup(p, m):
    """The no-cut Setup and reference, as nocut_maps.py (cs) and tol_nocut.py (3x2)."""
    CM.setup_globals()
    f = np.load(os.path.join(HERE, "cancel", f"nocut_{'3x2_' if p == '3x2' else ''}{m}.npz"))
    S = FM.Setup(m, 0.3, "FLAMlinbEB", p, True, 0.2 if p == "3x2" else 0.3, 0.2, None, False, 0.15)
    if p == "cs":
        S.mask, cov = np.ones(FM.NXI, bool), np.load(os.path.join(FM.RD, "cocoa", "analysis", "cov_example1_xi.npy"))
    else:
        S.mask, cov = f["mask"], FM.common_masks_3x2()["cov"]
    S.Lw = np.linalg.inv(np.linalg.cholesky(cov[np.ix_(S.mask, S.mask)]))
    assert S.names == f["names"].tolist()
    w = np.where(np.isfinite(S.lo), np.sqrt(12)/(S.hi - S.lo), 0.0)
    for q in ("ns", "H0", "omegab"):
        w[S.names.index(q)] = 0.0
    return S, f["ref"], w, f["Mmap"]


def main():
    p, m, nd = sys.argv[1], sys.argv[2], int(sys.argv[3])
    t0 = time.time()
    S, ref, w, Mold = setup(p, m)
    X = np.load(os.path.join(HERE, "tolerance", "checked_nocut_draws.npz"))[f"{p}|{m}"][:, :len(S.mask)]      # (400, ndata)
    v0, s8r = S.vector(ref)
    J0, g = S.jac(ref)
    M, sig = TS.linmap(S, J0, g, w)
    L = X[:, S.mask] @ M.T
    out = dict(about=__doc__, rms=L.std(0).tolist(), refits=[])
    print(f"NCR {p} {m}: map against the stored one {np.abs(M - Mold).max()/np.abs(Mold).max():.1e}, rms shift of the draws {np.round(L.std(0), 3)} [{time.time() - t0:.0f} s]", flush=True)
    io, f = S.names.index("omegam"), os.path.join(HERE, "tolerance", f"checked_nocut_refit_{p}_{m}.json")
    if "half" in sys.argv:
        h = S.h.copy()
        S.h = h/2
        J2, g2 = S.jac(ref)
        S.h = h
        L2 = X[:, S.mask] @ TS.linmap(S, J2, g2, w)[0].T
        out["rms_half"], out["half_diff"] = L2.std(0).tolist(), np.sqrt(np.mean((L2 - L)**2, 0)).tolist()
        print(f"NCR {p} {m}: half steps, rms shift {np.round(L2.std(0), 3)}, rms change of one shift {np.round(out['half_diff'], 3)} [{time.time() - t0:.0f} s]", flush=True)
    for q in range(nd):
        S.d = v0 + X[q]
        th, J, c2 = ref.copy(), J0, None
        for it in range(6):
            r = np.r_[S.resid(th), w*(th - ref)]
            c2 = float(r @ r)
            step = -np.linalg.pinv(np.vstack([J, np.diag(w)])) @ r
            new = np.clip(th + step, np.where(np.isfinite(S.lo), S.lo + 1e-6, -np.inf), np.where(np.isfinite(S.hi), S.hi - 1e-6, np.inf))
            size, th = float(np.linalg.norm(J @ (new - th))), new
            mu = np.array([th[io] - ref[io], S.vector(th)[1] - s8r])/sig
            print(f"NCR {p} {m} draw {q} it {it}: chi2 before {c2:.4f}, step {size:.4f}, mu {np.round(mu, 3)}, linear {np.round(L[q], 3)} [{time.time() - t0:.0f} s]", flush=True)
            if size < 0.03:
                break
            if it < 5:
                J = S.jac(th)[0]
        # chi2 must refer to the returned point. Report exhaustion explicitly.
        r_final = np.r_[S.resid(th), w*(th-ref)]
        out["refits"].append(dict(mu=mu.tolist(), lin=L[q].tolist(), step=size,
                                  chi2=float(r_final @ r_final), iterations=it+1,
                                  step_test_passed=bool(size < 0.03)))
        json.dump(out, open(f, "w"), indent=1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Inputs of the IA error budget with no scale cut (tol_nocut_band.py): two independent stages.

cp    responses of the compact pairs on the k and z cells of tol_tables.py, E and B together
      (xi_+- only, ell_max 1e6 as in build_truth): with no cut they are part of the measured P_II,
      so an error of P_II there is an error of distinct plus compact pairs. tolerance/resp_cp.npz.
map   3x2pt with every point (all xi_+-, all gamma_t with the source behind the lens, all w; linear
      galaxy bias in data and model): the IA fit at the fiducial cosmology and the flat-prior map,
      exactly as nocut_maps.py does for cosmic shear. cancel/nocut_3x2_<model>.npz.

    bash ../gbias_ia_test/cocoa_python.sh $PWD/tol_nocut.py cp | map NLA | map TATT
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def cp():
    import tol_tables as TT                                     # its own process: the library state is global
    t0 = time.time()
    t = np.load(os.path.join(HERE, "data", "truth_tables.npz"))
    KW, CT, BTR = t["KW"], TT.CT, TT.BTR
    CT.TAB = os.path.join(HERE, "tables", "tolerance_cp")
    os.makedirs(CT.TAB, exist_ok=True)
    P = CT.Projector()
    B, Z = TT.tents(np.log(KW), np.log(TT.KN)), TT.tents(BTR.ZD, TT.ZN)
    out = np.zeros((len(TT.KN), len(TT.ZN), BTR.NXI))
    half = BTR.NXI//2
    for i, b in enumerate(B):
        for j, z in enumerate(Z):
            W = np.outer(z, b)
            e, m = P.cp(t["T_dense_cpe"]*W, KW)[:BTR.NXI], P.cp(t["T_dense_cpb"]*W, KW)[:BTR.NXI]
            out[i, j] = e + np.r_[m[:half], -m[half:]]
        print(f"CP node {i}: {time.time() - t0:.0f} s", flush=True)
    full = np.load(os.path.join(HERE, "cancel", "truth_pieces.npz"))
    ref = sum(full[f"cp|{r}"] for r in ("0|0.06", "0.06|0.3", "0.3|inf"))[:BTR.NXI]
    print(f"CP closure {np.abs(out.sum((0, 1)) - ref).max()/np.abs(ref).max():.1e}", flush=True)
    np.savez(os.path.join(HERE, "tolerance", "resp_cp.npz"), cp=out, about=__doc__)


def nomap(mdl):
    import cancel_maps as CM
    FM = CM.FM
    t0 = time.time()
    CM.setup_globals()
    S = FM.Setup(mdl, 0.6, "FLAMlinbEB", "3x2", True, 0.2, 0.2, None, False, 0.15)
    c = FM.common_masks_3x2()
    S.mask = np.r_[np.ones(FM.NXI, bool), c["behind"].astype(bool), np.ones(c["w|none"].size, bool)]
    ev = np.linalg.eigvalsh(c["cov"][np.ix_(S.mask, S.mask)])
    print(f"{mdl}: {S.mask.sum()} points, smallest covariance eigenvalue {ev[0]:.2e} (largest {ev[-1]:.2e})", flush=True)
    S.Lw = np.linalg.inv(np.linalg.cholesky(c["cov"][np.ix_(S.mask, S.mask)]))
    n, k = len(S.names), len(FM.IA[mdl]["free"])
    iia = np.arange(n - k, n)
    best = None
    for st in [FM.IA_START[mdl]] + (FM.TATT_STARTS[:2] if mdl == "TATT" else []):
        th, c2, _ = FM.solve(S, S.theta(FM.FID, {}, st), iia)
        print(f"{mdl} start {st}: chi2 {c2:.3f}, IA {np.round(th[iia], 4)} [{time.time() - t0:.0f} s]", flush=True)
        if best is None or c2 < best[1] - 1e-6:
            best = (th, c2)
    ref = best[0]
    J, g = S.jac(ref)
    w = np.where(np.isfinite(S.lo), 12/(S.hi - S.lo)**2, 0.0)
    for q in ("ns", "H0", "omegab"):
        w[S.names.index(q)] = 0.0
    Finv = np.linalg.inv(J.T @ J + np.diag(w))
    G = np.zeros((2, n))
    G[0, S.names.index("omegam")] = 1.0
    G[1] = g
    sig = np.sqrt(np.diag(G @ Finv @ G.T))
    M = -(G @ Finv @ J[:int(S.mask.sum())].T) @ S.Lw/sig[:, None]
    E = S.d - S.vector(ref)[0]
    mu = M @ E[S.mask]
    np.savez(os.path.join(HERE, "cancel", f"nocut_3x2_{mdl}.npz"), names=S.names, ref=ref, chi2_ref=best[1], Mmap=M, sig=sig,
             mask=S.mask, E_direct=E, mu_full=mu, about=__doc__)
    print(f"MAP {mdl}: chi2 {best[1]:.2f}, IA {dict(zip(S.names[-k:], np.round(ref[iia], 4)))}, sigma {np.round(sig, 5)}, mu {np.round(mu, 3)} "
          f"[{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    cp() if sys.argv[1] == "cp" else nomap(sys.argv[2])

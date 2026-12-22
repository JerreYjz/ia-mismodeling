#!/usr/bin/env python3
"""Cosmic shear with no scale cut (all 1080 xi_+- points) on the step-2 ladder data: the IA
reference fit and the linear map of NLA and TATT, for the spline error band (spline_band.py).

The setup of the ladder jobs (cancel_maps.setup_globals: CAMB, data/fid_dv_step2.npz, m fixed,
the CMB prior, Delta z ~ N(0, 0.002)) with the cs mask replaced by every point. The reference is
that of fisher_minimize.run: the IA parameters fitted at the fiducial cosmology (D3A,
Delta z = 0), TATT from its usual start and the TATT_STARTS (the ladder's --extra-starts),
keeping the lowest chi2. At the reference: J, the flat-prior Fisher (as cancel_maps.py) and
    Mmap = -(G F^-1 J_data^T) L / sigma,
so a data-minus-model vector E of the 1080 points shifts (Omega_m, S8)/sigma by Mmap @ E.
Writes cancel/nocut_<model>.npz (ref, chi2_ref, Mmap, sig, C2, mu of E_direct).

    bash ../gbias_ia_test/cocoa_python.sh $PWD/nocut_maps.py NLA TATT
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import cancel_maps as CM                                        # noqa: E402
import fisher_minimize as FM                                    # noqa: E402

OUTD = os.path.join(HERE, "cancel")


def run(mdl):
    t0 = time.time()
    S = FM.Setup(mdl, 0.3, "FLAMlinbEB", "cs", True, 0.3, 0.2, None, False, 0.15)
    S.mask = np.ones(FM.NXI, bool)                               # no cut
    cov = np.load(os.path.join(FM.RD, "cocoa", "analysis", "cov_example1_xi.npy"))
    S.Lw = np.linalg.inv(np.linalg.cholesky(cov))
    n = len(S.names)
    iia = np.arange(n - len(FM.IA[mdl]["free"]), n)
    starts = [FM.IA_START[mdl]] + (FM.TATT_STARTS if mdl == "TATT" else [])
    best = None
    for st in starts:
        th, c2, _ = FM.solve(S, S.theta(FM.FID, {}, st), iia)
        print(f"{mdl} start {st}: chi2 {c2:.4f}, IA {np.round(th[iia], 4)}", flush=True)
        if best is None or c2 < best[1] - 1e-6:
            best = (th, c2)
    ref, chi2_ref = best
    J, g = S.jac(ref)
    F = J.T @ J
    wflat = np.where(np.isfinite(S.lo), (S.hi - S.lo)**2/12, np.inf)
    for q in ("ns", "H0", "omegab"):
        wflat[S.names.index(q)] = np.inf
    Finv = np.linalg.inv(F + np.diag(np.where(np.isfinite(wflat), 1/wflat, 0.0)))
    G = np.zeros((2, n))
    G[0, S.names.index("omegam")] = 1.0
    G[1] = g
    C2 = G @ Finv @ G.T
    sig = np.sqrt(np.diag(C2))
    Mmap = -(G @ Finv @ J[:FM.NXI].T) @ S.Lw/sig[:, None]
    v, _ = S.vector(ref)
    E = S.d - v
    mu = Mmap @ E
    mu_full = (G @ (-Finv @ J.T @ S.resid(ref)))/sig
    at = [q for q, x, lo, hi in zip(S.names, ref, S.lo, S.hi)
          if np.isfinite(lo) and ((x - lo) < 0.02*(hi - lo) or (hi - x) < 0.02*(hi - lo))]
    np.savez(os.path.join(OUTD, f"nocut_{mdl}.npz"), names=S.names, ref=ref, chi2_ref=chi2_ref,
             Mmap=Mmap, sig=sig, C2=C2, E_direct=E, mu_direct=mu, mu_full=mu_full,
             at_bound=np.array(at, dtype=str), about=__doc__)
    print(f"{mdl} no cut: chi2_ref {chi2_ref:.4f}, IA {dict(zip(S.names[-len(iia):], np.round(ref[iia], 4)))}, "
          f"at bound {at}; sigma {np.round(sig, 5)}; mu {np.round(mu, 3)} (prior rows {np.round(mu_full, 3)}) "
          f"[{time.time() - t0:.0f} s]", flush=True)


def main():
    os.makedirs(OUTD, exist_ok=True)
    CM.setup_globals()
    for mdl in sys.argv[1:]:
        run(mdl)


if __name__ == "__main__":
    main()

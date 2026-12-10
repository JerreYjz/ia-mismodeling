#!/usr/bin/env python3
"""Split the linear Fisher shift of NLA in cosmic shear into the parts from
the xi_+- rows kept at the previous cut and the rows added at this one, to
explain where FoB falls as the cut opens from K0 = 0.6 to 0.8 (result-
examination check). Same method as ../tatt_fid_test/shift_split.py: the
shift dtheta = -Finv J^T Lw e is linear in the raw residual e of the masked
rows, so it splits into the parts with e zeroed outside each group. Also
splits each group into xi_+ and xi_-.

    bash ../gbias_ia_test/cocoa_python.sh $PWD/shift_split.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tatt_fid_test"))
sys.path.insert(0, os.path.join(HERE, ".."))
import fisher_minimize as FM  # noqa: E402
import shift_split as SS      # noqa: E402  (setup with truth label only; data from FM.DATA)


def setup(K0):
    S = FM.Setup("NLA", K0, "FLAMlinb", "cs", cmb=True, gt=K0, wc=0.2, w8=0.15)
    n = len(S.names)
    iia = np.arange(n - 2, n)
    ref, _, _ = FM.solve(S, S.theta(FM.FID, {}, FM.IA_START["NLA"]), iia)
    J, g = S.jac(ref)
    wflat = np.where(np.isfinite(S.lo), (S.hi - S.lo)**2/12, np.inf)
    for q in ("ns", "H0", "omegab"):
        wflat[S.names.index(q)] = np.inf
    Fi = np.linalg.inv(J.T @ J + np.diag(np.where(np.isfinite(wflat), 1/wflat, 0.0)))
    G = np.zeros((2, n))
    G[0, S.names.index("omegam")] = 1.0
    G[1] = g
    sig = np.sqrt(np.diag(G @ Fi @ G.T))
    v, _ = S.vector(ref)
    e = (S.d - v)[S.mask]
    return S, J, Fi, G, sig, e


def main():
    FM.MM, FM.PRIOR = [], {p: FM.PRIOR[p] for p in FM.DZ}
    FM.B1_TRUE = list(FM.B1_FLAM)
    FM.DATA = os.path.join(HERE, "data", "fid_dv_flam_linb.npz")
    prev = None
    for K0 in (0.6, 0.8):
        S, J, Fi, G, sig, e = setup(K0)
        idx = np.where(S.mask)[0]
        old = np.isin(idx, prev) if prev is not None else np.ones(idx.size, bool)
        plus = idx < FM.NXI//2
        groups = {"kept, xi_+": np.where(old & plus)[0], "kept, xi_-": np.where(old & ~plus)[0],
                  "added, xi_+": np.where(~old & plus)[0], "added, xi_-": np.where(~old & ~plus)[0]}
        SS.report(f"cs K0 {K0} ({idx.size} pts)", S, J, Fi, G, sig, e, groups)
        prev = idx


if __name__ == "__main__":
    main()

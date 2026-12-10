#!/usr/bin/env python3
"""Split the linear Fisher shift of NLA into the parts from groups of data
rows, to explain where FoB falls as a cut opens (result-examination check).

The shift from the reference is linear in the residual e = d - m(theta_ref)
of the masked data rows: dtheta = -Finv J^T Lw e (J the whitened
derivatives, Lw the whitening), so it is a sum over groups of rows of e,
each group's part being the shift with e zeroed outside it. The split is on
the raw residual, not the whitened one: whitening mixes rows (a w row would
carry gamma_t residual through their covariance). w has no IA, so its
residual and its part are zero; the w rows still act through F. Groups:
    3x2  xi_+- / gamma_t / w            (rows in the data-vector order)
    2x2  rows kept at K0_prev / rows added at K0 (gamma_t), w
Prints mu = dtheta/sigma of (Omega_m, S8) per group (sigma with the flat
priors as Gaussians, as the Fisher rows of results.json).

    bash ../gbias_ia_test/cocoa_python.sh shift_split.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import fisher_minimize as FM  # noqa: E402


def setup(probe, K0):
    S = FM.Setup("NLA", K0, "TATTfid", probe, cmb=True, gt=0.2 if probe == "3x2" else K0, wc=0.2, w8=0.15)
    n = len(S.names)
    iia = np.arange(n - 2, n)
    ref, _, _ = FM.solve(S, S.theta(FM.FID, {}, [2.0, 0.8]), iia)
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
    assert np.allclose(S.resid(ref)[:e.size], S.Lw @ e)
    return S, J, Fi, G, sig, e


def report(label, S, J, Fi, G, sig, e, groups):
    def mu(ee):
        r = np.zeros(J.shape[0])
        r[:ee.size] = S.Lw @ ee
        return G @ (-Fi @ J.T @ r)/sig
    tot = mu(e)
    print(f"{label}: total mu (Om, S8) = ({tot[0]:+.3f}, {tot[1]:+.3f})")
    for name, rows in groups.items():
        ee = np.zeros_like(e)
        ee[rows] = e[rows]
        m = mu(ee)
        print(f"   {name:<22} ({m[0]:+.3f}, {m[1]:+.3f})")


def main():
    FM.MM, FM.PRIOR = [], {p: FM.PRIOR[p] for p in FM.DZ}
    FM.B1_TRUE = list(FM.B1_FLAM)
    FM.DATA = os.path.join(HERE, "data", "fid_dv_tatt.npz")
    for K0 in (0.1, 0.15, 0.2):
        S, J, Fi, G, sig, e = setup("3x2", K0)
        idx = np.where(S.mask)[0]                 # data-vector index of every whitened row
        nd = idx.size
        groups = {"xi_+-": np.where(idx < FM.NXI)[0], "gamma_t": np.where((idx >= FM.NXI) & (idx < FM.NXI + 915))[0],
                  "w": np.where(idx >= FM.NXI + 915)[0]}
        report(f"3x2 K0 {K0} ({nd} pts)", S, J, Fi, G, sig, e, groups)
    prev = None
    for K0 in (0.3, 0.35, 0.4, 0.5):
        S, J, Fi, G, sig, e = setup("2x2", K0)
        idx = np.where(S.mask)[0]
        nd = idx.size
        gt = (idx >= FM.NXI) & (idx < FM.NXI + 915)
        old = np.isin(idx, prev) if prev is not None else gt
        groups = {"gamma_t kept before": np.where(gt & old)[0], "gamma_t added": np.where(gt & ~old)[0],
                  "w": np.where(idx >= FM.NXI + 915)[0]}
        report(f"2x2 K0 {K0} ({nd} pts)", S, J, Fi, G, sig, e, groups)
        prev = idx


if __name__ == "__main__":
    main()

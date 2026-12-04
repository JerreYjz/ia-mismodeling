"""How the cosmic-shear bias and Delta chi2 build up, point by point.

For one IA model and the stored cosmic-shear fits (results.json, truth S1D unless given, CMB prior), at every xi_+- cut K0:
the Fisher-only shift of fisher_minimize.run is linear in the residual Delta d = d - model(theta_ref),

    Delta p = -(F + P_flat)^-1 J^T r,     J^T r = J_raw^T C^-1 Delta d      (whitened rows r = L^-1 Delta d)

so the Omega_m and S8 shifts and Delta chi2 split exactly into one term per data point i:

    s_i  = -[G (F + P_flat)^-1 J_raw^T C^-1]_{S8, i} Delta d_i            sum_i s_i = Delta S8
    o_i  = the same with the Omega_m row of G                               sum_i o_i = Delta Omega_m
    c_i  = Delta d_i (C^-1 Delta d)_i                                       sum_i c_i = Delta chi2

(the prior rows add nothing to J^T r at theta_ref = fiducial cosmology and nuisance). The script checks both
sums against results.json, then stores s_i / sigma(S8), o_i / sigma(Omega_m), c_i, the angle index, the source-bin pair and xi_+ or
xi_- of every point in data/acc_<model>.npz.

One IA model per process (cosmolike keeps one IA mode per process):
    bash ../gbias_ia_test/cocoa_python.sh accumulate.py NLA
Another truth, from another results file (output data/acc_<model>_<truth>.npz next to that file):
    bash ../gbias_ia_test/cocoa_python.sh accumulate.py NLA prod ../cs_stitch/results.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import fisher_minimize as FM  # noqa: E402

K0 = [0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6]
NTH, NPAIR = 15, 36          # angles per source-bin pair, pairs per xi_+ or xi_- block


def decompose(S, row):
    """Per-point S8 shift (in sigma_S8) and Delta chi2 of one stored fit."""
    names = S.names
    ref = np.array([row["ref"][p] for p in names])
    J, g = S.jac(ref)
    nd = S.mask.sum()
    # the flat priors as Gaussians, as in fisher_minimize.run
    wflat = np.where(np.isfinite(S.lo), (S.hi - S.lo)**2/12, np.inf)
    for q in ("ns", "H0", "omegab"):
        wflat[names.index(q)] = np.inf
    A = np.linalg.inv(J.T @ J + np.diag(np.where(np.isfinite(wflat), 1/wflat, 0.0)))
    G = np.zeros((2, len(names)))
    G[0, names.index("omegam")] = 1.0
    G[1] = g
    r = S.resid(ref)
    shift = G @ (-A @ J.T @ r)                       # all rows (data, priors, CMB)
    sig = np.sqrt(np.diag(G @ A @ G.T))
    v, _ = S.vector(ref)
    dd = (S.d - v)[S.mask]                           # raw residual inside the cut
    # data rows: r_d = L^-1 dd and J_d^T r_d = (J_d^T L^-1) dd, one weight per raw residual
    Jd = J[:nd]
    W = -(G @ A @ (Jd.T @ S.Lw))                     # (Omega_m, S8) weight of each raw residual
    s = W[1]*dd/sig[1]
    o = W[0]*dd/sig[0]
    Cinv_dd = S.Lw.T @ (S.Lw @ dd)
    c = dd*Cinv_dd
    corr = (G @ A @ G.T)/np.outer(sig, sig)          # (Omega_m, S8) correlation of the shift
    return dict(s=s, o=o, c=c, shift=shift, sig=sig, sum_s=s.sum(), sum_o=o.sum(), sum_c=c.sum(),
                chi2_ref=float(r[:nd] @ r[:nd]), W=W, corr=corr, Cinv_dd=Cinv_dd)


def main():
    mdl = sys.argv[1]
    truth = sys.argv[2] if len(sys.argv) > 2 else "S1D"
    res = os.path.abspath(sys.argv[3]) if len(sys.argv) > 3 else os.path.join(HERE, "results.json")
    R = json.load(open(res))["runs"]
    out = {}
    idx = np.arange(FM.NXI)
    for K in K0:
        row = R[f"cs+cmb|{mdl}|{K:g}|{truth}|fisher"]
        S = FM.Setup(mdl, K, truth, probe="cs", cmb=True)
        d = decompose(S, row)
        ds8 = row["flatprior"]["shift_mean_linear"][1]
        dom = row["flatprior"]["shift_mean_linear"][0]
        print(f"{mdl} K0 {K}: sum o_i {d['sum_o']:+.4f} vs stored mu_Om {dom/row['sigma_flatprior'][0]:+.4f};"
              f" sum s_i {d['sum_s']:+.4f} vs stored mu_S8 {ds8/row['sigma_flatprior'][1]:+.4f};"
              f" sum c_i {d['sum_c']:.4f} vs stored chi2_ref {row['chi2_ref']:.4f}", flush=True)
        m = S.mask
        out[f"s|{K:g}"], out[f"o|{K:g}"], out[f"c|{K:g}"] = d["s"], d["o"], d["c"]
        out[f"idx|{K:g}"] = idx[m]
    out["about"] = np.array(__doc__)
    out["layout"] = np.array("point n: block n // 540 (0 xi_+, 1 xi_-), pair (n % 540) // 15, angle index n % 15")
    dout = os.path.join(os.path.dirname(res), "data")
    os.makedirs(dout, exist_ok=True)
    np.savez(os.path.join(dout, f"acc_{mdl}.npz" if truth == "S1D" else f"acc_{mdl}_{truth}.npz"), **out)


if __name__ == "__main__":
    main()

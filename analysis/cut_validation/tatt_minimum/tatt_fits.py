#!/usr/bin/env python3
"""TATT fitted to the measured FLAMINGO IA spectra, per snapshot: the large-scale
side of the TATT-stitched truth (tatt_stitch.py).

The S1 truth (roman_dchi2/v3/stitched_test.py) is, per snapshot s and in ratios
R_X = P_X/P_NL (Takahashi halofit, D3A),

    R_X^S1(k) = [1 - w(k)] R_X^NLA + w(k) R_X^meas(k),

w the logistic in ln k at k_t(z) (width 0.30), R^meas the smoothing spline of
the measured ratios, and R^NLA = (-C1, C1^2) with C1 fitted to P_hE/b at
0.05 <= k <= 0.3. The TATT stitch replaces R^NLA by TATT. Here TATT is fitted
per snapshot to the measured spectra of roman_dchi2/v2/fits.npz (the inputs of
S1), in the form of tatt_fit/fit_stitched_kmax.py:

    P_hE = b(k) P_dE^TATT,  P_EE - N_s = P_EE^TATT + N,  P_BB - N_s = P_BB^TATT + N,

free a1, a2, b_TA and a white residual N (the close-pair term of P_EE and P_BB,
equal in E and B; N_s is the B plateau at 5 to 10 h/Mpc, as in S1), over
0.05 <= k <= k_fit, weights the FLAMINGO mode-scatter errors, starts on a grid
in (a2, b_TA). The NLA fit (a1 alone, P_hE only) is redone as a check of the
inputs: it must give S1's C1.

    bash ../gbias_ia_test/cocoa_python.sh $PWD/tatt_fits.py
writes data/tatt_fits.json.
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
AN = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(AN, "tatt_fit"))
import fit_tatt_flamingo as F                      # noqa: E402

KFITS = (0.3, 0.5, 1.0)         # upper ends of the fit range [h/Mpc]
KMIN = 0.05
LO = np.array([-30.0, -100.0, -20.0, -50.0])     # a1, a2, b_TA, N (fit_stitched_kmax bounds)
HI = np.array([60.0, 100.0, 20.0, 50.0])
GRID = [(a2, bt) for a2 in (-2.0, 0.0, 2.0) for bt in (-1.0, 0.0, 1.0)]


def fit_snapshot(tm, z, k, y, err, b, Ns, kfit, a1_start):
    """Least squares of (a1, a2, b_TA, N) on hE, EE, BB at KMIN <= k <= kfit."""
    m = (k >= KMIN) & (k <= kfit*(1 + 1e-6))
    km, P = k[m], tm.Pnl(z, k[m])
    K = tm.kernels(z, km)
    data = np.concatenate([y[0, m], y[1, m] - Ns, y[2, m] - Ns])
    sig = np.concatenate([err[0, m], err[1, m], err[2, m]])

    def model(x):
        o = tm.predict(z, km, x[0], x[1], x[2], 1.0, K=K, PNL=P, bk=b[m])
        return np.concatenate([o["hE"], o["EE"] + x[3], o["BB"] + x[3]])

    best = None
    for a2, bt in GRID:
        r = least_squares(lambda x: (data - model(x))/sig, [a1_start, a2, bt, 0.0], bounds=(LO, HI),
                          xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=4000)
        c2 = float(r.fun @ r.fun)
        if best is None or c2 < best[1] - 1e-9:
            best = (r.x, c2, r)
    x, c2, r = best
    try:
        cov = np.linalg.inv(r.jac.T @ r.jac)
        e = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        e = np.full(4, np.nan)
    # NLA on the same probes (a1 and N free), for the chi2 comparison
    rn = least_squares(lambda x: (data - model([x[0], 0.0, 0.0, x[1]]))/sig, [a1_start, 0.0],
                       bounds=(LO[[0, 3]], HI[[0, 3]]), xtol=1e-12, ftol=1e-12, gtol=1e-12)
    return dict(kfit=kfit, npts=int(data.size), a1=x[0], a2=x[1], bTA=x[2], N=x[3], err=e.tolist(), chi2=c2,
                dof=int(data.size - 4), chi2_nla=float(rn.fun @ rn.fun), a1_nla=float(rn.x[0]),
                at_bound=[n for n, v, lo, hi in zip(("a1", "a2", "bTA", "N"), x, LO, HI)
                          if v - lo < 1e-3*(hi - lo) or hi - v < 1e-3*(hi - lo)])


def main():
    tm = F.TATTModel(halofit="takahashi")
    f = np.load(os.path.join(AN, "roman_dchi2", "v2", "fits.npz"))
    st = np.load(os.path.join(AN, "roman_dchi2", "v3", "stitched_truths.npz"))
    zs, kd = f["zs"], f["k"][0]
    assert np.allclose(kd, st["k"]) and np.allclose(zs, st["zs"])
    out = dict(about=__doc__, zs=zs.tolist(), k=kd.tolist(), fits={}, checks={})
    pnl_dev, c1_dev = [], []
    for s, z in enumerate(zs):
        k, y, err, b, Ns = f["k"][s], f["y"][s], f["err"][s], f["b"][s], float(f["Ns_true"][s])
        pnl_dev.append(float(np.max(np.abs(tm.Pnl(z, k)/f["PNL"][s] - 1))))
        # NLA check: C1 from P_hE/b at 0.05-0.3 with mode-scatter weights (fit_stitched_kmax.nla_fit)
        m = (k >= 0.05) & (k <= 0.3)
        D = tm.D(z)
        T = -(F.COSMO["Om"]*F.C1RHOCRIT/D)*b*f["PNL"][s]
        wt = 1/err[0]**2
        a1 = float(np.sum((wt*y[0]*T)[m])/np.sum((wt*T**2)[m]))
        C1 = a1*F.COSMO["Om"]*F.C1RHOCRIT/D
        c1_dev.append(float(C1/st["C1"][s] - 1))
        out["fits"][f"{z:g}"] = {f"{kf:g}": fit_snapshot(tm, z, k, y, err, b, Ns, kf, a1) for kf in KFITS}
        out["fits"][f"{z:g}"]["nla_a1_hE"] = a1
        out["fits"][f"{z:g}"]["D"] = D
        print(f"z {z:4.2f}  NLA a1 {a1:6.3f} (C1/S1 - 1 = {c1_dev[-1]:+.1e})  " + "  ".join(
            f"k<{kf:g}: a1 {r['a1']:6.3f} a2 {r['a2']:+7.3f} bTA {r['bTA']:+6.3f} N {r['N']:+.3f} "
            f"chi2 {r['chi2']:.1f}/{r['dof']} (NLA {r['chi2_nla']:.1f})"
            for kf, r in ((kf, out["fits"][f"{z:g}"][f"{kf:g}"]) for kf in KFITS)), flush=True)
    out["checks"] = dict(max_PNL_dev=max(pnl_dev), max_C1_dev=float(np.max(np.abs(c1_dev))))
    print("checks:", out["checks"])
    json.dump(out, open(os.path.join(HERE, "data", "tatt_fits.json"), "w"), indent=1,
              default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))


if __name__ == "__main__":
    main()

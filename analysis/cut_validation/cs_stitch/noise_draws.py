"""FLAMINGO noise of the prod truth, as fractional errors of P_GI and P_II on the FINE tents of v9/ia_base_prod.npz.

The prod truth is, per snapshot s and spectrum X (GI from P_hE / (b P_NL), II from (P_EE - N_s) / P_NL), a weighted
cubic smoothing spline in ln k of the measured FLAMINGO ratio over k >= 0.05 (chi2 = number of points), held at its
k = 0.05 value below (v2/flamingo_truth.py, v3/stitched_test.py). Its noise is the scatter of that spline when the
measurement scatters by FLAMINGO's error bars (mode scatter, v2/fits.npz 'err'). One realization:

    y* = T + err * n,  n ~ N(0, 1) per k bin,     dR = spline(y*) - spline(T)    (same weights and smoothing)

so the smoothing's own bias cancels. Two limits of the unknown correlation between snapshots (the same box at 13
times shares its large-scale modes):
    indep   independent n at every snapshot;
    zcorr   the same n at every snapshot (fully correlated in z; GI and II independent in both).
The fractional error dR / R_prod on the data k grid is interpolated linearly in ln k to the FINE nodes (held below
k = 0.05, as the truth). Stored per case: 'all' (the whole prod noise) and 'low', the part (1 - w) dR / R_prod in
the k range that S1 replaces by NLA (w: the stitch weight of S1). Their xi_+- response is sum R_X[s,j] delta[X,s,j]
(the tent columns of ia_base_prod.npz).

Writes data/noise_draws.npz: delta|<case>|<part> (N, 2, 13, 61) float32.
    bash ../gbias_ia_test/cocoa_python.sh $PWD/noise_draws.py [N]
"""
import os
import sys

import numpy as np
from scipy.interpolate import UnivariateSpline

HERE = os.path.dirname(os.path.abspath(__file__))
RD = os.path.join(HERE, "..", "..", "roman_dchi2")
KMIN = 0.05            # the spline starts here; held at its first value below
SEED = 20261204


def spline_ratio(lk, y, e, m):
    """The prod smoothing spline of one ratio (v2/flamingo_truth.smooth_truth)."""
    sp = UnivariateSpline(lk[m], y[m], w=1.0/e[m], k=3, s=float(m.sum()))
    r = sp(lk)
    r[~m] = sp(lk[m][0])
    return r


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    f = np.load(os.path.join(RD, "v2", "fits.npz"))
    st = np.load(os.path.join(RD, "v3", "stitched_truths.npz"))
    fine = np.load(os.path.join(RD, "v9", "ia_base_prod.npz"))["fine"]
    k = f["k"][0]
    assert np.allclose(st["k"], k)
    lk, m = np.log(k), k >= KMIN
    nz = len(f["zs"])
    # the smooth truth T as a ratio, its error bars and the S1 stitch weight, per (X, s)
    T = np.zeros((2, nz, k.size))
    E = np.zeros_like(T)
    for s in range(nz):
        for x in range(2):
            n = f["b"][s]*f["PNL"][s] if x == 0 else f["PNL"][s]
            T[x, s] = (f["T"][s, x] - (f["Ns_true"][s] if x == 1 else 0.0))/n
            E[x, s] = f["err"][s, x]/n
    assert np.allclose(T, st["R_prod"].transpose(1, 0, 2))
    clean = np.array([[spline_ratio(lk, T[x, s], E[x, s], m) for s in range(nz)] for x in range(2)])
    w = st["w"]                                       # (nz, nk), S1 = (1 - w) NLA + w spline
    rng = np.random.default_rng(SEED)
    out = {}
    for case in ("indep", "zcorr"):
        d_all = np.zeros((N, 2, nz, fine.size), np.float32)
        d_low = np.zeros_like(d_all)
        for i in range(N):
            # one standard normal per (X, s, k), or per (X, k) repeated at every s
            n = rng.standard_normal((2, nz, k.size)) if case == "indep" else \
                np.repeat(rng.standard_normal((2, 1, k.size)), nz, axis=1)
            for x in range(2):
                for s in range(nz):
                    dR = spline_ratio(lk, T[x, s] + E[x, s]*n[x, s], E[x, s], m) - clean[x, s]
                    frac = dR/T[x, s]
                    d_all[i, x, s] = np.interp(np.log(fine), lk, frac)
                    d_low[i, x, s] = np.interp(np.log(fine), lk, (1 - w[s])*frac)
        out[f"delta|{case}|all"], out[f"delta|{case}|low"] = d_all, d_low
        # the fractional rms at k = 0.1 (FINE node nearest) per snapshot, as a check on the size
        j = int(np.argmin(np.abs(fine - 0.1)))
        print(f"{case}: rms of dR/R at k = {fine[j]:.3f}: GI " +
              " ".join(f"{v:.3f}" for v in d_all[:, 0, :, j].std(0)) + " | II " +
              " ".join(f"{v:.3f}" for v in d_all[:, 1, :, j].std(0)), flush=True)
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    np.savez(os.path.join(HERE, "data", "noise_draws.npz"), zs=f["zs"], fine=fine, about=np.array(__doc__), **out)
    print("wrote data/noise_draws.npz")


if __name__ == "__main__":
    main()

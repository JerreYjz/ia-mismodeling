#!/usr/bin/env python3
"""The linear map from a data-minus-model vector to the (Omega_m, S8) shift of a step-2 ladder
fit (results_step2.json), recomputed at its stored reference point.

The setup is that of the ladder jobs (jobs_step2.txt): CAMB, the step-2 data
(data/fid_dv_step2.npz), m fixed, linear bias at B1_FLAM, the CMB prior, gamma_t at 0.2 in
3x2pt, w at 0.2 (lens bin 8 at 0.15). At theta_ref, J = d resid/d theta (fisher_minimize's
central differences), F = J^T J plus the flat priors as Gaussians (n_s, H0 and Omega_b left to
the CMB prior), G the rows of Omega_m and S8, sigma = sqrt(diag G F^-1 G^T): the ladder's
"flatprior" Fisher. A data-minus-model vector E (unwhitened, the masked rows) shifts
(Omega_m, S8)/sigma by
    mu = Mmap @ E[mask],   Mmap = -(G F^-1 J_data^T) L / sigma,
L the whitening of the masked covariance. Stored per fit in cancel/map_<probe>_<model>_<K0>.npz
with E_direct = d - v(ref) (cosmolike through cobaya, the vector the ladder's shift comes
from), mu_direct = Mmap @ E_direct (plus the prior rows, zero at ref), the ladder's own
mu_mean_linear for comparison, and the whitened data columns of the IA parameters (for the
amplitude piece).

    bash ../gbias_ia_test/cocoa_python.sh $PWD/cancel_maps.py probe model K0 [...]
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CV = os.path.join(HERE, "..")
sys.path.insert(0, CV)
import fisher_minimize as FM                                    # noqa: E402

OUTD = os.path.join(HERE, "cancel")
RES = os.path.join(HERE, "results_step2.json")


def setup_globals():
    """The global flags of the ladder jobs: --camb --data step2 --fix-m --flamb1."""
    FM.CAMB = True
    FM.DATA = os.path.join(HERE, "data", "fid_dv_step2.npz")
    FM.MM = []
    FM.PRIOR = {p: FM.PRIOR[p] for p in FM.DZ}
    FM.B1_TRUE = list(FM.B1_FLAM)


def run(probe, mdl, K0):
    t0 = time.time()
    pre = f"{probe}+cmb|{mdl}|{K0:g}|FLAMlinbEB|"
    runs = json.load(open(RES))["runs"]
    keys = [k for k in runs if k.startswith(pre)]
    assert len(keys) == 1, (pre, keys)
    key, row = keys[0], runs[keys[0]]
    gt = row["gt"] if probe == "3x2" else 0.3
    S = FM.Setup(mdl, K0, "FLAMlinbEB", probe, True, gt, row["wc"], None, False, row["w8"])
    assert S.names == row["names"], (S.names, row["names"])
    ref = np.array([row["ref"][q] for q in S.names])
    J, g = S.jac(ref)
    n = len(S.names)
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
    nd = int(S.mask.sum())
    Mmap = -(G @ Finv @ J[:nd].T) @ S.Lw/sig[:, None]
    r_ref = S.resid(ref)
    mu_full = (G @ (-Finv @ J.T @ r_ref))/sig               # the ladder's dlinP/sigP
    v_ref, _ = S.vector(ref)
    E = S.d - v_ref
    mu_direct = Mmap @ E[S.mask]
    iia = [S.names.index(q) for q in FM.IA[mdl]["free"]]
    out = dict(key=key, names=S.names, Mmap=Mmap, sig=sig, C2=C2, mask=S.mask, E_direct=E,
               mu_direct=mu_direct, mu_full=mu_full, mu_ladder=np.array(row["flatprior"]["mu_mean_linear"]),
               sig_ladder=np.array(row["flatprior"]["sigma"]), J_ia=J[:nd, iia], Lw=S.Lw,
               ia_names=np.array(list(FM.IA[mdl]["free"])), seconds=time.time() - t0)
    np.savez(os.path.join(OUTD, f"map_{probe}_{mdl}_{K0:g}.npz"), **out, about=__doc__)
    print(f"{key}: mu direct {np.round(mu_direct, 4)}, with prior rows {np.round(mu_full, 4)}, "
          f"ladder {np.round(out['mu_ladder'], 4)}; sigma {np.round(sig, 5)} vs {np.round(out['sig_ladder'], 5)} "
          f"[{out['seconds']:.0f} s]", flush=True)


def main():
    a = sys.argv[1:]
    os.makedirs(OUTD, exist_ok=True)
    setup_globals()
    for i in range(0, len(a), 3):
        run(a[i], a[i + 1], float(a[i + 2]))


if __name__ == "__main__":
    main()

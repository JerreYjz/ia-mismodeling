"""How much of the NLA-family figure of bias comes from freeing the linear
galaxy bias, when the data's galaxy bias is itself linear (design_flamb1.yaml:
FLAMINGO's b1, S1D truth, K0 0.2, 2x2pt and 3x2pt with the CMB priors).

For NLA, NLAz and NLAzp, at the stored reference point of each run (IA fitted at
the fiducial cosmology, b1 at FLAMINGO's values) the linear (Omega_m, S8) shift
of the fisher runs (flat priors as Gaussians) is recomputed twice:
  free   the 8 linear biases free in [0.4, 4], as stored (reproduces the fob);
  fixed  the 8 linear biases held at the truth (their rows and columns of the
         Fisher matrix removed), everything else unchanged.
The residual at the reference is the same in both cases, so the difference is
only how the fit is allowed to absorb it. Each shift is also split by data
block (xi_+, xi_-, gamma_t, w), and for the free case the shift of every b_i is
given in units of its marginal sigma. Writes nlaz_b1_fixed.json.
Run through run_py.sh (cosmolike)."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fisher_minimize as FM

FM.B1_TRUE = list(FM.B1_FLAM)          # as --flamb1
K0, TRUTH, NXI, NGT = 0.2, "S1D", FM.NXI, 915
runs = json.load(open(os.path.join(HERE, "results_flamb1.json")))["runs"]
idx = np.arange(FM.NDV)
BLOCKS = dict(xip=idx < NXI//2, xim=(idx >= NXI//2) & (idx < NXI), gt=(idx >= NXI) & (idx < NXI + NGT),
              w=idx >= NXI + NGT)


def shifts(S, J, g, E, keep):
    """Linear (Omega_m, S8) shift from the residual E (full data vector), with
    only the parameters `keep` free; total and by block, in posterior sigma."""
    n = len(S.names)
    wflat = np.where(np.isfinite(S.lo), (S.hi - S.lo)**2/12, np.inf)
    for q in ("ns", "H0", "omegab"):         # these carry the CMB priors
        wflat[S.names.index(q)] = np.inf
    Fp = J.T @ J + np.diag(np.where(np.isfinite(wflat), 1/wflat, 0.0))
    Finv = np.linalg.inv(Fp[np.ix_(keep, keep)])
    G = np.zeros((2, n))
    G[0, S.names.index("omegam")], G[1] = 1.0, g
    G = G[:, keep]
    C2 = G @ Finv @ G.T
    sig = np.sqrt(np.diag(C2))
    ndat = S.mask.sum()
    A = -Finv @ J[:ndat, keep].T @ S.Lw      # masked residual -> parameter shift

    def one(sel):
        dth = A @ np.where(sel, E, 0.0)[S.mask]
        dp = G @ dth
        return dict(mu=(dp/sig).tolist(), fob=float(np.sqrt(dp @ np.linalg.solve(C2, dp)))), dth

    out, dth = one(np.ones(FM.NDV, bool))
    out["by_block"] = {b: one(s)[0] for b, s in BLOCKS.items()}
    out["sigma"] = sig.tolist()
    return out, dth, np.sqrt(np.diag(Finv))


res = dict(about=__doc__, runs={})
for probe in ("2x2", "3x2"):
    for mdl in ("NLA", "NLAz", "NLAzp"):
        key = f"{probe}+cmb|{mdl}|{K0:g}|{TRUTH}" + ("|gt0.2" if probe == "3x2" else "") + "|w8:0.15|fb1|fisher"
        row = runs[key]
        S = FM.Setup(mdl, K0, TRUTH, probe, True, 0.2, 0.2, None, False, 0.15,
                     yaml=os.path.join(HERE, "models", row["yaml"]))
        ref = np.array([row["ref"][q] for q in S.names])
        r_ref = S.resid(ref)
        chi2 = float(np.sum(r_ref**2))
        assert abs(chi2 - row["chi2_ref"]) < 1e-3*max(1, row["chi2_ref"]), (chi2, row["chi2_ref"])
        assert np.allclose(r_ref[S.mask.sum():], 0, atol=1e-8), "CMB rows not zero at ref"
        J, g = S.jac(ref)
        E = S.d - S.vector(ref)[0]
        ib = np.array([S.names.index(q) for q in FM.BB])
        allp = np.arange(len(S.names))
        free, dth, sd = shifts(S, J, g, E, allp)
        fixed, _, _ = shifts(S, J, g, E, np.setdiff1d(allp, ib))
        # every b_i's shift with the b_i free: in its marginal sigma and relative to its value
        free["db1_sigma"] = (dth[ib]/sd[ib]).tolist()
        free["db1_rel"] = (dth[ib]/ref[ib]).tolist()
        assert abs(free["fob"] - row["fob"]) < 2e-3, (free["fob"], row["fob"])   # reproduces the stored run
        res["runs"][key] = dict(model=mdl, probe=probe, chi2_ref=chi2, fob_stored=row["fob"], free=free, fixed=fixed)
        print(f"{key}: fob free {free['fob']:.3f} (stored {row['fob']:.3f}) fixed {fixed['fob']:.3f}; "
              f"mu free {np.round(free['mu'], 3)} fixed {np.round(fixed['mu'], 3)}", flush=True)
        print("   by block free ", {b: round(v["fob"], 3) for b, v in free["by_block"].items()},
              " fixed ", {b: round(v["fob"], 3) for b, v in fixed["by_block"].items()}, flush=True)
        print("   db1/sigma", np.round(free["db1_sigma"], 2), " db1/b1", np.round(free["db1_rel"], 3), flush=True)
        json.dump(res, open(os.path.join(HERE, "nlaz_b1_fixed.json"), "w"), indent=1)
print("DONE")

"""Why NLAz (one A1 per source bin) jumps from FoB 0.00 in 2x2pt to 0.48 in 3x2pt
with linear galaxy bias (design_flamb1.yaml, FLAMINGO b1, S1D truth, K0 0.2).

For NLA, NLAz and NLAzp, at the fiducial cosmology and FLAMINGO's b1:
  1. the IA parameters fitted to xi_+- alone, to gamma_t alone and to both
     (the 3x2pt reference); the tension chi2_joint - chi2_xi - chi2_gt is the
     cost of one IA set for both probes. sigma of each parameter from the
     IA-only Fisher of that probe.
  2. the linear (Omega_m, S8) shift of the 3x2pt fit split by data block
     (xi_+, xi_-, gamma_t, w) and by source bin, in posterior sigma, with the
     flat priors as Gaussians (the fob of --fisher-only).
Writes nlaz_probe_split.json. Run from ~/cocoa/Cocoa after start_cocoa.sh."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CV = os.path.dirname(HERE)
sys.path.insert(0, CV)
import fisher_minimize as FM

FM.B1_TRUE = list(FM.B1_FLAM)          # as --flamb1
K0, TRUTH = 0.2, "S1D"
NXI, NGT = FM.NXI, 915
runs = json.load(open(os.path.join(HERE, "results_flamb1.json")))["runs"]
cov = FM.common_masks_3x2()["cov"]
idx = np.arange(FM.NDV)
PAIRS_GT = np.load(os.path.join(FM.RD, "v9", "ia_base_3x2_common.npz"))["pairs"]   # (lens, source)
PAIRS_XI = [(i, j) for i in range(8) for j in range(i, 8)]                          # 36 xi pairs
# source bin of every row (-1 outside the block): gamma_t's source; for xi the lower bin
# of the pair (i <= j, cosmolike's order), whose IA carries the dominant GI term
SRC_GT = np.full(FM.NDV, -1)
SRC_GT[NXI:NXI + NGT] = np.repeat(PAIRS_GT[:, 1], 15)
SRC_XI = np.full(FM.NDV, -1)
SRC_XI[:NXI] = np.tile(np.repeat([min(p) for p in PAIRS_XI], 15), 2)
BLOCKS = dict(xip=idx < NXI//2, xim=(idx >= NXI//2) & (idx < NXI), gt=(idx >= NXI) & (idx < NXI + NGT),
              w=idx >= NXI + NGT)


def set_mask(S, m):
    S.mask = m
    S.Lw = np.linalg.inv(np.linalg.cholesky(cov[np.ix_(m, m)]))


def ia_fit(S, ref, iia):
    th, chi2, _ = FM.solve(S, ref, iia)
    J = S.jac(th, iia)[0][:S.mask.sum(), iia]
    F = J.T @ J
    seen = np.diag(F) > 1e-12*np.diag(F).max()
    sig = np.full(len(iia), np.nan)
    sig[seen] = np.sqrt(np.diag(np.linalg.inv(F[np.ix_(seen, seen)])))
    return dict(chi2=chi2, value=th[iia].tolist(), sigma=sig.tolist())


out = dict(about=__doc__, models={})
for mdl in ("NLA", "NLAz", "NLAzp"):
    key = f"3x2+cmb|{mdl}|{K0:g}|{TRUTH}|gt0.2|w8:0.15|fb1|fisher"
    row = runs[key]
    S = FM.Setup(mdl, K0, TRUTH, "3x2", True, 0.2, 0.2, None, False, 0.15,
                 yaml=os.path.join(HERE, "models", row["yaml"]))
    ref = np.array([row["ref"][q] for q in S.names])
    full = S.mask.copy()
    chi2_ref = float(np.sum(S.resid(ref)**2))
    assert abs(chi2_ref - row["chi2_ref"]) < 1e-3*max(1, row["chi2_ref"]), (chi2_ref, row["chi2_ref"])
    n = len(S.names)
    iia = np.arange(n - len(FM.IA[mdl]["free"]), n)
    res = dict(names=[S.names[i] for i in iia], key=key, fob=row["fob"])
    for probe, sel in (("xi", BLOCKS["xip"] | BLOCKS["xim"]), ("gt", BLOCKS["gt"]), ("joint", np.ones(FM.NDV, bool))):
        set_mask(S, full & sel)
        res[probe] = ia_fit(S, ref, iia)
        print(mdl, probe, f"chi2 {res[probe]['chi2']:.3f}", np.round(res[probe]["value"], 2), flush=True)
    res["tension"] = res["joint"]["chi2"] - res["xi"]["chi2"] - res["gt"]["chi2"]
    # linear shift of the 3x2pt fit from ref, split by block and source bin
    set_mask(S, full)
    J, g = S.jac(ref)
    wflat = np.where(np.isfinite(S.lo), (S.hi - S.lo)**2/12, np.inf)
    for q in ("ns", "H0", "omegab"):
        wflat[S.names.index(q)] = np.inf
    Finv = np.linalg.inv(J.T @ J + np.diag(np.where(np.isfinite(wflat), 1/wflat, 0.0)))
    G = np.zeros((2, n))
    G[0, S.names.index("omegam")], G[1] = 1.0, g
    C2 = G @ Finv @ G.T
    sig = np.sqrt(np.diag(C2))
    M = -(G @ Finv @ J[:full.sum()].T) @ S.Lw           # masked residual -> (dOm, dS8)
    v_ref, _ = S.vector(ref)
    E = S.d - v_ref

    def shift(sel):
        dp = M @ np.where(sel, E, 0.0)[full]
        return dict(mu=(dp/sig).tolist(), fob=float(np.sqrt(dp @ np.linalg.solve(C2, dp))),
                    chi2=float(np.sum((S.Lw @ np.where(sel, E, 0.0)[full])**2)))
    res["split"] = {b: shift(s) for b, s in {"total": np.ones(FM.NDV, bool), **BLOCKS}.items()}
    res["split_xi_src"] = [shift((BLOCKS["xip"] | BLOCKS["xim"]) & (SRC_XI == s)) for s in range(8)]
    res["split_gt_src"] = [shift(BLOCKS["gt"] & (SRC_GT == s)) for s in range(8)]
    print(mdl, "tension", round(res["tension"], 3), "fob", row["fob"],
          {b: round(v["fob"], 3) for b, v in res["split"].items()}, flush=True)
    out["models"][mdl] = res
    json.dump(out, open(os.path.join(HERE, "nlaz_probe_split.json"), "w"), indent=1)
print("DONE")

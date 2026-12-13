#!/usr/bin/env python3
"""Cosmic shear: the NLA reference and every TATT minimum of the Fisher runs,
evaluated with cosmolike itself, on one truth (default: the step-2 rerun data,
the NLA stitch; --label ds: the data stitch, the fiducial truth since 2026-12-12).

For each cut K0 and each reference point theta_ref (IA fitted at the D3A
cosmology, from the Fisher runs: by default NLA from flam_linb_test/results_dd.json,
TATT from results_dd_bta.json; each basin its five starts reached):
    vec      the model vector at theta_ref and its IA part (the vector minus the
             one with every IA amplitude 0);
    A        the 2 x n_mask map from the raw residual e = (d - model)[mask] to
             the linear shift of (Omega_m, S8) in sigma, the Fisher-only shift of
             fisher_minimize.py (flat priors as Gaussians, CMB prior), so that
             mu = A e exactly and any split of e splits mu;
    chi2, mu as recomputed here (checked against the stored rows), and corr, the
             (Omega_m, S8) correlation of the Fisher posterior (for the FoB).
Also checks the per-snapshot TATT templates (tatt_templates_cs_S1.npz), used by
analysis.py to split the residual by snapshot and by GI, II and B: their sum at
theta_ref against cosmolike's IA vector.

TATT minima are named by the sign of the a2 power law: TATT_lowz (A2 > 0, eta2 < 0: a2 large at low z),
TATT_highz (A2 > 0, eta2 >= 0: a2 large at high z) and TATT_nlalike (A2 <= 0; on the NLA stitch this minimum
is close to NLA, on the data stitch it has A2 near -0.5). The lowest chi2 of each kept, the stored reference
included as a candidate.

    bash ../gbias_ia_test/cocoa_python.sh $PWD/basins.py [--data FILE --results FILE [--results-nla FILE]
                                                          --label NAME --cuts 0.2,0.3,...]
writes data/basins_<label>.npz (default label dd: the step-2 rerun data; default cuts 0.35 to 0.8). --results
replaces the TATT results file; the NLA reference is then taken from --results-nla (skipped if not given).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CV = os.path.join(HERE, "..")
sys.path.insert(0, CV)
import fisher_minimize as FM                            # noqa: E402

LINB = os.path.join(CV, "flam_linb_test")
KS = (0.35, 0.4, 0.5, 0.6, 0.8)
IA_NAMES = {"NLA": ["roman_A1_1", "roman_A1_2"],
            "TATT": ["roman_A1_1", "roman_A1_2", "roman_A2_1", "roman_A2_2", "roman_BTA_1"]}


def tatt_template_ia(p, t):
    """Sum of the per-snapshot monomial templates at the power-law amplitudes of p (cosmic shear)."""
    x = (1 + t["zs"])/FM.X0
    a1 = p["roman_A1_1"]*x**p["roman_A1_2"]
    a2 = p.get("roman_A2_1", 0.0)*x**p.get("roman_A2_2", 0.0)
    b = p.get("roman_BTA_1", 0.0)
    cg = np.array([a1, a1*b, a2])
    ci = np.array([a1**2, a1**2*b, a1**2*b**2, a1*a2, a1*a2*b, a2**2])
    return np.einsum("ms,msn->n", cg, t["T_GI"]) + np.einsum("ms,msn->n", ci, t["T_II"])


def analyse(S, ia, cmb=True):
    """Model vector, IA part, chi2 and the shift map A at the reference with IA values ia."""
    n = len(S.names)
    th = S.theta(FM.FID, {}, ia)
    v, _ = S.vector(th)
    v0, _ = S.vector(S.theta(FM.FID, {}, ia, zero_ia=True))
    r = S.resid(th)
    J, g = S.jac(th)
    wflat = np.where(np.isfinite(S.lo), (S.hi - S.lo)**2/12, np.inf)
    if cmb:
        for q in ("ns", "H0", "omegab"):
            wflat[S.names.index(q)] = np.inf
    Fi = np.linalg.inv(J.T @ J + np.diag(np.where(np.isfinite(wflat), 1/wflat, 0.0)))
    G = np.zeros((2, n))
    G[0, S.names.index("omegam")] = 1.0
    G[1] = g
    sig = np.sqrt(np.diag(G @ Fi @ G.T))
    nd = int(S.mask.sum())
    # resid rows: [Lw (d - v)[mask], priors, cmb]; at theta = FID the prior rows are 0, so
    # shift = -G Fi J^T r = -G Fi J_d^T Lw e  (J_d the data rows)
    A = -(G @ Fi @ J[:nd].T @ S.Lw)/sig[:, None]
    e = (S.d - v)[S.mask]
    mu_all = (-(G @ Fi @ J.T @ r))/sig
    C = G @ Fi @ G.T
    corr = float(C[0, 1]/np.sqrt(C[0, 0]*C[1, 1]))                   # (Omega_m, S8) correlation, for the FoB
    return dict(v=v, ia=v - v0, chi2=float(r @ r), A=A, e=e, mu=A @ e, mu_all=mu_all, sigma=sig, theta=th,
                corr=corr)


def main():
    a = sys.argv[1:]
    data = os.path.join(LINB, "data", "fid_dv_flam_linb_dd.npz")
    res_t = os.path.join(LINB, "results_dd_bta.json")
    res_n = os.path.join(LINB, "results_dd.json")
    label = "dd"
    if "--data" in a:
        data = a[a.index("--data") + 1]
    if "--results" in a:
        res_t = a[a.index("--results") + 1]
        res_n = a[a.index("--results-nla") + 1] if "--results-nla" in a else None
    if "--label" in a:
        label = a[a.index("--label") + 1]
    cuts = [float(x) for x in a[a.index("--cuts") + 1].split(",")] if "--cuts" in a else KS
    FM.MM, FM.PRIOR = [], {p: FM.PRIOR[p] for p in FM.DZ}       # --fix-m
    FM.B1_TRUE = list(FM.B1_FLAM)                               # --flamb1 (no effect in cs)
    FM.DATA = data
    rt = json.load(open(res_t))["runs"]
    rn = json.load(open(res_n))["runs"] if res_n else {}
    tmpl = np.load(os.path.join(CV, "tatt_templates_cs_S1.npz"))
    out, meta = {}, {}
    S = {}
    for K0 in cuts:
        for mdl in ("NLA", "TATT"):
            src = rn if mdl == "NLA" else rt
            keys = [k for k in src if k.startswith(f"cs+cmb|{mdl}|{K0:g}|") and k.endswith("|fisher")]
            if not keys:
                continue
            row = src[keys[0]]
            S[mdl] = FM.Setup(mdl, K0, row["truth"], "cs", cmb=True, gt=0.3, wc=0.2, w8=0.15)
            refs = {}
            if mdl == "NLA":
                refs["NLA"] = [row["ref"][q] for q in IA_NAMES["NLA"]]
            else:
                # the basins by the sign of the a2 power law; lowest chi2 of each (stored reference included)
                cands = [(st["ia"], st["chi2"]) for st in row["ref_restart"]["starts"]]
                cands.append(([row["ref"][q] for q in IA_NAMES["TATT"]], row["chi2_ref"]))
                for ia_, c2 in cands:
                    b = ("TATT_nlalike" if ia_[2] <= 0 else "TATT_lowz" if ia_[3] < 0 else "TATT_highz")
                    if b not in refs or c2 < refs[b][1] - 1e-9:
                        refs[b] = (ia_, c2)
                refs = {b: v[0] for b, v in refs.items()}
            for name, ia in refs.items():
                r = analyse(S[mdl], ia)
                tag = f"{K0:g}|{name}"
                for q in ("v", "ia", "A", "e", "theta"):
                    out[f"{tag}|{q}"] = r[q]
                out[f"{tag}|mask"] = S[mdl].mask
                p = dict(zip(S[mdl].names, r["theta"]))
                m = dict(chi2=r["chi2"], mu=r["mu"].tolist(), corr=r["corr"], mu_all=r["mu_all"].tolist(), sigma=r["sigma"].tolist(),
                         ia=dict(zip(IA_NAMES[mdl], ia)), npts=int(S[mdl].mask.sum()),
                         stored=dict(key=keys[0], chi2_ref=row["chi2_ref"], mu=row["mu"], fob=row["fob"],
                                     is_ref=bool(np.allclose([row["ref"][q] for q in IA_NAMES[mdl]], ia, atol=1e-4))))
                if mdl == "TATT":
                    tsum = tatt_template_ia(p, tmpl)
                    sg = np.sqrt(np.diag(np.load(os.path.join(FM.RD, "cocoa", "analysis", "cov_example1_xi.npy"))))
                    m["template_vs_cosmolike_max_sigma"] = float(np.max(np.abs(tsum - r["ia"])/sg))
                    m["template_vs_cosmolike_in_cut_max_sigma"] = float(
                        np.max(np.abs(tsum - r["ia"])[S[mdl].mask]/sg[S[mdl].mask]))
                meta[tag] = m
                print(f"K0 {K0:g} {name:13s} chi2 {r['chi2']:.3f} mu ({r['mu'][0]:+.3f}, {r['mu'][1]:+.3f}) "
                      f"[all rows {r['mu_all'][0]:+.3f}]; stored chi2 {row['chi2_ref']:.3f} mu "
                      f"({row['mu'][0]:+.3f}, {row['mu'][1]:+.3f}) is_ref {m['stored']['is_ref']}"
                      + (f"; templates vs cosmolike {m['template_vs_cosmolike_in_cut_max_sigma']:.2e} sigma in cut"
                         if mdl == "TATT" else ""), flush=True)
    out["meta"] = json.dumps(meta)
    np.savez(os.path.join(HERE, "data", f"basins_{label}.npz"), **out)
    json.dump(meta, open(os.path.join(HERE, "data", f"basins_{label}.json"), "w"), indent=1)
    print("wrote", f"data/basins_{label}.npz")


if __name__ == "__main__":
    main()

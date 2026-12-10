#!/usr/bin/env python3
"""Write plots/<name>/data.json of every figure of the step-2 note from the
analysis outputs (the only script that knows where they are):

    analysis/cut_validation/flam_linb_test/results.json        Fisher fits
    analysis/cut_validation/flam_linb_test/results_min.json    minimizer spot checks
    analysis/cut_validation/flam_linb_test/data/beta_dm_tables.npz  beta of the data

FoB here is max(|mu_Omega_m|, |mu_S8|), mu = shift / sigma, both from the
Fisher matrix with the flat priors as Gaussians of the same variance (the
rows' "mu"; for the minimizer rows, flatprior.mu_map).

    python make_figure_data.py
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.join(HERE, "..", "..", "..", "analysis", "cut_validation", "flam_linb_test")
PROBES = {"cs": "cosmic shear", "2x2": "2x2pt", "3x2": "3x2pt"}
MODELS = ("NLA", "NLAz", "NLAzp", "TATT", "TATTz", "TATTzp")
TRUTH = "FLAMlinb"


def rows(path):
    """Rows of a results file, each with its key (the key marks --extra-starts rows: |xs)."""
    if not os.path.exists(path):
        return []
    return [dict(r, key=k) for k, r in json.load(open(path))["runs"].items()]


def pick(rs):
    """One row per K0: for TATT the --extra-starts row (lowest chi2 of four starts) when it exists."""
    out = {}
    for r in rs:
        k = r["K0"]
        if k not in out or ("|xs|" in r["key"] and "|xs|" not in out[k]["key"]):
            out[k] = r
    return out


def fob_figure():
    fis = [r for r in rows(os.path.join(RUN, "results.json")) if r.get("truth") == TRUTH]
    mins = [r for r in rows(os.path.join(RUN, "results_min.json")) if r.get("truth") == TRUTH]
    K = sorted({r["K0"] for r in fis})
    panels = []
    for p, name in PROBES.items():
        pan = dict(name=name, probe=p, fob={}, mu={}, fob2d={}, chi2_ref={}, npts={}, sigma={}, at_bound={},
                   minimizer={})
        for m in MODELS:
            by = pick([r for r in fis if r["probe"] == p and r["model"] == m])
            get = lambda f: [f(by[k]) if k in by else None for k in K]    # noqa: E731
            pan["fob"][m] = get(lambda r: float(np.max(np.abs(r["mu"]))))
            pan["mu"][m] = get(lambda r: r["mu"])
            pan["fob2d"][m] = get(lambda r: r["fob"])
            pan["chi2_ref"][m] = get(lambda r: r["chi2_ref"])
            pan["npts"][m] = get(lambda r: r["npts"])
            pan["sigma"][m] = get(lambda r: r["sigma_flatprior"])
            pan["at_bound"][m] = get(lambda r: r["at_bound_ref"])
            pan.setdefault("extra_starts", {})[m] = get(lambda r: "|xs|" in r["key"])
            mn = {r["K0"]: r for r in mins if r["probe"] == p and r["model"] == m}
            pan["minimizer"][m] = {f"{k:g}": dict(fob=float(np.max(np.abs(r["flatprior"]["mu_map"]))),
                                                  mu=r["flatprior"]["mu_map"], chi2_min=r["chi2_min"],
                                                  at_bound=r["at_bound"]) for k, r in sorted(mn.items())}
        panels.append(pan)
    d = dict(about=("FoB = max(|mu_Om|, |mu_S8|) of NLA, TATT and their per-bin (z) and per-bin times power "
                    "law (zp) variants, linear bias, fitted to the step-2 data vector (FLAMINGO IA truth S1D, "
                    "linear bias on FLAMINGO's dark matter), against the cut K0 of the varied probe (cosmic "
                    "shear and 3x2pt: xi_+-, gamma_t at 0.2 in 3x2pt; 2x2pt: gamma_t; w at 0.2, lens bin 8 at "
                    "0.15). Fisher linear shift, flat priors as Gaussians. Written by notes/nla_tatt_flam_linb/"
                    "plots/make_figure_data.py from analysis/cut_validation/flam_linb_test/results.json (and "
                    "results_min.json for the minimizer spot checks)."),
             x=K, models=list(MODELS), threshold=0.3, panels=panels)
    json.dump(d, open(os.path.join(HERE, "fob_flam_linb", "data.json"), "w"), indent=1)
    print(f"fob_flam_linb: {len(fis)} Fisher rows, {len(mins)} minimizer rows")


def beta_figure():
    t = np.load(os.path.join(RUN, "data", "beta_dm_tables.npz"))
    z, k = t["z"], t["k"]
    sel = (k >= 0.01) & (k <= 10.0)
    zshow = [0.0, 0.5, 1.0, 2.0]
    d = dict(about=("beta_gg(k, z) = (P_cdm/P_matter)/(its mean over 0.01 < k < 0.05 h/Mpc), FLAMINGO L1_m8 "
                    "SWIFT spectra, the factor that puts linear bias on the dark matter in the step-2 data "
                    "(P_gg = b1^2 beta_gg P_NL, P_gm = b1 sqrt(beta_gg) P_NL). Written by notes/nla_tatt_flam_linb/"
                    "plots/make_figure_data.py from analysis/cut_validation/flam_linb_test/data/beta_dm_tables.npz "
                    "(make_beta_dm.py)."),
             k=k[sel].tolist(), z=zshow,
             beta_gg={f"{q:g}": t["beta_gg"][int(np.argmin(np.abs(z - q)))][sel].tolist() for q in zshow},
             bary_LS=dict(zip([f"{q:g}" for q in z], t["bary_LS"].tolist())))
    json.dump(d, open(os.path.join(HERE, "beta_dm", "data.json"), "w"), indent=1)
    print("beta_dm written")


if __name__ == "__main__":
    beta_figure()
    fob_figure()

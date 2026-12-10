#!/usr/bin/env python3
"""Write plots/<name>/data.json of every figure of the note from the
analysis outputs (the only script that knows where they are):

    analysis/cut_validation/tatt_fid_test/results.json      Fisher fits
    analysis/cut_validation/tatt_fid_test/results_min.json  minimizer spot checks
    analysis/cut_validation/tatt_fid_test/data/fid_dv_tatt.npz  injected parameters

FoB here is max(|mu_Omega_m|, |mu_S8|), mu = shift / sigma, both from the
Fisher matrix with the flat priors as Gaussians of the same variance (the
rows' "mu"; for the minimizer rows, flatprior.mu_map).

    python make_figure_data.py
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.join(HERE, "..", "..", "..", "analysis", "cut_validation", "tatt_fid_test")
PROBES = {"cs": "cosmic shear", "2x2": "2x2pt", "3x2": "3x2pt"}
MODELS = ("TATT", "NLA")


def rows(path):
    return list(json.load(open(path))["runs"].values()) if os.path.exists(path) else []


def main():
    fis = [r for r in rows(os.path.join(RUN, "results.json")) if r.get("truth") == "TATTfid"]
    mins = [r for r in rows(os.path.join(RUN, "results_min.json")) if r.get("truth") == "TATTfid"]
    K = sorted({r["K0"] for r in fis})
    panels = []
    for p, name in PROBES.items():
        pan = dict(name=name, probe=p, lines={}, mu={}, fob2d={}, chi2_ref={}, npts={}, sigma={}, at_bound={},
                   minimizer={})
        for m in MODELS:
            by = {r["K0"]: r for r in fis if r["probe"] == p and r["model"] == m}
            get = lambda f: [f(by[k]) if k in by else None for k in K]    # noqa: E731
            pan["lines"][m] = {"base": get(lambda r: float(np.max(np.abs(r["mu"]))))}
            pan["mu"][m] = get(lambda r: r["mu"])
            pan["fob2d"][m] = get(lambda r: r["fob"])
            pan["chi2_ref"][m] = get(lambda r: r["chi2_ref"])
            pan["npts"][m] = get(lambda r: r["npts"])
            pan["sigma"][m] = get(lambda r: r["sigma_flatprior"])
            pan["at_bound"][m] = get(lambda r: r["at_bound_ref"])
            mn = {r["K0"]: r for r in mins if r["probe"] == p and r["model"] == m}
            pan["minimizer"][m] = {f"{k:g}": dict(fob=float(np.max(np.abs(r["flatprior"]["mu_map"]))),
                                                  mu=r["flatprior"]["mu_map"], chi2_min=r["chi2_min"],
                                                  at_bound=r["at_bound"]) for k, r in sorted(mn.items())}
        panels.append(pan)
    d = dict(about=("FoB = max(|mu_Om|, |mu_S8|) of NLA and TATT (linear bias) fitted to the TATT fiducial "
                    "data vector, against the scale cut K0 of the varied probe (cosmic shear and 3x2pt: "
                    "the xi_+- cut, gamma_t at 0.2 in 3x2pt; 2x2pt: the gamma_t cut). Fisher linear shift "
                    "with flat priors as Gaussians. Written by notes/nla_tatt_on_tatt/plots/"
                    "make_figure_data.py from analysis/cut_validation/tatt_fid_test/results.json "
                    "(and results_min.json for the minimizer spot checks)."),
             x=K, xlabel=r"$K_0$ of the varied probe", ylabel="FoB", threshold=0.3, panels=panels)
    json.dump(d, open(os.path.join(HERE, "fob_nla_tatt", "data.json"), "w"), indent=1)
    print(f"{len(fis)} Fisher rows, {len(mins)} minimizer rows")


if __name__ == "__main__":
    main()

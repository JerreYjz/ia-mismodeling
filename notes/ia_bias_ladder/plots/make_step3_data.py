#!/usr/bin/env python3
"""Data of the step-3 figures of the IA-bias-ladder tables note.

bias_step3/data.json: the factors that turn the step-2 rerun (linear bias on
dark matter) into the step-3 data (FLAMINGO's nonlinear galaxy bias), from
analysis/cut_validation/flam_nlb_test/data/fid_dv_flam_nlb.npz (make_fid_dv.py):
    A_gm = (b_gm/b1) T,  A_gg = (b_gg/b1)^2 T,  A_gI = beta_gm^dm (b_gI/b1),
each the step-3 spectrum over the linear-bias one on Halofit (gm, gg) or on
b1 P_tI^F (gI); at large scales all three tend to 1.
fob_step3/data.json: FoB of the six models with one-loop bias against the cut,
2x2pt and 3x2pt from flam_nlb_test/results.json (TATT: the --extra-starts row
when present), cosmic shear from the step-2 rerun (flam_linb_test/results_dd.json:
no galaxy term, the same data and models), and for comparison the step-2 rerun's
linear-bias FoB on its own data.
dfob_step3/data.json: step 3 minus the step-2 rerun, 2x2pt and 3x2pt.

    python make_step3_data.py
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CV = os.path.join(HERE, "..", "..", "..", "analysis", "cut_validation")
S3 = os.path.join(CV, "flam_nlb_test")
S2 = os.path.join(CV, "flam_linb_test")
MODELS = ("NLA", "NLAz", "NLAzp", "TATT", "TATTz", "TATTzp")
ZSHOW = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)


def bias_figure():
    d = np.load(os.path.join(S3, "data", "fid_dv_flam_nlb.npz"))
    z, k = d["z"], d["k"]
    sel = (k >= 0.01) & (k <= 5.0)
    out = dict(about=("Factors from the step-2 rerun (linear bias on FLAMINGO's dark matter) to the step-3 data "
                      "(FLAMINGO's measured scale-dependent galaxy bias): A_gm = (b_gm/b1) T on b1 P^HF (gamma_t), "
                      "A_gg = (b_gg/b1)^2 T on b1^2 P^HF (w), A_gI = beta_gm^dm (b_gI/b1) on b1 P_tI^F (gamma_t IA). "
                      "Written by notes/ia_bias_ladder/plots/make_step3_data.py from "
                      "analysis/cut_validation/flam_nlb_test/data/fid_dv_flam_nlb.npz."),
               k=k[sel].tolist(), z=list(ZSHOW), k_markers=[0.2, 0.3, 1.0])
    for name in ("A_gm", "A_gg", "A_gI"):
        out[name] = {f"{q:g}": d[name][int(np.argmin(np.abs(z - q)))][sel].tolist() for q in ZSHOW}
    json.dump(out, open(os.path.join(HERE, "bias_step3", "data.json"), "w"), indent=1)
    print("bias_step3 written")


def rows(path, truth):
    if not os.path.exists(path):
        return []
    return [dict(r, key=k) for k, r in json.load(open(path))["runs"].items() if r.get("truth") == truth]


def pick(rs):
    out = {}
    for r in rs:
        if r["K0"] not in out or ("|xs" in r["key"] and "|xs" not in out[r["K0"]]["key"]):
            out[r["K0"]] = r
    return out


def fob_figure():
    s3 = rows(os.path.join(S3, "results.json"), "FLAMnlb")
    s3m = rows(os.path.join(S3, "results_min.json"), "FLAMnlb")
    s2 = rows(os.path.join(S2, "results_dd.json"), "FLAMlinb")
    K = sorted({r["K0"] for r in s2})
    panels = []
    for p, name in (("cs", "cosmic shear"), ("2x2", "2x2pt"), ("3x2", "3x2pt")):
        pan = dict(name=name, probe=p, fob={}, mu={}, fob_step2={}, b2={}, at_bound={}, chi2_ref={}, minimizer={},
                   source="step-2 rerun (no galaxy term)" if p == "cs" else "step 3")
        for m in MODELS:
            src = s2 if p == "cs" else s3
            by = pick([r for r in src if r["probe"] == p and r["model"] == m])
            b2 = pick([r for r in s2 if r["probe"] == p and r["model"] == m])
            pan["fob"][m] = [float(np.max(np.abs(by[k]["mu"]))) if k in by else None for k in K]
            pan["mu"][m] = [by[k]["mu"] if k in by else None for k in K]
            pan["fob_step2"][m] = [float(np.max(np.abs(b2[k]["mu"]))) if k in b2 else None for k in K]
            pan["at_bound"][m] = [by[k]["at_bound_ref"] if k in by else None for k in K]
            pan["chi2_ref"][m] = [by[k]["chi2_ref"] if k in by else None for k in K]
            pan["b2"][m] = [[by[k]["ref"][q] for q in sorted(by[k]["ref"]) if "B2_" in q] if k in by and "ref" in by[k]
                            else None for k in K]
            mn = {r["K0"]: r for r in s3m if r["probe"] == p and r["model"] == m}
            pan["minimizer"][m] = {f"{k:g}": dict(fob=float(np.max(np.abs(r["flatprior"]["mu_map"]))),
                                                  at_bound=r["at_bound"]) for k, r in sorted(mn.items())}
        panels.append(pan)
    out = dict(about=("FoB = max(|mu_Om|, |mu_S8|), linear Fisher shift, of NLA, TATT and their z and zp variants "
                      "with cosmolike's one-loop galaxy bias (b2 free per lens bin) fitted to the step-3 data "
                      "(FLAMINGO IA, FLAMINGO's measured nonlinear galaxy bias on its dark matter), against the cut "
                      "K0 of the varied probe; cosmic shear has no galaxy term and is the step-2 rerun. fob_step2: "
                      "the step-2 rerun (linear bias data and models). Written by notes/ia_bias_ladder/plots/"
                      "make_step3_data.py from analysis/cut_validation/flam_nlb_test/results.json and "
                      "flam_linb_test/results_dd.json."),
               x=K, models=list(MODELS), threshold=0.3, panels=panels)
    os.makedirs(os.path.join(HERE, "fob_step3"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "fob_step3", "data.json"), "w"), indent=1)
    print(f"fob_step3: {len(s3)} step-3 rows, {len(s3m)} minimizer rows")
    # dfob_step3: step 3 minus the step-2 rerun, 2x2pt and 3x2pt (cosmic shear is the same run)
    dpan = []
    for pan in panels[1:]:
        dpan.append(dict(name=pan["name"], probe=pan["probe"], dfob={
            m: [None if a is None or b is None else a - b for a, b in zip(pan["fob"][m], pan["fob_step2"][m])]
            for m in MODELS}))
    dout = dict(about=("FoB(step 3, one-loop bias on FLAMINGO's nonlinear galaxy bias) - FoB(step-2 rerun, linear "
                       "bias on linear-bias data), Fisher linear shift, 2x2pt and 3x2pt (cosmic shear has no galaxy "
                       "term and is the same run). Written by notes/ia_bias_ladder/plots/make_step3_data.py from "
                       "fob_step3/data.json's inputs."),
                x=K, models=list(MODELS), panels=dpan)
    os.makedirs(os.path.join(HERE, "dfob_step3"), exist_ok=True)
    json.dump(dout, open(os.path.join(HERE, "dfob_step3", "data.json"), "w"), indent=1)


if __name__ == "__main__":
    bias_figure()
    fob_figure()

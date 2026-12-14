#!/usr/bin/env python3
"""Data of the data-stitch figures of the IA-bias-ladder tables note: steps 2
and 3 rerun on the data-stitched FLAMINGO truth (analysis/cut_validation/
ladder_ds, Yijie's choice of fiducial truth, 2026-12-12).

fob_step2_ds/data.json   FoB of the six models, linear bias, step-2 data on the
                         data stitch (ladder_ds/results_step2.json), cs, 2x2pt, 3x2pt
dfob_step2_ds/data.json  FoB(data stitch) - FoB(S1D), step 2; S1D from
                         flam_linb_test/results_dd.json (NLA family) and
                         results_dd_bta.json (TATT family, b_TA in [-2, 2] as here)
fob_step3_ds/data.json   FoB of the six models, one-loop bias, step-3 data on the
                         data stitch (ladder_ds/results_step3.json); cosmic shear
                         has no galaxy term and is step 2's
dfob_step3_ds/data.json  FoB(step 3) - FoB(step 2), both on the data stitch, 2x2pt, 3x2pt
FoB = max(|mu_Om|, |mu_S8|), linear Fisher shift, as in the rest of the note;
TATT is the --extra-starts row (lowest-chi2 reference of four starts) when present.

    python make_ds_data.py
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CV = os.path.join(HERE, "..", "..", "..", "analysis", "cut_validation")
DS = os.path.join(CV, "ladder_ds")
S2 = os.path.join(CV, "flam_linb_test")
S3 = os.path.join(CV, "flam_nlb_test")
MODELS = ("NLA", "NLAz", "NLAzp", "TATT", "TATTz", "TATTzp")
K = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.8]
NAMES = {"cs": "cosmic shear", "2x2": "2x2pt", "3x2": "3x2pt"}
GEN = "Written by notes/ia_bias_ladder/plots/make_ds_data.py from "


def rows(path, truth):
    if not os.path.exists(path):
        return []
    return [dict(r, key=k) for k, r in json.load(open(path))["runs"].items() if r.get("truth") == truth]


def table(rs, probe, model):
    """{K0: row} for one probe and model, the --extra-starts row preferred."""
    out = {}
    for r in rs:
        if r["probe"] != probe or r["model"] != model:
            continue
        if r["K0"] not in out or ("|xs" in r["key"] and "|xs" not in out[r["K0"]]["key"]):
            out[r["K0"]] = r
    return out


def fob(t):
    return [float(np.max(np.abs(t[k]["mu"]))) if k in t else None for k in K]


def panel(rs, probe, extra=False):
    p = dict(name=NAMES[probe], probe=probe, fob={}, mu={}, chi2_ref={}, at_bound={}, ref={})
    for m in MODELS:
        t = table(rs, probe, m)
        p["fob"][m] = fob(t)
        p["mu"][m] = [t[k]["mu"] if k in t else None for k in K]
        p["chi2_ref"][m] = [t[k]["chi2_ref"] if k in t else None for k in K]
        p["at_bound"][m] = [t[k]["at_bound_ref"] if k in t else None for k in K]
        p["ref"][m] = [t[k]["ref"] if k in t else None for k in K]
    return p


def diff(a, b):
    return [None if x is None or y is None else x - y for x, y in zip(a, b)]


def save(name, out):
    os.makedirs(os.path.join(HERE, name), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, name, "data.json"), "w"), indent=1)
    n = sum(v is not None for p in out["panels"] for m in MODELS for v in p["fob" if "fob" in p else "dfob"][m])
    print(f"{name}: {n} values")


def main():
    d2 = rows(os.path.join(DS, "results_step2.json"), "FLAMlinbDS")
    d3 = rows(os.path.join(DS, "results_step3.json"), "FLAMnlbDS")
    s2 = rows(os.path.join(S2, "results_dd.json"), "FLAMlinb")
    s2 = [r for r in s2 if r["model"].startswith("NLA")] + rows(os.path.join(S2, "results_dd_bta.json"), "FLAMlinb")
    s3 = [r for r in rows(os.path.join(S3, "results.json"), "FLAMnlb") if r["model"].startswith("NLA")]
    s3 += rows(os.path.join(S3, "results_bta.json"), "FLAMnlb")
    p2 = [panel(d2, p) for p in ("cs", "2x2", "3x2")]
    p3 = [p2[0]] + [panel(d3, p) for p in ("2x2", "3x2")]
    q2 = [panel(s2, p) for p in ("cs", "2x2", "3x2")]
    q3 = [q2[0]] + [panel(s3, p) for p in ("2x2", "3x2")]
    base = dict(x=K, models=list(MODELS), threshold=0.3)
    save("fob_step2_ds", dict(base, panels=p2, about=(
        "FoB = max(|mu_Om|, |mu_S8|), linear Fisher shift, of NLA, TATT and their z and zp variants with linear "
        "bias, fitted to the step-2 data vector on the data-stitched FLAMINGO truth (GI = P_dI^DS, II = P_II^DS, "
        "gI = b1 P_dI^DS, gm = b1 P_dd, gg = b1^2 P_dd + RSD), against the cut K0 of the varied probe. "
        + GEN + "analysis/cut_validation/ladder_ds/results_step2.json.")))
    save("dfob_step2_ds", dict(base, panels=[dict(name=a["name"], probe=a["probe"], dfob={
        m: diff(a["fob"][m], b["fob"][m]) for m in MODELS}) for a, b in zip(p2, q2)], about=(
        "FoB(step 2 on the data stitch) - FoB(step 2 on S1D, the dark-matter rerun with b_TA in [-2, 2]), same "
        "fits and cuts. " + GEN + "ladder_ds/results_step2.json, flam_linb_test/results_dd.json (NLA family) "
        "and results_dd_bta.json (TATT family).")))
    save("fob_step3_ds", dict(base, panels=p3, fob_s1d={p["probe"]: p["fob"] for p in q3}, about=(
        "FoB = max(|mu_Om|, |mu_S8|), linear Fisher shift, of the six models with cosmolike's one-loop galaxy "
        "bias (b2 free per lens bin), fitted to the step-3 data on the data-stitched truth (step 2's with "
        "FLAMINGO's measured nonlinear galaxy bias: gm = b_gm P_dd, gg = b_gg^2 P_dd + RSD, gI = b_gI P_dI^DS); "
        "cosmic shear has no galaxy term and is step 2's. fob_s1d: the same on S1D (flam_nlb_test/results.json "
        "for the NLA family, results_bta.json for the TATT family). " + GEN
        + "ladder_ds/results_step3.json and results_step2.json.")))
    save("dfob_step3_ds", dict(base, panels=[dict(name=a["name"], probe=a["probe"], dfob={
        m: diff(a["fob"][m], b["fob"][m]) for m in MODELS}) for a, b in zip(p3[1:], p2[1:])], about=(
        "FoB(step 3) - FoB(step 2), both on the data-stitched truth, 2x2pt and 3x2pt (cosmic shear is the same "
        "run). " + GEN + "ladder_ds/results_step3.json and results_step2.json.")))


if __name__ == "__main__":
    main()

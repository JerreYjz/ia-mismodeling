#!/usr/bin/env python3
"""data.json of the FoB figures of the CAMB rerun note (notes/ladder_camb), from the fits of
analysis/cut_validation/ladder_camb (fisher_minimize --camb) and, for the differences, the earlier
emulator runs:

fob_step<n>/data.json    FoB of the models of step n against the cut K0 of the varied probe
dfob_step<n>/data.json   FoB(CAMB rerun) - FoB(earlier run), same models, probes and cuts:
                           step 1  tatt_fid_test/results.json      (emulator, same TATT data definition;
                                                                    TATT's b_TA prior was [0, 2] there)
                           step 2  ladder_ds/results_step2.json    (emulator, data-stitched truth)
                           step 3  ladder_ds/results_step3.json
shift_om_step<n>, shift_s8_step<n>/data.json   the signed shifts mu_Om and mu_S8 behind fob_step<n>
fob2d_step<n>/data.json  the 2D distance sqrt(d^T C^-1 d) of the same shift d in the (Om, S8) plane, C its
                         2x2 posterior covariance (the "fob" of the fits' logs and json files)
FoB = max(|mu_Om|, |mu_S8|), linear Fisher shift; TATT is the --extra-starts row when present.
shifts_step<n>/data.json the signed shifts, the 2D distance and the chi2 of NLA and TATT in one file, K0 <= 0.6
min_check/data.json   FoB of the minimizer against Fisher, for the fits checked
REFITS[n] lists files with Fisher fits of step n redone from another start of the reference fit (--ia-start);
an entry there replaces the one of the same key when its reference chi2 is lower (step 2: cosmic shear TATTz at
K0 = 0.8, whose first reference fit stopped in a second minimum with A2_8 = -1.83).
Missing fits are null (the figures are redrawn while the runs go on).

    python make_figure_data.py
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CV = os.path.join(HERE, "..", "..", "..", "analysis", "cut_validation")
LC = os.path.join(CV, "ladder_camb")
K = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.8]
NAMES = {"cs": "cosmic shear", "2x2": "2x2pt", "3x2": "3x2pt"}
SIX = ["NLA", "NLAz", "NLAzp", "TATT", "TATTz", "TATTzp"]
STEPS = {
    1: dict(models=["NLA", "TATT"], probes=("cs", "2x2", "3x2"), new=("results_step1.json", "TATTfid"),
            old=(os.path.join(CV, "tatt_fid_test", "results.json"), "TATTfid"),
            what="cosmolike's TATT (A1 = 2, eta1 = 0.8, A2 = 1, eta2 = 0.8, b_TA = 1, its own E and B modes), "
                 "linear bias B1_FLAM"),
    2: dict(models=SIX, probes=("cs", "2x2", "3x2"), new=("results_step2.json", "FLAMlinbEB"),
            old=(os.path.join(CV, "ladder_ds", "results_step2.json"), "FLAMlinbDS"),
            what="the FLAMINGO IA truth of build_truth.py (GI from the direct P_dI at all 13 snapshots, II E and B "
                 "of distinct galaxies with the B remainder tapered below 0.2 h/Mpc, data stitch at k_s = 0.1) "
                 "with linear bias (gI = b1 P_GI, gm = b1 P_dd, gg = b1^2 P_dd + RSD)"),
    3: dict(models=SIX, probes=("2x2", "3x2"), new=("results_step3.json", "FLAMnlbEB"),
            old=(os.path.join(CV, "ladder_ds", "results_step3.json"), "FLAMnlbDS"),
            what="step 2's truth with FLAMINGO's measured nonlinear galaxy bias (gm = b_gm P_dd, "
                 "gg = b_gg^2 P_dd + RSD, gI = b_gI P_dI), fitted with one-loop bias (b2 free per lens bin)"),
}


REFITS = {2: ["results_step2_iastart.json"]}


def runs(path):
    """The fits of path; for a CAMB results file, refits of the same key with a lower reference chi2 replace them."""
    d = json.load(open(path))["runs"]
    for n, files in REFITS.items():
        if os.path.abspath(path) != os.path.abspath(os.path.join(LC, STEPS[n]["new"][0])):
            continue
        for f in files:
            for k, r in json.load(open(os.path.join(LC, f)))["runs"].items():
                if k in d and r["chi2_ref"] < d[k]["chi2_ref"]:
                    print(f"refit {k}: chi2_ref {d[k]['chi2_ref']:.3f} -> {r['chi2_ref']:.3f}")
                    d[k] = r
    return d


def rows(path, truth, camb=None):
    if not os.path.exists(path):
        return []
    out = []
    for k, r in runs(path).items():
        if r.get("truth") != truth or (camb is not None and ("|camb" in k) != camb):
            continue
        out.append(dict(r, key=k))
    return out


def table(rs, probe, model):
    out = {}
    for r in rs:
        if r["probe"] != probe or r["model"] != model or "|fisher" not in r["key"]:
            continue
        if r["K0"] not in out or ("|xs" in r["key"] and "|xs" not in out[r["K0"]]["key"]):
            out[r["K0"]] = r
    return out


def panel(rs, probe, models):
    p = dict(name=NAMES[probe], probe=probe, fob={}, mu={}, chi2_ref={}, at_bound={}, ref={})
    for m in models:
        t = table(rs, probe, m)
        get = lambda q: [t[k][q] if k in t else None for k in K]          # noqa: E731
        p["fob"][m] = [float(np.max(np.abs(t[k]["mu"]))) if k in t else None for k in K]
        p["mu"][m], p["chi2_ref"][m] = get("mu"), get("chi2_ref")
        p["at_bound"][m], p["ref"][m] = get("at_bound_ref"), get("ref")
    return p


def diff(a, b):
    return [None if x is None or y is None else x - y for x, y in zip(a, b)]


def save(name, out, key):
    os.makedirs(os.path.join(HERE, name), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, name, "data.json"), "w"), indent=1)
    n = sum(v is not None for p in out["panels"] for m in out["models"] for v in p[key][m])
    print(f"{name}: {n} values")


def min_check():
    """min_check/data.json: FoB of the bounded minimizer against the linear Fisher shift, steps 1 to 3."""
    out = []
    for n in STEPS:
        path = os.path.join(LC, f"results_step{n}_min.json")
        if not os.path.exists(path):
            continue
        for r in json.load(open(path))["runs"].values():
            f = r["flatprior"]
            out.append(dict(step=n, probe=r["probe"], model=r["model"], K0=r["K0"], mu_fisher=f["mu_mean_linear"],
                            mu_min=f["mu_map"], fob_fisher=float(np.max(np.abs(f["mu_mean_linear"]))),
                            fob_min=float(np.max(np.abs(f["mu_map"]))), chi2_min=r["chi2_min"],
                            chi2_starts=[q["chi2"] for q in r["starts"]], at_bound=r["at_bound"]))
    out.sort(key=lambda q: (q["step"], list(NAMES).index(q["probe"]), SIX.index(q["model"]), q["K0"]))
    os.makedirs(os.path.join(HERE, "min_check"), exist_ok=True)
    json.dump(dict(threshold=0.3, fits=out, about=(
        "FoB = max(|mu_Om|, |mu_S8|) of the bounded minimizer (the MAP in flat-prior posterior sigma, three starts) and "
        "of the linear Fisher shift, for the fits checked in steps 1 to 3. Written by "
        "notes/ladder_camb/plots/make_figure_data.py from analysis/cut_validation/ladder_camb/results_step{1,2,3}_min.json.")),
        open(os.path.join(HERE, "min_check", "data.json"), "w"), indent=1)
    print(f"min_check: {len(out)} fits")


def shifts(n, models=("NLA", "TATT"), kmax=0.6):
    """shifts_step<n>/data.json: mu_Om, mu_S8, the 2D distance and chi2 of step n's fits of models for K0 <= kmax."""
    s = STEPS[n]
    new = rows(os.path.join(LC, s["new"][0]), s["new"][1], camb=True)
    ks = [k for k in K if k <= kmax]
    get = dict(mu_om=lambda r: r["mu"][0], mu_s8=lambda r: r["mu"][1], d2d=lambda r: r["fob"],
               chi2=lambda r: r["chi2_ref"])
    ps = []
    for probe in s["probes"]:
        t = {m: table(new, probe, m) for m in models}
        ps.append(dict(name=NAMES[probe], probe=probe, **{
            q: {m: [float(f(t[m][k])) if k in t[m] else None for k in ks] for m in models}
            for q, f in get.items()}))
    save(f"shifts_step{n}", dict(x=ks, models=list(models), threshold=0.3, panels=ps, about=(
        f"Step {n} of the IA bias ladder with CAMB, the fits of fob_step{n}: mu_om and mu_s8, the signed linear "
        f"Fisher shifts of Omega_m and S_8 in posterior sigma; d2d, their 2D distance sqrt(d^T C^-1 d); chi2, the "
        f"lowest chi2 to the noise-free data with the cosmology at the truth and the IA parameters fitted "
        f"(chi2_ref). Against the cut K0 of the varied probe. Written by notes/ladder_camb/plots/make_figure_data.py "
        f"from analysis/cut_validation/ladder_camb/{s['new'][0]}.")), "chi2")


VARIANTS = os.path.join(HERE, "..", "..", "ladder_variants", "plots")


def fob_variants(n=2, models=("NLAz", "NLAzp", "TATTz", "TATTzp")):
    """notes/ladder_variants/plots/fob_variants_step<n>/data.json: fob_step<n> restricted to the per-bin (z) and
    power-law (zp) variants. Step 3 has no cosmic-shear fits: its cosmic-shear data are those of step 2 bit for bit
    (fid_dv_step3.npz "cs" = fid_dv_step2.npz "cs"; galaxy bias does not enter xi_+-), so its cosmic-shear panel is
    step 2's."""
    d = json.load(open(os.path.join(HERE, f"fob_step{n}", "data.json")))
    if n == 3:
        cs = [p for p in json.load(open(os.path.join(HERE, "fob_step2", "data.json")))["panels"] if p["probe"] == "cs"]
        d["panels"] = cs + d["panels"]
    d["models"] = list(models)
    for p in d["panels"]:
        for q in ("fob", "mu", "chi2_ref", "at_bound", "ref"):
            p[q] = {m: p[q][m] for m in models}
    d["about"] = (f"FoB = max(|mu_Om|, |mu_S8|), linear Fisher shift, of the per-bin (NLAz, TATTz) and power-law "
                  f"(NLAzp, TATTzp) IA models of step {n}: the fob_step{n} numbers for these four models"
                  + ("; the cosmic-shear panel is step 2's (same cosmic-shear data, galaxy bias does not enter)"
                     if n == 3 else "")
                  + f". Written by notes/ladder_camb/plots/make_figure_data.py from fob_step{n}/data.json.")
    out = os.path.join(VARIANTS, f"fob_variants_step{n}")
    os.makedirs(out, exist_ok=True)
    json.dump(d, open(os.path.join(out, "data.json"), "w"), indent=1)
    print(f"fob_variants_step{n}: {sum(v is not None for p in d['panels'] for m in models for v in p['fob'][m])} values")


def main():
    min_check()
    for n in STEPS:
        shifts(n)
    for n, s in STEPS.items():
        new = rows(os.path.join(LC, s["new"][0]), s["new"][1], camb=True)
        old = rows(s["old"][0], s["old"][1], camb=False)
        pn = [panel(new, p, s["models"]) for p in s["probes"]]
        po = [panel(old, p, s["models"]) for p in s["probes"]]
        base = dict(x=K, models=s["models"], threshold=0.3)
        save(f"fob_step{n}", dict(base, panels=pn, about=(
            f"Step {n} of the IA bias ladder, rerun with CAMB (AccuracyBoost 2, k_per_logint 15; cosmolike "
            f"accuracyboost 2.5, integration_accuracy 4): FoB = max(|mu_Om|, |mu_S8|), linear Fisher shift, "
            f"of the models fitted to {s['what']}, against the cut K0 of the varied probe. Written by "
            f"notes/ladder_camb/plots/make_figure_data.py from analysis/cut_validation/ladder_camb/{s['new'][0]}.")), "fob")
        for name, what, q in (("shift_om", "mu_Om, the signed shift of Omega_m in posterior sigma",
                               lambda r: r["mu"][0]),
                              ("shift_s8", "mu_S8, the signed shift of S_8 in posterior sigma",
                               lambda r: r["mu"][1]),
                              ("fob2d", "the 2D distance sqrt(d^T C^-1 d) of the shift in the (Omega_m, S_8) plane",
                               lambda r: r["fob"])):
            ps = []
            for probe in s["probes"]:
                t = {m: table(new, probe, m) for m in s["models"]}
                ps.append(dict(name=NAMES[probe], probe=probe, value={
                    m: [float(q(t[m][k])) if k in t[m] else None for k in K] for m in s["models"]}))
            save(f"{name}_step{n}", dict(base, panels=ps, about=(
                f"Step {n} of the IA bias ladder with CAMB, the fits of fob_step{n}: {what}, linear Fisher shift, "
                f"against the cut K0 of the varied probe. Written by notes/ladder_camb/plots/make_figure_data.py "
                f"from analysis/cut_validation/ladder_camb/{s['new'][0]}.")), "value")
        save(f"dfob_step{n}", dict(base, panels=[dict(name=a["name"], probe=a["probe"], dfob={
            m: diff(a["fob"][m], b["fob"][m]) for m in s["models"]}) for a, b in zip(pn, po)], about=(
            f"FoB(step {n}, CAMB rerun) - FoB(step {n}, earlier emulator run), same fits and cuts. Written by "
            f"notes/ladder_camb/plots/make_figure_data.py from ladder_camb/{s['new'][0]} and "
            f"{os.path.relpath(s['old'][0], CV)}.")), "dfob")
    fob_variants(2)
    fob_variants(3)


if __name__ == "__main__":
    main()

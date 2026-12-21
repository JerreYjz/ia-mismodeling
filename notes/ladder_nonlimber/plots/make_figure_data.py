#!/usr/bin/env python3
"""data.json of the figures of the non-Limber ladder note (notes/ladder_nonlimber), from the fits of
analysis/cut_validation/ladder_camb_nonlimber (fisher_minimize --camb --nonlimber, UA HPC run nonlimber_v1,
merged into results/nonlimber_v1/merged/):

fob_step<n>/data.json    FoB of the models of step n against the cut K0 of the varied probe (2x2pt, 3x2pt)
dfob_step<n>/data.json   FoB(non-Limber) - FoB(Limber), the same fit of the CAMB ladder
                         (analysis/cut_validation/ladder_camb/results_step<n>.json)
min_check/data.json   FoB of the bounded minimizer against the linear Fisher shift, for the 32 fits checked,
                      with the Limber minimizer of the same fit (analysis/cut_validation/ladder_camb) alongside
limits.json           the last cut K0 below 0.3 of every model and probe, Fisher alone and with the minimizer,
                      non-Limber and Limber (the table of the note)

Cosmic shear has no non-Limber option in cosmolike; its fits are not rerun and are left out here.
TATT is the --extra-starts (|xs) row, as in notes/ladder_camb.

FoB = max(|mu_Om|, |mu_S8|) in flat-prior posterior sigma.

    python make_figure_data.py
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CV = os.path.join(HERE, "..", "..", "..", "analysis", "cut_validation")
NL = os.path.join(CV, "ladder_camb_nonlimber", "results", "nonlimber_v1", "merged")
LC = os.path.join(CV, "ladder_camb")
NAMES = {"cs": "cosmic shear", "2x2": "2x2pt", "3x2": "3x2pt"}
SIX = ["NLA", "NLAz", "NLAzp", "TATT", "TATTz", "TATTzp"]
K = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.8]
PROBES = ("2x2", "3x2")
STEPS = {1: dict(models=["NLA", "TATT"], truth="TATTfid",
                 what="cosmolike's TATT (A1 = 2, eta1 = 0.8, A2 = 1, eta2 = 0.8, b_TA = 1, its own E and B modes), "
                      "linear bias B1_FLAM, recomputed with non-Limber gamma_t and w"),
         2: dict(models=SIX, truth="FLAMlinbEB",
                 what="the FLAMINGO IA truth of ladder_camb/build_truth.py with linear bias, the galaxy part "
                      "recomputed with non-Limber gamma_t and w (the IA part of gamma_t projected with Limber)"),
         3: dict(models=SIX, truth="FLAMnlbEB",
                 what="step 2's truth with FLAMINGO's measured nonlinear galaxy bias, fitted with one-loop bias "
                      "(b2 free per lens bin), non-Limber gamma_t and w")}


def fob(mu):
    return float(np.max(np.abs(mu)))


def min_check():
    """min_check/data.json: minimizer against linear Fisher (non-Limber), and the Limber minimizer of the same fit."""
    out = []
    for n in (1, 2, 3):
        limber = json.load(open(os.path.join(LC, f"results_step{n}_min.json")))["runs"]
        for k, r in json.load(open(os.path.join(NL, f"results_step{n}_min.json")))["runs"].items():
            f, lim = r["flatprior"], limber.get(k.replace("|nl", ""))
            out.append(dict(step=n, probe=r["probe"], model=r["model"], K0=r["K0"], key=k,
                            mu_fisher=f["mu_mean_linear"], mu_min=f["mu_map"],
                            fob_fisher=fob(f["mu_mean_linear"]), fob_min=fob(f["mu_map"]),
                            fob_min_limber=fob(lim["flatprior"]["mu_map"]) if lim else None,
                            chi2_ref=r["chi2_ref"], chi2_min=r["chi2_min"],
                            chi2_starts=[q["chi2"] for q in r["starts"]], at_bound=r["at_bound"],
                            no_info=r.get("no_info", [])))
    out.sort(key=lambda q: (q["step"], list(NAMES).index(q["probe"]), SIX.index(q["model"]), q["K0"]))
    json.dump(dict(threshold=0.3, fits=out, about=(
        "FoB = max(|mu_Om|, |mu_S8|) of the bounded minimizer (the MAP in flat-prior posterior sigma, three starts) and "
        "of the linear Fisher shift, non-Limber gamma_t and w, for the 32 fits checked in steps 1 to 3; fob_min_limber "
        "is the minimizer of the same fit with Limber. Written by notes/ladder_nonlimber/plots/make_figure_data.py from "
        "analysis/cut_validation/ladder_camb_nonlimber/results/nonlimber_v1/merged/results_step{1,2,3}_min.json and "
        "analysis/cut_validation/ladder_camb/results_step{1,2,3}_min.json.")),
        open(os.path.join(HERE, "min_check", "data.json"), "w"), indent=1)
    print(f"min_check: {len(out)} fits")


def table(runs, probe, model):
    """K0 -> the Fisher fit of probe and model (the |xs row when there is one)."""
    out = {}
    for k, r in runs.items():
        if r["probe"] != probe or r["model"] != model or "|fisher" not in k:
            continue
        if r["K0"] not in out or ("|xs" in k and "|xs" not in out[r["K0"]]["key"]):
            out[r["K0"]] = dict(r, key=k)
    return out


def last_below(values, threshold=0.3):
    """The last K0 before the first FoB at or above threshold (None if the first cut is above)."""
    last = None
    for k, v in zip(K, values):
        if v is None or v >= threshold:
            break
        last = k
    return last


def save(name, out):
    os.makedirs(os.path.join(HERE, name), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, name, "data.json"), "w"), indent=1)
    print(f"{name}: written")


def fob_figures():
    """fob_step<n> and dfob_step<n> for n = 1, 2, 3, and limits.json."""
    limits = []
    for n, s in STEPS.items():
        nl = json.load(open(os.path.join(NL, f"results_step{n}.json")))["runs"]
        lim = json.load(open(os.path.join(LC, f"results_step{n}.json")))["runs"]
        nmin = json.load(open(os.path.join(NL, f"results_step{n}_min.json")))["runs"]
        lmin = json.load(open(os.path.join(LC, f"results_step{n}_min.json")))["runs"]
        pn, pd = [], []
        for probe in PROBES:
            p = dict(name=NAMES[probe], probe=probe, fob={}, mu={}, chi2_ref={}, at_bound={}, ref={})
            d = dict(name=NAMES[probe], probe=probe, dfob={})
            for m in s["models"]:
                t = table(nl, probe, m)
                tl = table({k: v for k, v in lim.items() if v.get("truth") == s["truth"] and "|camb" in k}, probe, m)
                assert all(t[k]["key"].replace("|nl", "") == tl[k]["key"] for k in K), (n, probe, m)
                f = [fob(t[k]["mu"]) for k in K]
                fl = [fob(tl[k]["mu"]) for k in K]
                p["fob"][m] = f
                p["mu"][m] = [t[k]["mu"] for k in K]
                p["chi2_ref"][m] = [t[k]["chi2_ref"] for k in K]
                p["at_bound"][m] = [t[k]["at_bound_ref"] for k in K]
                p["ref"][m] = [t[k]["ref"] for k in K]
                d["dfob"][m] = [a - b for a, b in zip(f, fl)]

                def with_min(values, runs_min, suffix):
                    """Fisher FoB with the minimizer's MAP FoB in place wherever that fit was checked."""
                    out = list(values)
                    for r in runs_min.values():
                        if r["probe"] == probe and r["model"] == m and r["truth"] == s["truth"]:
                            out[K.index(r["K0"])] = fob(r["flatprior"]["mu_map"])
                    return out
                limits.append(dict(step=n, probe=probe, model=m, fisher_nl=last_below(f), fisher_limber=last_below(fl),
                                   min_nl=last_below(with_min(f, nmin, "|nl")),
                                   min_limber=last_below(with_min(fl, lmin, ""))))
            pn.append(p)
            pd.append(d)
        base = dict(x=K, models=s["models"], threshold=0.3)
        save(f"fob_step{n}", dict(base, panels=pn, about=(
            f"Step {n} of the IA bias ladder with CAMB and non-Limber gamma_t and w: FoB = max(|mu_Om|, |mu_S8|), "
            f"linear Fisher shift, of the models fitted to {s['what']}, against the cut K0 of the varied probe. "
            f"Written by notes/ladder_nonlimber/plots/make_figure_data.py from "
            f"analysis/cut_validation/ladder_camb_nonlimber/results/nonlimber_v1/merged/results_step{n}.json.")))
        save(f"dfob_step{n}", dict(base, panels=pd, about=(
            f"FoB(step {n}, non-Limber) - FoB(step {n}, Limber), same fits and cuts, both with CAMB. Written by "
            f"notes/ladder_nonlimber/plots/make_figure_data.py from ladder_camb_nonlimber/results/nonlimber_v1/merged/"
            f"results_step{n}.json and ladder_camb/results_step{n}.json.")))
    json.dump(dict(limits=limits, about=(
        "Last cut K0 with every FoB below 0.3 up to it, per step, probe and model: Fisher alone, and with the "
        "minimizer's FoB in place where a fit was checked; non-Limber (nl) and Limber. Written by "
        "notes/ladder_nonlimber/plots/make_figure_data.py.")), open(os.path.join(HERE, "limits.json"), "w"), indent=1)
    for q in limits:
        flag = "" if (q["fisher_nl"], q["min_nl"]) == (q["fisher_limber"], q["min_limber"]) else "   <- differs"
        print(f"step {q['step']} {q['probe']} {q['model']:6s} Fisher nl {q['fisher_nl']} L {q['fisher_limber']} | "
              f"with min nl {q['min_nl']} L {q['min_limber']}{flag}")


if __name__ == "__main__":
    fob_figures()
    min_check()

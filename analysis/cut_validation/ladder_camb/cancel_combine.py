#!/usr/bin/env python3
"""The bias-cancellation split of the step-2 ladder fits: each piece of the IA model error
(cancel_tables.py) pushed through the fit's linear map (cancel_maps.py). No cosmolike.

For (probe, model, K0), with E_X|r the projected truth-minus-model error of spectrum X on range r:
    GI|r        gi pieces
    II|r        ee + bb + compact-pair pieces (II E+B as one spectrum)
    gal         the galaxy term of the step-2 3x2pt data (make_galaxy.py: gamma_t and w on the
                hydro P_dd, the model on P_mm; data/galaxy_terms.npz dgal_step2), not IA; zero in cs
    z|amplitude the part of the whole error along the data directions of A1 and eta1 (the
                amplitude and redshift slope of the power law), the least-squares projection
                in the whitened data; zero up to the convergence of the reference fit, which
                already fitted the IA parameters at the fiducial cosmology. Its shift is ~0
                either way (an error along a free parameter moves only that parameter).
    total       the ladder's step-2 Fisher shift (flatprior mu_mean_linear), reproduced by the
                map from E_direct = d - v(ref) (mu_direct, stored as a check)
    remainder   total minus the sum of the pieces: the Python model against cosmolike's own
                (model_sim - model_native) and the amplitude piece, which the k ranges keep
Shifts in units of the fit's sigma (Omega_m, S8); fob the 2D distance with the fit's
correlation. Writes cancel/cancel_pieces.json and plots/ks01_cancel_signed/data.json.

    python cancel_combine.py
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CV = os.path.join(HERE, "..")
OUTD = os.path.join(HERE, "cancel")
FIG = os.path.join(CV, "plots", "ks01_cancel_signed", "data.json")
K0 = [0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6]
PROBES, MODELS = ["cs", "3x2"], ["NLA", "TATT"]
RANGES = ["0|0.06", "0.06|0.3", "0.3|inf"]
PIECES = ["z|amplitude"] + [f"GI|{r}" for r in RANGES] + [f"II|{r}" for r in RANGES] + ["gal"]
NXI = 1080


def one(probe, mdl, K, T):
    m = np.load(os.path.join(OUTD, f"map_{probe}_{mdl}_{K:g}.npz"))
    p = np.load(os.path.join(OUTD, f"pieces_{probe}_{mdl}_{K:g}.npz"))
    n = len(m["E_direct"])
    assert n == (NXI if probe == "cs" else len(T["truth_sim"])), n
    mask, M = m["mask"], m["Mmap"]
    C = m["C2"]/np.outer(m["sig"], m["sig"])

    def mu(E):
        return M @ E[:n][mask]

    def fob(u):
        return float(np.sqrt(u @ np.linalg.solve(C, u)))
    vec = {}
    for r in RANGES:
        vec[f"GI|{r}"] = T[f"gi|{r}"] - p[f"gi|{r}"]
        vec[f"II|{r}"] = (T[f"ee|{r}"] - p[f"ee|{r}"]) + (T[f"bb|{r}"] - p[f"bb|{r}"]) + T[f"cp|{r}"]
    # amplitude: E's projection on the whitened data columns of A1 and eta1
    Lw = m["Lw"]
    e = Lw @ m["E_direct"][mask]
    ia = list(m["ia_names"])
    Ja = m["J_ia"][:, [ia.index("roman_A1_1"), ia.index("roman_A1_2")]]
    coef, *_ = np.linalg.lstsq(Ja, e, rcond=None)
    E_amp = np.zeros(n)
    E_amp[mask] = np.linalg.solve(Lw, Ja @ coef)
    vec["z|amplitude"] = E_amp
    vec["gal"] = np.zeros_like(T["_gal"]) if probe == "cs" else T["_gal"]
    out = {q: dict(mu=mu(vec[q]).tolist(), fob=fob(mu(vec[q]))) for q in PIECES}
    tot = m["mu_ladder"]
    summed = np.sum([out[q]["mu"] for q in PIECES], axis=0)
    E_split = sum(vec[q] for q in PIECES if q != "z|amplitude")
    ew = Lw @ (m["E_direct"] - E_split[:n])[mask]
    return dict(key=str(m["key"]), pieces=out, mu_total=tot.tolist(), fob_total=fob(tot),
                mu_direct=m["mu_direct"].tolist(), remainder=(tot - summed).tolist(),
                fob_remainder=fob(tot - summed), chi2_E=float(e @ e), chi2_remainder=float(ew @ ew),
                amp_coef=(-coef).tolist(), sigma=m["sig"].tolist())


def main():
    T = dict(np.load(os.path.join(OUTD, "truth_pieces.npz")))
    T["_gal"] = np.load(os.path.join(HERE, "data", "galaxy_terms.npz"))["dgal_step2"]
    res = {}
    for probe in PROBES:
        for mdl in MODELS:
            for K in K0:
                f = os.path.join(OUTD, f"map_{probe}_{mdl}_{K:g}.npz")
                if not os.path.exists(f):
                    continue
                r = one(probe, mdl, K, T)
                res[f"{probe}|{mdl}|{K:g}"] = r
                big = max(v["fob"] for v in r["pieces"].values())
                print(f"{probe:3s} {mdl:4s} {K:<4g} total {np.round(r['mu_total'], 3)} (direct "
                      f"{np.round(r['mu_direct'], 3)}), remainder {np.round(r['remainder'], 3)}, "
                      f"largest piece {big:.2f}, amp coef {np.round(r['amp_coef'], 4)}, "
                      f"chi2 E {r['chi2_E']:.3f} rem {r['chi2_remainder']:.2e}")
    json.dump(dict(about=__doc__, runs=res), open(os.path.join(OUTD, "cancel_pieces.json"), "w"), indent=1)
    # the figure's data, in the layout of plots/cp_cancel_signed/data.json
    lines = {}
    for probe in PROBES:
        for mdl in MODELS:
            ks = [f"{probe}|{mdl}|{K:g}" for K in K0]
            if not all(k in res for k in ks):
                continue
            R = [res[k] for k in ks]
            lines[f"{probe}|{mdl}|DS"] = dict(
                total=[r["fob_total"] for r in R], mu_map=[r["mu_total"] for r in R],
                remainder=[r["fob_remainder"] for r in R],
                pieces={q: dict(mu=[r["pieces"][q]["mu"] for r in R], fob=[r["pieces"][q]["fob"] for r in R])
                        for q in PIECES})
    os.makedirs(os.path.dirname(FIG), exist_ok=True)
    json.dump(dict(about=("ladder_camb/cancel_combine.py from cancel/cancel_pieces.json (cancel_tables.py, "
                          "cancel_maps.py). Step-2 ladder fits (CAMB, data stitch at k_s = 0.1, direct P_dI, "
                          "E+B II with the Cm taper, linear bias B1_FLAM, Delta z prior 0.002, m fixed, CMB "
                          "prior, gamma_t at 0.2 in 3x2pt). Shifts [Omega_m, S8] in sigma: mu_map is the "
                          "ladder's Fisher total (flatprior mu_mean_linear), the pieces the linear shifts of "
                          "the truth-minus-model IA error by spectrum and k range [h/Mpc], and gal the galaxy term of the "
                          "3x2pt data (gamma_t and w on P_dd, not IA; zero in cosmic shear)."),
                   K0=K0, threshold=0.3, pieces=PIECES, probes=PROBES, models=MODELS, truths=["DS"],
                   lines=lines), open(FIG, "w"), indent=1)
    print("wrote", FIG)


if __name__ == "__main__":
    main()

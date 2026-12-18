#!/usr/bin/env python3
"""ia_tables.tex and ia_tables.json: the per-bin IA amplitudes of NLAz and TATTz fitted to cosmic shear, 2x2pt
and 3x2pt, and the chi2 cost of fitting the two probes with one set of amplitudes.

Values are the reference fit of analysis/cut_validation/ladder_camb (cosmology at the truth, IA and galaxy bias
fitted; "ref" of results_step{2,3}.json, the |fisher rows, the |xs row when present as in the figures); errors
are the Fisher marginal sigma with the cosmology free ("sigma_all"). Step 3 has no cosmic-shear fits: its
cosmic-shear data are step 2's bit for bit, so the cosmic-shear column is step 2's. An amplitude at its prior
bound is marked with a dagger.

At K0 = 0.2 the 3x2pt masks are exactly the cosmic-shear mask (xi_+- at K0) plus the 2x2pt one (gamma_t at 0.2,
w at 0.2), so chi2(3x2pt) - chi2(cs) - chi2(2x2pt), all at the truth cosmology, is the cost of one set of IA
parameters for both probes (up to the cross covariance of xi_+- with gamma_t and w).

    python make_ia_tables.py [K0]
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LC = os.path.join(HERE, "..", "..", "analysis", "cut_validation", "ladder_camb")
TRUTH = {2: "FLAMlinbEB", 3: "FLAMnlbEB"}
K0 = float(sys.argv[1]) if len(sys.argv) > 1 else 0.2
RUNS = {s: json.load(open(os.path.join(LC, f"results_step{s}.json")))["runs"] for s in (2, 3)}
SIX = ("NLA", "NLAz", "NLAzp", "TATT", "TATTz", "TATTzp")
COLS = [(2, "cs"), (2, "2x2"), (2, "3x2"), (3, "2x2"), (3, "3x2")]   # cosmic shear once: same data in both steps


def fit(step, probe, model):
    """The reference fit of step, probe, model at K0 (cosmic shear from step 2)."""
    s = 2 if probe == "cs" else step
    keys = [k for k in RUNS[s] if k.startswith(probe + "+") and f"|{model}|{K0}|" in k and "|fisher" in k
            and TRUTH[s] in k]
    keys.sort(key=lambda k: "|xs" not in k)
    assert keys, (step, probe, model)
    return RUNS[s][keys[0]]


def amplitudes():
    out = {}
    for model, par in (("NLAz", "A1"), ("TATTz", "A1"), ("TATTz", "A2")):
        rows = []
        for i in range(1, 9):
            n = f"roman_{par}_{i}"
            row = []
            for step, probe in COLS:
                r = fit(step, probe, model)
                row.append(dict(step=step, probe=probe, value=r["ref"][n], sigma=r["sigma_all"][n],
                                at_bound=n in r["at_bound_ref"]))
            rows.append(row)
        out[f"{model} {par}"] = rows
    return out


def tension():
    out = []
    for step in (2, 3):
        for m in SIX:
            c, g, t = (fit(step, p, m) for p in ("cs", "2x2", "3x2"))
            out.append(dict(step=step, model=m, chi2_cs=c["chi2_ref"], chi2_2x2=g["chi2_ref"], chi2_3x2=t["chi2_ref"],
                            cost=t["chi2_ref"] - c["chi2_ref"] - g["chi2_ref"], fob_3x2=max(map(abs, t["mu"]))))
    return out


def cell(q):
    s = f"{q['value']:+.2f} \\pm {q['sigma']:.2f}" if q["sigma"] < 10 else f"{q['value']:+.2f} \\pm {q['sigma']:.0f}"
    mark = r"^\dagger" if q["at_bound"] else ""
    return f"${s}{mark}$"


def tex(amp, ten):
    head = (r"\begin{tabular}{c ccc cc}" "\n" r"\toprule" "\n"
            r" & cosmic shear & \multicolumn{2}{c}{step 2} & \multicolumn{2}{c}{step 3} \\" "\n"
            r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}" "\n"
            r"bin & steps 2, 3 & 2x2pt & 3x2pt & 2x2pt & 3x2pt \\" "\n" r"\midrule" "\n")
    what = {"NLAz A1": r"$A_1$ of NLAz", "TATTz A1": r"$A_1$ of TATTz", "TATTz A2": r"$A_2$ of TATTz"}
    lab = {"NLAz A1": "tab:a1nlaz", "TATTz A1": "tab:a1tattz", "TATTz A2": "tab:a2tattz"}
    s = [f"% written by make_ia_tables.py (K0 = {K0}); do not edit by hand\n"]
    for key, rows in amp.items():
        s.append(r"\begin{table}[h]" "\n" r"\centering\small" "\n")
        s.append(rf"\caption{{{what[key]} per source bin at $K_0 = {K0:g}\hMpc$, reference fit (cosmology at the "
                 r"truth) with the Fisher marginal $\sigma$ (cosmology free). $^\dagger$: at the prior bound.}" "\n")
        s.append(rf"\label{{{lab[key]}}}" "\n" + head)
        for i, row in enumerate(rows, 1):
            s.append(f"{i} & " + " & ".join(cell(q) for q in row) + r" \\" "\n")
        s.append(r"\bottomrule" "\n" r"\end{tabular}" "\n" r"\end{table}" "\n\n")
    s.append(r"\begin{table}[h]" "\n" r"\centering\small" "\n")
    s.append(rf"\caption{{Reference $\chi^2$ at the truth cosmology, $K_0 = {K0:g}\hMpc$: cosmic shear and 2x2pt "
             r"fitted apart and together (3x2pt), the cost $\Delta\chi^2 = \chi^2_{\rm 3x2pt} - \chi^2_{\rm cs} - "
             r"\chi^2_{\rm 2x2pt}$ of one set of IA parameters for both, and the 3x2pt FoB.}" "\n")
    s.append(r"\label{tab:cost}" "\n" r"\begin{tabular}{c l ccc c c}" "\n" r"\toprule" "\n"
             r"step & model & $\chi^2_{\rm cs}$ & $\chi^2_{\rm 2x2pt}$ & $\chi^2_{\rm 3x2pt}$ & $\Delta\chi^2$ & "
             r"FoB (3x2pt) \\" "\n" r"\midrule" "\n")
    for j, q in enumerate(ten):
        if j == len(SIX):
            s.append(r"\midrule" "\n")
        s.append(f"{q['step']} & {q['model']} & {q['chi2_cs']:.2f} & {q['chi2_2x2']:.2f} & {q['chi2_3x2']:.2f} & "
                 f"${q['cost']:+.2f}$ & {q['fob_3x2']:.2f}" r" \\" "\n")
    s.append(r"\bottomrule" "\n" r"\end{tabular}" "\n" r"\end{table}" "\n")
    return "".join(s)


def main():
    amp, ten = amplitudes(), tension()
    json.dump(dict(K0=K0, amplitudes=amp, cost=ten, about=__doc__.split("\n\n")[0] + " Written by "
                   "notes/ladder_variants/make_ia_tables.py from analysis/cut_validation/ladder_camb/"
                   "results_step2.json and results_step3.json."),
              open(os.path.join(HERE, "ia_tables.json"), "w"), indent=1)
    open(os.path.join(HERE, "ia_tables.tex"), "w").write(tex(amp, ten))
    print("wrote ia_tables.tex and ia_tables.json")


if __name__ == "__main__":
    main()

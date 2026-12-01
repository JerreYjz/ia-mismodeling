"""Write data.json of plot_zp_quick.py: the figure of bias in 3x2pt with
gamma_t at 0.5 (w at 0.2), CMB prior, stitched truth (S1), Fisher only, for
NLA, TATT, NLAz, TATTz (every K0 run) and NLAzp, TATTzp (the quick test,
K0 = 0.2, 0.4, 0.6), from analysis/cut_validation/fisher_minimize.json,
keys 3x2+cmb|<model>|<K0>|S1|gt0.5|fisher.

    python make_data.py      (any python with the standard library)
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "..", "..", "fisher_minimize.json")))["runs"]
MODELS = ["NLA", "TATT", "NLAz", "TATTz", "NLAzp", "TATTzp"]
K0S = [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6]
lines = {}
for m in MODELS:
    keep = [(k, R[f"3x2+cmb|{m}|{k:g}|S1|gt0.5|fisher"]) for k in K0S
            if f"3x2+cmb|{m}|{k:g}|S1|gt0.5|fisher" in R]
    lines[m] = {"K0": [k for k, _ in keep], "fob": [r["fob"] for _, r in keep],
                "chi2_ref": [r["chi2_ref"] for _, r in keep],
                "sigma_S8": [r["sigma_flatprior"][1] for _, r in keep],
                "at_bound": [r["at_bound_ref"] for _, r in keep]}
out = dict(about=__doc__.split("\n\n")[0] + " Producer: analysis/cut_validation/plots/zp_quick/make_data.py.",
           threshold=0.3, models=MODELS, lines=lines)
json.dump(out, open(os.path.join(HERE, "data.json"), "w"), indent=1)
for m in MODELS:
    print(m, [(k, round(f, 3), round(c, 2), round(s, 5), b) for k, f, c, s, b in
              zip(*[lines[m][q] for q in ("K0", "fob", "chi2_ref", "sigma_S8", "at_bound")]) if k in (0.2, 0.4, 0.6)])

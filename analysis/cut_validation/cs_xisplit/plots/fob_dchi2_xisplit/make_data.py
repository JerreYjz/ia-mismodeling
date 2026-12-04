"""data.json of plots/fob_dchi2_xisplit from ../../results.json (fisher_minimize.py --xi, cs_xisplit/jobs.txt) and
../../../cs_s1d/results.json (xi_+ and xi_- together).

Per IA model (NLA, TATT) and xi_+- cut K0: the Fisher-only figure of bias in (Omega_m, S8) and Delta chi2 of cosmic
shear with a CMB prior on truth S1D, fitting xi_+ and xi_- together, xi_+ alone, or xi_- alone (each a separate fit
with its own nuisance and IA parameters)."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "..", "..", "results.json")))["runs"]
R.update(json.load(open(os.path.join(HERE, "..", "..", "..", "cs_s1d", "results.json")))["runs"])
MODELS = ["NLA", "TATT"]
K0 = [0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6]
VARIANTS = {"both": "", "plus": "|xip", "minus": "|xim"}

lines = {}
for m in MODELS:
    for v, suf in VARIANTS.items():
        q = lines[f"{m}|{v}"] = dict(fob=[], dchi2=[], npts=[], at_bound=[], keys=[])
        for k in K0:
            key = f"cs+cmb|{m}|{k:g}|S1D{suf}|fisher"
            r = R.get(key)
            q["fob"].append(r and r["fob"])
            q["dchi2"].append(r and r["chi2_ref"])
            q["npts"].append(r and r["npts"])
            q["at_bound"].append(r and r["at_bound_ref"])
            q["keys"].append(key)
json.dump(dict(about=__doc__, K0=K0, threshold=0.3, models=MODELS, variants=list(VARIANTS), lines=lines),
          open(os.path.join(HERE, "data.json"), "w"), indent=1)
print("wrote data.json")

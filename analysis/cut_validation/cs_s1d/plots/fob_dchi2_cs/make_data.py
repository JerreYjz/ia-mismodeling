"""data.json of plots/fob_dchi2_cs from ../../results.json (fisher_minimize.py, cs_s1d/jobs.txt).

Per IA model and xi_+- cut K0: the Fisher-only figure of bias in (Omega_m, S8) and Delta chi2, the chi2 of the
best-fitting IA model against the truth at the D3A cosmology (the data are noiseless, so chi2 = Delta chi2)."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "..", "..", "results.json")))["runs"]
MODELS = ["NLA", "TATT", "NLAz", "TATTz", "NLAzp", "TATTzp"]
K0 = [0.05, 0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6]

lines = {}
for m in MODELS:
    q = lines[m] = dict(fob=[], dchi2=[], npts=[], at_bound=[], keys=[])
    for k in K0:
        key = f"cs+cmb|{m}|{k:g}|S1D|fisher"
        v = R.get(key)
        q["fob"].append(v and v["fob"])
        q["dchi2"].append(v and v["chi2_ref"])
        q["npts"].append(v and v["npts"])
        q["at_bound"].append(v and v["at_bound_ref"])
        q["keys"].append(key)
about = __doc__
json.dump(dict(about=about, K0=K0, threshold=0.3, lines=lines), open(os.path.join(HERE, "data.json"), "w"), indent=1)
print("wrote data.json")

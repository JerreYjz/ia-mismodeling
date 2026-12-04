"""data.json of plots/fob_dchi2_stitch from ../../results.json (fisher_minimize.py, cs_stitch/jobs.txt).

Per IA model (NLA, TATT) and xi_+- cut K0: the Fisher-only figure of bias in (Omega_m, S8) and Delta chi2 of cosmic
shear with a CMB prior, on two truths that differ only in the stitch: S1 (NLA below k_t(z), the FLAMINGO spline
above) and prod (the FLAMINGO spline down to k = 0.05, no NLA patch). Neither has the P_GI correction of S1D."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "..", "..", "results.json")))["runs"]
MODELS = ["NLA", "TATT"]
K0 = [0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6]
TRUTHS = ["S1", "prod"]

lines = {}
for m in MODELS:
    for t in TRUTHS:
        q = lines[f"{m}|{t}"] = dict(fob=[], dchi2=[], npts=[], at_bound=[], mu=[], keys=[])
        for k in K0:
            key = f"cs+cmb|{m}|{k:g}|{t}|fisher"
            r = R.get(key)
            q["fob"].append(r and r["fob"])
            q["dchi2"].append(r and r["chi2_ref"])
            q["npts"].append(r and r["npts"])
            q["at_bound"].append(r and r["at_bound_ref"])
            q["mu"].append(r and [r["flatprior"]["shift_mean_linear"][i]/r["sigma_flatprior"][i] for i in (0, 1)])
            q["keys"].append(key)
json.dump(dict(about=__doc__, K0=K0, threshold=0.3, models=MODELS, variants=TRUTHS, lines=lines),
          open(os.path.join(HERE, "data.json"), "w"), indent=1)
print("wrote data.json")

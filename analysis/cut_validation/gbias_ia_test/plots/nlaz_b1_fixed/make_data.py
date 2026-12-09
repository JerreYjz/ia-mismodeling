"""data.json of the figure, from ../../nlaz_b1_fixed.json."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
r = json.load(open(os.path.join(HERE, "..", "..", "nlaz_b1_fixed.json")))["runs"]
out = dict(about=("FoB (linear shift, flat priors as Gaussians) of NLA, NLAz and NLAzp with FLAMINGO b1 "
                  "(design_flamb1.yaml, S1D, K0 0.2, +CMB), the 8 linear biases free in [0.4, 4] or held "
                  "at the truth; from nlaz_b1_fixed.py. mu = (Omega_m, S8) shift in posterior sigma, "
                  "sigma = posterior sigma of (Omega_m, S8)."), models=["NLA", "NLAz", "NLAzp"], probes={})
for v in r.values():
    p = out["probes"].setdefault(v["probe"], {})
    p[v["model"]] = {c: dict(fob=v[c]["fob"], mu=v[c]["mu"], sigma=v[c]["sigma"]) for c in ("free", "fixed")}
json.dump(out, open(os.path.join(HERE, "data.json"), "w"), indent=1)

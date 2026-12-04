"""data.json of plots/acc_cs_pm: the K0 0.6 curves of ../acc_cs/data.json (run its make_data.py first), total and
xi_+ and xi_- alone, for the Omega_m shift, the S8 shift and Delta chi2 accumulated from the largest angle down."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
K0 = "0.6"
src = json.load(open(os.path.join(HERE, "..", "acc_cs", "data.json")))
keys = [f"cum_{x}{p}" for x in "osc" for p in ("", "_plus", "_minus")]
models = {m: {k: q[K0][k] for k in keys} for m, q in src["models"].items()}
json.dump(dict(about=__doc__ + "\n" + src["about"], K0=float(K0), theta=src["theta"], models=models),
          open(os.path.join(HERE, "data.json"), "w"), indent=1)
print("wrote data.json")

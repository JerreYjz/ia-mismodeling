"""data.json of plots/acc_cs from ../../data/acc_<model>.npz (accumulate.py).

For each IA model and xi_+- cut K0 the per-point Omega_m and S8 shifts o_i, s_i (in their sigmas) and Delta chi2
term c_i are summed
over all source pairs and xi_+ and xi_- at each of the 15 angles, then accumulated from the largest angle to the
smallest: the value at theta is the sum over every kept point at angles >= theta. The last value equals the
fit's mu_Om, mu_S8 and Delta chi2. Also stored: the xi_+ and xi_- parts per angle and accumulated (cum_<x>_plus, cum_<x>_minus), and the sum of |s_i|."""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "..", "..", "data")
MODELS = ["NLA", "TATT", "NLAz", "TATTz", "NLAzp", "TATTzp"]
K0 = [0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6]
NTH = 15
# angle centers [arcmin]: 15 log bins from 2.5 to 250 (cosmolike_driver ntheta, tmin, tmax)
edges = np.logspace(np.log10(2.5), np.log10(250.0), NTH + 1)
theta = np.sqrt(edges[:-1]*edges[1:])

out = dict(about=__doc__, theta=theta.tolist(), K0=K0, models={})
for m in MODELS:
    a = np.load(os.path.join(D, f"acc_{m}.npz"))
    q = out["models"][m] = {}
    for K in K0:
        idx, s, o, c = a[f"idx|{K:g}"], a[f"s|{K:g}"], a[f"o|{K:g}"], a[f"c|{K:g}"]
        it, blk = idx % NTH, idx // 540
        per = {}
        for name, sel in (("all", np.ones(idx.size, bool)), ("plus", blk == 0), ("minus", blk == 1)):
            per[f"s_{name}"] = [float(s[sel & (it == i)].sum()) for i in range(NTH)]
            per[f"o_{name}"] = [float(o[sel & (it == i)].sum()) for i in range(NTH)]
            per[f"c_{name}"] = [float(c[sel & (it == i)].sum()) for i in range(NTH)]
        per["abs_s"] = [float(np.abs(s[it == i]).sum()) for i in range(NTH)]
        per["abs_o"] = [float(np.abs(o[it == i]).sum()) for i in range(NTH)]
        # accumulated from the largest angle down
        per["cum_s"] = np.cumsum(per["s_all"][::-1])[::-1].tolist()
        per["cum_o"] = np.cumsum(per["o_all"][::-1])[::-1].tolist()
        per["cum_c"] = np.cumsum(per["c_all"][::-1])[::-1].tolist()
        for x in ("o", "s", "c"):          # the same for xi_+ and xi_- alone (they add up to cum_<x>)
            for part in ("plus", "minus"):
                per[f"cum_{x}_{part}"] = np.cumsum(per[f"{x}_{part}"][::-1])[::-1].tolist()
        per["npts"] = int(idx.size)
        q[f"{K:g}"] = per
json.dump(out, open(os.path.join(HERE, "data.json"), "w"), indent=1)
print("wrote data.json")

"""data.json of plots/acc_stitch_pm from ../../data/acc_<model>_<truth>.npz (cs_s1d/accumulate.py on cs_stitch/results.json).

For NLA and TATT on truths S1 (stitched) and prod (no stitch), at the xi_+- cut K0 0.6: the per-point Omega_m and S8
shifts (in their sigmas) and Delta chi2 terms, summed over source pairs at each of the 15 angles and accumulated from
the largest angle down, in total and for xi_+ and xi_- alone (which add up to the total). The leftmost value is the
fit's mu_Om, mu_S8 and Delta chi2."""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "..", "..", "data")
K0 = 0.6
NTH = 15
edges = np.logspace(np.log10(2.5), np.log10(250.0), NTH + 1)       # 15 log bins from 2.5 to 250 arcmin
theta = np.sqrt(edges[:-1]*edges[1:])

out = dict(about=__doc__, K0=K0, theta=theta.tolist(), models={})
for m in ("NLA", "TATT"):
    for t in ("S1", "prod"):
        a = np.load(os.path.join(D, f"acc_{m}_{t}.npz"))
        idx = a[f"idx|{K0:g}"]
        it, blk = idx % NTH, idx // 540
        q = out["models"][f"{m}|{t}"] = {}
        for x in "osc":
            v = a[f"{x}|{K0:g}"]
            for suf, sel in (("", np.ones(idx.size, bool)), ("_plus", blk == 0), ("_minus", blk == 1)):
                per = np.bincount(it[sel], weights=v[sel], minlength=NTH)     # sum over pairs at each angle
                q[f"cum_{x}{suf}"] = np.cumsum(per[::-1])[::-1].tolist()   # angles >= theta
json.dump(out, open(os.path.join(HERE, "data.json"), "w"), indent=1)
print("wrote data.json")

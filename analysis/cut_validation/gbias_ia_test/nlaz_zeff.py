"""The redshift at which xi_+- and gamma_t measure the IA amplitude of each source bin
(3x2pt cuts of design_flamb1.yaml at K0 0.2: xi at K0, gamma_t at 0.2, behind only).

N_GI[s] of hm_templates_3x2_prod.npz is the NLA GI data vector of snapshot s at unit
amplitude, so the GI vector of an amplitude a(z) is T = sum_s a(z_s) N_GI[s]. A
constant amplitude A_i fitted to the rows R_i of source bin i weights the snapshots by
    w_s = N_GI[s]_R^T C_RR^-1 T_R / sum,
the share of snapshot s in the information on A_i. Its mean z is the redshift the probe
measures, and sum_s w_s a(z_s) the constant amplitude it would fit to a(z). a(z) is the
NLA power law of the joint 3x2pt fit (A1 3.38, eta1 0.86, nlaz_probe_split.json).
xi rows belong to the lower bin of the pair (its GI term dominates); II is left out.
Writes nlaz_zeff.json."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CV = os.path.dirname(HERE)
sys.path.insert(0, CV)
import fisher_minimize as FM

NXI, NGT, NDV = FM.NXI, 915, FM.NDV
t = np.load(os.path.join(CV, "hm_templates_3x2_prod.npz"))
zs, N = t["zs"], t["N_GI"]                       # (13,), (13, 2115)
c = FM.common_masks_3x2()
mask = np.concatenate([c["xi|0.2"], FM.gt_mask(c, 0.2) & c["behind"], np.zeros(NDV - NXI - NGT, bool)]).astype(bool)
cov = c["cov"]
pairs_gt = c["pairs"]
src = np.full(NDV, -1)
src[:NXI] = np.tile(np.repeat([i for i in range(8) for j in range(i, 8)], 15), 2)
src[NXI:NXI + NGT] = np.repeat(pairs_gt[:, 1], 15)
probe = np.where(np.arange(NDV) < NXI, "xi", np.where(np.arange(NDV) < NXI + NGT, "gt", "w"))
A1, ETA = 3.38, 0.86
a = A1*((1 + zs)/1.62)**ETA
T = a @ N
out = dict(about=__doc__, zs=zs.tolist(), a=a.tolist(), bins={})
for P in ("xi", "gt"):
    for i in range(8):
        R = mask & (probe == P) & (src == i)
        if not R.any():
            continue
        Ci = np.linalg.inv(cov[np.ix_(R, R)])
        w = N[:, R] @ Ci @ T[R]
        w = w/w.sum()
        out["bins"][f"{P}|{i + 1}"] = dict(w=w.tolist(), zeff=float(w @ zs), a_eff=float(w @ a), npts=int(R.sum()))
        print(f"{P} source {i + 1}: {R.sum():3d} pts  z_eff {w @ zs:.2f}  A_eff {w @ a:.2f}  "
              f"negative weight {-w[w < 0].sum():.2f}")
json.dump(out, open(os.path.join(HERE, "nlaz_zeff.json"), "w"), indent=1)

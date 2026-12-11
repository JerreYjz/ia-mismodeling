#!/usr/bin/env python3
"""Dark matter (d) versus total matter (t) in the galaxy and GI columns of the
step-2 data vector (FLAMINGO IA, linear bias delta_g = b1 delta_dm).

Three options. GG = P^HF (CAMB Halofit, total matter) and II = P^F_II in all:
  all-t:   GI = P_tI,  gI = b1 P_tI,  gm = b1 P_tt,  gg = b1^2 P_tt   (P_tt = P^HF)
  all-d:   GI = P_dI,  gI = b1 P_dI,  gm = b1 P_dd,  gg = b1^2 P_dd
  current: GI = P_tI,  gI = b1 P_dI,  gm = b1 P_dt,  gg = b1^2 P_dd   (the mixed row)
with P_dd = beta_gg P^HF, P_dt = beta_gm P^HF, P_dI = beta_gm P_tI, so each
ratio to all-t is 1, beta_gm or beta_gg, and b1 cancels. beta_gg is FLAMINGO
P_cdm/P_matter (SWIFT on-the-fly spectra) divided by its mean over
0.01 < k < 0.05 h/Mpc, beta_gm = sqrt(beta_gg); tables from ../make_beta_dm.py
(../data/beta_dm_tables.npz), all 13 redshifts. P_dI itself is measured only at
z = 1.5, 2, 3 (analysis/pgi_direct); its ratio to P_tI is beta_gm at every z.

Output: data.json with k [h/Mpc] (0.01 to 5), z, ratio_to_all_t[option][obs][z],
and frac_diff_d_vs_t[obs][z][k] = all-d/all-t - 1 at k = 0.1, 0.3, 1, 3.

    python make_data.py
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TAB = os.path.join(HERE, "..", "data", "beta_dm_tables.npz")
KRANGE = (0.01, 5.0)
KTAB = (0.1, 0.3, 1.0, 3.0)
OBS = ("GI", "gI", "gm", "gg")
# which beta each option carries per observable, relative to all-t (None = 1)
BETA = {"all-d": {"GI": "beta_gm", "gI": "beta_gm", "gm": "beta_gg", "gg": "beta_gg"},
        "current": {"GI": None, "gI": "beta_gm", "gm": "beta_gm", "gg": "beta_gg"}}


def main():
    t = np.load(TAB)
    k, zs = t["k"], t["z"]
    sel = (k >= KRANGE[0]) & (k <= KRANGE[1])

    def ratio(opt, obs, iz):
        b = BETA[opt][obs]
        return np.ones(k.size) if b is None else t[b][iz]

    out = {"about": __doc__, "k_hMpc": k[sel].tolist(), "z": zs.tolist(), "z_PdI_measured": [1.5, 2.0, 3.0],
           "k_markers_hMpc": [0.2, 0.3, 1.0], "ratio_to_all_t": {}, "frac_diff_d_vs_t": {}}
    for opt in BETA:
        out["ratio_to_all_t"][opt] = {o: {f"{z:g}": ratio(opt, o, i)[sel].tolist() for i, z in enumerate(zs)}
                                      for o in OBS}
    for o in OBS:
        out["frac_diff_d_vs_t"][o] = {f"{z:g}": {f"{q:g}": float(np.interp(np.log(q), np.log(k), ratio("all-d", o, i)) - 1)
                                                 for q in KTAB} for i, z in enumerate(zs)}
    with open(os.path.join(HERE, "data.json"), "w") as f:
        json.dump(out, f, indent=1)

    # checks
    lo = k < 0.05
    print("max |ratio - 1| at k < 0.05:", f"{max(abs(t[b][:, lo] - 1).max() for b in ('beta_gg', 'beta_gm')):.2e}")
    for i, z in enumerate(zs):
        b = t["beta_gm"][i][sel]
        d1 = np.diff(np.log(b)) / np.diff(np.log(k[sel]))
        at = [float(np.interp(np.log(q), np.log(k), t["beta_gm"][i])) for q in (0.3, 1.0, 3.0)]
        print(f"z {z:4.2f}: beta_gm(0.3, 1, 3) " + " ".join(f"{v:.4f}" for v in at)
              + f"  beta_gg(3) {at[2]**2:.4f}  max |dlnbeta/dlnk| {abs(d1).max():.3f}"
              + f"  max jump in slope {abs(np.diff(d1)).max():.3f}")


if __name__ == "__main__":
    main()

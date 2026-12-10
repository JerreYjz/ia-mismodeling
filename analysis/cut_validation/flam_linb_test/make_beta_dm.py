#!/usr/bin/env python3
"""Linear galaxy bias with respect to the dark matter, as beta tables for the
step-2 data vector (make_fid_dv.py).

Step 2 puts linear bias on the dark matter of FLAMINGO: delta_g = b1 delta_dm,
so P_gm = b1 P_dm,m and P_gI = b1 P_dm,I, with b1 FLAMINGO's large-scale bias
(fisher_minimize.B1_FLAM). The model (cosmolike, Halofit) is for total matter.
Taking dark and total matter as fully correlated, against total matter
    P_gm  = b1 sqrt(bary) P_tot,      P_gg = b1^2 bary P_tot,
    P_gI  = b1 sqrt(bary) P_tot,I     (gamma_t IA term),
with bary(k, z) = P_dm/P_tot, the ratio of FLAMINGO's SWIFT on-the-fly
spectra of the cold dark matter (in the total mean density) and of all matter.
bary is divided by its large-scale value (mode-weighted mean over
0.01 < k < 0.05 h/Mpc), so b1 keeps its meaning (the large-scale bias, the same
b1 as step 1) and only the scale dependence enters:
    beta_gg = bary/bary_LS,           beta_gm = sqrt(beta_gg).
beta = 1 below the first SWIFT point; flat beyond k = KMAX (the shot-noise
subtracted SWIFT spectra get noisy above it). Same 13 snapshots and output
grid as galaxy_bias/flamingo_beta.py.

Output: data/beta_dm_tables.npz (z, k [h/Mpc], beta_gg, beta_gm, bary_LS,
source), the format gbias_contamination.beta_on reads.

    python make_beta_dm.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "galaxy_bias"))
import flamingo_beta as FB  # noqa: E402   (SWIFT reader, snapshots, output grid)

KLS = (0.01, 0.05)       # large-scale range of the normalization [h/Mpc]
KMAX = 10.0              # beta held flat above [h/Mpc]


def main():
    zs = sorted(FB.SWIFT)
    bgg, bls = [], []
    for z in zs:
        kc, pc = FB.swift(z, "cdm")
        km, pm = FB.swift(z, "matter")
        k = km[(km >= kc.min()) & (km <= min(kc.max(), KMAX))]
        bary = np.exp(np.interp(np.log(k), np.log(kc), np.log(pc)))/np.exp(np.interp(np.log(k), np.log(km), np.log(pm)))
        sel = (k > KLS[0]) & (k < KLS[1])
        ls = float(np.sum(bary[sel]*k[sel]**2)/np.sum(k[sel]**2))      # mode weight ~ k^2 on linear bins
        b = bary/ls
        out = np.interp(np.log(np.clip(FB.KOUT, k[0], k[-1])), np.log(k), b)
        out[FB.KOUT < k[0]] = 1.0
        bgg.append(out)
        bls.append(ls)
        at = {q: float(np.interp(np.log(q), np.log(FB.KOUT), out)) for q in (0.1, 0.3, 1.0, 3.0)}
        print(f"z {z:4.2f}  bary_LS {ls:.4f}  beta_gg(k=0.1, 0.3, 1, 3) " + " ".join(f"{v:.4f}" for v in at.values()))
    bgg = np.array(bgg)
    np.savez(os.path.join(HERE, "data", "beta_dm_tables.npz"), z=np.array(zs), k=FB.KOUT, beta_gg=bgg,
             beta_gm=np.sqrt(bgg), bary_LS=np.array(bls),
             source=np.array(["SWIFT P_cdm/P_matter, normalized at 0.01 < k < 0.05"]*len(zs)), about=__doc__)


if __name__ == "__main__":
    main()

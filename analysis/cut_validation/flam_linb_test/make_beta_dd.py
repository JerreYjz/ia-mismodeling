#!/usr/bin/env python3
"""The dark-matter spectrum of the step-2 data vector, as a ratio to Halofit:
the table of P_dd = T P^HF for make_fid_dv_dd.py (gm = b1 P_dd, gg = b1^2 P_dd).

    T(k, z) = P_cdm^hydro / P_matter^DMO

the hydro run's dark matter (L1_m8) against the total matter of its
dark-matter-only twin (L1_m8_DMO, same box and output list), from SWIFT's
on-the-fly spectra (shot-noise subtracted). Halofit is fitted to
dark-matter-only simulations, so P^HF stands for P_matter^DMO and T P^HF is the
hydro run's own dark-matter spectrum, with the baryons' back-reaction on the
dark matter (+0.9% at k = 1, +2% at k = 3 h/Mpc, z = 0) and no gas loss.
Step 2's beta_gg P^HF (make_beta_dm.py) is instead the hydro P_dd divided by
the hydro total-matter suppression S = P_matter^hydro/P_matter^DMO, 7.5% too
high at k = 3, z = 0 (backreaction/, data.json).

Same rules as make_beta_dm.py: T divided by its mode-weighted mean over
0.01 < k < 0.05 h/Mpc (so b1 stays the large-scale bias; this also removes the
cdm rescaling and the neutrino offset), T = 1 below the first SWIFT point, held
flat above KMAX = 10 h/Mpc, same output grid and 13 snapshots. Single-bin
spikes (log T more than 0.02 off the mean of its two neighbours: a grid feature
at k = 4.4 to 4.7 h/Mpc in the DMO run at z = 1.5, 2, 3) are interpolated over.

Output: data/beta_dd_tables.npz (z, k [h/Mpc], T, T_LS, about), read by
make_fid_dv_dd.py through gbias_contamination.beta_on.

    python make_beta_dd.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "galaxy_bias"))
import flamingo_beta as FB  # noqa: E402   (snapshots, output grid, H)

DMO = os.path.join(HERE, "..", "..", "..", "flamingo", "data", "flamingo_pmm_dmo")
HYD = os.path.join(HERE, "..", "..", "..", "flamingo", "data", "flamingo_pmm")
KLS = (0.01, 0.05)
KMAX = 10.0
SPIKE = 0.02


def load(folder, kind, z):
    """SWIFT spectrum in h/Mpc, (Mpc/h)^3; rows with P <= 0 (noise) dropped."""
    d = np.loadtxt(os.path.join(folder, f"power_{kind}_{FB.SWIFT[z]}.txt"))
    assert abs(d[0, 0] - z) < 0.01, (folder, kind, z)
    d = d[d[:, 2] > 0]
    return d[:, 1]/FB.H, d[:, 2]*FB.H**3


def main():
    zs = sorted(FB.SWIFT)
    T, TLS = [], []
    for z in zs:
        kc, pc = load(HYD, "cdm", z)
        km, pm = load(DMO, "matter", z)
        k = kc[(kc <= KMAX) & np.isin(kc, km)]                 # shared k bins (same box)
        t = pc[np.isin(kc, k)]/pm[np.isin(km, k)]
        sel = (k > KLS[0]) & (k < KLS[1])
        ls = float(np.sum(t[sel]*k[sel]**2)/np.sum(k[sel]**2))
        lt = np.log(t/ls)
        bad = np.zeros(k.size, bool)
        bad[1:-1] = np.abs(lt[1:-1] - 0.5*(lt[:-2] + lt[2:])) > SPIKE
        bad &= k > 1.0                                          # low k: cosmic variance cancels, no grid spikes
        lt = np.interp(np.log(k), np.log(k[~bad]), lt[~bad])
        out = np.exp(np.interp(np.log(np.clip(FB.KOUT, k[0], k[-1])), np.log(k), lt))
        out[FB.KOUT < k[0]] = 1.0
        T.append(out)
        TLS.append(ls)
        at = [float(np.interp(np.log(q), np.log(FB.KOUT), out)) for q in (0.1, 0.3, 1.0, 3.0)]
        print(f"z {z:4.2f}  T_LS {ls:.4f}  spikes at k = {np.round(k[bad], 2)}  T(k=0.1, 0.3, 1, 3) "
              + " ".join(f"{v:.4f}" for v in at))
    T = np.array(T)
    # checks: T near 1 at large scales, within a few percent to k = 3, same as backreaction/data.json
    bt = np.load(os.path.join(HERE, "data", "beta_dm_tables.npz"))
    assert np.allclose(bt["k"], FB.KOUT) and np.allclose(bt["z"], zs)
    lo = (FB.KOUT > 0.01) & (FB.KOUT < 0.1)
    print(f"check: max |T - 1| at 0.01 < k < 0.1: {np.abs(T[:, lo] - 1).max():.4f}; "
          f"max |T - 1| at k < 3: {np.abs(T[:, FB.KOUT < 3] - 1).max():.4f}")
    np.savez(os.path.join(HERE, "data", "beta_dd_tables.npz"), z=np.array(zs), k=FB.KOUT, T=T,
             T_LS=np.array(TLS), about=__doc__)
    print("wrote data/beta_dd_tables.npz")


if __name__ == "__main__":
    main()

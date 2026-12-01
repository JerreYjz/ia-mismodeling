#!/usr/bin/env python3
"""F21 (Fortuna et al. 2021) halo-model pieces for spectra measured against the
GALAXY density (P_hE, as FLAMINGO), at the five core snapshots, on the k grid
of spectra/split_data.npz.

Uses analysis/roman_dchi2/v6/halo_ia.py unchanged (CAMB linear power, Tinker
mass function and bias, NFW with Bhattacharya concentrations, the F21 radial
satellite kernel gamma_hat(k|M; a_1h), HOD of the v6 tables with sigma = 0.25,
alpha = 1). Satellites radially aligned, centrals at the halo centre:

  1-halo GI, galaxy density x satellite shapes (per all galaxies):
     S_gI^cs(k) = int dlnM dn/dlnM  N_c N_s / n_g^2        |gamma_hat|   (central x satellite pairs)
     S_gI^ss(k) = int dlnM dn/dlnM  N_s^2 u(k|M) / n_g^2   |gamma_hat|   (satellite pairs, Poisson)
     P_hE^1h = -a_1h (S_gI^cs + S_gI^ss)
  1-halo II (as F21): S_II = int dlnM dn/dlnM (N_s/n_g)^2 gamma_hat^2,  P_EE^1h = a_1h^2 S_II
  2-halo matter power: P_mm^2h(k) = I1m(k)^2 P_lin(k), I1m = int dlnM dn/dlnM b (M/rho) u(k|M)
     (normalised to 1 at k -> 0, halo_ia.strict_grid), and the HOD galaxy bias b_g.
Satellite-only shape fields divide S_gI by f_s and S_II by f_s^2 (HOD f_s).

    ~/cocoa/Cocoa/.local/bin/python f21_galaxy_tables.py   (a few minutes)
Writes f21_galaxy_tables.npz next to this file.
"""
import os
import sys
import time

import numpy as np
from scipy.integrate import trapezoid

HERE = os.path.dirname(os.path.abspath(__file__))
TOP = os.path.dirname(HERE)
V6 = os.path.expanduser("~/cocoa/.claude/worktrees/online-env-code-dev-16edd0/ia_mismodeling/"
                        "analysis/roman_dchi2/v6")
sys.path.insert(0, V6)
import halo_ia as H  # noqa: E402

SIG_LGM, ALPHA = 0.25, 1.0


def main():
    t0 = time.time()
    D = np.load(os.path.join(TOP, "spectra", "split_data.npz"))
    sat = np.load(os.path.join(V6, "halo_tables.npz"))
    zs = [float(z) for z in D["zs"]]
    k = D["k"][0]
    a_grid = sat["a_grid"]
    lin = H.Linear(zs)
    out = {q: [] for q in ("SgI_cs", "SgI_ss", "SII", "I1m", "Plin", "Pmm2h", "bg", "fs", "fc")}
    for i, z in enumerate(zs):
        assert np.allclose(D["k"][i], k)
        t = int(np.argmin(np.abs(sat["zs"] - z)))
        hod = sat["hod"][t]
        hm = H.Halo(lin, z, k)
        hm.set_hod(hod[0], SIG_LGM, hod[1], alpha=ALPHA)
        SdI, SII, Q, I1m = hm.strict_grid(a_grid)
        G = np.abs(hm.gamma_hat_grid(a_grid))                    # [n_a, nM, nk]
        w = hm.dndlnM[None, :, None]
        ng2 = hm.ng**2
        cs = trapezoid(w*(hm.Nc*hm.Ns)[None, :, None]/ng2*G, hm.lnM, axis=1)
        ss = trapezoid(w*(hm.Ns**2)[None, :, None]*hm.u[None, :, :]/ng2*G, hm.lnM, axis=1)
        plin = lin.Ptot(z, k)
        out["SgI_cs"].append(cs)
        out["SgI_ss"].append(ss)
        out["SII"].append(SII)
        out["I1m"].append(I1m)
        out["Plin"].append(plin)
        out["Pmm2h"].append(I1m**2*plin)
        out["bg"].append(hm.bg)
        out["fs"].append(hm.f_sat)
        out["fc"].append(hm.f_rc)
        # check against the stored v6 tables (same HOD): f_sat, and S_dI at a1h = 0.05
        ia = int(np.argmin(np.abs(a_grid - 0.05)))
        idx = np.searchsorted(sat["k_all"], k)
        rel = np.nanmax(np.abs(SdI[ia]/sat["SdI"][t][ia][idx] - 1))
        print(f"z {z:.1f}: f_sat {hm.f_sat:.3f} (table {hod[6]:.3f}), b_g {hm.bg:.3f}, I1m(0.1, 1, 3) "
              f"{np.interp([0.1, 1.0, 3.0], k, I1m).round(3)}, S_dI vs v6 table max rel diff {rel:.1e}  "
              f"[{time.time() - t0:.0f} s]", flush=True)
    np.savez(os.path.join(HERE, "f21_galaxy_tables.npz"), zs=np.array(zs), k=k, a_grid=a_grid,
             **{q: np.array(v) for q, v in out.items()})


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""data.json of the truth figures of notes/ladder_camb, from analysis/cut_validation/ladder_camb
(build_truth.py: data/truth_tables.npz, data/truth_ia.npz) and the earlier data-stitched truth
(tatt_minimum/data/fid_dv_data_stitch.npz, data_stitch_meas.npz):

truth_z/data.json    every truth component against z at k = 0.1, 0.3, 1, 3 h/Mpc: the 13 snapshot values
                     and the PCHIP curve on the dense nodes cosmolike reads (the kink check)
truth_gi/data.json   GI of the new truth (direct P_dI) over GI of the data stitch (P_hE/b times the
                     z = 1.5 to 3 correction, held below 1.5), against k, per snapshot
truth_dv/data.json   Delta chi2 inside the cosmic-shear cut, against K0, of: new truth - data stitch
                     (IA parts), the II B mode, the compact pairs (ell_max 1e6), their ell_max 1e5 - 1e6
                     ringing, and the z interpolation (PCHIP nodes - cosmolike's linear between snapshots)

    python make_truth_data.py [--test]
"""
import json
import os
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator

HERE = os.path.dirname(os.path.abspath(__file__))
AN = os.path.join(HERE, "..", "..", "..", "analysis")
LC = os.path.join(AN, "cut_validation", "ladder_camb")
TM = os.path.join(AN, "cut_validation", "tatt_minimum", "data")
RD = os.path.join(AN, "roman_dchi2")
SUF = "_test" if "--test" in sys.argv else ""
KSEL = [0.1, 0.3, 1.0, 3.0]
GEN = "Written by notes/ladder_camb/plots/make_truth_data.py from "


def save(name, out):
    os.makedirs(os.path.join(HERE, name), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, name, "data.json"), "w"), indent=1)
    print("wrote", name)


def main():
    t = np.load(os.path.join(LC, "data", f"truth_tables{SUF}.npz"))
    x = np.load(os.path.join(LC, "data", f"truth_ia{SUF}.npz"))
    ds = np.load(os.path.join(TM, "fid_dv_data_stitch.npz"))
    dm = np.load(os.path.join(TM, "data_stitch_meas.npz"))
    zs, KW, ZD = t["zs"], t["KW"], t["ZD"]
    comps = [("GI_r", r"$P_{\rm GI}/P_{\rm NL}$", 1.0), ("E_r", r"$\Delta_E/P_{\rm NL}$", 1.0),
             ("B_sm", r"$\Delta_B\,w_B$ [$(h^{-1}{\rm Mpc})^3$]", 1.0), ("SW_E", r"$P^{\rm SW}_{E}$ [$(h^{-1}{\rm Mpc})^3$]", 1.0)]
    panels = []
    for q, label, _ in comps:
        lines = {}
        for k in KSEL:
            j = int(np.argmin(np.abs(KW - k)))
            y = t[q][:, j]
            lines[f"{k:g}"] = dict(snap=y.tolist(), dense=PchipInterpolator(zs, y)(ZD).tolist(), k=float(KW[j]))
        panels.append(dict(name=q, label=label, lines=lines))
    save("truth_z", dict(z=zs.tolist(), zd=ZD.tolist(), panels=panels, about=(
        "Truth components against z at four k: GI_r = P_GI/P_NL (direct P_dI, data stitch at k_s = 0.1), "
        "E_r = smooth E remainder over P_NL, B_sm = smooth B remainder times the taper w_B, SW_E = same-host "
        "pairs at r >= 2 Mpc/h (catalog sum). Points: the 13 snapshots; lines: PCHIP in z on the dense nodes "
        "(dz = 0.025) that cosmolike interpolates linearly. " + GEN + f"ladder_camb/data/truth_tables{SUF}.npz.")))
    kd = t["kd"]
    old = ds["R_DS"][:, 0]*dm["C_k"]
    ratio = t["g_r_gi"]/old - 1
    save("truth_gi", dict(k=kd.tolist(), z=zs.tolist(), ratio=ratio.tolist(), about=(
        "GI of the new truth over GI of the data stitch, minus 1, against k, per snapshot. New: the stitched "
        "direct P_dI over P_NL (1.5/(2R) shear conversion, sqrt(bary_LS)). Old: R_DS(dE) x C(k), the pipeline "
        "P_hE/b stitch times the direct-matter correction measured at z = 1.5, 2, 3 (held below 1.5). "
        + GEN + f"truth_tables{SUF}.npz, tatt_minimum/data/fid_dv_data_stitch.npz and data_stitch_meas.npz.")))
    cov = np.load(os.path.join(RD, "cocoa", "analysis", "cov_example1_xi.npy"))
    m = np.load(os.path.join(RD, "cocoa", "run", "cosmolike_xi_ia.npz"))
    pieces = {"new - data stitch": x["cs"] - (ds["cs"] - ds["gg"]),
              "II B mode": x["dense_bb"][:1080],
              "compact pairs": x["cp_1e+06"],
              "compact, ell_max 1e5 - 1e6": x["cp_1e+05"] - x["cp_1e+06"],
              "PCHIP - linear in z": x["step2_3x2"][:1080] - x["snap_3x2"][:1080]}
    Ks, chi = [], {n: [] for n in pieces}
    for K, mk in zip(m["K_n1"], m["masks_n1"]):
        mk = mk.astype(bool)
        L = np.linalg.inv(np.linalg.cholesky(cov[np.ix_(mk, mk)]))
        Ks.append(float(K))
        for n, v in pieces.items():
            e = L @ v[mk]
            chi[n].append(float(e @ e))
    save("truth_dv", dict(K0=Ks, chi2=chi, about=(
        "Delta chi2 inside the cosmic-shear cut K0 (example1 covariance) of each change of the IA part of the "
        "data: the new truth minus the data stitch, the II B mode alone, the compact pairs (ell_max 1e6), the "
        "compact pairs' ell_max 1e5 - 1e6 difference, and PCHIP-in-z nodes minus cosmolike's linear interpolation "
        "between the 13 snapshots. " + GEN + f"ladder_camb/data/truth_ia{SUF}.npz and fid_dv_data_stitch.npz.")))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""FLAMINGO-noise spread of the shift on the data-stitched truth, from its large-scale level.

The data stitch (data_stitch.py) holds the measured large-scale level R_LA of
each snapshot (dE and EE, inverse-variance means at 0.02 <= k <= 0.07 h/Mpc,
errors sigma_LA of about 3 and 7 percent) below k_s = 0.05. A 1-sigma change of
one level changes the data by
    delta d = sum_j R_GI[s,j] beta_gm (1 - w'_j) sigma_LA,dE C_j / P_GI^S1D_j      (dE)
    delta d = sum_j R_II[s,j]        (1 - w'_j) sigma_LA,EE / P_EE^S1D_j          (EE)
(R the v9 responses of S1D, per unit fractional change of the table), and the
shift by delta mu = A delta d[mask], A the linear map of basins.py at each
reference (exact for the Fisher-only shift, which is linear in the data). The
26 levels (13 snapshots x dE, EE) are taken as independent, so
    sigma(mu_i) = sqrt(sum over levels of (A delta d)_i^2),
and FoB's spread is estimated by drawing 2000 level realizations and recomputing
sqrt(mu C2^-1 mu) about the central shift, C2 the (Omega_m, S8) correlation of
the Fisher posterior at each reference (basins.py "corr"). The noise of the
spline above k_s is not included.

    python noise_ds.py      (cocoa environment not needed)
writes data/noise_ds.json.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RD = os.path.join(HERE, "..", "..", "roman_dchi2")
AN = os.path.join(HERE, "..", "..")


def main():
    ds = np.load(os.path.join(HERE, "data", "fid_dv_data_stitch.npz"))
    dm = np.load(os.path.join(HERE, "data", "data_stitch_meas.npz"))
    base = np.load(os.path.join(RD, "v9", "ia_base_S1D.npz"))
    B = np.load(os.path.join(HERE, "data", "basins_ds.npz"), allow_pickle=True)
    meta = json.loads(str(B["meta"]))
    res = json.load(open(os.path.join(HERE, "results_ds.json")))["runs"]
    fine, kd = ds["fine"], ds["k_s1"]
    lw = np.interp(np.log(fine), np.log(kd), 1 - ds["w"])            # 1 - w' on the tents
    Ck = np.array([np.interp(np.log(fine), np.log(kd), c) for c in dm["C_k"]])
    gi_s1d = ds["R_GI_S1D"]/ds["beta_gm"]                             # P_GI^S1D / P_NL (no beta)
    ee_s1d = ds["R_EE_S1D"]
    dd = []
    for s in range(len(ds["zs"])):
        fgi = np.zeros_like(gi_s1d)
        fgi[s] = lw*dm["R_LA_err"][s, 0]*Ck[s]/gi_s1d[s]                  # (sign irrelevant: a symmetric spread)
        dd.append(np.einsum("sj,sjn->n", ds["beta_gm"]*fgi, base["R_GI"]))
        fee = np.zeros_like(ee_s1d)
        fee[s] = lw*dm["R_LA_err"][s, 1]/ee_s1d[s]
        dd.append(np.einsum("sj,sjn->n", fee, base["R_II"]))
    dd = np.array(dd)                                                 # (26, 1080)
    rng = np.random.default_rng(1)
    out = {}
    for tag, m in meta.items():
        K0, name = tag.split("|")
        mdl = "NLA" if name == "NLA" else "TATT"
        row = res[m["stored"]["key"]]
        A, mask = B[f"{tag}|A"], B[f"{tag}|mask"]
        dmu = dd[:, mask] @ A.T                                       # (26, 2)
        sig = np.sqrt((dmu**2).sum(0))
        c = m["corr"]                                                 # (Omega_m, S8) correlation at this reference
        C2i = np.linalg.inv(np.array([[1, c], [c, 1]]))
        mu0 = np.array(m["mu"])
        draws = mu0 + rng.standard_normal((2000, dd.shape[0])) @ dmu
        fobs = np.sqrt(np.einsum("ni,ij,nj->n", draws, C2i, draws))
        out[tag] = dict(model=mdl, mu=mu0.tolist(), sigma_mu=sig.tolist(),
                        fob=float(np.sqrt(mu0 @ C2i @ mu0)), fob_stored=row["fob"],
                        fob_p16_p84=np.percentile(fobs, [16, 84]).tolist(), is_ref=m["stored"]["is_ref"])
        print(f"K0 {K0} {name:13s} mu ({mu0[0]:+.3f}, {mu0[1]:+.3f}) +- ({sig[0]:.3f}, {sig[1]:.3f}); FoB "
              f"{out[tag]['fob']:.3f} (stored {row['fob']:.3f}), 68% of draws "
              f"{out[tag]['fob_p16_p84'][0]:.3f} to {out[tag]['fob_p16_p84'][1]:.3f}; is_ref {m['stored']['is_ref']}")
    json.dump(out, open(os.path.join(HERE, "data", "noise_ds.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

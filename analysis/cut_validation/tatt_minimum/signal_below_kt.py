#!/usr/bin/env python3
"""How much of the cosmic-shear IA signal inside the cuts comes from k below the stitch scale?

The IA part of the data is a sum over snapshots s and ln k tents j,
    xi_IA = sum_{s,j} [R_GI[s,j] beta_gm[s,j] f_GI[s,j] + R_II[s,j] f_EE[s,j]],
R the v9 responses of S1D (the contribution of tent j, since a response is per
unit fractional change of the table), f = 1 for the NLA-stitched truth (S1D) and
f = P^DS/P^S1D for the data-stitched truth (data_stitch.py). Split at k_t(z) (where S1's weight w = 0.5)
and at k_s (the data stitch's scale, 0.1 h/Mpc), and whiten inside each cut with the example1
covariance: S/N^2 = v^T C^-1 v of the whole IA vector and of each part.
The parts below k_t can exceed the whole: the part above partly cancels it.

    python signal_below_kt.py
out: truths -> S1D | DS -> K0 -> part -> S/N^2.
writes data/signal_below_kt.json.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RD = os.path.join(HERE, "..", "..", "roman_dchi2")


def main():
    base = np.load(os.path.join(RD, "v9", "ia_base_S1D.npz"))
    ts = np.load(os.path.join(HERE, "data", "fid_dv_tatt_stitch.npz"))
    cov = np.load(os.path.join(RD, "cocoa", "analysis", "cov_example1_xi.npy"))
    m = np.load(os.path.join(RD, "cocoa", "run", "cosmolike_xi_ia.npz"))
    masks = {round(float(k), 4): mk.astype(bool) for k, mk in zip(m["K_n1"], m["masks_n1"])}
    fine = base["fine"]
    kt = np.array([np.exp(np.interp(0.5, w, np.log(ts["k_s1"]))) for w in ts["w"]])
    parts = {"all": np.ones((len(kt), fine.size), bool),
             "k < k_t": np.log(fine)[None, :] < np.log(kt)[:, None],
             "k < k_s": None}
    ds = np.load(os.path.join(HERE, "data", "fid_dv_data_stitch.npz"))
    ks = float(ds["ks"])
    parts["k < k_s"] = np.broadcast_to(fine < ks, (len(kt), fine.size))
    contribs = {"S1D": base["R_GI"]*ts["beta_gm"][:, :, None] + base["R_II"],
                "DS": (base["R_GI"]*(ds["beta_gm"]*ds["R_GI_DS"]/ds["R_GI_S1D"])[:, :, None]
                       + base["R_II"]*(ds["R_EE_DS"]/ds["R_EE_S1D"])[:, :, None])}
    out = dict(k_t=kt.tolist(), k_s=ks, truths={})
    for tname, contrib in contribs.items():
        out["truths"][tname] = {}
        for K in (0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.8):
            mk = masks[K]
            L = np.linalg.inv(np.linalg.cholesky(cov[np.ix_(mk, mk)]))
            sn = {}
            for name, sel in parts.items():
                v = L @ np.einsum("sj,sjn->n", sel*1.0, contrib)[mk]
                sn[name] = float(v @ v)
            out["truths"][tname][f"{K:g}"] = sn
            print(f"{tname} K0 {K:g}: IA S/N^2 " + ", ".join(f"{n} {x:.0f}" for n, x in sn.items()))
    json.dump(out, open(os.path.join(HERE, "data", "signal_below_kt.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

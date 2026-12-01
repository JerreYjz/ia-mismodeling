#!/usr/bin/env python3
"""Write plots/pctdiff/data.json: the percent difference between FLAMINGO and
NLA or TATT refitted at every k_max, the same fits as plots/chi2dof.

For each core snapshot and k_max the model is rebuilt from the parameters
v3_flamingo.py stored (v3.npz, <model>_x), with the same prediction as there
(fit_tatt_flamingo.TATTModel, takahashi halofit, b(k) and P_NL of
v2/fits.npz). Its deviation from the noise-free FLAMINGO spectra (the
smoothing splines T of v2/fits.npz) is

    GI   P_hE^model / T_hE - 1
    II   (P_EE^model - N_s) / (T_EE - N_s) - 1      (N_s: the B-mode plateau)

and the figure shows max |dev| over GI and II and over 0.05 <= k <= k_max.
The stored chi2 is reproduced from the rebuilt model as a check (it uses the
measured spectra, the noise-free ones only enter the deviation).

    ~/cocoa/Cocoa/.local/bin/python make_pctdiff_data.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tatt_fit"))
import fit_tatt_flamingo as F  # noqa: E402

KMIN = 0.05
PROBES = ("hE", "EE", "BB")
NPAR = {"NLA": 1, "TATT": 3}


def main():
    f = np.load(os.path.join(HERE, "..", "v2", "fits.npz"))
    v = np.load(os.path.join(HERE, "v3.npz"))
    zs, kd = f["zs"], f["k"][0]
    y, err, T, b, Pnl, Ns = f["y"], f["err"], f["T"], f["b"], f["PNL"], f["Ns_true"]
    assert np.allclose(zs, v["zs"])
    kg, core = v["kgrid"], v["core"]
    model = F.TATTModel(halofit="takahashi")
    out = dict(about=__doc__.split("\n\n")[0] + " Producer: analysis/roman_dchi2/v3/make_pctdiff_data.py.",
               kmax=kg.tolist(), z=zs[core].tolist(), npar=NPAR, models={})
    worst = 0.0
    for m in NPAR:
        dev = {"GI": [], "II": [], "max": []}
        for s in np.where(core)[0]:
            K = model.kernels(zs[s], kd)
            rows = {"GI": [], "II": []}
            for j, kmax in enumerate(kg):
                a1, a2, bTA = v[f"{m}_x"][s, j]
                pr = model.predict(zs[s], kd, a1, a2, bTA, 1.0, K=K, PNL=Pnl[s], Ns=0.0, bk=b[s])
                P = np.array([pr["hE"], pr["EE"] + Ns[s], pr["BB"] + Ns[s]])
                msk = (kd >= KMIN) & (kd <= kmax*(1 + 1e-9))
                c2 = float(np.sum(((y[s] - P)/err[s])[:, msk]**2))
                worst = max(worst, abs(c2/v[f"{m}_chi2"][s, j] - 1))
                dGI = P[0]/T[s, 0] - 1
                dII = (P[1] - Ns[s])/(T[s, 1] - Ns[s]) - 1
                rows["GI"].append(float(np.max(np.abs(dGI[msk]))))
                rows["II"].append(float(np.max(np.abs(dII[msk]))))
            dev["GI"].append(rows["GI"])
            dev["II"].append(rows["II"])
            dev["max"].append(np.maximum(rows["GI"], rows["II"]).tolist())
        out["models"][m] = dev
    print(f"rebuilt chi2 vs stored: max relative difference {worst:.1e}")
    d = os.path.join(HERE, "plots", "pctdiff")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "data.json"), "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()

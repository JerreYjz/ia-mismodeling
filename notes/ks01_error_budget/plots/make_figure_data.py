#!/usr/bin/env python3
"""Data of the two figures and the numbers quoted in ks01_error_budget.tex (numbers.json).

Figures: data.json is copied from analysis/cut_validation/plots/<name>, written there by
ladder_camb/spline_band.py and ladder_camb/cancel_combine.py.
numbers.json:
    totals    ladder Fisher shifts (Omega_m, S8)/sigma of every fit (cancel/cancel_pieces.json)
    split     the II pieces of every fit, by k range [h/Mpc]: all, the compact pairs alone
              (r < 2 Mpc/h; Mmap @ the projected cp tables) and the rest (distinct pairs
              minus model). The models have no compact pairs, so cp is truth only.
    cp_chi2   chi2 of the whole compact-pair signal inside each fit's cut
    cp_ratio  P_E compact pairs / P_E of the rest of the truth, range over 0.2 <= z <= 2
    band      node tolerances and band rms (cancel/spline_band.json), errors of the models
    nocut     chi2 and shifts of the no-cut fits (cancel/nocut_<model>.npz)
Needs the local arrays ladder_camb/cancel/*.npz (not in git; cancel_tables.py, cancel_maps.py
and nocut_maps.py rebuild them).

    python make_figure_data.py
"""
import json
import os
import shutil

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CV = os.path.join(HERE, "..", "..", "..", "analysis", "cut_validation")
LC = os.path.join(CV, "ladder_camb")
RANGES = ["0|0.06", "0.06|0.3", "0.3|inf"]


def main():
    for name in ("ks01_spline_band", "ks01_cancel_signed"):
        shutil.copyfile(os.path.join(CV, "plots", name, "data.json"), os.path.join(HERE, name, "data.json"))
    runs = json.load(open(os.path.join(LC, "cancel", "cancel_pieces.json")))["runs"]
    T = np.load(os.path.join(LC, "cancel", "truth_pieces.npz"))
    out = dict(about=__doc__, totals={}, split={}, cp_chi2={})
    for key, r in runs.items():
        m = np.load(os.path.join(LC, "cancel", "map_" + key.replace("|", "_") + ".npz"))
        n, mask = len(m["E_direct"]), m["mask"]
        cp = {q: m["Mmap"] @ T[f"cp|{q}"][:n][mask] for q in RANGES}
        al = {q: np.array(r["pieces"][f"II|{q}"]["mu"]) for q in RANGES}
        for d in (cp, al):
            d["sum"] = sum(d[q] for q in RANGES)
        out["totals"][key] = r["mu_total"]
        out["split"][key] = {q: dict(all=al[q].tolist(), compact=cp[q].tolist(), rest=(al[q] - cp[q]).tolist())
                             for q in RANGES + ["sum"]}
        w = m["Lw"] @ sum(T[f"cp|{q}"][:n] for q in RANGES)[mask]
        out["cp_chi2"][key] = float(w @ w)
    t = np.load(os.path.join(LC, "data", "truth_tables.npz"))
    core = (t["zs"] >= 0.2 - 1e-9) & (t["zs"] <= 2 + 1e-9)
    ratio = (t["T_snap_cpe"]/t["T_snap_ee"])[core]
    out["cp_ratio"] = {f"{k:g}": [float(f([np.interp(np.log(k), np.log(t["KW"]), x) for x in ratio]))
                                  for f in (np.min, np.max)] for k in (0.1, 0.2, 0.5, 1.0, 2.0)}
    s = json.load(open(os.path.join(LC, "cancel", "spline_band.json")))
    fine = np.log(np.logspace(-2, 1, 61))
    out["band"] = dict(n3=s["budget"]["dens"]["3"], errors={
        m: {X: {f"{k:g}": [100*float(np.interp(np.log(k), fine, s["models"][m][X][q])) for q in ("mean", "lo", "hi")]
                for k in (0.2, 0.5, 1.0, 2.0)} for X in ("GI", "II")} for m in ("NLA", "TATT")})
    out["nocut"] = {}
    for m in ("NLA", "TATT"):
        f = np.load(os.path.join(LC, "cancel", f"nocut_{m}.npz"))
        out["nocut"][m] = dict(chi2=float(f["chi2_ref"]), mu=f["mu_direct"].tolist(),
                               ref={str(q): float(v) for q, v in zip(f["names"], f["ref"]) if "_A" in str(q) or "BTA" in str(q)})
    json.dump(out, open(os.path.join(HERE, "..", "numbers.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Dark-matter back-reaction in FLAMINGO L1_m8: hydro run versus its
dark-matter-only twin L1_m8_DMO (same box, same output list; the two runs use
their own initial-condition files, DES3_M060_L1000_N3600 and ..._DMO).

SWIFT on-the-fly spectra, shot-noise subtracted (hydro: flamingo/data/flamingo_pmm,
DMO: flamingo/data/flamingo_pmm_dmo, fetched by fetch_dmo.py). Every ratio is
divided by its mode-weighted mean over 0.01 < k < 0.05 h/Mpc (the rule of
../make_beta_dm.py), so constant factors (density normalization of the cdm
field, which carries the baryon mass in the DMO run) drop out:
  S    = P_matter^hydro / P_matter^DMO   total-matter suppression
  B    = P_cdm^hydro    / P_cdm^DMO      back-reaction on the dark matter
  T    = P_cdm^hydro    / P_matter^DMO   hydro dark matter against a DMO-like P^HF
  beta_gg = P_cdm^hydro / P_matter^hydro (= T/S), what all-d multiplies P^HF by.
If P^HF stands for the DMO spectrum, the true hydro P_dd is T P^HF; all-t uses
1 P^HF and all-d uses beta_gg P^HF, so all-d / truth = 1/S.

Single-bin spikes (log of a ratio more than 0.02 off the mean of its two
neighbours; a grid feature at k = 4.58 h/Mpc, much stronger in the DMO run)
are dropped and stored as null.

Output: data.json (k [h/Mpc] 0.01 to 5, z, S, B, T, beta_gg per z, raw
large-scale values of each ratio, and a table at k = 0.1, 0.3, 1, 3).

    python make_data.py
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "..", "..", "flamingo", "data")
H = 0.681
SWIFT = {0.0: "0122", 0.1: "0120", 0.2: "0118", 0.3: "0116", 0.4: "0114", 0.5: "0112", 0.6: "0110",
         0.75: "0107", 1.0: "0102", 1.5: "0092", 2.0: "0082", 3.0: "0062", 4.0: "0058"}
KLS = (0.01, 0.05)
KRANGE = (0.01, 5.0)
KTAB = (0.1, 0.3, 1.0, 3.0)
SPIKE = 0.02


def load(run, kind, z):
    d = np.loadtxt(os.path.join(DATA, "flamingo_pmm" if run == "hydro" else "flamingo_pmm_dmo",
                                f"power_{kind}_{SWIFT[z]}.txt"))
    assert abs(d[0, 0] - z) < 0.01, (run, kind, z, d[0, 0])
    return d[:, 1]/H, d[:, 2]*H**3


def main():
    out = {"about": __doc__, "z": list(SWIFT), "k_markers_hMpc": [0.2, 0.3, 1.0], "raw_LS": {}, "table": {}}
    for z in SWIFT:
        sp = {(r, c): load(r, c, z) for r in ("hydro", "dmo") for c in ("cdm", "matter")}
        k = sp["hydro", "matter"][0]
        for key2, (kr, pr) in sp.items():                  # DMO files extend to higher k: keep the hydro grid
            idx = np.searchsorted(kr, k)
            assert np.allclose(kr[np.clip(idx, 0, kr.size - 1)], k, rtol=1e-6), key2
            sp[key2] = (k, pr[idx])
        good = np.all([v[1] > 0 for v in sp.values()], axis=0) & (k >= KRANGE[0]) & (k <= KRANGE[1])
        sel = good & (k > KLS[0]) & (k < KLS[1])
        rat = {"S": ("matter", "matter"), "B": ("cdm", "cdm"), "T": ("cdm", "matter")}
        res, raw = {}, {}
        for name, (ch, cd) in rat.items():
            r = sp["hydro", ch][1]/sp["dmo", cd][1]
            raw[name] = float(np.sum(r[sel]*k[sel]**2)/np.sum(k[sel]**2))
            res[name] = r/raw[name]
        r = sp["hydro", "cdm"][1]/sp["hydro", "matter"][1]
        raw["beta_gg"] = float(np.sum(r[sel]*k[sel]**2)/np.sum(k[sel]**2))
        res["beta_gg"] = r/raw["beta_gg"]
        spike = np.zeros(k.size, bool)                       # single-bin spikes in a ratio: log ratio more
        for v in res.values():                               # than SPIKE off its two neighbours' mean
            lv = np.log(np.abs(v) + 1e-30)          # negative beyond KRANGE (shot-noise subtracted)
            spike[1:-1] |= np.abs(lv[1:-1] - 0.5*(lv[:-2] + lv[2:])) > SPIKE
        good &= ~spike
        print(f"z {z:4.2f}: dropped spike bins at k =", np.round(k[spike & (k >= KRANGE[0]) & (k <= KRANGE[1])], 3))
        key = f"{z:g}"
        if "k_hMpc" not in out:
            out["k_hMpc"] = k[(k >= KRANGE[0]) & (k <= KRANGE[1])].tolist()
            out.update({n: {} for n in res})
        kin = (k >= KRANGE[0]) & (k <= KRANGE[1])
        for n, v in res.items():                             # dropped bins stored as null
            out[n][key] = [float(x) if g else None for x, g in zip(v[kin], good[kin])]
        out["raw_LS"][key] = raw
        out["table"][key] = {n: {f"{q:g}": float(np.interp(np.log(q), np.log(k[good]), v[good])) for q in KTAB}
                             for n, v in res.items()}
    with open(os.path.join(HERE, "data.json"), "w") as f:
        json.dump(out, f, indent=1)

    # checks
    beta = np.load(os.path.join(HERE, "..", "data", "beta_dm_tables.npz"))
    kk = np.array(out["k_hMpc"])
    print("z     raw LS: S B T beta  | max|beta_here/beta_table - 1| | rms(S-1) 0.01<k<0.05 | S, B, T at k = 0.1 0.3 1 3")
    for i, z in enumerate(SWIFT):
        key = f"{z:g}"
        bt = np.interp(np.log(kk), np.log(beta["k"]), beta["beta_gg"][i])
        lo = (kk > 0.01) & (kk < 0.05)
        t = out["table"][key]
        print(f"{z:4.2f}  " + " ".join(f"{out['raw_LS'][key][n]:.4f}" for n in ("S", "B", "T", "beta_gg"))
              + f" | {np.nanmax(abs(np.array(out['beta_gg'][key], float)/bt - 1)):.1e}"
              + f" | {np.nanstd(np.array(out['S'][key], float)[lo] - 1):.1e} | "
              + "  ".join(n + " " + " ".join(f"{t[n][f'{q:g}']:.4f}" for q in KTAB) for n in ("S", "B", "T")))


if __name__ == "__main__":
    main()

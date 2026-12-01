#!/usr/bin/env python3
"""Fit-ready split spectra in the convention of analysis/roman_dchi2/v2/fits.npz.

Per core snapshot, on the v2 k grid (fold 1 below k = 1.2, fold 4 from 1.2 to
9 h/Mpc), in shear units (gamma = e/(2R), R = 1 - e_rms^2 of the FULL sample,
fit_tatt_flamingo.SNAPSHOTS, so the sum rule holds in shear units too):
    hE_x  = 1.5 P_hEx0 / (2R)                       (k_perp value, as load_snapshot)
    XY    = (P0 - 2.5 P2 + 27/8 P4) / (2R)^2 / W2   (EE, BB, cross; NGP window W2)
for x in c (centrals), s (satellites), and the shape cross c x s:
    hEc, EcEc, BcBc | hEs, EsEs, BsBs | EcEs, BcBs
Errors: the mode scatter of the PS files, propagated the same way.
Also: the full-sample probes rebuilt from the split (must equal fits.npz y),
b(k) and P_NL taken from fits.npz (identical k), the white plateaus
Ns_x = median of the BB-type spectrum at 5 <= k <= 9 (v2 rule: 5 to 10).

    ~/cocoa/Cocoa/.local/bin/python make_split_data.py    (seconds)
Writes split_data.npz next to this file.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.expanduser("~/cocoa/ia_mismodeling")
V2 = os.path.expanduser("~/cocoa/.claude/worktrees/online-env-code-dev-16edd0/ia_mismodeling/"
                        "analysis/roman_dchi2/v2/fits.npz")
sys.path.insert(0, os.path.join(REPO, "analysis", "tatt_fit"))
import fit_tatt_flamingo as F  # noqa: E402

SPL = os.path.join(HERE, "PS")
CORE = [int(s) for s in os.environ.get("SPLIT_CORE", "74,68,58,48,38").split(",")]
FOLDS = [(1, 0.0, 1.2), (4, 1.2, 9.0)]
KNS = (5.0, 9.0)
PROBES = {"c": ("hEc", "EcEc", "BcBc"), "s": ("hEs", "EsEs", "BsBs"), "x": (None, "EcEs", "BcBs")}


def rd(name, sn, nf):
    return np.loadtxt(os.path.join(SPL, f"{name}_sn{sn}_nfold{nf}.dat"))


def one_fold(sn, nf):
    z, erms = F.SNAPSHOTS[sn][:2]
    s1 = 1.0/(2.0*(1.0 - erms**2))
    out = {}
    k = rd("Phh", sn, nf)[:, 0]
    out["k"] = k
    W2 = F.ngp_w2_avg(k, F.BOX_HMPC/(nf*F.NGRID))
    for x in ("c", "s"):
        d = rd(f"PhE{x}0", sn, nf)
        out[f"hE{x}"] = (1.5*s1*d[:, 1], 1.5*s1*d[:, 2])
    pairs = {"EcEc": "EcEc", "BcBc": "BcBc", "EsEs": "EsEs", "BsBs": "BsBs", "EcEs": "EcEs", "BcBs": "BcBs"}
    for key, nm in pairs.items():
        M = [rd(f"P{nm}{ell}", sn, nf) for ell in (0, 2, 4)]
        c = (1.0, -2.5, 27.0/8.0)
        P = sum(ci*m[:, 1] for ci, m in zip(c, M))
        sig = np.sqrt(sum((ci*m[:, 2])**2 for ci, m in zip(c, M)))
        out[key] = (P*s1**2/W2, sig*s1**2/W2)
    return out


def main():
    fits = np.load(V2)
    sns = list(fits["sns"])
    res = dict(sns=np.array(CORE), zs=np.array([F.SNAPSHOTS[s][0] for s in CORE]))
    rows = {q: [] for q in ("k", "b", "PNL", "y_full", "err_full", "fc", "fs", "Ns_full")}
    keys = ("hEc", "EcEc", "BcBc", "hEs", "EsEs", "BsBs", "EcEs", "BcBs")
    for q in keys:
        rows[q] = []
        rows[q + "_err"] = []
    for q in ("Ns_c", "Ns_s", "Ns_x"):
        rows[q] = []
    print("sn    z   f_s    Ns_c      Ns_s      Ns_x      Ns_full(rebuilt)  Ns_full(v2)   max|rebuilt-v2|/sigma (hE, EE, BB)")
    for sn in CORE:
        i = sns.index(sn)
        info = json.load(open(os.path.join(SPL, f"info_sn{sn}_nfold1.json")))
        fc, fs = info["f_c"], info["f_s"]
        parts = {}
        ks = []
        for nf, lo, hi in FOLDS:
            d = one_fold(sn, nf)
            m = (d["k"] >= lo) & (d["k"] < hi)
            ks.append(d["k"][m])
            for q in keys:
                parts.setdefault(q, ([], []))
                parts[q][0].append(d[q][0][m])
                parts[q][1].append(d[q][1][m])
        k = np.concatenate(ks)
        nk = len(k)
        kv = fits["k"][i][:nk]
        assert np.allclose(k, kv, rtol=1e-4), f"sn {sn}: k grid differs from fits.npz"
        P = {q: np.concatenate(v[0]) for q, v in parts.items()}
        S = {q: np.concatenate(v[1]) for q, v in parts.items()}
        full = np.array([fc*P["hEc"] + fs*P["hEs"],
                         fc**2*P["EcEc"] + 2*fc*fs*P["EcEs"] + fs**2*P["EsEs"],
                         fc**2*P["BcBc"] + 2*fc*fs*P["BcBs"] + fs**2*P["BsBs"]])
        dev = np.max(np.abs(full - fits["y"][i][:, :nk])/fits["err"][i][:, :nk], axis=1)
        nsel = (k >= KNS[0]) & (k <= KNS[1])
        ns = {x: float(np.median(P[q][nsel])) for x, q in (("c", "BcBc"), ("s", "BsBs"), ("x", "BcBs"))}
        ns_full = fc**2*ns["c"] + 2*fc*fs*ns["x"] + fs**2*ns["s"]
        print(f"{sn:3d} {F.SNAPSHOTS[sn][0]:4.1f} {fs:.3f}  {ns['c']:+.5f}  {ns['s']:+.5f}  {ns['x']:+.5f}  "
              f"{ns_full:.5f}          {fits['Ns_true'][i]:.5f}      {dev[0]:.1e} {dev[1]:.1e} {dev[2]:.1e}")
        rows["k"].append(k)
        rows["b"].append(fits["b"][i][:nk])
        rows["PNL"].append(fits["PNL"][i][:nk])
        rows["y_full"].append(fits["y"][i][:, :nk])
        rows["err_full"].append(fits["err"][i][:, :nk])
        rows["fc"].append(fc)
        rows["fs"].append(fs)
        rows["Ns_full"].append(float(fits["Ns_true"][i]))
        for q in keys:
            rows[q].append(P[q])
            rows[q + "_err"].append(S[q])
        for x in ("c", "s", "x"):
            rows[f"Ns_{x}"].append(ns[x])
    nk = min(len(k) for k in rows["k"])
    for q, v in rows.items():
        if isinstance(v[0], np.ndarray):
            res[q] = np.array([a[..., :nk] for a in v])
        else:
            res[q] = np.array(v)
    np.savez(os.path.join(HERE, "split_data.npz"), **res)
    print("wrote split_data.npz, nk =", nk)


if __name__ == "__main__":
    main()

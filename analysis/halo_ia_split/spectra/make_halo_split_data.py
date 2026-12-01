#!/usr/bin/env python3
"""Measured 1-halo and 2-halo IA spectra of FLAMINGO L1_m8 from halo shuffling.

The halo-shuffled spectra (measure_split_spectra.py with SHUFFLE_SEED; every host
halo with its galaxies moved by a random offset) keep all pairs inside a halo
and randomise pairs between halos:
    P^1h = mean over the shuffles,   P^2h = P(measured) - P^1h
for every component (hEc, hEs, EcEc, BcBc, EsEs, BsBs, EcEs, BcBs; the shape-noise
floors are identical in both and cancel), for the full sample (sum rule,
f_c, f_s) and for P_hh (the shot noise cancels in P_hh^2h). Same conversion as
make_split_data.py (shear units, full-sample R, v2 k grid, fold 1 below 1.2 and
fold 4 above). Errors: sigma_1h = sqrt(mean sigma_shuf^2 / N_shuf) (mode scatter),
sigma_2h^2 = sigma_meas^2 + sigma_1h^2; the scatter between shuffles is stored as
a check (sd_1h).

    ~/cocoa/Cocoa/.local/bin/python make_halo_split_data.py    (seconds)
Writes halo_split_data.npz next to this file.
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_split_data as MS  # noqa: E402

KEYS = ("hEc", "EcEc", "BcBc", "hEs", "EsEs", "BsBs", "EcEs", "BcBs")
FOLDS = MS.FOLDS


def load(spl, sn):
    '''Converted components and P_hh on the combined grid from one PS folder.'''
    MS.SPL = spl
    P, S, ks, hh = {q: [] for q in KEYS}, {q: [] for q in KEYS}, [], []
    for nf, lo, hi in FOLDS:
        d = MS.one_fold(sn, nf)
        m = (d["k"] >= lo) & (d["k"] < hi)
        ks.append(d["k"][m])
        hh.append(np.loadtxt(os.path.join(spl, f"Phh_sn{sn}_nfold{nf}.dat"))[:, 1][m])
        for q in KEYS:
            P[q].append(d[q][0][m])
            S[q].append(d[q][1][m])
    return (np.concatenate(ks), {q: np.concatenate(v) for q, v in P.items()},
            {q: np.concatenate(v) for q, v in S.items()}, np.concatenate(hh))


def full(P, fc, fs):
    return np.array([fc*P["hEc"] + fs*P["hEs"],
                     fc**2*P["EcEc"] + 2*fc*fs*P["EcEs"] + fs**2*P["EsEs"],
                     fc**2*P["BcBc"] + 2*fc*fs*P["BcBs"] + fs**2*P["BsBs"]])


def main():
    base = np.load(os.path.join(HERE, "split_data.npz"))
    shuf = sorted(glob.glob(os.path.join(HERE, "PS_shuf*")))
    res = dict(sns=base["sns"], zs=base["zs"], fc=base["fc"], fs=base["fs"], b=base["b"], PNL=base["PNL"],
               nshuf=len(shuf))
    rows = {}
    for i, sn in enumerate(base["sns"]):
        fc, fs = float(base["fc"][i]), float(base["fs"][i])
        k, Pm, Sm, hhm = load(os.path.join(HERE, "PS"), sn)
        nk = base["k"].shape[1]
        assert np.allclose(k[:nk], base["k"][i])
        sh = [load(d, sn) for d in shuf]
        for d in sh:
            assert np.allclose(d[0], k)
        ent = {"k": k[:nk]}
        for q in KEYS:
            arr = np.array([d[1][q] for d in sh])
            s1 = np.sqrt(np.mean(np.array([d[2][q] for d in sh])**2, axis=0)/len(sh))
            ent[q + "_1h"], ent[q + "_1h_err"], ent[q + "_1h_sd"] = arr.mean(0), s1, arr.std(0, ddof=1)/np.sqrt(len(sh))
            ent[q + "_2h"] = Pm[q] - arr.mean(0)
            ent[q + "_2h_err"] = np.sqrt(Sm[q]**2 + s1**2)
            ent[q] = Pm[q]
            ent[q + "_err"] = Sm[q]
        p1 = {q: ent[q + "_1h"] for q in KEYS}
        e1 = {q: ent[q + "_1h_err"] for q in KEYS}
        em = {q: Sm[q] for q in KEYS}
        ent["full"] = full(Pm, fc, fs)
        ent["full_1h"] = full(p1, fc, fs)
        ent["full_2h"] = ent["full"] - ent["full_1h"]
        # errors of the full-sample combinations (components treated as independent: conservative)
        var = lambda E: np.array([fc**2*E["hEc"]**2 + fs**2*E["hEs"]**2,
                                  fc**4*E["EcEc"]**2 + 4*fc**2*fs**2*E["EcEs"]**2 + fs**4*E["EsEs"]**2,
                                  fc**4*E["BcBc"]**2 + 4*fc**2*fs**2*E["BcBs"]**2 + fs**4*E["BsBs"]**2])
        ent["full_err"] = base["err_full"][i]
        ent["full_1h_err"] = np.sqrt(var(e1))
        ent["full_2h_err"] = np.sqrt(ent["full_err"]**2 + var(e1))
        hh1 = np.mean([d[3] for d in sh], axis=0)
        ent["hh"], ent["hh_1h"], ent["hh_2h"] = hhm, hh1, hhm - hh1
        for q, v in ent.items():
            rows.setdefault(q, []).append(np.asarray(v)[..., :nk])
        print(f"sn {sn} z {float(base['zs'][i]):.1f}: {len(sh)} shuffles;  1h/total of full P_hE at k = 0.1, 0.5, 1, 3: "
              f"{np.round(np.interp([0.1, 0.5, 1.0, 3.0], k[:nk], (ent['full_1h'][0]/ent['full'][0])[:nk]), 3)};  "
              f"P_EE: {np.round(np.interp([0.1, 0.5, 1.0, 3.0], k[:nk], (ent['full_1h'][1]/ent['full'][1])[:nk]), 3)}")
        print(f"     hEc_1h/hEs_1h at k = 1, 3: {np.round(np.interp([1.0, 3.0], k[:nk], (fc*ent['hEc_1h']/(fs*ent['hEs_1h']))[:nk]), 3)}"
              f";  shuffle-to-shuffle sd / sigma_1h of full hE (median): "
              f"{np.median(np.sqrt(fc**2*ent['hEc_1h_sd']**2 + fs**2*ent['hEs_1h_sd']**2)/ent['full_1h_err'][0]):.2f}")
    for q, v in rows.items():
        res[q] = np.array(v)
    np.savez(os.path.join(HERE, "halo_split_data.npz"), **res)
    print("wrote halo_split_data.npz")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Print the split fits (split_fits.json): cuts, parameters with errors and
bound flags at chosen k_max, the cross fits, the stitch chi2 against the full
sample, and the summed chi2 over the core snapshots per k_max.

    ~/cocoa/Cocoa/.local/bin/python summarize_split.py > summary_log.txt
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "split_fits.json")))
kg = np.array(d["kgrid"])
SHOW = (0.522928, 0.940565, 1.6919)
J = [int(np.argmin(np.abs(kg - k))) for k in SHOW]
NM = {"C": d["names"]["C"], "C_nw": d["names"]["C"], "S": d["names"]["S"], "S_nw": d["names"]["S"],
      "Sc": d["names"]["Sc"], "REF": d["names"]["REF"]}


def fmt(r, names):
    out = []
    for n, x, e, b in zip(names, r["x"], r["sig"], r["at_bound"]):
        out.append(f"{n} {x:.3g}" + ("[B]" if b else f"+-{e:.2g}" if e is not None and np.isfinite(e) else ""))
    return "  ".join(out)


for s in d["snaps"]:
    print(f"\n=== z = {s['z']:.1f} (sn {s['sn']}), f_s = {s['fs']:.3f} (HOD {s['fs_hod']:.3f}), "
          f"Ns c/s/x = {s['Ns']['c']:.4f}/{s['Ns']['s']:.4f}/{s['Ns']['x']:.4f}, Ns_full {s['Ns_full']:.4f}")
    print("   GOF cuts: " + "  ".join(f"{m} {s['cut_' + m]:.2f}" for m in NM))
    for j in J:
        print(f"  k_max = {kg[j]:.2f}")
        for m in ("C", "S", "Sc", "REF"):
            r = s["fits"][m][j]
            print(f"    {m:3s} chi2 {r['chi2']:7.1f}/{r['nu']:3d} p {r['p']:.3f}  {fmt(r, NM[m])}")
        w = s["wx"]["coh"][j]
        print(f"    cross: W_x {w['Wx1']:+.4f} chi2 {w['chi2_1']:.1f}/{w['nu_1']}  (q free: q {w['q']:.3f}, W_x {w['Wx']:+.4f}, chi2 {w['chi2']:.1f})")
        st = s["stitch"]
        print("    full sample chi2/N: " + "  ".join(f"{v} {st[v][j]['chi2']:.1f}" for v in st)
              + f"  REF {s['fits']['REF'][j]['chi2']:.1f}   N {st['ST0'][j]['n']}")
print("\nSummed over the five core snapshots (chi2 / N_data):")
print(" k_max  " + "  ".join(f"{v:>8s}" for v in ("ST0", "ST1", "STc0", "STc1", "STc2", "ST1_nw", "REF")))
for j, k in enumerate(kg):
    if j == 0:
        continue
    n = sum(s["stitch"]["ST0"][j]["n"] for s in d["snaps"])
    row = [sum(s["stitch"][v][j]["chi2"] for s in d["snaps"])/n for v in ("ST0", "ST1", "STc0", "STc1", "STc2", "ST1_nw")]
    row.append(sum(s["fits"]["REF"][j]["chi2"] for s in d["snaps"])/n)
    print(f" {k:5.2f}  " + "  ".join(f"{v:8.2f}" for v in row) + f"   N {n}")
print("\nSummed chi2/nu of the component fits:")
print(" k_max      C     S    Sc   REF")
for j, k in enumerate(kg):
    if j == 0:
        continue
    row = []
    for m in ("C", "S", "Sc", "REF"):
        c = sum(s["fits"][m][j]["chi2"] for s in d["snaps"])
        nu = sum(s["fits"][m][j]["nu"] for s in d["snaps"])
        row.append(c/nu)
    print(f" {k:5.2f} " + " ".join(f"{v:5.2f}" for v in row))

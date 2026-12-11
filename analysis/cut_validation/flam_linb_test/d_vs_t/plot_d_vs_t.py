#!/usr/bin/env python3
"""Ratio of each choice for the step-2 galaxy and GI terms to all-t, one panel
per observable (GI, gI, gm, gg). Reads data.json (written by make_data.py) only.

Color: redshift (Okabe-Ito). Line style: option (solid all-d, dashed current
mixed row). all-t is the horizontal line at 1. Grey verticals: k = 0.2, 0.3, 1.

    python plot_d_vs_t.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
ZPLOT = ("0", "0.5", "1", "1.5", "2", "3", "4")
OI = ("#000000", "#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00", "#CC79A7")
OPTS = {"all-d": dict(ls="-", lw=1.4), "current": dict(ls=(0, (4, 2)), lw=1.4)}
OBS = {"GI": r"GI ($\gamma\gamma$ IA)", "gI": r"gI ($\gamma_t$ IA)", "gm": r"gm ($\gamma_t$)", "gg": r"gg ($w$)"}


def main():
    with open(os.path.join(HERE, "data.json")) as f:
        d = json.load(f)
    k = np.array(d["k_hMpc"])
    r = d["ratio_to_all_t"]

    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 7, "xtick.direction": "in",
                         "ytick.direction": "in", "xtick.top": True, "ytick.right": True})
    fig, ax = plt.subplots(1, 4, figsize=(11, 3.3), sharex=True, sharey=True)
    for a, o in zip(ax, OBS):
        a.axhline(1, color="0.4", lw=0.8)
        for q in d["k_markers_hMpc"]:
            a.axvline(q, color="0.85", lw=0.8, zorder=0)
        for opt, sty in OPTS.items():
            for c, z in zip(OI, ZPLOT):
                a.plot(k, r[opt][o][z], color=c, **sty)
        same = np.allclose(r["all-d"][o]["0"], r["current"][o]["0"])
        note = {"GI": "current = all-t", "gI": "current = all-d", "gg": "current = all-d"}.get(o, "")
        if note:
            a.text(0.04, 0.62, note, transform=a.transAxes, fontsize=7, color="0.3")
        assert (o in ("gI", "gg")) == same
        a.set_xscale("log")
        a.set_xlim(0.01, 5)
        a.set_title(OBS[o], fontsize=9)
        a.set_xlabel(r"$k$ [$h$/Mpc]")
    ax[0].set_ylabel("ratio to all-t")
    zh = [Line2D([], [], color=c, lw=1.4, label=f"z = {z}") for c, z in zip(OI, ZPLOT)]
    oh = [Line2D([], [], color="0.3", label=lab, **sty)
          for lab, sty in (("all-d / all-t", OPTS["all-d"]), ("current / all-t", OPTS["current"]))]
    ax[0].legend(handles=zh, loc="upper left", frameon=False, ncol=2)
    ax[1].legend(handles=oh, loc="upper left", frameon=False)
    fig.tight_layout()
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(os.path.join(HERE, f"d_vs_t_ratios.{ext}"), **kw)

    print("frac diff all-d vs all-t [%] at k = 0.1, 0.3, 1, 3")
    for o in OBS:
        for z in d["z"]:
            v = d["frac_diff_d_vs_t"][o][f"{z:g}"]
            print(f"  {o} z {z:g}: " + " ".join(f"{100*x:+.2f}" for x in v.values()))


if __name__ == "__main__":
    main()

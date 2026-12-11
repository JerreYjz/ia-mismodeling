#!/usr/bin/env python3
"""FLAMINGO L1_m8 hydro against its DMO twin. Reads data.json (make_data.py) only.

Left: total-matter suppression S = P_m^hydro/P_m^DMO (solid) and dark-matter
back-reaction B = P_cdm^hydro/P_cdm^DMO (dashed).
Right: hydro dark matter against DMO matter, T = P_cdm^hydro/P_m^DMO (solid),
which is the true P_dd/P^HF if P^HF stands for the DMO spectrum, and beta_gg
(dotted), what all-d multiplies P^HF by; all-t is the line at 1.
Color: redshift (Okabe-Ito). Grey verticals: k = 0.2, 0.3, 1 h/Mpc.

    python plot_backreaction.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
ZPLOT = ("0", "0.5", "1", "2", "3")
OI = ("#000000", "#E69F00", "#56B4E9", "#009E73", "#D55E00")


def main():
    with open(os.path.join(HERE, "data.json")) as f:
        d = json.load(f)
    k = np.array(d["k_hMpc"])

    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 7, "xtick.direction": "in",
                         "ytick.direction": "in", "xtick.top": True, "ytick.right": True})
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.4), sharex=True)
    panels = ((ax[0], (("S", "-"), ("B", (0, (4, 2)))), "hydro / DMO",
               (r"$S = P_{\rm m}^{\rm hydro}/P_{\rm m}^{\rm DMO}$", r"$B = P_{\rm cdm}^{\rm hydro}/P_{\rm cdm}^{\rm DMO}$")),
              (ax[1], (("T", "-"), ("beta_gg", ":")), r"ratio to $P^{\rm HF}$ (= DMO)",
               (r"true hydro $P_{\rm dd}$: $P_{\rm cdm}^{\rm hydro}/P_{\rm m}^{\rm DMO}$",
                r"all-d: $\beta_{\rm gg}$ (all-t = 1)")))
    for a, series, ylab, labs in panels:
        a.axhline(1, color="0.4", lw=0.8)
        for q in d["k_markers_hMpc"]:
            a.axvline(q, color="0.85", lw=0.8, zorder=0)
        for (name, ls) in series:
            for c, z in zip(OI, ZPLOT):
                a.plot(k, np.array(d[name][z], float), color=c, ls=ls, lw=1.4)
        a.set_xscale("log")
        a.set_xlim(0.01, 5)
        a.set_xlabel(r"$k$ [$h$/Mpc]")
        a.set_ylabel(ylab)
        a.legend(handles=[Line2D([], [], color="0.3", ls=ls, lw=1.4, label=lab) for (_, ls), lab in zip(series, labs)],
                 loc="upper left" if a is ax[1] else "lower left", frameon=False)
    ax[0].add_artist(ax[0].get_legend())
    ax[0].legend(handles=[Line2D([], [], color=c, lw=1.4, label=f"z = {z}") for c, z in zip(OI, ZPLOT)],
                 loc="center left", frameon=False, ncol=2)
    fig.tight_layout()
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(os.path.join(HERE, f"backreaction.{ext}"), **kw)


if __name__ == "__main__":
    main()

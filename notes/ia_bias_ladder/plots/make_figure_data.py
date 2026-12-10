#!/usr/bin/env python3
"""Data of the figures of the IA-bias-ladder tables note.

posterior_step1/data.json: the (Omega_m, S_8) posterior of the step-1 chains
(NLA and TATT on the TATT data vector) for cosmic shear, 2x2pt and 3x2pt, as a
smoothed weighted 2D histogram on a grid with its 68% and 95% density levels,
plus the posterior means, the truth and cobaya's last R-1. The chains are read
from ~/cocoa/Cocoa/projects/roman_real/chains/tattfid/<run>.{1..4}.txt with
the first 30% of each chain dropped, as in
analysis/cut_validation/tatt_fid_test/chains/analyze_chains.py.

The chains are not converged (R-1 0.04 to 0.09 against 0.01): the figure is
provisional and will be redrawn after the rerun.

    python make_figure_data.py
"""
import json
import os

import numpy as np
from scipy.ndimage import gaussian_filter

HERE = os.path.dirname(os.path.abspath(__file__))
CHAINS = os.path.expanduser("~/cocoa/Cocoa/projects/roman_real/chains/tattfid")
PROBES = {"cs": "k0p2", "2x2": "gt0p25", "3x2": "k0p2"}
CUTS = {"cs": "xi cut K0 = 0.2", "2x2": "gamma_t cut K0 = 0.25", "3x2": "xi cut K0 = 0.2, gamma_t 0.2"}
TRUE = {"omegam": 0.306, "S8": 0.8157576289084688}
BURN = 0.3
NGRID, SMOOTH = 60, 2.2      # histogram bins per axis; Gaussian smoothing in bins


def load(run):
    """Weighted (Omega_m, S8) samples of the four chains after burn-in."""
    files = [os.path.join(CHAINS, f"{run}.{i}.txt") for i in range(1, 5)]
    hdr = open(files[0]).readline().split()[1:]
    col = {h: j for j, h in enumerate(hdr)}
    d = np.vstack([c[int(BURN*len(c)):] for c in (np.loadtxt(f) for f in files)])
    return d[:, col["weight"]], d[:, col["omegam"]], d[:, col["S8"]]


def last_rminus1(run):
    rows = [ln.split() for ln in open(os.path.join(CHAINS, f"{run}.progress"))
            if ln.strip() and not ln.startswith("#")]
    return float(rows[-1][3])


def density(w, x, y, xr, yr):
    """Smoothed normalized 2D histogram and the density levels enclosing 95% and 68%."""
    h, xe, ye = np.histogram2d(x, y, bins=NGRID, range=[xr, yr], weights=w)
    h = gaussian_filter(h, SMOOTH)
    h /= h.sum()
    s = np.sort(h.ravel())[::-1]
    c = np.cumsum(s)
    levels = [float(s[np.searchsorted(c, q)]) for q in (0.95, 0.68)]
    return h.T, 0.5*(xe[1:] + xe[:-1]), 0.5*(ye[1:] + ye[:-1]), levels


def main():
    out = {"about": __doc__.strip().split("\n\n")[0] + " Written by notes/ia_bias_ladder/plots/make_figure_data.py.",
           "provisional": "chains not converged (R-1 0.04 to 0.09 vs 0.01); may change after the rerun",
           "truth": TRUE, "probes": {}}
    for probe, cut in PROBES.items():
        runs = {m: load(f"{m}_{probe}_{cut}") for m in ("NLA", "TATT")}
        # one range per probe, covering both models to 4 sd
        allx = np.concatenate([r[1] for r in runs.values()])
        ally = np.concatenate([r[2] for r in runs.values()])
        sx, sy = allx.std(), ally.std()
        xr = [float(np.median(allx) - 4*sx), float(np.median(allx) + 4*sx)]
        yr = [float(np.median(ally) - 4*sy), float(np.median(ally) + 4*sy)]
        P = {"cut": CUTS[probe], "xrange": xr, "yrange": yr}
        for m, (w, x, y) in runs.items():
            h, xc, yc, lev = density(w, x, y, xr, yr)
            mx, my = np.average(x, weights=w), np.average(y, weights=w)
            sdx = np.sqrt(np.average((x - mx)**2, weights=w))
            sdy = np.sqrt(np.average((y - my)**2, weights=w))
            P[m] = {"x": xc.tolist(), "y": yc.tolist(), "density": h.round(8).tolist(), "levels": lev,
                    "mean": [float(mx), float(my)], "sd": [float(sdx), float(sdy)],
                    "mu": [float((mx - TRUE["omegam"])/sdx), float((my - TRUE["S8"])/sdy)],
                    "rminus1": last_rminus1(f"{m}_{probe}_{cut}"), "nsamples": int(len(w))}
            print(f"{probe:3s} {m:4s} mu_Om {P[m]['mu'][0]:+.3f} mu_S8 {P[m]['mu'][1]:+.3f} "
                  f"R-1 {P[m]['rminus1']:.3f}")
        out["probes"][probe] = P
    os.makedirs(os.path.join(HERE, "posterior_step1"), exist_ok=True)
    with open(os.path.join(HERE, "posterior_step1", "data.json"), "w") as f:
        json.dump(out, f)
    print("wrote posterior_step1/data.json")


if __name__ == "__main__":
    main()

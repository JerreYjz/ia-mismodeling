#!/usr/bin/env python3
"""The scale-cut table (NLA fitted to a TATT data vector) from step 1 of the CAMB ladder.

Reads ../cut_validation/ladder_camb/results_step1.json (Fisher fits) and writes two versions that
differ only in the 2D column and in what passes 0.3:
    (Yijie chose the raw distance for the paper, 2026-12-17)
    scale_cut_table_camb.tex        2D shift as an equivalent 1D significance (the old table's definition)
    scale_cut_table_camb_raw2d.tex  2D shift as the distance d = sqrt(delta^T C^-1 delta) (notes/ladder_camb)
Bold: the largest K0 below which every listed cut passes.

    python make_scale_cut_table.py
"""
import json
import os

import numpy as np
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = json.load(open(os.path.join(HERE, "..", "cut_validation", "ladder_camb", "results_step1.json")))["runs"]
ROWS = {"cs": [0.2, 0.25, 0.3, 0.35, 0.4, 0.5],
        "2x2": [0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6],
        "3x2": [0.2, 0.25, 0.3, 0.35, 0.4, 0.5]}
NAMES = {"cs": ["Cosmic shear"], "2x2": [r"2$\times$2pt", r"($\gamma_{\rm t}+w$)"],
         "3x2": [r"3$\times$2pt", r"(shear / $\gamma_{\rm t}$)"]}
DEF = {"eq1d": "expressed as an equivalent 1D significance",
       "raw": r"$d_{\rm 2D}=(\boldsymbol\delta^{\rm T}\mathsf{C}^{-1}\boldsymbol\delta)^{1/2}$ with $\boldsymbol\delta$ "
              r"the shift of the two parameters and $\mathsf{C}$ their marginalized covariance"}


def equivalent_1d(d):
    """1D significance with the same probability content as a 2D Gaussian distance d."""
    return float(norm.isf(np.exp(-d*d/2)/2))


def signed(x):
    """Two decimals with the sign, 0.00 without one."""
    return "0.00" if round(x, 2) == 0 else f"{x:+.2f}"


def fit(probe, K0):
    hit = [r for r in RUNS.values() if (r["probe"], r["model"], r["K0"]) == (probe, "NLA", K0)]
    assert len(hit) == 1 and not hit[0]["at_bound_ref"] and not hit[0]["no_info"], (probe, K0)
    return hit[0]


def block(probe, kind):
    vals = []
    for K in ROWS[probe]:
        r = fit(probe, K)
        f = r["flatprior"]
        d = f["fob_mean_linear"]
        vals.append((K, r["chi2_ref"], f["mu_mean_linear"], equivalent_1d(d) if kind == "eq1d" else d, f["sigma"][1]))
    ok = [v[3] < 0.3 for v in vals]
    best = (ok.index(False) if False in ok else len(ok)) - 1       # last cut before the first failure
    out = []
    for i, (K, chi2, (om, s8), s, sig) in enumerate(vals):
        k = f"{K:.2f}" + ("/0.20" if probe == "3x2" else "")
        k, t = (rf"$\mathbf{{{k}}}$", rf"$\mathbf{{{s:.2f}}}$") if i == best else (k, f"{s:.2f}")
        name = NAMES[probe][i] if i < len(NAMES[probe]) else ""
        out.append(rf"{name} & {k} & {chi2:.2f} & ${signed(s8)}$ & ${signed(om)}$ & {t} "
                   + (r"\checkmark" if ok[i] else r"$\times$") + rf" & {sig:.4f} \\")
    return "\n".join(out)


def table(kind):
    body = "\n\\hline\n".join(block(p, kind) for p in ROWS)
    return rf"""% Requires \usepackage{{booktabs,amsmath,amssymb}}. Written by make_scale_cut_table.py
\begin{{table*}}
\centering
\begin{{tabular}}{{lcccccc}}
\toprule
Probe & $K_0\,[h\,{{\rm Mpc}}^{{-1}}]$ & $\chi^2$
  & $\Delta S_8/\sigma$ & $\Delta\Omega_{{\rm m}}/\sigma$
  & 2D shift $[\sigma]$ & $\sigma(S_8)$ \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\caption{{Scale-cut validation for an NLA fit to a TATT data vector. For each probe we list the UV cut $K_0$, with
$k_{{\rm UV}}(z)=K_0/D(z)$ and $\alpha=0.05$; the $\chi^2$ of the best-fit NLA model at the true cosmology; the shifts of
$S_8$ and $\Omega_{{\rm m}}$ from the truth in units of their marginalized $1\sigma$ errors, from the Fisher
matrix; the shift in the $(S_8,\Omega_{{\rm m}})$ plane, {DEF[kind]}; and the $1\sigma$ error on $S_8$. A cut passes if the
2D shift is below $0.3\sigma$; the largest $K_0$ up to which every listed cut passes is in bold. $K_0$ applies to
$\xi_\pm$ in cosmic shear and to $\gamma_{{\rm t}}$ in 2$\times$2pt; in 3$\times$2pt it applies to $\xi_\pm$, with $\gamma_{{\rm t}}$ at
0.20. $w$ is cut at 0.20 (0.15 for the eighth lens bin) throughout. $n_{{\rm s}}$, $H_0$ and $\Omega_{{\rm b}}h^2$ have Gaussian
priors of \textit{{Planck}} 2018 width centred on the truth; photo-$z$ shifts and linear galaxy bias are free, and the shear
calibration is fixed. The matched TATT fit recovers the truth ($\chi^2\ll1$) in every case. In the joint fits the
shift is mainly in $S_8$, and in cosmic shear it is mainly in $\Omega_{{\rm m}}$.}}
\label{{tab:scale_cuts}}
\end{{table*}}
"""


for kind, name in (("eq1d", "scale_cut_table_camb.tex"), ("raw", "scale_cut_table_camb_raw2d.tex")):
    open(os.path.join(HERE, name), "w").write(table(kind))

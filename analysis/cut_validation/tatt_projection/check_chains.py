#!/usr/bin/env python3
"""Checks behind the note notes/tatt_projection: convergence, prior volume and additivity of the ten chains.

For every run, after a 30% burn-in, in units of the posterior sigma and for [Omega_m, S8] where a pair:
  shift, dist2d         mean minus best fit (as proj_shifts), and its 2D distance
  shift_s8w             the same with the samples weighted by sigma8^8. The data fix b_i sigma8, so each of the
                        8 flat galaxy biases gives a volume ~ 1/sigma8; the weight removes it.
                        No meaning for cosmic shear (A2_cs, B_cs), which has no galaxy bias: null there
  from_truth_2d         2D distance of the mean from the true cosmology
  Rm1_1d, err_max       largest one-parameter R-1 and largest error of a mean, over cosmology, IA and biases
  Rm1_split             R-1 of the worst direction of all sampled parameters, 16 half chains
  sig_lns8              fractional sigma of sigma8
  half                  mean of the second half minus the first
  ia                    [mean, sigma, best fit] of the IA parameters
  sd_A2_low, _high      sigma of A2 for eta2 < -3 and > 3; p_eta2_4: posterior fraction with eta2 > 4
additive: mean minus truth on the FLAMINGO data against (best fit minus truth) + (shift of A2, the TATT data).

    python check_chains.py       (about 30 s) -> checks.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PLOTS = os.path.join(HERE, "..", "..", "..", "notes", "tatt_projection", "plots")
sys.path.insert(0, PLOTS)
import make_figure_data as M  # noqa: E402


def wmean(x, w):
    return np.average(x, axis=0, weights=w)


def main():
    sh = json.load(open(os.path.join(PLOTS, "proj_shifts", "data.json")))["runs"]
    truth = np.array(json.load(open(os.path.join(PLOTS, "proj_contours", "data.json")))["truth"])
    out = {}
    for r in M.META:
        names, ch = M.load(r)
        ix = names.index
        A = np.vstack(ch)
        w = A[:, 0]
        cols = [ix(k) for k in ["omegam", "S8", "sigma8"] + M.IA + [f"roman_B1_{i}" for i in range(1, 9)] if k in names]
        mu, sd = wmean(A[:, cols], w), np.sqrt(np.diag(np.cov(A[:, cols].T, aweights=w)))
        m = np.array([wmean(c[:, cols], c[:, 0]) for c in ch])
        v = np.mean([np.diag(np.cov(c[:, cols].T, aweights=c[:, 0])) for c in ch], axis=0)
        # split R-1 of the worst direction
        k = [ix(p) for p in M.META[r]["names"]]
        H = [h for c in ch for h in np.array_split(c, 2)]
        hm = np.array([wmean(h[:, k], h[:, 0]) for h in H])
        Li = np.linalg.inv(np.linalg.cholesky(np.mean([np.cov(h[:, k].T, aweights=h[:, 0]) for h in H], axis=0)))
        half = np.mean([wmean(b[:, cols[:2]], b[:, 0]) - wmean(a[:, cols[:2]], a[:, 0]) for a, b in zip(H[::2], H[1::2])], axis=0)
        d8 = (wmean(A[:, cols[:2]], w*A[:, ix("sigma8")]**8) - mu[:2])/sd[:2]
        C, d = np.cov(A[:, cols[:2]].T, aweights=w), mu[:2] - truth
        a2, e2 = A[:, ix("roman_A2_1")], A[:, ix("roman_A2_2")]
        s = lambda q: float(np.sqrt(np.cov(a2[q], aweights=w[q])))
        ref = (dict(zip(M.META[r]["names"], M.META[r]["truth"])) if r[0] != "B" else
               next(iter(json.load(open(f"{M.V1}/min/{r}.json"))["runs"].values()))["best"])
        out[r] = dict(shift=sh[r]["shift"], dist2d=sh[r]["dist2d"], shift_s8w=None if r.endswith("cs") else (np.array(sh[r]["shift"]) + d8).tolist(),
                      from_truth_2d=float(np.sqrt(d @ np.linalg.solve(C, d))),
                      Rm1_1d=float((m.var(axis=0, ddof=1)/v).max()), Rm1_split=float(np.linalg.eigvalsh(Li @ np.cov(hm.T) @ Li.T).max()),
                      err_max=float((m.std(axis=0, ddof=1)/np.sqrt(len(ch))/sd).max()), half=(half/sd[:2]).tolist(),
                      ia={p: [float(mu[3 + i]), float(sd[3 + i]), float(ref[p])] for i, p in enumerate(M.IA)},
                      sig_lns8=float(sd[2]/mu[2]), sd_A2_low=s(e2 < -3), sd_A2_high=s(e2 > 3), p_eta2_4=float(w[e2 > 4].sum()/w.sum()))
    add = {p: dict(measured=sh["B_" + p]["from_truth"],
                   predicted=(np.array(sh["B_" + p]["best_from_truth"]) + sh["A2_" + p]["shift"]).tolist()) for p in ("3x2", "2x2", "cs")}
    json.dump(dict(about="check_chains.py from runs/v1; see its docstring", runs=out, additive=add),
              open(os.path.join(HERE, "checks.json"), "w"), indent=1)
    f = lambda x: np.round(x, 3).tolist()
    for r, o in out.items():
        print(r, {k: f(v) for k, v in o.items() if k != "ia" and v is not None})
        if o["shift_s8w"]:
            print("   removed fraction of the shift", f(1 - np.array(o["shift_s8w"])/o["shift"]))
        print("   ", {p[6:]: f(v) for p, v in o["ia"].items()})
    print({p: {k: f(v) for k, v in a.items()} for p, a in add.items()})


if __name__ == "__main__":
    main()

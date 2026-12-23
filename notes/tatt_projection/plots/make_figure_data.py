#!/usr/bin/env python3
"""Numbers of the projection-chain figures: reads runs/v1 (chains and minimizers), runs.json and the
step-1 chains (../tatt_fid_test), writes proj_shifts, proj_contours and proj_ia data.json.

shift    (posterior mean - best fit)/posterior sigma. Best fit: the input truth for A and C (noise-free
         data, priors centered on the truth), the emulator minimizer for B, results_min.json for NLA.
error    scatter of the 8 (NLA: 4) chain means over sqrt(number of chains), in sigma.
burn-in  the first 30% of each chain is dropped.

    python plots/make_figure_data.py            (about 10 s)
"""
import json
import os

import numpy as np
from getdist import MCSamples

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.abspath(os.path.join(HERE, "..", "..", "..", "analysis", "cut_validation", "tatt_projection"))
V1 = os.path.join(PROJ, "runs", "v1")
FID = os.path.join(PROJ, "..", "tatt_fid_test")
BURN, NCH, FULL = 0.3, 8, 40000
COSMO = ["As_1e9", "ns", "H0", "omegab", "omegam"]
TRUE = dict(As_1e9=2.099, ns=0.967, H0=68.1, omegab=0.0486, omegam=0.306)
IA = ["roman_A1_1", "roman_A1_2", "roman_A2_1", "roman_A2_2", "roman_BTA_1"]
META = json.load(open(os.path.join(PROJ, "runs.json")))["runs"]


def load(run):
    """Column names and the 8 burned-in chains, or None while the run has neither converged nor reached its cap."""
    f = os.path.join(V1, "chains", run, run)
    names = open(f + ".1.txt").readline().lstrip("#").split()
    ch = [np.loadtxt(f"{f}.{i}.txt") for i in range(1, NCH + 1)]
    if min(len(c) for c in ch) < FULL and "converged: true" not in open(f + ".checkpoint").read():
        return None
    return names, [c[int(BURN*len(c)):] for c in ch]


def quad(X):
    """Quadratic features of ln(cosmology/truth)."""
    x = np.log(X/np.array([TRUE[k] for k in COSMO]))
    return np.column_stack([np.ones(len(x)), x] + [x[:, i]*x[:, j] for i in range(5) for j in range(i, 5)])


def fit_sigma8(names, ch):
    """sigma8 is a fixed function of the cosmology: fitted on the samples, exact to 3e-6 rms."""
    A = np.vstack(ch)[::10]
    F, y = quad(A[:, [names.index(k) for k in COSMO]]), np.log(A[:, names.index("sigma8")])
    c = np.linalg.lstsq(F, y, rcond=None)[0]
    assert (F @ c - y).std() < 1e-5
    return lambda p: float(np.exp(quad(np.array([[p[k] for k in COSMO]])) @ c)[0])


def main():
    data = {r: load(r) for r in META}
    data = {r: d for r, d in data.items() if d}
    sigma8 = fit_sigma8(*data["A1_3x2"])
    s8 = lambda p: sigma8(p)*np.sqrt(p["omegam"]/0.3)
    truth = [TRUE["omegam"], s8(TRUE)]
    shifts, cont, ia = {}, {}, {}
    for r, (names, ch) in data.items():
        ref = (dict(zip(META[r]["names"], META[r]["truth"])) if r[0] != "B" else
               next(iter(json.load(open(f"{V1}/min/{r}.json"))["runs"].values()))["best"])
        best = [ref["omegam"], s8(ref)]
        A = np.vstack(ch)
        w = A[:, 0]
        X = A[:, [names.index("omegam"), names.index("S8")]]
        mean, cov = np.average(X, axis=0, weights=w), np.cov(X.T, aweights=w)
        sd = np.sqrt(np.diag(cov))
        cm = np.array([np.average(c[:, [names.index("omegam"), names.index("S8")]], axis=0, weights=c[:, 0]) for c in ch])
        d = mean - best
        shifts[r] = dict(shift=list(d/sd), err=list(cm.std(axis=0, ddof=1)/np.sqrt(NCH)/sd),
                         from_truth=list((mean - truth)/sd), best_from_truth=list((np.array(best) - truth)/sd),
                         dist2d=float(np.sqrt(d @ np.linalg.solve(cov, d))), sd=list(sd))
        rng = {p: META[r].get("prior", {}).get(p, [-2, 2] if p == "roman_BTA_1" else [-5, 5]) for p in IA}
        g = MCSamples(samples=[c[:, [names.index(p) for p in ["omegam", "S8"] + IA]] for c in ch],
                      weights=[c[:, 0] for c in ch], names=["omegam", "S8"] + IA, ranges=rng,
                      settings=dict(ignore_rows=0, smooth_scale_1D=0.25))
        if r[:2] in ("A2", "B_"):
            D = g.get2DDensity("omegam", "S8")
            i, j = [slice(None, None, max(1, len(v)//90)) for v in (D.x, D.y)]
            cont[r] = dict(omegam=D.x[i].tolist(), S8=D.y[j].tolist(), P=np.round(D.P[j][:, i], 4).tolist(),
                           levels=[float(v) for v in D.getContourLevels([0.68, 0.95])], mean=list(mean), best=best)
        if r.endswith("3x2") and r[0] != "B":
            ia[r] = dict(ranges=rng, truth={p: ref[p] for p in IA}, curves={})
            for p in IA:
                D = g.get1DDensity(p)
                x = np.linspace(D.x[0], D.x[-1], 200)
                ia[r]["curves"][p] = dict(x=x.tolist(), y=np.round(D.Prob(x)/D.P.max(), 4).tolist())
    # NLA control: the step-1 chains (Limber, TATT step-1 data, 4 chains of 10000), about the NLA minimizer
    cs, mn = (json.load(open(os.path.join(FID, f))) for f in ("chains/chain_summary.json", "results_min.json"))
    for tag, k in (("3x2", "3x2+cmb|NLA|0.2|TATTfid|gt0.2|w8:0.15|fb1|fixm"), ("2x2", "2x2+cmb|NLA|0.25|TATTfid|w8:0.15|fb1|fixm")):
        c = cs["NLA_3x2_k0p2" if tag == "3x2" else "NLA_2x2_gt0p25"]["params"]
        b = mn["runs"][k]["shift"]
        shifts["NLA_" + tag] = dict(shift=[(c[p]["mean"] - c[p]["truth"] - b[i])/c[p]["sd"] for i, p in enumerate(("omegam", "S8"))],
                                    err=[c[p]["mu_mc_err"] for p in ("omegam", "S8")])
    about = "notes/tatt_projection/plots/make_figure_data.py from analysis/cut_validation/tatt_projection/runs/v1; "
    for name, d in (("proj_shifts", dict(about=about + "shifts and errors in posterior sigma, [Omega_m, S8]", threshold=0.3, runs=shifts)),
                    ("proj_contours", dict(about=about + "2D posterior densities (getdist, 68 and 95 percent levels), means, best fits", truth=truth, runs=cont)),
                    ("proj_ia", dict(about=about + "1D IA posteriors, peak 1, with priors and input values", runs=ia))):
        json.dump(d, open(os.path.join(HERE, name, "data.json"), "w"), indent=None)
    for r, v in shifts.items():
        print(r, {k: np.round(x, 3).tolist() for k, x in v.items()})


if __name__ == "__main__":
    main()

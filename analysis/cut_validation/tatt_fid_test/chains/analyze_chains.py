#!/usr/bin/env python3
"""Summary of the MCMC runs of make_chains.py (NLA and TATT on the TATT data
vector), next to the Fisher predictions of results.json.

For each run in ~/cocoa/Cocoa/projects/roman_real/chains/tattfid/<name>.{1..4}.txt
(first BURN of each chain dropped):
  - posterior mean and standard deviation of every sampled parameter, Omega_m,
    sigma_8 and S_8;
  - the shift mu_p = (mean_p - truth_p)/sd_p for Omega_m and S_8, and its Monte
    Carlo error, the scatter of the four chain means over sqrt(4) (in sd units);
    FoB = max(|mu_Om|, |mu_S8|);
  - the 1D Gelman-Rubin R-1 of each parameter (variance of the chain means over
    the mean within-chain variance) and cobaya's last multi-parameter R-1;
  - the drift of mu with chain length (samples between BURN and f of each chain);
  - the posterior mass within 2% of the prior width of each flat bound;
  - the best sample (lowest chi2) and its chi2.
Writes chain_summary.json next to this script and prints a table.

    python analyze_chains.py
"""
import json
import os

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
CHAINS = os.path.expanduser("~/cocoa/Cocoa/projects/roman_real/chains/tattfid")
RUNS = ["NLA_cs_k0p2", "TATT_cs_k0p2", "NLA_2x2_gt0p25", "TATT_2x2_gt0p25", "NLA_3x2_k0p2", "TATT_3x2_k0p2"]
# Fisher keys of results.json for each configuration (probe, K0)
FISHER = {"cs_k0p2": "cs+cmb|{m}|0.2|TATTfid|w8:0.15|fb1|fixm|fisher",
          "2x2_gt0p25": "2x2+cmb|{m}|0.25|TATTfid|w8:0.15|fb1|fixm|fisher",
          "3x2_k0p2": "3x2+cmb|{m}|0.2|TATTfid|gt0.2|w8:0.15|fb1|fixm|fisher"}
TRUE = {"omegam": 0.306, "S8": 0.8157576289084688, "sigma8": 0.8077,
        "roman_A1_1": 2.0, "roman_A1_2": 0.8, "roman_A2_1": 1.0, "roman_A2_2": 0.8, "roman_BTA_1": 1.0}
BURN = 0.3                                    # fraction of each chain dropped
DRIFT = [0.5, 0.65, 0.8, 1.0]                 # chain fractions for the drift of mu


def wstats(x, w):
    """Weighted mean and variance."""
    m = np.average(x, weights=w)
    return m, np.average((x - m)**2, weights=w)


def last_rminus1(name):
    """cobaya's last multi-parameter R-1 (column 4 of <name>.progress) and its accepted-sample count."""
    p = os.path.join(CHAINS, f"{name}.progress")
    rows = [ln.split() for ln in open(p) if ln.strip() and not ln.startswith("#")]
    return (float(rows[-1][3]), int(float(rows[-1][0]))) if rows else (np.nan, 0)


def analyze(name, fisher):
    files = [os.path.join(CHAINS, f"{name}.{i}.txt") for i in range(1, 5)]
    if not all(os.path.exists(f) for f in files):
        return None
    hdr = open(files[0]).readline().split()[1:]
    col = {h: j for j, h in enumerate(hdr)}
    raw = [np.loadtxt(f) for f in files]
    ch = [d[int(BURN*len(d)):] for d in raw]
    info = yaml.safe_load(open(os.path.join(CHAINS, f"{name}.input.yaml")))
    sampled = [p for p, e in info["params"].items() if isinstance(e, dict) and "prior" in e]
    out = {"n_accepted_per_chain": [len(d) for d in raw], "burn_fraction": BURN,
           "sampler": {k: info["sampler"]["mcmc"][k] for k in ("Rminus1_stop", "max_samples")}}
    out["Rminus1_all"], out["n_accepted_total_progress"] = last_rminus1(name)
    W = np.concatenate([c[:, 0] for c in ch])
    params = {}
    for p in sampled + ["omegam", "sigma8", "S8"]:
        if p in params:
            continue
        j = col[p]
        x = np.concatenate([c[:, j] for c in ch])
        m, v = wstats(x, W)
        per = [wstats(c[:, j], c[:, 0]) for c in ch]
        e = {"mean": m, "sd": np.sqrt(v),
             "Rminus1_1d": float(np.var([a for a, _ in per], ddof=1)/np.mean([b for _, b in per])),
             "chain_means": [a for a, _ in per]}
        pr = info["params"][p].get("prior", {}) if isinstance(info["params"].get(p), dict) else {}
        if "min" in pr:                          # posterior mass near each flat bound
            width = pr["max"] - pr["min"]
            e["mass_near_min"] = float(W[x < pr["min"] + 0.02*width].sum()/W.sum())
            e["mass_near_max"] = float(W[x > pr["max"] - 0.02*width].sum()/W.sum())
        if p in TRUE:
            e["truth"] = TRUE[p]
            e["mu"] = (m - TRUE[p])/np.sqrt(v)
            e["mu_mc_err"] = float(np.std([a for a, _ in per], ddof=1)/np.sqrt(v)/2)
            e["mu_per_chain"] = [(a - TRUE[p])/np.sqrt(v) for a, _ in per]
        params[p] = e
    out["params"] = params
    out["mu"] = [params["omegam"]["mu"], params["S8"]["mu"]]
    out["mu_mc_err"] = [params["omegam"]["mu_mc_err"], params["S8"]["mu_mc_err"]]
    out["fob"] = max(abs(v) for v in out["mu"])
    # drift of mu with chain length
    drift = []
    for f in DRIFT:
        sub = [d[int(BURN*len(d)):int(f*len(d))] for d in raw]
        w = np.concatenate([s[:, 0] for s in sub])
        row = {"fraction": f}
        for p in ("omegam", "S8"):
            m, v = wstats(np.concatenate([s[:, col[p]] for s in sub]), w)
            row[p] = (m - TRUE[p])/np.sqrt(v)
        drift.append(row)
    out["drift"] = drift
    # best sample (lowest chi2) over all chains, burn-in included
    allr = np.concatenate(raw)
    k = np.argmin(allr[:, col["chi2"]])
    out["best_sample"] = {"chi2": float(allr[k, col["chi2"]]),
                          **{p: float(allr[k, col[p]]) for p in ("omegam", "S8")}}
    # Fisher prediction at the same cut (shift of the maximum; TATT: zero)
    # (results.json's "fob" is the 2D version; the 1D max|mu| is the one compared here)
    out["fisher"] = {"mu": fisher["mu"], "sigma": fisher["sigma"],
                     "fob": float(max(abs(v) for v in fisher["mu"])), "fob2d": fisher["fob"],
                     "chi2_ref": fisher["chi2_ref"]}
    return out


def main():
    R = json.load(open(os.path.join(HERE, "..", "results.json")))["runs"]
    summary = {"about": "analyze_chains.py: MCMC posteriors of NLA and TATT on the TATT data vector "
                        "(make_chains.py), with the Fisher predictions of results.json at the same cuts"}
    for name in RUNS:
        mdl, cfg = name.split("_", 1)
        res = analyze(name, R[FISHER[cfg].format(m=mdl)])
        if res is None:
            print(f"{name}: no chains")
            continue
        summary[name] = res
        p = res["params"]
        print(f"{name:16s} n/chain {min(res['n_accepted_per_chain']):6d}  R-1 all {res['Rminus1_all']:.3f}  "
              f"R-1 Om {p['omegam']['Rminus1_1d']:.4f} S8 {p['S8']['Rminus1_1d']:.4f}")
        print(f"    MCMC   mu Om {res['mu'][0]:+.3f}+-{res['mu_mc_err'][0]:.3f}  S8 {res['mu'][1]:+.3f}"
              f"+-{res['mu_mc_err'][1]:.3f}  FoB {res['fob']:.3f}  sd Om {p['omegam']['sd']:.4f} "
              f"S8 {p['S8']['sd']:.4f}")
        f = res["fisher"]
        print(f"    Fisher mu Om {f['mu'][0]:+.3f}        S8 {f['mu'][1]:+.3f}        FoB {f['fob']:.3f}  "
              f"sd Om {f['sigma'][0]:.4f} S8 {f['sigma'][1]:.4f}")
        print("    drift " + "  ".join(f"{d['fraction']:.2f}: {d['omegam']:+.3f} {d['S8']:+.3f}" for d in res["drift"]))
        worst = sorted(((q, e["Rminus1_1d"]) for q, e in p.items()), key=lambda t: -t[1])[:3]
        print("    worst 1D R-1 " + ", ".join(f"{q} {r:.3f}" for q, r in worst))
        bounds = [(q, e["mass_near_min"], e["mass_near_max"]) for q, e in p.items()
                  if "mass_near_min" in e and max(e["mass_near_min"], e["mass_near_max"]) > 0.01]
        print("    mass >1% near a flat bound: " + (", ".join(f"{q} ({a:.2f}, {b:.2f})" for q, a, b in bounds)
                                                     or "none"))
        ia = [q for q in p if q.startswith("roman_A") or q.startswith("roman_BTA")]
        print("    IA " + ", ".join(f"{q[6:]} {p[q]['mean']:.2f}+-{p[q]['sd']:.2f}" for q in ia))
    json.dump(summary, open(os.path.join(HERE, "chain_summary.json"), "w"), indent=1,
              default=lambda o: float(o) if isinstance(o, np.floating) else o)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""data.json of the figure of notes/nla_tatt_mcmc, from
analysis/cut_validation/tatt_fid_test/chains/chain_summary.json (analyze_chains.py).

shift_mcmc_fisher: mu_Om and mu_S8 of NLA and TATT in each configuration, from
the MCMC posterior mean (with its Monte Carlo error) and from the Fisher shift.

    python make_figure_data.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "..", "..")
SUMMARY = os.path.join(REPO, "analysis", "cut_validation", "tatt_fid_test", "chains", "chain_summary.json")
CONFIGS = [("cs", "cs_k0p2"), ("2x2", "2x2_gt0p25"), ("3x2", "3x2_k0p2")]


def main():
    S = json.load(open(SUMMARY))
    out = {"about": "mu = (posterior mean - truth)/posterior sd of Omega_m and S8 for NLA and TATT "
                    "(linear bias) on the TATT data vector, MCMC (mu_mc_err: chain-to-chain scatter of "
                    "the mean over sqrt(4)) and Fisher linear shift (mu_fisher), one cut per configuration. "
                    "Written by notes/nla_tatt_mcmc/plots/make_figure_data.py from " + os.path.relpath(SUMMARY, REPO),
           "configs": [p for p, _ in CONFIGS], "threshold": 0.3, "params": ["omegam", "S8"], "runs": {}}
    for mdl in ("NLA", "TATT"):
        r = {"mu": [], "mu_mc_err": [], "mu_fisher": []}
        for _, cfg in CONFIGS:
            s = S.get(f"{mdl}_{cfg}")
            r["mu"].append(s["mu"] if s else None)
            r["mu_mc_err"].append(s["mu_mc_err"] if s else None)
            r["mu_fisher"].append(s["fisher"]["mu"] if s else None)
        out["runs"][mdl] = r
    json.dump(out, open(os.path.join(HERE, "shift_mcmc_fisher", "data.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

"""data.json of plots/noise_stitch from ../../data/noise_<model>.json (noise_project.py) and ../../results.json.

Per IA model (NLA, TATT) and xi_+- cut K0, cosmic shear with a CMB prior, Fisher-only fits:
  mu_S1, mu_prod     the (Omega_m, S8) shifts in sigma on truths S1 and prod;
  sig_indep, sig_zcorr   the 1 sigma scatter of the prod shift from FLAMINGO's noise (spline realizations,
                     noise_draws.py), snapshots independent or fully correlated in z;
  chi2_stitch        chi2 of xi_ia(prod) - xi_ia(S1) inside the cut, against Roman's covariance;
  chi2_noise_*       median and 16th, 84th percentiles of the chi2 of one noise realization of prod (indep)."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "..", "..", "results.json")))["runs"]
K0 = [0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6]
out = dict(about=__doc__, K0=K0, models=["NLA", "TATT"], lines={})


def mu(r):
    return [r["flatprior"]["shift_mean_linear"][i]/r["sigma_flatprior"][i] for i in (0, 1)]


for m in out["models"]:
    n = json.load(open(os.path.join(HERE, "..", "..", "data", f"noise_{m}.json")))["cuts"]
    q = out["lines"][m] = {key: [] for key in ("mu_S1", "mu_prod", "sig_indep", "sig_zcorr", "chi2_stitch",
                                               "chi2_noise_med", "chi2_noise_p16", "chi2_noise_p84")}
    for k in K0:
        c = n[f"{k:g}"]
        q["mu_S1"].append(mu(R[f"cs+cmb|{m}|{k:g}|S1|fisher"]))
        q["mu_prod"].append(mu(R[f"cs+cmb|{m}|{k:g}|prod|fisher"]))
        q["sig_indep"].append(c["indep|all"]["sigma_mu"])
        q["sig_zcorr"].append(c["zcorr|all"]["sigma_mu"])
        q["chi2_stitch"].append(c["chi2_stitch"])
        q["chi2_noise_med"].append(c["indep|all"]["chi2_median"])
        q["chi2_noise_p16"].append(c["indep|all"]["chi2_p16_p84"][0])
        q["chi2_noise_p84"].append(c["indep|all"]["chi2_p16_p84"][1])
json.dump(out, open(os.path.join(HERE, "data.json"), "w"), indent=1)
print("wrote data.json")

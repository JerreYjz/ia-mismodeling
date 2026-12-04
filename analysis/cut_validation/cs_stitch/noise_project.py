"""The FLAMINGO noise of the prod truth in Roman's units: its Delta chi2 and its (Omega_m, S8) shift.

For one IA model and each xi_+- cut K0 (cosmic shear, CMB prior, Fisher-only fits of results.json on truth prod):
the noise realizations of data/noise_draws.npz (noise_draws.py) are pushed into xi_+- through the tent columns of
v9/ia_base_prod.npz,  dxi = sum_{X,s,j} R_X[s,j] delta[X,s,j],  and, inside the cut,

    chi2_noise = dxi^T C^-1 dxi                           (the noise against Roman's covariance)
    mu_noise   = W dxi / sigma                            (its Omega_m and S8 shift in sigma; linear, as the fit)

with W and sigma from cs_s1d/accumulate.decompose at the stored prod fit. FoB of prod plus noise uses
mu_prod + mu_noise. The stitch is compared with the same yardstick:

    dxi_stitch = xi_ia(prod) - xi_ia(S1),   mu_stitch = W dxi_stitch / sigma   (linear)

against the stored mu(prod) - mu(S1) of the two fits, and against the noise of the part S1 replaces ('low'):
m^2 = mu_stitch^T Cov(mu_noise,low)^-1 mu_stitch, the stitch's shift in units of that noise.

Writes data/noise_<model>.json. One model per process (cosmolike keeps one IA mode per process):
    bash ../gbias_ia_test/cocoa_python.sh $PWD/noise_project.py NLA
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "cs_s1d"))
import fisher_minimize as FM  # noqa: E402
from accumulate import decompose  # noqa: E402

K0 = [0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6]
V9 = os.path.join(HERE, "..", "..", "roman_dchi2", "v9")


def fob(mu, corr):
    """Figure of bias of shifts mu (..., 2) in sigma with the (Omega_m, S8) correlation."""
    ci = np.linalg.inv(corr)
    return np.sqrt(np.einsum("...i,ij,...j->...", mu, ci, mu))


def mu_of(row):
    return np.array([row["flatprior"]["shift_mean_linear"][i]/row["sigma_flatprior"][i] for i in (0, 1)])


def main():
    mdl = sys.argv[1]
    R = json.load(open(os.path.join(HERE, "results.json")))["runs"]
    base = np.load(os.path.join(V9, "ia_base_prod.npz"))
    resp = np.concatenate([base["R_GI"], base["R_II"]]).reshape(-1, FM.NXI)   # (2*13*61, 1080), X outermost
    dxi_stitch_all = base["xi_ia"] - np.load(os.path.join(V9, "ia_base_S1.npz"))["xi_ia"]
    nd = np.load(os.path.join(HERE, "data", "noise_draws.npz"))
    deltas = {key.split("|", 1)[1]: nd[key].reshape(nd[key].shape[0], -1).astype(float)
              for key in nd.files if key.startswith("delta|")}
    out = dict(about=__doc__, model=mdl, K0=K0, cuts={})
    for K in K0:
        row = R[f"cs+cmb|{mdl}|{K:g}|prod|fisher"]
        S = FM.Setup(mdl, K, "prod", probe="cs", cmb=True)
        d = decompose(S, row)
        mu_p = mu_of(row)
        assert abs(fob(mu_p, d["corr"]) - row["fob"]) < 1e-3*max(row["fob"], 1e-3), "FoB check"
        Wn = d["W"]/d["sig"][:, None]                                       # (2, nd) shift in sigma per residual
        Rm = resp[:, S.mask]
        q = out["cuts"][f"{K:g}"] = dict(npts=int(S.mask.sum()), mu_prod=mu_p.tolist(), fob_prod=row["fob"],
                                         corr=d["corr"].tolist())
        # the stitch on the same yardstick
        ds = dxi_stitch_all[S.mask]
        mu_s = Wn @ ds
        q["chi2_stitch"] = float(np.sum((S.Lw @ ds)**2))
        q["mu_stitch_lin"] = mu_s.tolist()
        q["mu_stitch_fit"] = (mu_p - mu_of(R[f"cs+cmb|{mdl}|{K:g}|S1|fisher"])).tolist()
        for case_part, dl in deltas.items():
            dx = dl @ Rm                                                    # (N, nd) noise of xi inside the cut
            mu_n = dx @ Wn.T                                                # (N, 2)
            chi2_n = np.sum((dx @ S.Lw.T)**2, axis=1)
            f_tot = fob(mu_p + mu_n, d["corr"])
            cov = np.cov(mu_n.T)
            q[case_part] = dict(
                sigma_mu=np.sqrt(np.diag(cov)).tolist(), corr_mu=float(cov[0, 1]/np.sqrt(cov[0, 0]*cov[1, 1])),
                chi2_median=float(np.median(chi2_n)), chi2_p16_p84=np.percentile(chi2_n, [16, 84]).tolist(),
                fob_noise_median=float(np.median(fob(mu_n, d["corr"]))),
                fob_noise_p68_p95=np.percentile(fob(mu_n, d["corr"]), [68, 95]).tolist(),
                fob_prod_p16_p50_p84=np.percentile(f_tot, [16, 50, 84]).tolist(),
                stitch_in_noise_sigma=float(np.sqrt(mu_s @ np.linalg.solve(cov, mu_s))))
        lo = q["indep|low"]
        print(f"{mdl} K0 {K}: mu_prod ({mu_p[0]:+.3f}, {mu_p[1]:+.3f}) FoB {row['fob']:.3f}; stitch mu lin "
              f"({mu_s[0]:+.3f}, {mu_s[1]:+.3f}) vs fits ({q['mu_stitch_fit'][0]:+.3f}, {q['mu_stitch_fit'][1]:+.3f}),"
              f" chi2 {q['chi2_stitch']:.2f}; noise(indep, all) sigma_mu ({q['indep|all']['sigma_mu'][0]:.3f}, "
              f"{q['indep|all']['sigma_mu'][1]:.3f}) chi2 med {q['indep|all']['chi2_median']:.2f}; "
              f"stitch / noise(low): indep {lo['stitch_in_noise_sigma']:.1f}, zcorr "
              f"{q['zcorr|low']['stitch_in_noise_sigma']:.1f}", flush=True)
    json.dump(out, open(os.path.join(HERE, "data", f"noise_{mdl}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Cobaya MCMC inputs for NLA and TATT (linear bias) on the TATT fiducial
data vector, one cut per probe: the last cut where NLA passes in the Fisher
scan (cosmic shear xi_+- K0 0.2; 2x2pt gamma_t 0.25; 3x2pt xi_+- 0.2 with
gamma_t 0.2; w at 0.2, lens bin 8 at 0.15).

For each configuration, from fisher_minimize.Setup with the flags of the
Fisher runs (--data --fix-m --flamb1 --cmb), so data, mask and covariance
are the Fisher fits' own:
  projects/roman_real/data/tattfid_<cfg>.modelvector, .mask, .dataset
  (the 2115-point layout; cosmic shear fills its first 1080 points)
and for each (model, configuration):
  covmat/<name>.covmat   proposal: the Fisher covariance at the truth (flat
                         priors as Gaussians of the same variance)
  yaml/<name>.yaml       NLA_on_flam_k0p2.yaml patched as the Fisher model
                         (m fixed at 0, b1 free in [0.4, 4], IA flat priors)
                         plus the Planck-width Gaussian priors on n_s, H0,
                         Omega_b h^2, sampler mcmc (R-1 < RMINUS1 or MAX_SAMPLES, start at
                         the truth with 0.3 Fisher sigma scatter)
Then checks every yaml: chi2 at the truth (TATT: 0) and, for NLA, chi2 at
its Fisher reference point against chi2_ref of results.json.

    OMP_NUM_THREADS=1 bash ../../gbias_ia_test/cocoa_python.sh make_chains.py
"""
import json
import os
import sys

import numpy as np
import yaml
from cobaya.model import get_model

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import fisher_minimize as FM  # noqa: E402

COCOA = os.path.expanduser("~/cocoa/Cocoa")
DDIR = os.path.join(COCOA, "projects", "roman_real", "data")
CHAINS = "./projects/roman_real/chains/tattfid"          # relative to ~/cocoa/Cocoa (cobaya-run there)
CONFIGS = {"cs_k0p2": ("cs", 0.2), "2x2_gt0p25": ("2x2", 0.25), "3x2_k0p2": ("3x2", 0.2)}
IA_TRUE = {"NLA": [2.0, 0.8], "TATT": [2.0, 0.8, 1.0, 0.8, 1.0]}
RMINUS1, MAX_SAMPLES = 0.01, 40000  # full rule; 2026-12-11 every run resumed from its checkpoint under it (first runs: NLA and TATT cs with 0.02, 10000; TATT 2x2, 3x2 stopped by hand at R-1 0.04, 0.09)
CMB_PRIOR = ("lambda ns, H0, omegab: -0.5*((ns - 0.967)/0.0042)**2 - 0.5*((H0 - 68.1)/0.54)**2"
             f" - 0.5*((omegab*(H0/100)**2 - {FM.OBH2_FID:.8f})/0.00015)**2")


def setup(mdl, probe, K0):
    return FM.Setup(mdl, K0, "TATTfid", probe, cmb=True, gt=0.2 if probe == "3x2" else K0, wc=0.2, w8=0.15)


def write_dataset(cfg, S, full3x2):
    """modelvector (2115 points), mask and dataset of one configuration."""
    d = full3x2.copy()
    d[:S.n] = S.d                                   # cosmic shear: its 1080 points first
    m = np.zeros(FM.NDV)
    m[:S.n] = S.mask
    np.savetxt(os.path.join(DDIR, f"tattfid_{cfg}.modelvector"), np.column_stack([np.arange(FM.NDV), d]),
               fmt=["%d", "%.10e"])
    np.savetxt(os.path.join(DDIR, f"tattfid_{cfg}.mask"), np.column_stack([np.arange(FM.NDV), m]),
               fmt=["%d", "%.1f"])
    cov = "example1_cov" if S.probe == "cs" else "cov3x2_gauss_d3a.txt"
    open(os.path.join(DDIR, f"tattfid_{cfg}.dataset"), "w").write(
        f"data_file = tattfid_{cfg}.modelvector\ncov_file = {cov}\nmask_file = tattfid_{cfg}.mask\n"
        "nz_lens_file = example1.nz\nnz_source_file = example1.nz\nlens_ntomo = 8\nsource_ntomo = 8\n"
        "n_theta = 15\ntheta_min_arcmin = 2.5\ntheta_max_arcmin = 250.\nall_sims_hdf5_file = baryons_logPkR.h5")


def fisher_cov(S, th):
    """F^-1 at th, the flat priors as Gaussians of the same variance (no CMB parameter double counted)."""
    J, _ = S.jac(th)
    w = np.where(np.isfinite(S.lo), (S.hi - S.lo)**2/12, np.inf)
    for q in ("ns", "H0", "omegab"):
        w[S.names.index(q)] = np.inf
    return np.linalg.inv(J.T @ J + np.diag(np.where(np.isfinite(w), 1/w, 0.0)))


def make_yaml(name, mdl, probe, cfg, th, C, names):
    info = FM.Setup.patched_info(mdl, "3x2" if probe == "2x2" else probe, False)
    L = info["likelihood"][FM.LIKS["3x2" if probe == "2x2" else probe]]
    L["data_file"] = f"tattfid_{cfg}.dataset"
    info["prior"] = {"cmb_planck_width": CMB_PRIOR}
    sig = np.sqrt(np.diag(C))
    for p, v, s in zip(names, th, sig):
        e = info["params"][p]
        assert "prior" in e, p
        e["ref"] = {"dist": "norm", "loc": float(v), "scale": float(0.3*s)}
        e["proposal"] = float(s)
    info["sampler"] = {"mcmc": {"covmat": os.path.join(HERE, "covmat", f"{name}.covmat"),
                                "learn_proposal": True, "learn_proposal_Rminus1_max": 30.,
                                "Rminus1_stop": RMINUS1, "Rminus1_cl_stop": 0.2, "Rminus1_cl_level": 0.95,
                                "max_samples": MAX_SAMPLES, "measure_speeds": False, "drag": False,
                                "burn_in": 0, "max_tries": 10000}}
    info["output"] = f"{CHAINS}/{name}"
    info["timing"] = True
    info["resume"] = True
    return info


def main():
    FM.MM, FM.PRIOR = [], {p: FM.PRIOR[p] for p in FM.DZ}
    FM.B1_TRUE = list(FM.B1_FLAM)
    FM.DATA = os.path.join(HERE, "..", "data", "fid_dv_tatt.npz")
    full3x2 = np.load(FM.DATA)["3x2"]
    fis = {(r["probe"], r["model"], r["K0"]): r for r in
           json.load(open(os.path.join(HERE, "..", "results.json")))["runs"].values()}
    for sub in ("covmat", "yaml"):
        os.makedirs(os.path.join(HERE, sub), exist_ok=True)
    for cfg, (probe, K0) in CONFIGS.items():
        for mdl in ("NLA", "TATT"):
            name = f"{mdl}_{cfg}"
            S = setup(mdl, probe, K0)
            if mdl == "NLA":
                write_dataset(cfg, S, full3x2)
            th = S.theta(FM.FID, {}, IA_TRUE[mdl])
            C = fisher_cov(S, th)
            np.savetxt(os.path.join(HERE, "covmat", f"{name}.covmat"), C, header=" ".join(S.names), fmt="%.6e")
            info = make_yaml(name, mdl, probe, cfg, th, C, S.names)
            yaml.safe_dump(info, open(os.path.join(HERE, "yaml", f"{name}.yaml"), "w"), sort_keys=False)
            # check: the cobaya model of the yaml against the Fisher setup
            cwd = os.getcwd()
            os.chdir(COCOA)
            M = get_model({k: v for k, v in info.items() if k not in ("sampler", "output", "resume")})
            os.chdir(cwd)
            pt = dict(zip(S.names, th))
            chi2_true = -2*M.loglikes(pt, as_dict=True)[0][L_name(probe)]
            msg = f"{name}: {len(S.names)} params, {S.mask.sum()} pts; chi2 at truth {chi2_true:.4f}"
            if mdl == "NLA":
                r = fis[(probe, mdl, K0)]
                ref = {p: r["ref"][p] for p in S.names}
                chi2_ref = -2*M.loglikes(ref, as_dict=True)[0][L_name(probe)]
                msg += f"; chi2 at the Fisher reference {chi2_ref:.4f} (Fisher {r['chi2_ref']:.4f})"
            sig = np.sqrt(np.diag(C))
            msg += f"; Fisher sigma(Om) {sig[S.names.index('omegam')]:.4f}"
            print(msg, flush=True)
            del M


def L_name(probe):
    return FM.LIKS["3x2" if probe == "2x2" else probe]


if __name__ == "__main__":
    main()

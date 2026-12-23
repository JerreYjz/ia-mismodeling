#!/usr/bin/env python3
"""Inputs of the TATT projection-effect chains (tests A, B, C) for UA HPC Puma.

Every chain fits TATT (A1, eta1, A2, eta2, b_TA; linear bias, b1 free per lens bin)
with the emulator pipeline (emulmps + cosmolike, use_emulator 2), gamma_t and w
without Limber (as fisher_minimize --nonlimber), m fixed at 0, Delta z ~ N(0, 0.002),
Planck-width priors on n_s, H0, Omega_b h^2, w at 0.2 (lens bin 8 at 0.15).
Cuts: 3x2pt xi_+- K0 0.2 with gamma_t 0.2; 2x2pt gamma_t 0.25 (the step-1 chains' cuts).

  A1  TATT data at the step-1 truth (A1 2, eta1 0.8, A2 1, eta2 0.8, b_TA 1), made
      by the emulator pipeline itself: the Fisher shift is exactly 0, any shift of the
      posterior mean is projection.                                  3x2pt, 2x2pt
  A2  the same at TATT's own best fit to the FLAMINGO truth: the reference IA of the
      non-Limber ladder's step-2 3x2pt TATT fit at K0 0.2 (eta2 at its +5 bound,
      b_TA -0.19); one IA point for both probes.                     3x2pt, 2x2pt
  B   the step-2 FLAMINGO data (ladder_camb_nonlimber/data/fid_dv_step2.npz, CAMB):
      projection on top of mismodeling; compared with the emulator minimizer of the
      same fit (min.tsv, run on Puma too).                           3x2pt, 2x2pt
  C1  A2 with eta1, eta2 flat in (-10, 10) instead of (-5, 5).       3x2pt
  C2  A1 with b_TA flat in (0, 2) instead of (-2, 2).                3x2pt
  A2_cs, B_cs  the xi_+- part of the A2 and B 3x2pt runs alone (added 2026-12-22): the same data vector,
      xi_+- cut and Gaussian covariance, no lens-bin b1. The ladder's own cosmic shear fits use
      example1_cov instead, which is not this matrix plus a positive part: at the ladder's reference point it gives
      sigma(Omega_m, S8) = (0.0114, 0.0095), the Gaussian one (0.0130, 0.0074).

Writes into this folder:
  data/proj_<data>.modelvector   the 2115-point data vectors (A1, A2, B)
  data/proj_<cut>.mask           the masks (3x2_k0p2, 2x2_gt0p25)
  data/proj_<run>.dataset        one per run (cov3x2_gauss_d3a.txt, as the ladder)
  covmat/<run>.covmat            proposal: Fisher covariance at the truth (A, C) or at
                                 the ladder's reference point (B)
  yaml/<run>.yaml                cobaya input; @COCOA@ @REPO@ @OUT@ are filled in by the
                                 Slurm job on the machine that runs it
  runs.json                      per run: truth, start, priors, check values (chi2 at
                                 the check point, evaluated here) for the preflight
  min.tsv                        the two emulator minimizers of B (fisher_minimize lines); B_cs: min_cs.py
and checks every yaml against fisher_minimize's own Setup (chi2 at the truth: 0 for
A and C; at the reference for B against the CAMB ladder's chi2_ref).

    OMP_NUM_THREADS=1 bash ../gbias_ia_test/cocoa_python.sh $PWD/make_runs.py [RUN ...]

With run names, only those are written: the data vectors come from data/proj_dv.npz and the other runs' files
and runs.json entries stay as they are.
"""
import copy
import json
import os
import sys
import time

import numpy as np
import yaml
from cobaya.model import get_model

HERE = os.path.dirname(os.path.abspath(__file__))
CV = os.path.dirname(HERE)
REPO = os.path.abspath(os.path.join(CV, "..", ".."))
sys.path.insert(0, CV)
import fisher_minimize as FM  # noqa: E402

COCOA = os.path.expanduser("~/cocoa/Cocoa")
NL = os.path.join(CV, "ladder_camb_nonlimber")
STEP1 = os.path.join(NL, "data", "fid_dv_step1.npz")
STEP2 = os.path.join(NL, "data", "fid_dv_step2.npz")
LADDER_CS = os.path.join(CV, "ladder_camb", "results_step2.json")   # cosmic shear has no non-Limber version
LADDER2 = os.path.join(NL, "results", "nonlimber_v1", "merged", "results_step2.json")
REF_KEY = {"3x2": "3x2+cmb|TATT|0.2|FLAMlinbEB|gt0.2|w8:0.15|fb1|xs|fixm|camb|nl|fisher",
           "2x2": "2x2+cmb|TATT|0.25|FLAMlinbEB|w8:0.15|fb1|xs|fixm|camb|nl|fisher",
           "cs": "cs+cmb|TATT|0.2|FLAMlinbEB|w8:0.15|fb1|xs|fixm|camb|fisher"}
IA_NAMES = list(FM.IA["TATT"]["free"])                      # A1, eta1, A2, eta2, b_TA
IA_A1 = [2.0, 0.8, 1.0, 0.8, 1.0]
CUTS = {"3x2_k0p2": ("3x2", 0.2), "2x2_gt0p25": ("2x2", 0.25), "cs_k0p2": ("cs", 0.2)}
RUNS = {
    "A1_3x2": dict(data="A1", cut="3x2_k0p2"),
    "A1_2x2": dict(data="A1", cut="2x2_gt0p25"),
    "A2_3x2": dict(data="A2", cut="3x2_k0p2"),
    "A2_2x2": dict(data="A2", cut="2x2_gt0p25"),
    "B_3x2": dict(data="B", cut="3x2_k0p2"),
    "B_2x2": dict(data="B", cut="2x2_gt0p25"),
    "C1_3x2": dict(data="A2", cut="3x2_k0p2", prior={"roman_A1_2": (-10, 10), "roman_A2_2": (-10, 10)}),
    "C2_3x2": dict(data="A1", cut="3x2_k0p2", prior={"roman_BTA_1": (0, 2)}),
    "A2_cs": dict(data="A2", cut="cs_k0p2"),
    "B_cs": dict(data="B", cut="cs_k0p2"),
}
N_CHAINS = 8                     # MPI chains per run (the Slurm job's --ntasks)
RMINUS1, MAX_SAMPLES = 0.01, 40000   # the rule of the step-1 chains (Yijie, 2026-12-11)
CMB_PRIOR = ("lambda ns, H0, omegab: -0.5*((ns - 0.967)/0.0042)**2 - 0.5*((H0 - 68.1)/0.54)**2"
             f" - 0.5*((omegab*(H0/100)**2 - {FM.OBH2_FID:.8f})/0.00015)**2")


def gaussian_xi(S):
    """Give a cosmic shear Setup the xi_+- block of the 3x2pt runs' Gaussian covariance (instead of example1)."""
    cov = FM.common_masks_3x2()["cov"][:S.n, :S.n]
    S.Lw = np.linalg.inv(np.linalg.cholesky(cov[np.ix_(S.mask, S.mask)]))
    return S


def setup(cut, prior=None):
    """fisher_minimize's Setup of one cut, with the run's IA priors (restored afterwards)."""
    probe, K0 = CUTS[cut]
    free = FM.IA["TATT"]["free"]
    keep = dict(free)
    for p, (lo, hi) in (prior or {}).items():
        free[p] = (lo, hi, free[p][2])
    try:
        S = FM.Setup("TATT", K0, "proj", probe, cmb=True, gt=0.2 if probe == "3x2" else K0, wc=0.2, w8=0.15)
        return gaussian_xi(S) if probe == "cs" else S
    finally:
        free.clear()
        free.update(keep)


def fisher_cov(S, th):
    """F^-1 at th, flat priors as Gaussians of the same variance (n_s, H0, Omega_b: the CMB rows)."""
    J, _ = S.jac(th)
    w = np.where(np.isfinite(S.lo), (S.hi - S.lo)**2/12, np.inf)
    for q in ("ns", "H0", "omegab"):
        w[S.names.index(q)] = np.inf
    return np.linalg.inv(J.T @ J + np.diag(np.where(np.isfinite(w), 1/w, 0.0)))


def chi2_of(S, th):
    """chi2 of the data alone (no Delta z or CMB prior rows), as the likelihood's."""
    v, _ = S.vector(th)
    r = S.Lw @ (S.d - v)[S.mask]
    return float(r @ r)


def make_info(run, cfg, S, start, C):
    """The cobaya input of one run (paths as placeholders)."""
    info = FM.Setup.patched_info("TATT", S.probe, False)     # S.probe: "cs", or "3x2" (also for 2x2pt)
    L = info["likelihood"][S.LIK]
    L["data_file"] = f"proj_{run}.dataset"
    info["theory"]["sigma8_from_pk"]["python_path"] = "@REPO@/analysis/theories"
    for p, (lo, hi) in cfg.get("prior", {}).items():
        info["params"][p]["prior"] = {"min": lo, "max": hi}
    info["prior"] = {"cmb_planck_width": CMB_PRIOR}
    sig = np.sqrt(np.diag(C))
    for p, v, s, lo, hi in zip(S.names, start, sig, S.lo, S.hi):
        e = info["params"][p]
        assert "prior" in e, p
        if np.isfinite(lo):      # start inside the prior (eta2 = +5 sits on its bound)
            pad = min(0.5*s, 0.05*(hi - lo))
            v = float(np.clip(v, lo + pad, hi - pad))
        e["ref"] = {"dist": "norm", "loc": float(v), "scale": float(0.3*s)}
        e["proposal"] = float(s)
    info["sampler"] = {"mcmc": {"covmat": f"@REPO@/analysis/cut_validation/tatt_projection/covmat/{run}.covmat",
                                "learn_proposal": True, "learn_proposal_Rminus1_max": 30.,
                                "Rminus1_stop": RMINUS1, "Rminus1_cl_stop": 0.2, "Rminus1_cl_level": 0.95,
                                "max_samples": MAX_SAMPLES, "measure_speeds": False, "drag": False,
                                "burn_in": 0, "max_tries": 10000}}
    info["output"] = f"@OUT@/chains/{run}/{run}"
    info["timing"] = True
    info["resume"] = True
    return info


def write_text(path, txt):
    with open(path, "w") as f:
        f.write(txt)


def make_data(s2, ia_a2):
    """The 2115-point data vectors A1, A2 (emulator pipeline) and B (step-2 data), written into data/."""
    S0 = setup("3x2_k0p2")
    th_a1 = S0.theta(FM.FID, {}, IA_A1)
    th_a2 = S0.theta(FM.FID, {}, ia_a2)
    t = time.time()
    dv = {"A1": S0.vector(th_a1)[0], "A2": S0.vector(th_a2)[0], "B": np.array(s2["3x2"], float)}
    print(f"two data vectors in {time.time() - t:.1f} s (1 thread)")
    # emulator A1 against the CAMB step-1 vector inside the 3x2pt cuts
    d1 = np.array(np.load(STEP1)["3x2"], float)
    r = S0.Lw @ (dv["A1"] - d1)[S0.mask]
    print(f"A1 emulator vs CAMB step-1 data, 3x2pt cuts: chi2 of the difference {r @ r:.4f}")
    for k, v in dv.items():
        np.savetxt(os.path.join(HERE, "data", f"proj_{k}.modelvector"), np.column_stack([np.arange(FM.NDV), v]),
                   fmt=["%d", "%.10e"])
    np.savez(os.path.join(HERE, "data", "proj_dv.npz"), **{k: v for k, v in dv.items()},
             ia_names=IA_NAMES, ia_A1=IA_A1, ia_A2=ia_a2, B1=FM.B1_FLAM,
             about="tatt_projection/make_runs.py: 3x2pt data vectors (2115 points) of the projection chains; "
                   "A1, A2 emulator + cosmolike TATT non-Limber, B = ladder_camb_nonlimber step-2 data")
    return dv


def main(only=()):
    FM.NONLIMBER = True
    FM.MM, FM.PRIOR = [], {p: FM.PRIOR[p] for p in FM.DZ}
    FM.B1_TRUE = list(FM.B1_FLAM)
    FM.DATA = STEP2                               # Setup needs a data file; replaced below per run
    for sub in ("data", "covmat", "yaml"):
        os.makedirs(os.path.join(HERE, sub), exist_ok=True)
    s2 = np.load(STEP2)
    assert np.allclose(s2["B1"], FM.B1_FLAM) and bool(s2["nonlimber"]), "step-2 data: b1 or Limber flag"
    ladder = json.load(open(LADDER2))
    ladder = ladder.get("runs", ladder)
    ladder[REF_KEY["cs"]] = json.load(open(LADDER_CS))["runs"][REF_KEY["cs"]]
    ref = {pr: ladder[k]["ref"] for pr, k in REF_KEY.items()}
    chi2_ladder = {pr: ladder[k]["chi2_ref"] for pr, k in REF_KEY.items()}
    ia_a2 = [ref["3x2"][p] for p in IA_NAMES]
    print("A2 truth IA (step-2 3x2pt TATT reference, K0 0.2):", dict(zip(IA_NAMES, np.round(ia_a2, 4))))

    # --- data vectors (2115 points) and masks
    if only:
        z = np.load(os.path.join(HERE, "data", "proj_dv.npz"))
        assert np.allclose(z["ia_A2"], ia_a2) and np.array_equal(z["B"], s2["3x2"]), "stored data vectors are stale"
        dv = {k: z[k] for k in ("A1", "A2", "B")}
    else:
        dv = make_data(s2, ia_a2)
    todo = {r: RUNS[r] for r in (only or RUNS)}
    masks = {}
    for cut in {c["cut"]: 0 for c in todo.values()}:
        S = setup(cut)
        masks[cut] = S.mask
        np.savetxt(os.path.join(HERE, "data", f"proj_{cut}.mask"),
                   np.column_stack([np.arange(FM.NDV), np.pad(S.mask.astype(float), (0, FM.NDV - S.n))]), fmt=["%d", "%.1f"])

    # --- per run: dataset, proposal, yaml, checks
    meta = {}
    for run, cfg in todo.items():
        probe = CUTS[cfg["cut"]][0]
        S = setup(cfg["cut"], cfg.get("prior"))
        S.d = dv[cfg["data"]][:S.n]            # cosmic shear: the xi_+- points only
        assert np.array_equal(S.mask, masks[cfg["cut"]])
        write_text(os.path.join(HERE, "data", f"proj_{run}.dataset"),
                   f"data_file = proj_{cfg['data']}.modelvector\ncov_file = cov3x2_gauss_d3a.txt\n"
                   f"mask_file = proj_{cfg['cut']}.mask\nnz_lens_file = example1.nz\nnz_source_file = example1.nz\n"
                   "lens_ntomo = 8\nsource_ntomo = 8\nn_theta = 15\ntheta_min_arcmin = 2.5\n"
                   "theta_max_arcmin = 250.\nall_sims_hdf5_file = baryons_logPkR.h5")
        if cfg["data"] == "B":                    # the ladder's reference point (CAMB fit)
            th = np.array([ref[probe][p] for p in S.names])
        else:
            th = S.theta(FM.FID, {}, IA_A1 if cfg["data"] == "A1" else ia_a2)
        C = fisher_cov(S, th)
        np.savetxt(os.path.join(HERE, "covmat", f"{run}.covmat"), C, header=" ".join(S.names), fmt="%.6e")
        info = make_info(run, cfg, S, th, C)
        with open(os.path.join(HERE, "yaml", f"{run}.yaml"), "w") as f:
            yaml.safe_dump(info, f, sort_keys=False)

        # check: the yaml's cobaya model (this machine's paths) against the Setup
        local = json.loads(json.dumps(info).replace("@REPO@", REPO).replace("@COCOA@", COCOA))
        # the dataset must be where cosmolike looks: copy it next to the project's data
        for fn in (f"proj_{run}.dataset", f"proj_{cfg['data']}.modelvector", f"proj_{cfg['cut']}.mask"):
            src, dst = os.path.join(HERE, "data", fn), os.path.join(COCOA, "projects", "roman_real", "data", fn)
            write_text(dst, open(src).read())
        cwd = os.getcwd()
        os.chdir(COCOA)
        M = get_model({k: v for k, v in local.items() if k not in ("sampler", "output", "resume")})
        os.chdir(cwd)
        pt = dict(zip(S.names, th))
        t = time.time()
        ll = M.loglikes(pt, as_dict=True)[0][S.LIK]
        dt = time.time() - t
        chi2_yaml, chi2_setup = -2*ll, chi2_of(S, th)
        lp = M.logprior(pt)
        sig = np.sqrt(np.diag(C))
        msg = (f"{run}: {len(S.names)} params, {int(S.mask.sum())} pts; chi2 at the check point: yaml "
               f"{chi2_yaml:.5f}, Setup {chi2_setup:.5f}")
        if cfg["data"] == "B":
            msg += f" (CAMB ladder {chi2_ladder[probe]:.4f})"
        msg += (f"; Fisher sigma(Om) {sig[S.names.index('omegam')]:.4f}; logprior {lp:.3f};"
                f" one evaluation {dt:.2f} s")
        print(msg, flush=True)
        assert abs(chi2_yaml - chi2_setup) < 1e-3*max(1.0, chi2_setup), "yaml and Setup disagree"
        if cfg["data"] != "B":
            # cosmic shear: its likelihood has another lmax than the 3x2pt one that made the data
            assert chi2_yaml < (1e-3 if probe == "cs" else 1e-6), "chi2 at the truth is not 0"
        meta[run] = dict(cfg, probe=probe, K0=CUTS[cfg["cut"]][1], names=S.names, check_point=th.tolist(),
                         chi2_check=chi2_yaml, eval_seconds_mac=dt,
                         truth=(th.tolist() if cfg["data"] != "B" else None),
                         fisher_sigma=dict(zip(S.names, sig.tolist())))
        del M

    if only:                                      # keep the other runs' entries
        old = json.load(open(os.path.join(HERE, "runs.json")))
        old["runs"].update(meta)
        with open(os.path.join(HERE, "runs.json"), "w") as f:
            json.dump(old, f, indent=1)
        print("updated runs.json:", ", ".join(meta))
        return
    with open(os.path.join(HERE, "runs.json"), "w") as f:
        json.dump(dict(about="tatt_projection/make_runs.py: the projection chains (A, B, C), their truths, "
                             "check points and the chi2 there (Mac, emulator pipeline, non-Limber)",
                       n_chains=N_CHAINS, rminus1_stop=RMINUS1, max_samples=MAX_SAMPLES,
                       ia_A1=dict(zip(IA_NAMES, IA_A1)), ia_A2=dict(zip(IA_NAMES, ia_a2)),
                       a2_source=REF_KEY["3x2"], runs=meta), f, indent=1)

    # --- the emulator minimizers of B (same flags as the ladder's, without --camb)
    lines = []
    for probe, (cut, K0) in (("3x2", ("3x2_k0p2", 0.2)), ("2x2", ("2x2_gt0p25", 0.25))):
        gt = " --gt 0.2" if probe == "3x2" else ""
        lines.append(f"B_{probe}_min\t--nonlimber --data {{CV}}/ladder_camb_nonlimber/data/fid_dv_step2.npz "
                     f"--fix-m --flamb1 --cmb --out {{OUT}}/min/B_{probe}.json --probe {probe}{gt} --w 0.2 --w8 0.15 "
                     f"--extra-starts TATT {K0:g} FLAMlinbEB")
    write_text(os.path.join(HERE, "min.tsv"), "\n".join(lines) + "\n")
    print("wrote runs.json, min.tsv,", len(RUNS), "yamls")


if __name__ == "__main__":
    main(sys.argv[1:])

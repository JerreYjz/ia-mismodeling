#!/usr/bin/env python3
"""The galaxy terms of steps 2 and 3 at the CAMB accuracy of the rerun.

The galaxy parts of the 3x2pt data are factors on cosmolike's nonlinear power, applied as the
difference D(P_NL A) - D(P_NL) on gamma_t (A_gm) and w (A_gg) at B1_FID, scaled by B1_FLAM/B1_FID
per lens bin (gamma_t) or its square (w), exactly as the earlier builders
(../flam_linb_test/make_fid_dv.galaxy_beta):
    step 2  A_gm = A_gg = T = P_cdm^hydro/P_matter^DMO        (gm = b1 P_dd, gg = b1^2 P_dd)
            (../flam_linb_test/data/beta_dd_tables.npz)
    step 3  A_gm, A_gg of ../flam_nlb_test/data/fid_dv_flam_nlb.npz (FLAMINGO's measured
            scale-dependent b_gm and b_gg of the IA shape sample, on P_dd)
Only the cosmolike driver changes: CAMB AccuracyBoost 2 (k_per_logint 15), cosmolike
accuracyboost 2.5, integration_accuracy 4. The stored pieces (default accuracy) are printed
against the new ones as a check.

    bash ../gbias_ia_test/cocoa_python.sh $PWD/make_galaxy.py     -> data/galaxy_terms.npz
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CV = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(CV, "flam_linb_test"))
import make_fid_dv as MF                          # noqa: E402  (galaxy_beta; also imports FM, GC)
FM, GC = MF.FM, MF.GC
ACC = dict(accuracyboost=2.5, integration_accuracy=4, camb_boost=2.0)
OUT = os.path.join(HERE, "data", "galaxy_terms.npz")


def main():
    base_cls = GC.Cosmolike3x2
    GC.Cosmolike3x2 = lambda so, data, threads=2, **kw: base_cls(so, data, threads=8, **{**ACC, **kw})
    dd = np.load(os.path.join(CV, "flam_linb_test", "data", "beta_dd_tables.npz"))
    s2 = np.load(os.path.join(CV, "flam_linb_test", "data", "fid_dv_flam_linb_dd.npz"))
    s3 = np.load(os.path.join(CV, "flam_nlb_test", "data", "fid_dv_flam_nlb.npz"))
    pairs = np.load(os.path.join(FM.RD, "v9", "ia_base_3x2_common.npz"))["pairs"]
    gt_lens = np.repeat(pairs[:, 0], 15)
    rb = np.array(FM.B1_FLAM)/np.array(FM.B1_FID)
    scale = np.ones(FM.NDV)
    scale[MF.GT] = rb[gt_lens]
    scale[MF.W] = np.repeat(rb, 15)**2
    out = {}
    for step, tab, old in ((2, {"z": dd["z"], "k": dd["k"], "beta_gm": dd["T"], "beta_gg": dd["T"]}, s2["dgal"]),
                           (3, {"z": s3["z"], "k": s3["k"], "beta_gm": s3["A_gm"], "beta_gg": s3["A_gg"]}, s3["dgal"])):
        d, D0 = MF.galaxy_beta(tab)
        d *= scale
        out[f"dgal_step{step}"] = d
        nz = np.abs(old) > 0
        rel = np.abs(d[nz]/old[nz] - 1)
        print(f"step {step}: new / stored galaxy piece - 1: median {np.median(rel):.2e}, 95th pct "
              f"{np.percentile(rel, 95):.2e}; rows {np.flatnonzero(d)[[0, -1]]}", flush=True)
    np.savez(OUT, **out, B1=np.array(FM.B1_FLAM), acc=str(ACC), about=__doc__)
    print("wrote", OUT)


if __name__ == "__main__":
    main()

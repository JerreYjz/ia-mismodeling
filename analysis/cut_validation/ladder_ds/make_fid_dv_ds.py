#!/usr/bin/env python3
"""Steps 2 and 3 of the IA bias ladder on the data-stitched FLAMINGO truth.

Yijie adopted the data stitch (../tatt_minimum/data_stitch.py) as the fiducial
FLAMINGO IA truth on 2026-12-12. It differs from S1D, the truth of the step-2
rerun and of step 3, only in the IA tables:
    P_GI^DS = f_GI(z, k) P_GI^S1D,   P_EE^DS = f_EE(z, k) P_EE^S1D,
f = R_DS/R_S1D on the 13 snapshots and 61 ln k tents of the v9 responses
(close to 1 above k ~ 0.3, where both use FLAMINGO's spline). Every other term
(GG, gm, gg, the galaxy biases of step 3) is unchanged.

The data vectors are the S1D ones plus the IA change, built from the stored
3x2pt responses of S1D (ia_base_3x2_S1D.npz; gamma_t rows at B1_FID, scaled by
B1_FLAM/B1_FID per lens bin as in ../flam_linb_test/make_fid_dv_dd.py):
    xi_+- rows   sum_{s,j} [R_GI beta_gm (f_GI - 1) + R_II (f_EE - 1)]
    gamma_t rows step 2: sum R_GI beta_gm (f_GI - 1)          (gI = b1 P_dI)
                 step 3: sum R_GI A_gI (f_GI - 1)              (gI = b_gI P_dI = A_gI b1 P_tI)
with beta_gm the dark-to-total factor of step 2 and A_gI step 3's gI factor
(../flam_nlb_test/data/fid_dv_flam_nlb.npz), both on the response nodes by the
same interpolation as the S1D builders. Cosmic shear is the data stitch's own
vector (fid_dv_data_stitch.npz "cs"), the same in steps 2 and 3.

Checks printed: the xi_+- rows of the 3x2pt vectors against the cosmic-shear
vector; w rows unchanged; the change from S1D inside the cuts.
Saved: data/fid_dv_step2_ds.npz and data/fid_dv_step3_ds.npz ("cs", "3x2", "dia").

    bash ../gbias_ia_test/cocoa_python.sh $PWD/make_fid_dv_ds.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CV = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(CV, "flam_linb_test"))
import make_fid_dv as MF              # noqa: E402  (puts cut_validation on the path)
FM, GC = MF.FM, MF.GC
NXI, GT, W, NDV = MF.NXI, MF.GT, MF.W, MF.NDV

S2 = os.path.join(CV, "flam_linb_test", "data", "fid_dv_flam_linb_dd.npz")
S3 = os.path.join(CV, "flam_nlb_test", "data", "fid_dv_flam_nlb.npz")
DS = os.path.join(CV, "tatt_minimum", "data", "fid_dv_data_stitch.npz")


def on_nodes(tab, name, zs, fine):
    """A (z, k) factor table on the response nodes, as make_fid_dv_dd.ia_part."""
    return np.exp(GC.beta_on(tab, name, zs, fine))


def main():
    FM.MM, FM.PRIOR = [], {p: FM.PRIOR[p] for p in FM.DZ}       # m held at 0, as steps 2 and 3
    FM.B1_TRUE = list(FM.B1_FLAM)
    s2, s3, ds = np.load(S2), np.load(S3), np.load(DS)
    t = np.load(os.path.join(FM.RD, "v9", "ia_base_3x2_S1D.npz"))
    zs, fine = t["zs"], t["fine"]
    assert np.allclose(ds["zs"], zs) and np.allclose(ds["fine"], fine)
    f_gi = ds["R_GI_DS"]/ds["R_GI_S1D"]
    f_ee = ds["R_EE_DS"]/ds["R_EE_S1D"]
    bdm = np.load(MF.BETA)
    beta = on_nodes(bdm, "beta_gm", zs, fine)
    a_gi = on_nodes({"z": s3["z"], "k": s3["k"], "beta_gm": s3["A_gI"]}, "beta_gm", zs, fine)
    print(f"beta_gm on the nodes vs the data stitch's: max rel diff {np.max(np.abs(beta/ds['beta_gm'] - 1)):.1e}")
    print(f"f_GI range {f_gi.min():.3f} to {f_gi.max():.3f}, f_EE {f_ee.min():.3f} to {f_ee.max():.3f}; "
          f"max |f - 1| at k > 0.5: GI {np.abs(f_gi - 1)[:, fine > 0.5].max():.1e}, "
          f"EE {np.abs(f_ee - 1)[:, fine > 0.5].max():.1e}")
    S = FM.Setup("NLA", 0.3, "S1D", "3x2")
    rb = np.array(FM.B1_FLAM)/np.array(FM.B1_FID)
    gscale = rb[S.gt_lens]
    xi_part = (np.tensordot(beta*(f_gi - 1), t["R_GI"], axes=([0, 1], [0, 1]))
               + np.tensordot(f_ee - 1, t["R_II"], axes=([0, 1], [0, 1])))
    out = {}
    for step, base, fac in ((2, s2, beta), (3, s3, a_gi)):
        dia = np.zeros(NDV)
        dia[:NXI] = xi_part[:NXI]
        dia[GT] = np.tensordot(fac*(f_gi - 1), t["R_GI"], axes=([0, 1], [0, 1]))[GT]*gscale
        v = {"cs": ds["cs"], "3x2": base["3x2"] + dia, "dia": dia, "base_3x2": base["3x2"]}
        rel = np.abs(v["3x2"][:NXI] - v["cs"])/np.abs(v["cs"])
        print(f"step {step}: xi_+- of 3x2 vs the data stitch's cs: max rel diff {rel.max():.2e}, "
              f"median {np.median(rel):.2e}; w rows changed: {np.abs(dia[W]).max():.1e}")
        for probe, cut in (("cs", 0.3), ("cs", 0.6), ("3x2", 0.2), ("3x2", 0.6), ("2x2", 0.2), ("2x2", 0.6)):
            St = FM.Setup("NLA", cut, "S1D", probe, gt=0.2 if probe == "3x2" else cut, wc=0.2, w8=0.15)
            diff = (v["cs"] - base["cs"]) if probe == "cs" else dia
            e = St.Lw @ diff[St.mask]
            print(f"   {probe} K0 {cut:g}: change from S1D inside the cut: chi2 {np.sum(e**2):.2f}, "
                  f"max |whitened| {np.abs(e).max():.3f}")
        name = os.path.join(HERE, "data", f"fid_dv_step{step}_ds.npz")
        os.makedirs(os.path.dirname(name), exist_ok=True)
        np.savez(name, **v, B1=np.array(FM.B1_FLAM), truth="DS", base_file=S2 if step == 2 else S3,
                 ds_file=DS, about=__doc__)
        out[step] = v
        print("wrote", name)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Step 2 with dark matter in GI and gm (Yijie, 2026-12-10): the step-2 data
vector of make_fid_dv.py with two terms changed,

    GI: P_tI^F  ->  P_dI^F = beta_gm P_tI^F       (xi_+- IA term)
    gm: b1 P_dt ->  b1 P_dd                       (gamma_t galaxy term)

so every matter field the galaxies and the shapes are paired with is FLAMINGO's
dark matter, and only GG (lensing x lensing, Halofit) is total matter.
P_dd here is the hydro run's own dark matter, T P^HF with
T = P_cdm^hydro/P_matter^DMO (make_beta_dd.py), in gm and in gg; step 2 used
beta_gg P^HF in gg, which is P_dd^hydro divided by the hydro total-matter
suppression (7.5% high at k = 3, z = 0).

    term   step 2 (make_fid_dv.py)       this file
    GG     P^HF                          P^HF
    II     P_II^F                        P_II^F
    GI     P_tI^F                        beta_gm P_tI^F
    gI     b1 beta_gm P_tI^F             b1 beta_gm P_tI^F   (unchanged)
    gm     b1 beta_gm P^HF               b1 T P^HF
    gg     b1^2 beta_gg P^HF + RSD       b1^2 T P^HF + RSD

beta_gm = sqrt(beta_gg), beta_gg = P_cdm/P_matter of the hydro run normalized
to 1 at 0.01 < k < 0.05 (data/beta_dm_tables.npz). The S1D truth's P_tI^F is
the direct dark-matter P_dI divided by sqrt(P_cdm/P_matter) without that
normalization, so beta_gm P_tI^F is the measured P_dI^F divided by a constant,
sqrt(bary_LS) = 1.006 to 1.007 (the neutrino offset of the dark-matter field
at large scales). The same constant is in gI, so gI = b1 GI exactly.

Pieces, all at D3A, from the functions of make_fid_dv.py:
  1. base: the step-2 base ("cs", "3x2"), i.e. Setup's data for truth S1D.
  2. galaxy part: D(P_NL T) - D(P_NL) on gamma_t and on w, scaled by
     B1_FLAM/B1_FID per lens bin (gamma_t) and its square (w).
  3. IA part: sum_{s,j} R_GI[s,j] (beta_gm(z_s,k_j) - 1) on the xi_+- rows (GI)
     and on the gamma_t rows (gI, scaled by B1_FLAM/B1_FID); cosmic shear from
     ia_base_S1D.npz, 3x2pt from ia_base_3x2_S1D.npz.
Saved: data/fid_dv_flam_linb_dd.npz with "cs" (1080) and "3x2" (2115), the
pieces, and checks printed (driver test, xi_+- of cs vs 3x2, the change from
step 2 in sigma inside the step-2 cuts).

    bash ../gbias_ia_test/cocoa_python.sh $PWD/make_fid_dv_dd.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_fid_dv as MF              # noqa: E402  (also puts cut_validation on the path)
FM = MF.FM
GC = MF.GC

OUT = os.path.join(HERE, "data", "fid_dv_flam_linb_dd.npz")
STEP2 = os.path.join(HERE, "data", "fid_dv_flam_linb.npz")
DD = os.path.join(HERE, "data", "beta_dd_tables.npz")
NXI, GT, W, NDV = MF.NXI, MF.GT, MF.W, MF.NDV


def ia_part(tab, name):
    """sum R_GI (beta_gm - 1) on every row of the stored S1D responses."""
    t = np.load(os.path.join(FM.RD, "v9", name))
    lnb = GC.beta_on(tab, "beta_gm", t["zs"], t["fine"])        # (13 z nodes, 61 k nodes)
    return np.tensordot(np.exp(lnb) - 1.0, t["R_GI"], axes=([0, 1], [0, 1]))


def main():
    FM.MM, FM.PRIOR = [], {p: FM.PRIOR[p] for p in FM.DZ}       # m held at 0, as step 2
    FM.B1_TRUE = list(FM.B1_FLAM)
    s2 = np.load(STEP2)
    bdm = np.load(MF.BETA)
    dd = np.load(DD)
    assert np.allclose(dd["z"], bdm["z"]) and np.allclose(dd["k"], bdm["k"])
    tabT = {"z": dd["z"], "k": dd["k"], "beta_gm": dd["T"], "beta_gg": dd["T"]}   # gm and gg both on T
    S = FM.Setup("NLA", 0.3, "S1D", "3x2")
    gt_lens = S.gt_lens
    rb = np.array(FM.B1_FLAM)/np.array(FM.B1_FID)
    scale = np.ones(NDV)
    scale[GT] = rb[gt_lens]
    scale[W] = np.repeat(rb, 15)**2
    out = {"base_cs": s2["base_cs"], "base_3x2": s2["base_3x2"]}
    dgal, _ = MF.galaxy_beta(tabT)
    dgal *= scale
    dia = ia_part(bdm, "ia_base_3x2_S1D.npz")
    dia[W] = 0.0
    dia *= scale                                                 # xi rows x 1, gamma_t rows x b1 ratio
    dia_cs = ia_part(bdm, "ia_base_S1D.npz")
    out.update(dgal=dgal, dia=dia, dia_cs=dia_cs)
    out["3x2"] = out["base_3x2"] + dgal + dia
    out["cs"] = out["base_cs"] + dia_cs
    # checks
    d = np.abs(out["3x2"][:NXI] - out["cs"])/np.abs(out["cs"])
    print(f"xi_+- of 3x2 vs cs: max rel diff {d.max():.2e}, median {np.median(d):.2e}")
    g = np.abs(dia[GT] - s2["dia"][GT])/np.maximum(np.abs(s2["dia"][GT]), 1e-30)
    print(f"gI piece vs step 2 (should be identical): max rel diff {g.max():.2e}")
    for probe, cut in (("cs", 0.2), ("cs", 0.6), ("3x2", 0.2), ("3x2", 0.6), ("2x2", 0.2), ("2x2", 0.6)):
        St = FM.Setup("NLA", cut, "S1D", probe, gt=0.2 if probe == "3x2" else cut, wc=0.2, w8=0.15)
        diff = (out["cs"] - s2["cs"]) if probe == "cs" else (out["3x2"] - s2["3x2"])
        e = St.Lw @ diff[St.mask]                       # whitened change inside the cut
        print(f"{probe} K0 {cut:g}: change from step 2 inside the cut: max |whitened| {np.abs(e).max():.3f}, "
              f"chi2 {np.sum(e**2):.3f}")
    rows = {"xi": slice(0, NXI), "gamma_t": GT, "w": W}
    for r, sl in rows.items():
        x = (out["3x2"] - s2["3x2"])[sl]/np.abs(s2["3x2"][sl])
        print(f"3x2 {r}: relative change from step 2, median {np.median(x):+.4f}, max |.| {np.abs(x).max():.4f}")
    np.savez(OUT, **out, B1=np.array(FM.B1_FLAM), cosmo=np.array([FM.FID[q] for q in FM.COSMO]),
             cosmo_names=np.array(FM.COSMO), truth="S1D", beta_file=MF.BETA, dd_file=DD, about=__doc__)
    print("wrote", OUT)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""The fiducial data vector of step 3: FLAMINGO's intrinsic alignments with
FLAMINGO's own nonlinear galaxy bias, built on the matter fields of step 2 as
rerun on 2026-12-10 (dark matter in GI and gm, ../flam_linb_test/make_fid_dv_dd.py).

Step 2 (rerun) has delta_g = b1 delta_d. Step 3 replaces the constant b1 by the
measured, scale-dependent biases of the FLAMINGO galaxies (the IA shape sample),
each against FLAMINGO's dark matter:

    term   step 2 rerun              step 3 (this file)
    GG     P^HF                      P^HF
    II     P_II^F                    P_II^F
    GI     P_dI^F                    P_dI^F
    gI     b1 P_dI^F                 b_gI(k) P_dI^F  = P_gI^F
    gm     b1 P_dd                   b_gm(k) P_dd    = P_gd^F
    gg     b1^2 P_dd + RSD           b_gg(k)^2 P_dd + RSD  (= P_gg^F - V/N)

with P_dd = T P^HF (../flam_linb_test/data/beta_dd_tables.npz) and P_dI^F =
beta_gm^dm P_tI^F (truth S1D). The biases, each divided by its large-scale
value so that b1 (= B1_FLAM) stays the large-scale bias:
    b_gm/b1 = beta_gm^F/beta_gm^dm,   b_gg^2/b1^2 = beta_gg^F/beta_gg^dm,
with beta^F the galaxy tables of the error budget's galaxy-bias test
(../galaxy_bias/beta_tables.npz, flamingo_beta.py: P_gd and P_gg - V/N of the
same galaxies against FLAMINGO's matter, moved to total matter by
sqrt(P_cdm/P_matter)) and beta^dm the dark-to-total matter tables of step 2
(../flam_linb_test/data/beta_dm_tables.npz); the ratio takes the total-matter
step back out. P_gd is measured at z = 1.5, 2, 3 only; at the other snapshots
beta_gm^F = r sqrt(beta_gg^F) with r of the nearest of them.
    b_gI/b1 = (b_gg/b1) K(k),
K = b_gI/b_gg measured directly at z = 1.5, 2, 3 (analysis/pgi_direct: P_hE/P_mE
and sqrt((P_gg - V/N)/(P_mm - V/N_dm)) on the same grids, folds 1 and 4): 1
within 0.5% below k = 0.3 h/Mpc, 1.10 at k = 2 to 3, 1.05 at 7, the same at the
three redshifts to 2%. K here is their mean, set to 1 below k = 0.25, held at
its last value above k = 7.3, the same at every redshift.

As in step 2 the absolute spectra are Halofit's; only ratios come from
FLAMINGO. Against the step-2 rerun the data change by factors on cosmolike's
nonlinear power (gamma_t: D(P_NL A) - D(P_NL)) and on the S1D responses (IA):
    gm  A_gm = (beta_gm^F/beta_gm^dm) T        (gamma_t rows)
    gg  A_gg = (beta_gg^F/beta_gg^dm) T        (w rows)
    gI  A_gI = beta_gm^dm (b_gI/b1) = sqrt(beta_gg^F) K   on b1 P_tI^F (gamma_t rows)
    GI  beta_gm^dm on P_tI^F (xi_+- rows), as the rerun.
The galaxy factors are applied to D(P_NL) at B1_FID and scaled by
B1_FLAM/B1_FID per lens bin (gamma_t) or its square (w), exact for a factor
that multiplies b1 P_NL. Cosmic shear has no galaxy term: its vector is the
rerun's.

Saved: data/fid_dv_flam_nlb.npz ("cs" 1080, "3x2" 2115, the pieces, the factor
tables) with checks printed.

    bash ../gbias_ia_test/cocoa_python.sh $PWD/make_fid_dv.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
S2 = os.path.join(HERE, "..", "flam_linb_test")
sys.path.insert(0, S2)
import make_fid_dv as MF        # noqa: E402  step 2: galaxy_beta, paths, FM, GC
import make_fid_dv_dd as MD     # noqa: E402  step 2 rerun: ia_part
FM, GC = MF.FM, MF.GC

OUT = os.path.join(HERE, "data", "fid_dv_flam_nlb.npz")
RERUN = os.path.join(S2, "data", "fid_dv_flam_linb_dd.npz")
GAL = os.path.join(HERE, "..", "galaxy_bias", "beta_tables.npz")
PGI = os.path.join(HERE, "..", "..", "pgi_direct", "data")
NXI, GT, W, NDV = MF.NXI, MF.GT, MF.W, MF.NDV
K_ONE, K_TOP = 0.25, 7.4          # K = 1 below, flat above [h/Mpc]


def k_table(kout):
    """K = b_gI/b_gg, mean of z = 1.5, 2, 3, on kout."""
    Ks = []
    for sn in (48, 38, 18):
        ks, kv = [], []
        for f, lo, hi in ((1, 0.0, 1.2), (4, 1.2, 9.0)):
            d = json.load(open(os.path.join(PGI, f"pgi_sn{sn}_f{f}.json")))
            k, n = np.array(d["k"]), np.array(d["num"], float)
            bgI = np.array(d["hE"])/np.array(d["mE"])
            bgg = np.sqrt((np.array(d["gg"]) - d["shot_gal"])/(np.array(d["mm"]) - d["shot_dm"]))
            s = (k > lo) & (k <= hi) & (n > 0)
            ks.append(k[s])
            kv.append((bgI/bgg)[s])
        ks, kv = np.concatenate(ks), np.concatenate(kv)
        if Ks:
            assert np.allclose(ks, kbins)
        kbins = ks
        Ks.append(kv)
    Km = np.mean(Ks, axis=0)
    use = kbins >= K_ONE
    kk = np.concatenate([[K_ONE*0.999], kbins[use]])
    vv = np.concatenate([[1.0], Km[use]])
    out = np.interp(np.log(np.clip(kout, kk[0], kk[-1])), np.log(kk), vv)
    out[kout < K_ONE] = 1.0
    return out, kbins, np.array(Ks)


def main():
    FM.MM, FM.PRIOR = [], {p: FM.PRIOR[p] for p in FM.DZ}       # m held at 0, as steps 1 and 2
    FM.B1_TRUE = list(FM.B1_FLAM)
    rr = np.load(RERUN)
    dm = np.load(MF.BETA)
    dd = np.load(MD.DD)
    gal = np.load(GAL)
    z, k = dm["z"], dm["k"]
    for t in (dd, gal):
        assert np.allclose(t["z"], z) and np.allclose(t["k"], k)
    Kk, kb, Kz = k_table(k)
    A_gm = gal["beta_gm"]/dm["beta_gm"]*dd["T"]
    A_gg = gal["beta_gg"]/dm["beta_gg"]*dd["T"]
    A_gI = np.sqrt(gal["beta_gg"])*Kk[None, :]
    S = FM.Setup("NLA", 0.3, "S1D", "3x2")
    rb = np.array(FM.B1_FLAM)/np.array(FM.B1_FID)
    scale = np.ones(NDV)
    scale[GT] = rb[S.gt_lens]
    scale[W] = np.repeat(rb, 15)**2
    # galaxy part against the linear-bias base: D(P_NL A) - D(P_NL), gamma_t with A_gm, w with A_gg
    dgal, _ = MF.galaxy_beta({"z": z, "k": k, "beta_gm": A_gm, "beta_gg": A_gg})
    dgal *= scale
    # IA part: xi_+- rows with beta_gm^dm (GI = P_dI^F), gamma_t rows with A_gI (gI = P_gI^F)
    dGI = MD.ia_part(dm, "ia_base_3x2_S1D.npz")
    dgI = MD.ia_part({"z": z, "k": k, "beta_gm": A_gI}, "ia_base_3x2_S1D.npz")
    dia = np.zeros(NDV)
    dia[:NXI] = dGI[:NXI]
    dia[GT] = dgI[GT]*scale[GT]
    out = {"base_3x2": rr["base_3x2"], "dgal": dgal, "dia": dia, "cs": rr["cs"],
           "3x2": rr["base_3x2"] + dgal + dia}
    # checks
    print("factors at k = 0.1, 0.3, 1, 3 h/Mpc:")
    for zq in (0.0, 0.5, 1.0, 1.5, 3.0):
        i = int(np.argmin(np.abs(z - zq)))
        f = lambda A: " ".join(f"{np.interp(np.log(q), np.log(k), A[i]):.3f}" for q in (0.1, 0.3, 1, 3))  # noqa: E731
        print(f"  z {z[i]:4.2f}  A_gm {f(A_gm)}   A_gg {f(A_gg)}   A_gI {f(A_gI)}")
    print("K: per-z scatter about the mean at k > 0.25:",
          f"{np.max(np.abs(Kz[:, kb > 0.25] - Kz[:, kb > 0.25].mean(0))):.3f}")
    # the gI factor against the direct measurement at z = 1.5, 2, 3: A_gI/beta_gm^dm = b_gI/b1
    for sn, zq in ((48, 1.5), (38, 2.0), (18, 3.0)):
        i = int(np.argmin(np.abs(z - zq)))
        d = json.load(open(os.path.join(PGI, f"pgi_sn{sn}_f1.json")))
        kd, n = np.array(d["k"]), np.array(d["num"], float)
        bgI = np.array(d["hE"])/np.array(d["mE"])
        ls = (kd > 0.01) & (kd < 0.05) & (n > 0)
        bgI = bgI/(np.sum(bgI[ls]*n[ls])/np.sum(n[ls]))
        model = np.interp(np.log(kd), np.log(k), A_gI[i]/dm["beta_gm"][i])
        s = (kd > 0.05) & (kd < 1.2) & (n > 0)
        print(f"  z {zq}: (b_gI/b1)_table / (b_gI/b1)_measured at 0.05 < k < 1.2: "
              f"{np.min(model[s]/bgI[s]):.3f} to {np.max(model[s]/bgI[s]):.3f}")
    d = np.abs(out["3x2"][:NXI] - rr["3x2"][:NXI])
    print(f"xi_+- of step 3 vs the rerun: max abs diff {d.max():.1e} (must be 0: no galaxy term)")
    for probe, cut in (("3x2", 0.2), ("3x2", 0.6), ("2x2", 0.2), ("2x2", 0.6)):
        St = FM.Setup("NLA", cut, "S1D", probe, gt=0.2 if probe == "3x2" else cut, wc=0.2, w8=0.15)
        e = St.Lw @ (out["3x2"] - rr["3x2"])[St.mask]
        print(f"{probe} K0 {cut:g}: change from the step-2 rerun inside the cut: max |whitened| "
              f"{np.abs(e).max():.3f}, chi2 {np.sum(e**2):.2f}")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez(OUT, **out, B1=np.array(FM.B1_FLAM), z=z, k=k, A_gm=A_gm, A_gg=A_gg, A_gI=A_gI, K=Kk,
             truth="S1D", rerun_file=RERUN, gal_file=GAL, about=__doc__)
    print("wrote", OUT)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""The fiducial data vector of step 2: FLAMINGO's intrinsic alignments (truth
S1D) with linear galaxy bias on FLAMINGO's dark matter, noise free.

    cosmology  FLAMINGO D3A (fisher_minimize.FID); matter: Halofit (emulmps),
               total matter, as in every data vector of the project
    IA         truth S1D: P_GI from the direct dark-matter measurement, moved
               to total matter, and P_II, both from FLAMINGO L1_m8
               (roman_dchi2/v9/ia_base_S1D.npz, ia_base_3x2_S1D.npz)
    bias       delta_g = b1 delta_dm, b1 per lens bin = B1_FLAM (FLAMINGO's
               large-scale bias, as step 1). Against total matter, with dark
               and total matter fully correlated:
                   P_gm = b1 beta_gm P_NL,  P_gg = b1^2 beta_gg P_NL,
                   P_gI = b1 beta_gm P_GI   (gamma_t IA term),
               beta from make_beta_dm.py (P_dm/P_tot of FLAMINGO, normalized to
               1 at large scales)
    nuisance   Delta z = 0, m = 0, no magnification, no nonlinear bias

Built from four pieces, all at D3A:
  1. base: fisher_minimize.Setup's own data with --flamb1 and truth S1D
     (cosmolike gg at B1_FLAM, IA off, plus the stored xi_IA of S1D with the
     gamma_t rows moved from B1_FID to B1_FLAM); "cs" and "3x2".
  2. galaxy part of beta: D(P_NL beta) - D(P_NL) of the gbias_contamination.py
     machinery (cosmolike driver, linear bias B1_FID, IA off) on gamma_t
     (beta_gm) and w (beta_gg), scaled per lens bin by B1_FLAM/B1_FID
     (gamma_t) and its square (w), exact for linear bias.
  3. IA part of beta: the gamma_t rows of sum_{s,j} R_GI[s,j] (beta_gm(z_s,k_j)
     - 1), R_GI the S1D responses to P_GI per (z node, k node), scaled by
     B1_FLAM/B1_FID per lens bin.
  4. xi_+- untouched by beta (lensing sees total matter).
Saved: data/fid_dv_flam_linb.npz with "cs" (1080) and "3x2" (2115), the
pieces (base_*, dgal, dia), and checks printed: the beta = 1.1 test of the
driver, the xi_+- of cs and 3x2 against each other, the size of pieces 2 and 3
in units of the Gaussian 3x2pt sigma inside the gamma_t 0.2 and w 0.2 cuts.

    bash ../gbias_ia_test/cocoa_python.sh make_fid_dv.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CV = os.path.join(HERE, "..")
sys.path.insert(0, CV)
sys.path.insert(0, os.path.join(CV, "galaxy_bias"))
import fisher_minimize as FM          # noqa: E402
import gbias_contamination as GC      # noqa: E402

BETA = os.path.join(HERE, "data", "beta_dm_tables.npz")
OUT = os.path.join(HERE, "data", "fid_dv_flam_linb.npz")
NXI, NGT, NDV = FM.NXI, 915, FM.NDV
GT, W = slice(NXI, NXI + NGT), slice(NXI + NGT, NDV)


def galaxy_beta(tab):
    """Piece 2 at B1_FID: D(P_NL beta) - D(P_NL) on gamma_t (beta_gm) and w (beta_gg)."""
    cwd = os.getcwd()
    cl = GC.Cosmolike3x2(GC.SO, GC.DATA, threads=2)
    os.chdir(cwd)
    ci, h = cl.ci, cl.h
    ci.init_IA(ia_model=0, ia_redshift_evolution=3, ia_code=0)
    cl.sim = False
    k = 10.0**cl.lk
    kh = k/h
    lnPL = np.log(cl.PKL.P(cl.z2, k)) + np.log(h**3)
    lnPNL = np.log(cl.PKNL.P(cl.z2, k)) + np.log(h**3)
    lnPLcb = np.log(cl.PKLcb.P(cl.z2, k)) + np.log(h**3)
    zg = cl.z1[cl.z1 <= cl.z2[-1]]
    G = np.sqrt(cl.PKL.P(zg, 0.05)/cl.PKL.P(0, 0.05))*(1 + zg)
    G = np.asarray(G/(np.sqrt(cl.PKL.P(cl.z2[-1], 0.05)/cl.PKL.P(0, 0.05))*(1 + cl.z2[-1]))).ravel()

    def dv(lnN):
        ci.set_cosmology(omegam=cl.cosmo["omegam"], omegab=cl.cosmo["omegab"], omegan2=cl.omegan2,
                         H0=cl.cosmo["H0"], log10k_2D=cl.lk - np.log10(h), z_2D=cl.z2,
                         lnP_linear=lnPL.flatten(order="F"), lnP_linear_cb=lnPLcb.flatten(order="F"),
                         lnP_nonlinear=lnN.flatten(order="F"), G=G, z_G=zg, z_1D=cl.z1,
                         chi=cl.res.comoving_radial_distance(cl.z1)*h)
        cl._nuisance([0.0], [0.0], [0.0])
        return np.asarray(ci.compute_data_vector_masked(), dtype=float)

    D0 = dv(lnPNL)
    D11 = dv(lnPNL + np.log(1.1))
    rel = (D11 - D0)[NXI:]/D0[NXI:]
    print(f"check: P_NL x 1.1 -> gamma_t and w change by {rel.min():.5f} to {rel.max():.5f} (0.1 expected)")
    Dgm = dv(lnPNL + GC.beta_on(tab, "beta_gm", cl.z2, kh))
    Dgg = dv(lnPNL + GC.beta_on(tab, "beta_gg", cl.z2, kh))
    d = np.zeros(NDV)
    d[GT] = (Dgm - D0)[GT]
    d[W] = (Dgg - D0)[W]
    return d, D0


def ia_beta(tab):
    """Piece 3 at B1_FID: gamma_t rows of sum R_GI (beta_gm - 1) over the S1D nodes."""
    t = np.load(os.path.join(FM.RD, "v9", "ia_base_3x2_S1D.npz"))
    zs, kf, R = t["zs"], t["fine"], t["R_GI"]
    lnb = GC.beta_on(tab, "beta_gm", zs, kf)              # (13, 61), z nodes x k nodes
    d = np.zeros(NDV)
    d[GT] = np.tensordot(np.exp(lnb) - 1.0, R[:, :, GT], axes=([0, 1], [0, 1]))
    return d


def main():
    FM.MM, FM.PRIOR = [], {p: FM.PRIOR[p] for p in FM.DZ}    # m held at 0 (as --fix-m)
    FM.B1_TRUE = list(FM.B1_FLAM)                             # data's linear bias (as --flamb1)
    tab = np.load(BETA)
    out = {}
    for probe in ("cs", "3x2"):
        S = FM.Setup("NLA", 0.3, "S1D", probe)
        out[f"base_{probe}"] = S.d.copy()
        if probe == "3x2":
            gt_lens = S.gt_lens
    # b1 scaling of the B1_FID pieces: gamma_t rows by lens bin, w rows (15 per lens bin) squared
    rb = np.array(FM.B1_FLAM)/np.array(FM.B1_FID)
    scale = np.ones(NDV)
    scale[GT] = rb[gt_lens]
    scale[W] = np.repeat(rb, 15)**2
    dgal, D0 = galaxy_beta(tab)
    dgal *= scale
    dia = ia_beta(tab)
    dia[W] = 0.0
    dia *= scale
    out["dgal"], out["dia"] = dgal, dia
    out["3x2"] = out["base_3x2"] + dgal + dia
    out["cs"] = out["base_cs"]
    # checks
    d = np.abs(out["3x2"][:NXI] - out["cs"])/np.abs(out["cs"])
    print(f"xi_+- of 3x2 vs cs: max rel diff {d.max():.2e}, median {np.median(d):.2e}")
    sig = np.sqrt(np.diag(FM.common_masks_3x2()["cov"]))
    for gt in (0.2, 0.6):     # the 3x2 cut of step 1 and a wide one
        S = FM.Setup("NLA", 0.2, "S1D", "3x2", gt=gt, wc=0.2, w8=0.15)
        m = S.mask
        for name, piece in (("galaxy beta", dgal), ("IA beta", dia)):
            rel = np.abs(piece[NXI:])/np.maximum(np.abs(out["base_3x2"][NXI:]), 1e-30)
            print(f"{name}, gamma_t {gt:g}, w 0.2: max |piece/base| (all gamma_t, w) {rel.max():.3f}; inside the "
                  f"cut max |piece|/sigma {np.max(np.abs(piece[m])/sig[m]):.3f}, chi2 {np.sum((S.Lw @ piece[m])**2):.3f}")
    np.savez(OUT, **out, B1=np.array(FM.B1_FLAM), cosmo=np.array([FM.FID[q] for q in FM.COSMO]),
             cosmo_names=np.array(FM.COSMO), truth="S1D", beta_file=BETA, about=__doc__)
    print("wrote", OUT)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""The TATT-stitched truth and its cosmic-shear data vector.

The step-2 rerun data (flam_linb_test/make_fid_dv_dd.py, "cs") is
    d = GG + sum_{s,j} R_GI[s,j] beta_gm[s,j] + sum_{s,j} R_II[s,j],
R_X the v9 responses of S1D (roman_dchi2/v9/ia_base_S1D.npz: xi_+- per unit
fractional change of the S1D table P_X on ln k tent j at snapshot s) and
beta_gm the dark-matter factor of GI. S1D is S1 with its GI corrected to the
direct dark-matter measurement (pgi_direct/build_truth.py):
    P_GI^S1D/P_NL = (1 - w) R_NLA Cbar + [R_S1 - (1 - w) R_NLA] C(k),
    P_II^S1D/P_NL = R_S1,EE,     no B mode,
with R_NLA = -C1 (GI) or C1^2 (II), the per-snapshot NLA fit to P_hE/b at
0.05 to 0.3 h/Mpc, w the stitch weight (0 on large scales).

The TATT-stitched truth (TS) puts TATT in place of NLA on the large-scale side,
with every other piece unchanged:
    P_GI^TS = P_GI^S1D + (1 - w) [R_TATT,dE - R_NLA,dE] Cbar P_NL,
    P_EE^TS = P_EE^S1D + (1 - w) [R_TATT,EE - C1^2] P_NL,
    P_BB^TS = (1 - w) R_TATT,BB P_NL,
R_TATT the per-snapshot TATT fit of tatt_fits.py at k_fit = 0.3 (the range of
the NLA fit; a1, a2, b_TA free per snapshot, its white term N left out as the
NLA side leaves it out). Every ratio is formed on the 26-point k grid of S1
and interpolated linearly in ln k onto the 61 tents, as build_truth.py does.
The data vector, exact in the tables:
    d_TS = GG + sum R_GI beta_gm (P_GI^TS/P_GI^S1D) + sum R_II (P_EE^TS/P_EE^S1D)
               + sum flip_B(R_II) (P_BB^TS/P_EE^S1D),
flip_B(v) = (xi_+ part, -xi_- part): a B-mode table enters xi_+ as an E table and
xi_- with the opposite sign (v9/bmode_tables.py). GG = base_cs - xi_ia(S1D).
Control variant (--a1only): NLA on the large-scale side at TATT's fitted a1,
R = (-C1_T, C1_T^2, 0) with C1_T = a1_TATT Omega_m c1rhocrit / D(z): the
amplitude change of the TATT stitch without its shape (a2, b_TA); writes
data/fid_dv_tatt_stitch_a1only.npz.
Checks: with R_TATT set to the NLA values the step-2 rerun data come back; the
change from the NLA-stitched data inside each cut, whitened by the example1
covariance; the B-mode part on its own.

    bash ../gbias_ia_test/cocoa_python.sh $PWD/tatt_stitch.py
    bash ../gbias_ia_test/cocoa_python.sh $PWD/tatt_stitch.py --a1only
writes data/fid_dv_tatt_stitch.npz ("cs", 1080 points, and the truth tables).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CV = os.path.join(HERE, "..")
AN = os.path.join(CV, "..")
RD = os.path.join(AN, "roman_dchi2")
sys.path.insert(0, os.path.join(CV, "flam_linb_test"))
sys.path.insert(0, os.path.join(AN, "tatt_fit"))
import make_fid_dv as MF                                  # noqa: E402  (puts FM, GC on the path)
import fit_tatt_flamingo as F                             # noqa: E402

KFIT = "0.3"
NXI = 1080
OUT = os.path.join(HERE, "data", "fid_dv_tatt_stitch.npz")


def flip_b(R):
    """B-mode response from the E-mode one: xi_+ rows kept, xi_- rows negated (last axis)."""
    out = R.copy()
    out[..., NXI//2:] *= -1
    return out


def to_fine(kd, fine, y):
    return np.interp(np.log(fine), np.log(kd), y)


def stitched_tables(st, cbar, fits, tm, fine, tatt=True, a1only=False):
    """Per snapshot on the tents: GI factor P_GI^TS/P_GI^S1, EE factor P_EE^TS/P_EE^S1D, BB/EE^S1D.
    tatt=False puts the NLA values in place of TATT (the closure check)."""
    zs, kd, w, R1 = st["zs"], st["k"], st["w"], st["R_S1"]
    gi, ee, bb, raw = [], [], [], []
    for s, z in enumerate(zs):
        nla, c1sq = R1[s, 0, 0], R1[s, 1, 0]
        if tatt:
            f = fits[f"{z:g}"][KFIT]
            P = tm.Pnl(z, kd)
            if a1only:
                c1 = f["a1"]*F.COSMO["Om"]*F.C1RHOCRIT/tm.D(z)
                rt = np.array([np.full_like(kd, -c1), np.full_like(kd, c1**2), np.zeros_like(kd)])
            else:
                o = tm.predict(z, kd, f["a1"], f["a2"], f["bTA"], 1.0, PNL=P)
                rt = np.array([o["dE"]/P, o["EE"]/P, o["BB"]/P])
        else:
            rt = np.array([np.full_like(kd, nla), np.full_like(kd, c1sq), np.zeros_like(kd)])
        raw.append(rt)
        gi.append(to_fine(kd, fine, (1 - w[s])*(rt[0] - nla)*cbar[s]/R1[s, 0]))   # added to the S1D ratio
        # above 13 h/Mpc (beyond the tents) w = 1 and EE^S1 may vanish: factor 1 for EE, 0 for BB there
        ok = kd <= 10.0
        ee.append(to_fine(kd[ok], fine, ((R1[s, 1] + (1 - w[s])*(rt[1] - c1sq))/R1[s, 1])[ok]))
        bb.append(to_fine(kd[ok], fine, ((1 - w[s])*rt[2]/R1[s, 1])[ok]))
    return np.array(gi), np.array(ee), np.array(bb), np.array(raw)


def main():
    a1only = "--a1only" in sys.argv
    out_file = OUT.replace(".npz", "_a1only.npz") if a1only else OUT
    fits = json.load(open(os.path.join(HERE, "data", "tatt_fits.json")))["fits"]
    st = np.load(os.path.join(RD, "v3", "stitched_truths.npz"))
    base = np.load(os.path.join(RD, "v9", "ia_base_S1D.npz"))
    corr = np.load(os.path.join(AN, "pgi_direct", "data", "correction.npz"))
    dd = np.load(os.path.join(CV, "flam_linb_test", "data", "fid_dv_flam_linb_dd.npz"))
    zs, fine = base["zs"], base["fine"]
    assert np.allclose(zs, st["zs"]) and np.allclose(corr["fine"], fine)
    lo = st["k"] <= 10.0          # the tents end at 10 h/Mpc; S1's EE crosses 0 only above 13 h/Mpc, where w = 1
    assert np.all(st["R_S1"][:, 0, lo] < 0) and np.all(st["R_S1"][:, 1, lo] > 0), "S1 GI < 0 and EE > 0 up to 10 h/Mpc"
    cbar = np.array([np.interp(np.clip(z, 1.5, 3.0), [1.5, 2.0, 3.0], corr["Cbar"]) for z in zs])
    beta = np.exp(MF.GC.beta_on(np.load(MF.BETA), "beta_gm", zs, fine))      # (13, 61), as make_fid_dv_dd
    RGI, RII = base["R_GI"], base["R_II"]
    gg = dd["base_cs"] - base["xi_ia"]
    tm = F.TATTModel(halofit="takahashi")

    def vector(gi_add, ee_f, bb_f):
        gi_f = (corr["ratio"] + gi_add)/corr["ratio"]                       # P_GI^TS / P_GI^S1D
        ia = (np.einsum("sj,sjn->n", beta*gi_f, RGI) + np.einsum("sj,sjn->n", ee_f, RII)
              + np.einsum("sj,sjn->n", bb_f, flip_b(RII)))
        return gg + ia, gi_f

    # closure: NLA in place of TATT gives back the step-2 rerun data
    g0, e0, b0, _ = stitched_tables(st, cbar, fits, tm, fine, tatt=False)
    d0, _ = vector(g0, e0, b0)
    cov = np.load(os.path.join(RD, "cocoa", "analysis", "cov_example1_xi.npy"))
    sg = np.sqrt(np.diag(cov))
    clos = float(np.max(np.abs(d0 - dd["cs"])/sg))
    print(f"closure (NLA in the stitch vs the step-2 rerun data): max |diff|/sigma {clos:.1e}")
    assert clos < 1e-6
    gi_add, ee_f, bb_f, raw = stitched_tables(st, cbar, fits, tm, fine, a1only=a1only)
    d, gi_f = vector(gi_add, ee_f, bb_f)
    dB = np.einsum("sj,sjn->n", bb_f, flip_b(RII))
    # the change inside the cuts, whitened (masks of fisher_minimize's Setup)
    m = np.load(os.path.join(RD, "cocoa", "run", "cosmolike_xi_ia.npz"))
    mlow = np.load(os.path.join(CV, "cs_s1d", "data", "masks_lowk.npz"))
    masks = {**{round(float(k), 4): mk.astype(bool) for k, mk in zip(m["K_n1"], m["masks_n1"])},
             **{round(float(k), 4): mk.astype(bool) for k, mk in zip(mlow["K"], mlow["masks"])}}
    checks = dict(closure_sigma=clos, change={})
    for K in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8):
        mk = masks[K]
        L = np.linalg.inv(np.linalg.cholesky(cov[np.ix_(mk, mk)]))
        e, eB = L @ (d - dd["cs"])[mk], L @ dB[mk]
        checks["change"][f"{K:g}"] = dict(chi2=float(e @ e), max_sigma=float(np.max(np.abs((d - dd["cs"])[mk])/sg[mk])),
                                          chi2_B=float(eB @ eB))
        print(f"K0 {K:g}: TS - NLA-stitched data inside the cut: chi2 {e @ e:.3f}, max |.|/sigma "
              f"{checks['change'][f'{K:g}']['max_sigma']:.3f}; B part alone chi2 {eB @ eB:.4f}")
    # large-scale amplitude of the two stitches (k = 0.01, where w ~ 0)
    j0 = int(np.argmin(np.abs(fine - 0.01)))
    amp = {f"{z:g}": dict(GI_TS_over_S1D=float(gi_f[s, j0]), EE_TS_over_S1D=float(ee_f[s, j0]))
           for s, z in enumerate(zs)}
    checks["k0p01"] = amp
    print("P^TS/P^S1D at k = 0.01:", {z: (round(v["GI_TS_over_S1D"], 3), round(v["EE_TS_over_S1D"], 3))
                                      for z, v in amp.items()})
    # truth tables on the tents, P_X/P_NL, for the figures (GI with beta_gm: what the data carry)
    R1f = np.array([[to_fine(st["k"], fine, st["R_S1"][s, i]) for i in (0, 1)] for s in range(len(zs))])
    gi_s1d = R1f[:, 0]*corr["ratio"]
    np.savez(out_file, cs=d, dB=dB, gg=gg, zs=zs, fine=fine, beta_gm=beta,
             R_GI_S1D=gi_s1d*beta, R_EE_S1D=R1f[:, 1],
             R_GI_TS=gi_s1d*gi_f*beta, R_EE_TS=R1f[:, 1]*ee_f, R_BB_TS=R1f[:, 1]*bb_f,
             tatt_raw=raw, k_s1=st["k"], w=st["w"], kfit=float(KFIT), checks=json.dumps(checks), about=__doc__)
    json.dump(checks, open(os.path.join(HERE, "data", "tatt_stitch_checks" + ("_a1only" if a1only else "")
                                        + ".json"), "w"), indent=1)
    print("wrote", out_file)


if __name__ == "__main__":
    main()

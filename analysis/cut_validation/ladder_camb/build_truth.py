#!/usr/bin/env python3
"""The FLAMINGO IA truth of the CAMB rerun of the bias ladder (Yijie, 2026-12-14): every IA term
projected by cosmolike from explicit tables (no stored response basis), at all 13 snapshots.

    GI   the direct dark-matter P_dI of analysis/pgi_direct at every snapshot (z = 0 to 4):
         y_GI(k) = [1.5/(2R) P_mE / W_NGP^2 / sqrt(bary_LS)] / P_NL(k),  folds 1 (k < 1.2) and 4 (k >= 1.2),
         1.5/(2R) the conversion of the production spectra (tatt_fit/fit_tatt_flamingo.load_snapshot:
         one shape leg distortion -> shear, R = 1 - e_rms^2, and mu = 0 from the monopole, x 3/2);
         the pgi_direct files hold the raw monopole (checked: production P_hE / pgi_direct P_hE
         = 0.799 to 0.860 = 1.5/(2R), flat in k),
         bary_LS the large-scale P_cdm/P_matter (so that P_GI = beta_gm P_tI, the step-2 convention,
         and gI = b1 P_GI exactly). The DS stitch at k_s = 0.1 (below).
    II   E and B of distinct galaxies, compact pairs projected separately (variant "B" of the
         two-snapshot validation, ~/cocoa/ia_review/highz/eb_truth/variants.py, with the Cm taper):
           E = SW_E + CP_E + smE P_NL,       B = SW_B + CP_B + smB w_B(k),
         SW: same-host pairs with 3D r >= 2 Mpc/h; CP: compact pairs, 3D r < 2 Mpc/h (same or
         different host); both exact at every k from the catalog pair sums (eb/pairs_hist.py).
         smE = stitch[(y_E - cat_E)/P_NL], smB = stitch(y_B - cat_B) (absolute P), the smooth
         remainders of the measured spectra (self pairs removed analytically, no N_s subtraction);
         w_B = 1/(1 + exp(-ln(k/0.2)/0.3)) tapers the B remainder toward zero below 0.2 h/Mpc
         (9%, 50%, 79% kept at k = 0.1, 0.2, 0.3), as variant Cm agreed with Astra.
    stitch  the data-stitch operator: (1 - w) L + w S(max(k, k_j)), w = logistic in ln k at
         k_s = 0.1 h/Mpc, width 0.3; L the inverse-variance mean at 0.02 <= k <= 0.07; S the s = n
         smoothing spline (weights 1/err) over k >= 0.05; k_j the first grid k >= k_s.
    z    every component on the 13 snapshots is interpolated in z by a monotone cubic (PCHIP,
         continuous first derivative, no overshoot) onto ZD (dz = 0.025, z = 0 to 4); ratio
         components (GI, smE) are interpolated as ratios to P_NL and multiplied by P_NL(z) there.
         cosmolike's sim_IA then interpolates linearly between the ZD nodes. A run on the 13
         snapshot nodes alone (cosmolike's linear interpolation) is kept for comparison.
    k    tables on the production wide grid KW (1e-4 to 300 h/Mpc); ratio components held at the
         edges in ln k (P_NL carries the shape outside the data), absolute ones held likewise;
         the catalog terms are exact at every k.

Projection (cosmolike interface_sim, CAMB Takahashi Halofit at D3A, AccuracyBoost 2,
k_per_logint 15; cosmolike accuracyboost 2.5, integration_accuracy 4; Limber gs and gg; linear
bias B1_FLAM; m = Delta z = 0). Every piece is a difference against the zero tables:
    gi   P_dE = GI tables                       (xi_+- GI and gamma_t gI = b1 P_GI)
    ee   P_EE = SW_E + smE P_NL                 (II E, no compact pairs)
    bb   P_EE = SW_B + smB w_B, then xi_- -> -xi_- (B through the E path, flip of bmode_tables)
    gi3  P_dE = (A_gI/beta_gm) GI               (step 3: gI = b_gI P_dI, gamma_t rows only)
    cp   compact pairs, E and B, xi_+- only, at ell_max = 1e6 (converged; at 1e5 they ring)
The truth's IA part:  cs = (gi + ee + bb + cp)[xi],  3x2 step 2 = gi + ee + bb + cp,
3x2 step 3 = the same with the gamma_t rows of gi3 in place of gi. make_data.py adds the
fitter's own GG (and the galaxy terms) to make the data vectors.

    bash ../gbias_ia_test/cocoa_python.sh $PWD/build_truth.py [--tables-only] [--test]
writes data/truth_tables.npz (components, checks) and, unless --tables-only, data/truth_ia.npz.
--test (before every P_dI exists): a snapshot without its direct P_dI takes the data stitch's
pipeline GI (P_hE/b times the z = 1.5 to 3 correction), and the files get the suffix _test.
"""
import json
import os
import sys
import time

import numpy as np
from scipy.interpolate import PchipInterpolator, UnivariateSpline

HERE = os.path.dirname(os.path.abspath(__file__))
CV = os.path.join(HERE, "..")
AN = os.path.join(CV, "..")
RD = os.path.join(AN, "roman_dchi2")
sys.path.insert(0, os.path.join(RD, "cocoa"))
sys.path.insert(0, os.path.join(AN, "tatt_fit"))
sys.path.insert(0, os.path.join(HERE, "eb"))
import pairs_hist as PH                                         # noqa: E402

SO_SIM = os.path.expanduser("~/cocoa/Cocoa/projects/roman_real/interface_sim")
DATA = os.path.expanduser("~/cocoa/Cocoa/projects/roman_real/data")
PGI = os.path.join(AN, "pgi_direct", "data")
TAB = os.path.join(HERE, "tables")                               # sim_IA table files (not committed)
OUTT = os.path.join(HERE, "data", "truth_tables.npz")
OUTX = os.path.join(HERE, "data", "truth_ia.npz")

KS, WIDTH, LA = 0.10, 0.30, (0.02, 0.07)                         # the data stitch
KMID_B, WIDTH_B = 0.2, 0.3                                       # the B taper (variant Cm)
ZD = np.round(np.arange(0.0, 4.0 + 1e-9, 0.025), 4)              # dense z nodes
B1_FLAM = [1.259, 1.345, 1.430, 1.532, 1.665, 1.844, 2.128, 2.959]
NXI, NGT = 1080, 915
ACC = dict(accuracyboost=2.5, integration_accuracy=4, camb_boost=2.0)
TEST = "--test" in sys.argv
if TEST:
    OUTT, OUTX = OUTT.replace(".npz", "_test.npz"), OUTX.replace(".npz", "_test.npz")


def logistic(k, k0, width):
    return 1.0/(1.0 + np.exp(-np.log(k/k0)/width))


def stitch(k, y, err):
    """The data-stitch operator on one measured ratio (or absolute P) y(k) with errors err."""
    la = (k >= LA[0]) & (k <= LA[1])
    sm = k >= 0.05
    j = int(np.searchsorted(k, KS))
    low = np.average(y[la], weights=err[la]**-2.0)
    spl = UnivariateSpline(np.log(k[sm]), y[sm], w=1/err[sm], s=sm.sum())
    w = logistic(k, KS, WIDTH)
    return (1 - w)*low + w*spl(np.log(np.maximum(k, k[j])))


def held(kfrom, y, kto):
    """y(kfrom) on kto, linear in ln k, edge values held outside."""
    return np.interp(np.log(kto), np.log(kfrom), y)


def load_pdi(sn):
    """Direct P_dI (= P_mE) of pgi_direct, folds 1 (k < 1.2) and 4 (k >= 1.2), NGP window
    removed, with its mode-scatter error; as pgi_direct/compare_pgi.py."""
    import fit_tatt_flamingo as F
    ks, P, E = [], [], []
    for fo, lo, hi in ((1, 0.02, 1.2), (4, 1.2, 18.0)):
        d = json.load(open(os.path.join(PGI, f"pgi_sn{sn}_f{fo}.json")))
        k, n = np.array(d["k"]), np.array(d["num"])
        s = (n > 0) & (k >= lo) & (k < hi)
        W2 = F.ngp_w2_avg(k[s], F.BOX_HMPC/(fo*d["ng"]))
        mE, mE2, w = (np.array(d[q])[s] for q in ("mE", "mE2", "w"))
        err = np.sqrt(np.maximum(mE2/w - mE**2, 0)/w)
        ks.append(k[s])
        P.append(mE/W2)
        E.append(err/W2)
    k, P, E = (np.concatenate(a) for a in (ks, P, E))
    i = np.argsort(k)
    return k[i], P[i], E[i]


def catalog(sn, k):
    """Catalog pair power on k: dict SC, SW, DC of (nk, 2) arrays (E, B), as variants.py."""
    h = np.load(os.path.join(HERE, "eb", "data", f"hist{sn}.npz"))
    out = {}
    for name, host, shells in (("SC", 0, slice(0, 6)), ("SW", 0, slice(6, 7)), ("DC", 1, slice(0, 6))):
        out[name] = PH.power(h["a0"][host, shells].sum((0, 1)), h["a4"][host, shells].sum((0, 1)), k)
    return out


def components():
    """Every truth component on the 13 snapshots and the wide grid KW, plus the per-snapshot checks."""
    from cosmolike_xi_ia import KW
    import fit_tatt_flamingo as F
    fits = np.load(os.path.join(RD, "v2", "fits.npz"))
    bdm = np.load(os.path.join(CV, "flam_linb_test", "data", "beta_dm_tables.npz"))
    sns, zs, kd = [int(s) for s in fits["sns"]], fits["zs"], fits["k"][0]
    assert np.allclose(bdm["z"], zs)
    model = F.TATTModel(halofit="takahashi")
    comp = {q: np.zeros((len(sns), len(KW))) for q in ("GI_r", "E_r", "SW_E", "SW_B", "CP_E", "CP_B", "B_sm")}
    grid = {q: np.zeros((len(sns), len(kd))) for q in ("y_gi", "e_gi", "r_gi", "y_E", "e_E", "y_B", "e_B",
                                                       "smE", "smB", "cat_E", "cat_B", "CP_E", "CP_B", "PNL")}
    checks = {}
    wB = logistic(KW, KMID_B, WIDTH_B)
    for s, (sn, z) in enumerate(zip(sns, zs)):
        P = fits["PNL"][s]
        pm = model.Pnl(float(z), kd)
        # GI: direct P_dI over Halofit, stitched
        if os.path.exists(os.path.join(PGI, f"pgi_sn{sn}_f4.json")):
            kg, Pg, Eg = load_pdi(sn)
            assert np.allclose(kg, kd[2:], rtol=0.01), f"sn {sn}: direct P_dI grid is not the spectra's above 0.02"
            pnl_g = model.Pnl(float(z), kg)
            sb = np.sqrt(float(bdm["bary_LS"][s]))
            conv = 1.5/(2*(1 - F.SNAPSHOTS[sn][1]**2))               # distortion -> shear, mu = 0
            y_gi, e_gi = conv*Pg/sb/pnl_g, conv*Eg/sb/pnl_g
        else:
            assert TEST, f"no direct P_dI for sn {sn} (run with --test for a stand-in)"
            dm = np.load(os.path.join(CV, "tatt_minimum", "data", "data_stitch_meas.npz"))
            kg = kd
            y_gi, e_gi = dm["meas"][s, 0]*dm["C_k"][s], dm["meas_err"][s, 0]*np.abs(dm["C_k"][s])
            print(f"   sn {sn}: no direct P_dI, the pipeline stand-in (--test)")
        r_gi = stitch(kg, y_gi, e_gi)
        # E and B: catalog terms exact, smooth remainders stitched
        yE, yB = fits["y"][s, 1], fits["y"][s, 2]
        eE, eB = fits["err"][s, 1], fits["err"][s, 2]
        cd = catalog(sn, kd)
        cat = cd["SC"] + cd["SW"] + cd["DC"]
        smE = stitch(kd, (yE - cat[:, 0])/P, eE/P)
        smB = stitch(kd, yB - cat[:, 1], eB)
        cw = catalog(sn, KW)
        comp["GI_r"][s] = held(kg, r_gi, KW)
        comp["E_r"][s] = held(kd, smE, KW)
        comp["SW_E"][s], comp["SW_B"][s] = cw["SW"][:, 0], cw["SW"][:, 1]
        comp["CP_E"][s] = cw["SC"][:, 0] + cw["DC"][:, 0]
        comp["CP_B"][s] = cw["SC"][:, 1] + cw["DC"][:, 1]
        comp["B_sm"][s] = held(kd, smB, KW)*wB
        y_gi, e_gi, r_gi = (held(kg, a, kd) for a in (y_gi, e_gi, r_gi))     # on kd (the two k < 0.02 points held)
        kg = kd
        for q, v in (("y_gi", y_gi), ("e_gi", e_gi), ("r_gi", r_gi), ("y_E", yE), ("e_E", eE), ("y_B", yB),
                     ("e_B", eB), ("smE", smE), ("smB", smB), ("cat_E", cat[:, 0]), ("cat_B", cat[:, 1]),
                     ("CP_E", cd["SC"][:, 0] + cd["DC"][:, 0]), ("CP_B", cd["SC"][:, 1] + cd["DC"][:, 1]),
                     ("PNL", P)):
            grid[q][s] = v
        # checks: recombination (cat + smooth vs measured), the GI stitch vs the data, P_NL of the two codes
        m = (kd >= 0.1) & (kd <= 10)
        pE = (cat[:, 0] + smE*P - yE)/eE
        pB = (cat[:, 1] + smB - yB)/eB
        pG = (r_gi - y_gi)/e_gi
        mg = (kg >= 0.02) & (kg <= 10)
        checks[f"{z:g}"] = dict(sn=sn, chi2_E=float(np.sum(pE[m]**2)), chi2_B=float(np.sum(pB[m]**2)), n=int(m.sum()),
                                chi2_GI=float(np.sum(pG[mg]**2)), n_GI=int(mg.sum()),
                                pnl_fits_vs_model=float(np.max(np.abs(pm/P - 1))),
                                gi_level=float(r_gi[0]), smB_low=float(smB[0]))
        c = checks[f"{z:g}"]
        print(f"z {z:4.2f} (sn {sn}): recombination chi2 E {c['chi2_E']:.1f}, B {c['chi2_B']:.1f} for {c['n']} points; "
              f"GI stitch vs data chi2 {c['chi2_GI']:.1f}/{c['n_GI']}; P_NL fits vs model {c['pnl_fits_vs_model']:.1e}; "
              f"GI level {r_gi[0]:+.4f}", flush=True)
    return dict(sns=np.array(sns), zs=np.asarray(zs, float), kd=kd, KW=KW, **comp, **{f"g_{q}": v for q, v in grid.items()}), checks


def interp_z(arr, zs, znew):
    """PCHIP in z, independently at every k (arr: (nz, nk))."""
    return PchipInterpolator(zs, arr, axis=0, extrapolate=False)(znew)


def gi3_factor(zt, KW):
    """(A_gI/beta_gm)(z, k) of step 3 (flam_nlb_test), i.e. b_gI/b1, on (zt, KW): ln-linear in k,
    linear in z, held outside (gbias_contamination.beta_on)."""
    sys.path.insert(0, os.path.join(CV, "galaxy_bias"))
    import gbias_contamination as GC
    s3 = np.load(os.path.join(CV, "flam_nlb_test", "data", "fid_dv_flam_nlb.npz"))
    bdm = np.load(os.path.join(CV, "flam_linb_test", "data", "beta_dm_tables.npz"))
    a = np.exp(GC.beta_on({"z": s3["z"], "k": s3["k"], "x": s3["A_gI"]}, "x", zt, KW))
    b = np.exp(GC.beta_on(bdm, "beta_gm", zt, KW))
    return a/b


def tables(c, znodes, pnl):
    """The table sets on the nodes znodes; pnl(z, k) in (Mpc/h)^3."""
    if np.array_equal(znodes, c["zs"]):
        get = {q: c[q] for q in ("GI_r", "E_r", "SW_E", "SW_B", "CP_E", "CP_B", "B_sm")}
    else:
        get = {q: interp_z(c[q], c["zs"], znodes) for q in ("GI_r", "E_r", "SW_E", "SW_B", "CP_E", "CP_B", "B_sm")}
    P = np.array([pnl(z) for z in znodes])
    gi = get["GI_r"]*P
    return dict(gi=gi, ee=get["SW_E"] + get["E_r"]*P, bb=get["SW_B"] + get["B_sm"],
                cpe=get["CP_E"], cpb=get["CP_B"], gi3=gi*gi3_factor(znodes, c["KW"]), P=P)


def flip_b(v):
    """B through the E path: xi_- changes sign; only the xi_+- rows carry a B mode."""
    out = np.zeros_like(v)
    out[:NXI] = v[:NXI]
    out[NXI//2:NXI] *= -1
    return out


def project(c):
    from cosmolike_xi_ia import write_set
    from cosmolike_driver import Cosmolike
    from driver3x2 import Cosmolike3x2
    t0 = time.time()
    cl = Cosmolike3x2(SO_SIM, DATA, lmax=100000, threads=8, **ACC)
    h = cl.h
    pnl = lambda z: cl.PKNL.P(z, c["KW"]*h)*h**3                    # noqa: E731
    sets = {"dense": (ZD, list(range(1000, 1000 + len(ZD)))), "snap": (c["zs"], [int(s) for s in c["sns"]])}
    out, T = {}, {}
    for name, (zn, sn) in sets.items():
        T[name] = t = tables(c, zn, pnl)
        zero = np.zeros_like(t["gi"])

        def run(tag, PdE, PEE):
            d = write_set(os.path.join(TAB, name), tag, sn, PdE, PEE, k=c["KW"])
            cl.use_sim_tables(d, sn, zn, 1)
            v = np.asarray(cl.dv_sim(B1=B1_FLAM))
            print(f"   {name} {tag}: {time.time() - t0:.0f} s", flush=True)
            return v
        x0 = run("zero", zero, zero)
        out[f"{name}_gi"] = run("gi", t["gi"], zero) - x0
        out[f"{name}_ee"] = run("ee", zero, t["ee"]) - x0
        out[f"{name}_bb"] = flip_b(run("bb", zero, t["bb"]) - x0)
        if name == "dense":
            g3 = run("gi3", t["gi3"], zero) - x0
            out["dense_gi3"] = np.zeros_like(g3)
            out["dense_gi3"][NXI:NXI + NGT] = g3[NXI:NXI + NGT]
    # compact pairs, xi_+- only, converged at ell_max = 1e6 (and at 1e5 for the record)
    for L in (100000, 1000000):
        cx = Cosmolike(SO_SIM, DATA, lmax=L, threads=8, **ACC)
        zn, sn = ZD, list(range(1000, 1000 + len(ZD)))
        t = T["dense"]
        zero = np.zeros_like(t["gi"])

        def runx(tag, PEE):
            d = write_set(os.path.join(TAB, f"cp{L:.0e}"), tag, sn, zero, PEE, k=c["KW"])
            cx.use_sim_tables(d, sn, zn, 1)
            v = np.asarray(cx.xi_sim())
            print(f"   compact {L:.0e} {tag}: {time.time() - t0:.0f} s", flush=True)
            return v
        x0 = runx("zero", zero)
        e = runx("cpe", t["cpe"]) - x0
        b = runx("cpb", t["cpb"]) - x0
        b[NXI//2:] *= -1
        out[f"cp_{L:.0e}"] = e + b
    return out, T


def main():
    c, checks = components()
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    if "--tables-only" in sys.argv:
        np.savez(OUTT, **c, checks=json.dumps(checks), about=__doc__)
        print("wrote", OUTT)
        return
    out, T = project(c)
    cp = out["cp_1e+06"]
    pad = np.zeros(NXI + NGT + 120)
    pad[:NXI] = cp
    s2 = out["dense_gi"] + out["dense_ee"] + out["dense_bb"] + pad
    s3 = s2.copy()
    s3[NXI:NXI + NGT] += out["dense_gi3"][NXI:NXI + NGT] - out["dense_gi"][NXI:NXI + NGT]
    snap = out["snap_gi"] + out["snap_ee"] + out["snap_bb"] + pad
    np.savez(OUTT, **c, ZD=ZD, **{f"T_{n}_{q}": v for n, t in T.items() for q, v in t.items()},
             checks=json.dumps(checks), about=__doc__)
    np.savez(OUTX, cs=s2[:NXI], step2_3x2=s2, step3_3x2=s3, snap_3x2=snap, B1=np.array(B1_FLAM),
             **out, acc=json.dumps(ACC), about=__doc__)
    print("wrote", OUTT, OUTX)


if __name__ == "__main__":
    main()

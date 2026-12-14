#!/usr/bin/env python3
"""The data-stitched truth (DS): FLAMINGO down to k_s = 0.1, its own large-scale level below.

S1 (and S1D) take FLAMINGO only above k_t(z) = 0.155 to 0.447 h/Mpc and put the
NLA fit of 0.05 <= k <= 0.3 below it, so the truth is a model (NLA) on the
scales that carry most of the cosmic-shear IA signal. DS moves the stitch down
to where FLAMINGO's measurement becomes noisy and uses no model above it:
    R_DS(k) = [1 - w'(k)] R_LA + w'(k) R_spl(k),
    w' = logistic in ln k at k_s = 0.1 h/Mpc, width 0.30 (S1's width), every z,
with
    R_spl = the smoothing spline of the measured ratios that S1 uses above k_t
            (roman_dchi2/v2/fits.npz "T": P_hE/(b P_NL), (P_EE - N_s)/P_NL with
            N_s the B plateau at 5 to 10 h/Mpc), held below the first measured
            k >= k_s (0.12 h/Mpc) at its value there;
    R_LA  = the measured large-scale level: the inverse-variance mean of the
            measured ratios ("y", mode-scatter errors "err") at
            0.02 <= k <= 0.07 h/Mpc (five grid points), separately for dE and EE.
R_LA is k independent, the shape every IA model takes as k -> 0 (linear
alignment), with its amplitude from the data rather than from a fit of NLA or
TATT over the range where they differ. dE and EE take separate levels, so the
truth's EE/dE^2 at k -> 0 is what FLAMINGO measures (1.0 to 1.4, not forced to 1).
No B mode (as S1D).

GI is corrected to the direct dark-matter measurement with C(k) of
pgi_direct/build_truth.py (rebuilt here; spline in ln k over 0.045 < k < 8,
held outside; z = 1.5, 2, 3, linear in z, held outside): P_GI^DS = R_DS,dE C(k) P_NL.
(S1D uses Cbar, the 0.05 to 0.3 mean of C, on its NLA part because its NLA amplitude
is a 0.05 to 0.3 average; R_LA is a 0.02 to 0.07 average, where C(k) is C(0.045).)
The rebuilt C reproduces correction.npz's S1D ratio (checked).

The data vector, exact in the tables (as tatt_stitch.py):
    d_DS = GG + sum R_GI beta_gm (P_GI^DS/P_GI^S1D) + sum R_II (P_EE^DS/P_EE^S1D).

    bash ../gbias_ia_test/cocoa_python.sh $PWD/data_stitch.py
writes data/fid_dv_data_stitch.npz and data/data_stitch_checks.json, and data/data_stitch_meas.npz (the measured
ratios, their errors and the GI factor C(k) on the 26-point grid, for the figures; --meas-only writes only this file).
--ks X moves the stitch scale to X h/Mpc (everything else fixed, the large-scale level still from 0.02 to 0.07);
for X != 0.1 the three files carry the suffix _ksX (the k_s scan, ks_scan/). --ks-growth X makes the stitch scale
z dependent, k_s(z) = X/D(z) (D = 1 at z = 0, as the cut k_UV = K0/D(z)); suffix _ksDX.
k_s = 0.1 is the fiducial since 2026-12-14 (0.05 before): the FoB is flat in k_s from 0.07 to 0.12 (ks_scan/),
and 0.05 to 0.06 hold the spline at the k = 0.067 point, which sits about 5 percent low at every z.
"""
import json
import os
import sys

import numpy as np
from scipy.interpolate import UnivariateSpline

HERE = os.path.dirname(os.path.abspath(__file__))
CV = os.path.join(HERE, "..")
AN = os.path.join(CV, "..")
RD = os.path.join(AN, "roman_dchi2")
sys.path.insert(0, os.path.join(CV, "flam_linb_test"))
import make_fid_dv as MF                                  # noqa: E402

KS, WIDTH = 0.10, 0.30          # stitch scale [h/Mpc] and logistic width in ln k
LA_RANGE = (0.02, 0.07)         # measured points averaged for the large-scale level
OUT = os.path.join(HERE, "data", "fid_dv_data_stitch.npz")


def tag(ks, growth=False):
    """File suffix of a stitch scale: none for the fiducial constant 0.1."""
    if growth:
        return f"_ksD{ks:g}"
    return "" if abs(ks - KS) < 1e-12 else f"_ks{ks:g}"


def growth_D(z, om=0.306):
    """Linear growth factor of flat LCDM at the fiducial Omega_m (radiation neglected), D(0) = 1:
    D(a) proportional to H(a) int_0^a da' / (a' H(a'))^3."""
    from scipy.integrate import quad

    def d_of(a):
        E = lambda x: np.sqrt(om/x**3 + 1 - om)                       # noqa: E731
        return E(a)*quad(lambda x: 1/(x*E(x))**3, 1e-8, a)[0]
    return np.array([d_of(1/(1 + zz)) for zz in np.atleast_1d(z)])/d_of(1.0)


def to_fine(kd, fine, y):
    return np.interp(np.log(fine), np.log(kd), y)


def direct_correction(ks):
    """C(k, z) of pgi_direct/build_truth.py on the grid ks, for z = 1.5, 2, 3, and their Cbar."""
    R = json.load(open(os.path.join(AN, "pgi_direct", "data", "compare.json")))
    C, CB = [], []
    for sn in ("48", "38", "18"):
        d = R[sn]
        k, y = np.array(d["k"]), 1/np.array(d["pipe"])
        e = np.array(d["epipe"])*y**2
        s = (k > .045) & (k < 8)
        u = UnivariateSpline(np.log(k[s]), y[s], w=1/np.hypot(e[s], .003), k=3, s=float(s.sum()))
        C.append(u(np.log(np.clip(ks, k[s][0], k[s][-1]))))
        f = (k > .05) & (k < .3)
        CB.append(float((y[f]/e[f]**2).sum()/(1/e[f]**2).sum()))
    return np.array(C), np.array(CB)


def at_z(z, arr):
    """Linear in z between 1.5, 2, 3, held outside (build_truth.py)."""
    zz = np.clip(z, 1.5, 3.0)
    wz = np.array([np.interp(zz, [1.5, 2.0, 3.0], np.eye(3)[i]) for i in range(3)])
    return np.tensordot(wz, arr, axes=1)


def main(ks=KS, growth=False):
    out = OUT.replace(".npz", tag(ks, growth) + ".npz")
    fits = np.load(os.path.join(RD, "v2", "fits.npz"))
    st = np.load(os.path.join(RD, "v3", "stitched_truths.npz"))
    base = np.load(os.path.join(RD, "v9", "ia_base_S1D.npz"))
    corr = np.load(os.path.join(AN, "pgi_direct", "data", "correction.npz"))
    dd = np.load(os.path.join(CV, "flam_linb_test", "data", "fid_dv_flam_linb_dd.npz"))
    zs, fine, kd = base["zs"], base["fine"], st["k"]
    assert np.allclose(zs, st["zs"]) and np.allclose(fits["k"][0], kd) and np.allclose(fits["zs"], zs)
    Cgrid, CB = direct_correction(kd)

    # check: the rebuilt C gives back S1D's GI ratio
    R1 = st["R_S1"]
    rb = np.array([to_fine(kd, fine, ((1 - st["w"][s])*R1[s, 0, 0]*at_z(z, CB)
                                      + (R1[s, 0] - (1 - st["w"][s])*R1[s, 0, 0])*at_z(z, Cgrid))/R1[s, 0])
                   for s, z in enumerate(zs)])
    c_check = float(np.max(np.abs(rb - corr["ratio"])))
    print(f"rebuilt S1D GI ratio vs correction.npz: max |diff| {c_check:.1e}")
    assert c_check < 1e-8

    y, err, T, b, P, Ns = fits["y"], fits["err"], fits["T"], fits["b"], fits["PNL"], fits["Ns_true"]
    ks_z = ks/growth_D(zs) if growth else np.full(len(zs), ks)          # stitch scale at each snapshot
    print("k_s(z):", " ".join(f"{z:g}:{q:.3f}" for z, q in zip(zs, ks_z)))
    W = 1/(1 + np.exp(-(np.log(kd)[None, :] - np.log(ks_z)[:, None])/WIDTH))
    sel = (kd >= LA_RANGE[0]) & (kd <= LA_RANGE[1])
    gi_f, ee_f, R_DS, R_LA, R_LA_err, MEAS, MERR, CK = [], [], [], [], [], [], [], []
    for s, z in enumerate(zs):
        meas = np.array([y[s, 0]/(b[s]*P[s]), (y[s, 1] - Ns[s])/P[s]])
        merr = np.array([err[s, 0]/(b[s]*P[s]), err[s, 1]/P[s]])
        iv = 1/merr[:, sel]**2
        la = (meas[:, sel]*iv).sum(1)/iv.sum(1)
        la_e = 1/np.sqrt(iv.sum(1))
        spl = np.array([T[s, 0]/(b[s]*P[s]), (T[s, 1] - Ns[s])/P[s]])
        w = W[s]
        m05 = kd >= ks_z[s] - 1e-9
        j05 = int(np.argmax(m05))
        spl = np.where(m05[None, :], spl, spl[:, j05:j05 + 1])          # held below the first grid k >= k_s
        r = (1 - w)[None, :]*la[:, None] + w[None, :]*spl
        R_DS.append(r)
        MEAS.append(meas)
        MERR.append(merr)
        CK.append(at_z(z, Cgrid))
        R_LA.append(la)
        R_LA_err.append(la_e)
        gi_ds = r[0]*at_z(z, Cgrid)                                     # P_GI^DS / P_NL
        ok = kd <= 10.0                                                  # the tents end at 10 h/Mpc
        gi_f.append(to_fine(kd, fine, gi_ds/R1[s, 0])/corr["ratio"][s])  # P_GI^DS / P_GI^S1D
        ee_f.append(to_fine(kd[ok], fine, (r[1]/R1[s, 1])[ok]))
    gi_f, ee_f, R_DS, R_LA, R_LA_err = map(np.array, (gi_f, ee_f, R_DS, R_LA, R_LA_err))
    np.savez(os.path.join(HERE, "data", f"data_stitch_meas{tag(ks, growth)}.npz"), k=kd, zs=zs, meas=np.array(MEAS), meas_err=np.array(MERR),
             C_k=np.array(CK), C1=st["C1"], R_LA=R_LA, R_LA_err=R_LA_err, la_range=np.array(LA_RANGE), ks=ks_z if growth else ks)
    if "--meas-only" in sys.argv:
        return
    assert np.all(R_DS[:, 0, kd <= 10] < 0) and np.all(R_DS[:, 1, kd <= 10] > 0)

    beta = np.exp(MF.GC.beta_on(np.load(MF.BETA), "beta_gm", zs, fine))
    gg = dd["base_cs"] - base["xi_ia"]
    d = gg + np.einsum("sj,sjn->n", beta*gi_f, base["R_GI"]) + np.einsum("sj,sjn->n", ee_f, base["R_II"])
    cov = np.load(os.path.join(RD, "cocoa", "analysis", "cov_example1_xi.npy"))
    d0 = gg + np.einsum("sj,sjn->n", beta, base["R_GI"]) + base["R_II"].sum((0, 1))     # all factors 1
    clos = float(np.max(np.abs(d0 - dd["cs"])/np.sqrt(np.diag(cov))))
    print(f"closure (factors 1 give the step-2 rerun data): max |diff|/sigma {clos:.1e}")
    assert clos < 1e-6

    m = np.load(os.path.join(RD, "cocoa", "run", "cosmolike_xi_ia.npz"))
    masks = {round(float(k), 4): mk.astype(bool) for k, mk in zip(m["K_n1"], m["masks_n1"])}
    C1 = st["C1"]
    checks = dict(c_rebuild=c_check, closure_sigma=clos, change={},
                  la_over_nla={f"{z:g}": dict(dE=float(-R_LA[s, 0]/C1[s]), dE_err=float(R_LA_err[s, 0]/C1[s]),
                                              EE=float(R_LA[s, 1]/C1[s]**2), EE_err=float(R_LA_err[s, 1]/C1[s]**2))
                               for s, z in enumerate(zs)})
    for K in (0.2, 0.3, 0.4, 0.5, 0.6, 0.8):
        mk = masks[K]
        L = np.linalg.inv(np.linalg.cholesky(cov[np.ix_(mk, mk)]))
        e = L @ (d - dd["cs"])[mk]
        checks["change"][f"{K:g}"] = dict(chi2=float(e @ e))
        print(f"K0 {K:g}: DS - NLA-stitched data inside the cut: chi2 {e @ e:.2f}")
    for s, z in enumerate(zs):
        q = checks["la_over_nla"][f"{z:g}"]
        print(f"z {z:4.2f}: large-scale level / NLA stitch: dE {q['dE']:.3f} +- {q['dE_err']:.3f}, "
              f"EE {q['EE']:.3f} +- {q['EE_err']:.3f}")
    R1f = np.array([[to_fine(kd, fine, R1[s, i]) for i in (0, 1)] for s in range(len(zs))])
    gi_s1d = R1f[:, 0]*corr["ratio"]
    np.savez(out, ks=ks_z if growth else ks, cs=d, gg=gg, zs=zs, fine=fine, beta_gm=beta, k_s1=kd, w=W if growth else W[0], R_DS=R_DS, R_LA=R_LA, R_LA_err=R_LA_err,
             R_GI_S1D=gi_s1d*beta, R_EE_S1D=R1f[:, 1], R_GI_DS=gi_s1d*gi_f*beta, R_EE_DS=R1f[:, 1]*ee_f,
             checks=json.dumps(checks), about=__doc__)
    json.dump(checks, open(os.path.join(HERE, "data", f"data_stitch_checks{tag(ks, growth)}.json"), "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    if "--ks-growth" in sys.argv:
        main(float(sys.argv[sys.argv.index("--ks-growth") + 1]), growth=True)
    else:
        main(float(sys.argv[sys.argv.index("--ks") + 1]) if "--ks" in sys.argv else KS)

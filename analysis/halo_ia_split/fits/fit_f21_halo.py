#!/usr/bin/env python3
"""F21 halo model fitted term by term to the measured 1-halo and 2-halo IA
spectra of FLAMINGO L1_m8 (spectra/halo_split_data.npz, from halo shuffling).

2-halo term (F21 NLA for the 2-halo part, on the 2-halo matter power only, no
windows), fitted to the measured 2-halo spectra:
    P_hE^2h = -b_1 A1 F P_mm^2h,   P_EE^2h = (A1 F)^2 P_mm^2h,   P_BB^2h = 0
    P_mm^2h = I1m(k)^2 P_lin (model/f21_galaxy_tables.npz), F = c1rhocrit Om / D(z),
    b_1 = sqrt(<P_hh^2h / P_mm^2h>) over 0.03 <= k <= 0.1 (measured, fixed).
  samples: full (one A1), centrals and satellites separately (A1c, A1s).
  Comparison variants, numbers only: "NL", the full nonlinear P_NL (F21 as
  published, without windows); "hh", the measured 2-halo galaxy clustering
  power P_hh^2h / b_1^2 in place of P_mm^2h (full sample).
1-halo term (F21 radial satellites against the galaxy density, no windows),
fitted to the measured 1-halo spectra:
    P_hE^1h = -a_1h [S_gI^cs + S_gI^ss](a_1h),  P_EE^1h = a_1h^2 S_II(a_1h) + W,  P_BB^1h = W
  (W: white E = B close-pair term, not in F21, free); full sample, and
  satellites only (tables / f_s, / f_s^2). Centrals' 1-halo spectra are
  compared with zero (F21 has no central 1-halo term).
Sum: P = 2h(A1) + 1h(a_1h, W), each fitted at the same k_max, against the
full-sample spectra (no refit), next to the HMc+alpha direct fit (REF) of
split_fits.json on the same data.

    ~/cocoa/Cocoa/.local/bin/python fit_f21_halo.py > f21_halo_log.txt   (about a minute)
Writes f21_halo_fits.json.
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import chi2 as chi2_dist

HERE = os.path.dirname(os.path.abspath(__file__))
TOP = os.path.dirname(HERE)
sys.path.insert(0, os.path.expanduser("~/cocoa/ia_mismodeling/analysis/tatt_fit"))
import fit_tatt_flamingo as F  # noqa: E402

KMIN = 0.05
KB = (0.03, 0.10)
PROBES = ("hE", "EE", "BB")


def interp_a(T, a, la):
    x = np.log(max(a, 1e-6))
    j = int(np.clip(np.searchsorted(la, x), 1, la.size - 1))
    w = np.clip((x - la[j - 1])/(la[j] - la[j - 1]), 0, 1)
    return T[j - 1]*(1 - w) + T[j]*w


def lsq(resid, x0, lo, hi, starts=None):
    best = None
    for s in (starts or [x0]):
        r = least_squares(resid, np.clip(s, lo + 1e-12, hi - 1e-12), bounds=(lo, hi), x_scale="jac")
        if best is None or r.cost < best.cost:
            best = r
    x = best.x
    atb = (x - lo < 1e-3*(hi - lo)) | (hi - x < 1e-3*(hi - lo))
    J = best.jac[:, ~atb]
    sig = np.full(len(x), np.nan)
    if J.size:
        sig[~atb] = np.sqrt(np.clip(np.diag(np.linalg.pinv(J.T@J)), 0, None))
    return x, sig, atb, float(2*best.cost), best.fun


def main():
    D = np.load(os.path.join(TOP, "spectra", "halo_split_data.npz"))
    T = np.load(os.path.join(TOP, "model", "f21_galaxy_tables.npz"))
    SF = json.load(open(os.path.join(HERE, "split_fits.json")))
    kgrid = np.array(SF["kgrid"])
    model = F.TATTModel(halofit="takahashi")
    la = np.log(np.maximum(T["a_grid"], 1e-6))
    out = dict(about=__doc__.split("\n\n")[0], kgrid=kgrid.tolist(), kmin=KMIN, nshuf=int(D["nshuf"]), snaps=[])
    for i, z in enumerate(D["zs"]):
        z = float(z)
        k = D["k"][i]
        assert np.allclose(k, T["k"])
        Fz = model.cosmo["Om"]*F.C1RHOCRIT/model.D(z)
        p2h, pnl = T["Pmm2h"][i], D["PNL"][i]
        fs_hod = float(T["fs"][i])
        mb = (k >= KB[0]) & (k <= KB[1])
        b1 = float(np.sqrt(np.mean(D["hh_2h"][i][mb]/p2h[mb])))
        b1_nl = float(np.sqrt(np.mean(D["hh_2h"][i][mb]/pnl[mb])))
        data = {"full": (D["full_2h"][i], D["full_2h_err"][i]),
                "cen": (np.array([D[q + "_2h"][i] for q in ("hEc", "EcEc", "BcBc")]),
                        np.array([D[q + "_2h_err"][i] for q in ("hEc", "EcEc", "BcBc")])),
                "sat": (np.array([D[q + "_2h"][i] for q in ("hEs", "EsEs", "BsBs")]),
                        np.array([D[q + "_2h_err"][i] for q in ("hEs", "EsEs", "BsBs")]))}
        d1 = {"full": (D["full_1h"][i], D["full_1h_err"][i]),
              "sat": (np.array([D[q + "_1h"][i] for q in ("hEs", "EsEs", "BsBs")]),
                      np.array([D[q + "_1h_err"][i] for q in ("hEs", "EsEs", "BsBs")]))}
        cen1 = np.array([D[q + "_1h"][i] for q in ("hEc", "EcEc", "BcBc")])
        cen1e = np.array([D[q + "_1h_err"][i] for q in ("hEc", "EcEc", "BcBc")])
        Scs, Sss, SII = T["SgI_cs"][i], T["SgI_ss"][i], T["SII"][i]

        phh2 = D["hh_2h"][i]/b1**2

        def m2h(A1, P):
            bb = b1_nl if P is pnl else b1
            return np.array([-bb*A1*Fz*P, (A1*Fz)**2*P, 0*k])

        def m1h(a1h, W, norm=1.0):
            sg = interp_a(Scs + Sss, a1h, la)/norm
            si = interp_a(SII, a1h, la)/norm**2
            return np.array([-a1h*sg, a1h**2*si + W, 0*k + W])

        rec = dict(z=z, sn=int(D["sns"][i]), b1=b1, b1_hod=float(T["bg"][i]), b1_nl=b1_nl, Fz=Fz,
                   fit2h={}, fit2h_nl={}, fit2h_hh={}, fit1h={}, sum=[], cen1h_chi2_zero=[])
        for nm in data:
            rec["fit2h"][nm], rec["fit2h_nl"][nm], rec["fit2h_hh"][nm] = [], [], []
        for nm in d1:
            rec["fit1h"][nm] = []
        for kmax in kgrid:
            m = (k >= KMIN) & (k <= kmax*(1 + 1e-9))
            for nm, (y, e) in data.items():
                for tag, P in (("fit2h", p2h), ("fit2h_nl", pnl), ("fit2h_hh", phh2)):
                    if tag == "fit2h_hh" and nm != "full":
                        continue
                    x, s, atb, c2, fun = lsq(lambda p: ((y - m2h(p[0], P))/e)[:, m].ravel(),
                                             [4.0], np.array([-5.0]), np.array([30.0]))
                    nu = int(3*m.sum() - 1)
                    per = [float(np.sum((((y - m2h(x[0], P))/e)[j][m])**2)) for j in range(3)]
                    rec[tag][nm].append(dict(A1=float(x[0]), A1_err=float(s[0]), chi2=c2, nu=nu, per_probe=per,
                                             p=float(chi2_dist.sf(c2, nu)) if nu > 0 else 1.0))
            for nm, (y, e) in d1.items():
                norm = fs_hod if nm == "sat" else 1.0
                wsc = float(np.max(np.abs(y[2][(k > 3) & (k < 9)]))) + 1e-6
                x, s, atb, c2, fun = lsq(lambda p: ((y - m1h(p[0], p[1], norm))/e)[:, m].ravel(),
                                         [0.05, 0.0], np.array([0.0, -2*wsc]), np.array([3.0, 5*wsc]),
                                         starts=[[a, 0.0] for a in (1e-3, 0.01, 0.05, 0.2, 1.0)])
                nu = int(3*m.sum() - 2)
                per = [float(np.sum((((y - m1h(x[0], x[1], norm))/e)[j][m])**2)) for j in range(3)]
                rec["fit1h"][nm].append(dict(a1h=float(x[0]), a1h_err=float(s[0]), W=float(x[1]), W_err=float(s[1]),
                                             at_bound=atb.tolist(), chi2=c2, nu=nu, per_probe=per,
                                             p=float(chi2_dist.sf(c2, nu)) if nu > 0 else 1.0))
            rec["cen1h_chi2_zero"].append([float(np.sum(((cen1[j]/cen1e[j])[m])**2)) for j in range(3)])
            f2 = rec["fit2h"]["full"][-1]
            f1 = rec["fit1h"]["full"][-1]
            tot = m2h(f2["A1"], p2h) + m1h(f1["a1h"], f1["W"])
            r = ((D["full"][i] - tot)/D["full_err"][i])[:, m]
            jj = len(rec["sum"])
            ref = SF["snaps"][i]["fits"]["REF"][jj]
            rec["sum"].append(dict(chi2=float(np.sum(r**2)), n=int(r.size), per_probe=[float(np.sum(q**2)) for q in r],
                                   ref_chi2=ref["chi2"], ref_nu=ref["nu"]))
        out["snaps"].append(rec)
    with open(os.path.join(HERE, "f21_halo_fits.json"), "w") as fh:
        json.dump(out, fh, indent=1)

    # printout
    sel = [int(np.argmin(np.abs(kgrid - v))) for v in (0.29, 0.52, 0.94, 1.69, 3.04)]
    for rec in out["snaps"]:
        print(f"\n=== z = {rec['z']:.1f}: b1 (P_hh^2h/P_mm^2h) {rec['b1']:.3f}, HOD b_g {rec['b1_hod']:.3f}, b1 on P_NL {rec['b1_nl']:.3f}")
        for j in sel:
            kx = kgrid[j]
            s = "  ".join(f"{nm} A1 {rec['fit2h'][nm][j]['A1']:.2f}+-{rec['fit2h'][nm][j]['A1_err']:.2f} "
                          f"chi2 {rec['fit2h'][nm][j]['chi2']:.1f}/{rec['fit2h'][nm][j]['nu']}" for nm in ("full", "cen", "sat"))
            print(f"  k_max {kx:.2f}  2h on P_mm^2h: {s}")
            fn = rec["fit2h_nl"]["full"][j]
            fh = rec["fit2h_hh"]["full"][j]
            print(f"                2h on P_hh^2h/b1^2 (full): A1 {fh['A1']:.2f} chi2 {fh['chi2']:.1f}/{fh['nu']}")
            print(f"                2h on P_NL (full): A1 {fn['A1']:.2f} chi2 {fn['chi2']:.1f}/{fn['nu']}; "
                  f"per probe P_mm^2h {np.round(rec['fit2h']['full'][j]['per_probe'], 1)} P_NL {np.round(fn['per_probe'], 1)}")
            for nm in ("full", "sat"):
                f1 = rec["fit1h"][nm][j]
                print(f"                1h {nm}: a1h {f1['a1h']:.4f}+-{f1['a1h_err']:.4f}{'[B]' if f1['at_bound'][0] else ''} "
                      f"W {f1['W']:.4f} chi2 {f1['chi2']:.1f}/{f1['nu']} per probe {np.round(f1['per_probe'], 1)}")
            c0 = rec["cen1h_chi2_zero"][j]
            sm = rec["sum"][j]
            print(f"                centrals' 1h against zero: chi2 hE {c0[0]:.1f} EE {c0[1]:.1f} BB {c0[2]:.1f} (N_k {sm['n']//3});"
                  f"  SUM vs full: chi2 {sm['chi2']:.1f}/{sm['n']} per probe {np.round(sm['per_probe'], 1)};  REF {sm['ref_chi2']:.1f}/{sm['ref_nu']}")
    print("\nSummed over the five snapshots, chi2/N of 2h+1h vs full | REF (HMc+alpha direct):")
    for j, kx in enumerate(kgrid):
        if j == 0:
            continue
        n = sum(r["sum"][j]["n"] for r in out["snaps"])
        c = sum(r["sum"][j]["chi2"] for r in out["snaps"])
        cr = sum(r["sum"][j]["ref_chi2"] for r in out["snaps"])
        c2 = sum(r["fit2h"]["full"][j]["chi2"] for r in out["snaps"])
        n2 = sum(r["fit2h"]["full"][j]["nu"] for r in out["snaps"])
        c2n = sum(r["fit2h_nl"]["full"][j]["chi2"] for r in out["snaps"])
        c2h = sum(r["fit2h_hh"]["full"][j]["chi2"] for r in out["snaps"])
        c1 = sum(r["fit1h"]["full"][j]["chi2"] for r in out["snaps"])
        n1 = sum(r["fit1h"]["full"][j]["nu"] for r in out["snaps"])
        print(f"  k_max {kx:5.2f}: sum {c/n:6.2f}  REF {cr/n:6.2f}   [2h fit chi2/nu P_mm^2h {c2/n2:6.2f}, P_NL {c2n/n2:6.2f}, P_hh^2h {c2h/n2:6.2f};"
              f" 1h fit chi2/nu {c1/n1:6.2f}]")


if __name__ == "__main__":
    main()

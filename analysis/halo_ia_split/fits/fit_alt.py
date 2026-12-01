#!/usr/bin/env python3
"""The earlier halo models, term by term, against the measured 2-halo and
1-halo IA spectra of FLAMINGO L1_m8 (spectra/halo_split_data.npz).

2-halo candidates (fitted to the measured 2-halo part; samples full, cen, sat):
  mm2h   F21 NLA on P_mm^2h = I1^2 P_lin:  GI = -b1 A1 F I1^2 P_lin, II = (A1 F)^2 I1^2 P_lin
  HMc    the strict halo model (v6): GI = -b1 A1 F I1 P_lin, II = (A1 F)^2 P_lin
  alpha  HMc + a share alpha of the nonlinear power (HMc+alpha, NLA form):
         GI = -b1 A1 F [I1 P_lin + alpha (P_NL - I1 P_lin)], II = (A1 F)^2 [P_lin + alpha (P_NL - P_lin)]
  betaNL nonlinear halo bias (Mead & Verde 2021; Dark Emulator; analysis/halo_nlbias
         nlbias_tables.npz), galaxy density and bias-weighted shape kernel, no b1:
         GI = -A1 F P_lin [b_g(k) + I^beta_gc(k)], II = (A1 F)^2 P_lin [1 + I^beta_cc(k)]
  TATT   TATT on P_NL with b1 (fit_tatt_flamingo kernels), reference
  hh2h   the measured 2-halo galaxy clustering P_hh^2h / b1^2 in place of P_mm^2h (empirical ceiling)
  P_BB^2h = 0 except TATT. b1 = sqrt(<P_hh^2h / (I1^2 P_lin)>) at 0.03 <= k <= 0.1.
  Check without free parameters: P_hh^2h against P_lin [b_g(k)^2 + I^beta_gg] (betaNL) and b1^2 I1^2 P_lin.
1-halo candidates (fitted to the measured 1-halo part of the full sample):
  F21W   F21 radial satellites + white E = B term W:  GI = -a1h S_gI, II = a1h^2 S_II + W, BB = W
  coh    F21 radial + the HMcs/HMc coherent terms, no W: GI = -a1h S_gI - a_c Pc_g,
         EE = a1h^2 S_II + a_c a_s Pcs + a_s^2 Pss, BB = a_c a_s Pcs + a_s^2 Pss  (a_c <= 1, a_s <= 2)
  cohW   coh + W
Sum: best 2-halo + best 1-halo, each at the same k_max, against the full sample (no
refit), next to REF (HMc+alpha fitted directly, 7 parameters, split_fits.json).

    ~/cocoa/Cocoa/.local/bin/python fit_alt.py > fit_alt_log.txt   (about 2 minutes)
Writes fit_alt.json.
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import chi2 as chi2_dist

HERE = os.path.dirname(os.path.abspath(__file__))
TOP = os.path.dirname(HERE)
CLONE = os.path.expanduser("~/cocoa/.claude/worktrees/online-env-code-dev-16edd0/ia_mismodeling/analysis")
V6 = os.path.join(CLONE, "roman_dchi2", "v6")
NLB = os.path.join(CLONE, "halo_nlbias", "nlbias_tables.npz")
sys.path.insert(0, os.path.expanduser("~/cocoa/ia_mismodeling/analysis/tatt_fit"))
import fit_tatt_flamingo as F  # noqa: E402

KMIN = 0.05
KB = (0.03, 0.10)
M2H = ("mm2h", "HMc", "alpha", "betaNL", "TATT", "hh2h")
M1H = ("F21W", "coh", "cohW")
NPAR2 = {"mm2h": 1, "HMc": 1, "alpha": 2, "betaNL": 1, "TATT": 3, "hh2h": 1}


def cut_rule(ps, kg):
    ok = [p >= 0.05 for p in ps]
    for j in range(len(ok) - 1):
        if not ok[j] and not ok[j + 1]:
            return float(kg[j - 1]) if j > 0 else float("nan")
    return float(kg[-1])


def lsq(resid, lo, hi, starts):
    best = None
    for s in starts:
        r = least_squares(resid, np.clip(np.array(s, float), lo + 1e-9*(hi - lo), hi - 1e-9*(hi - lo)),
                          bounds=(lo, hi), x_scale="jac", max_nfev=500)
        if best is None or r.cost < best.cost:
            best = r
    x = best.x
    atb = (x - lo < 1e-3*(hi - lo)) | (hi - x < 1e-3*(hi - lo))
    sig = np.full(len(x), np.nan)
    J = best.jac[:, ~atb]
    if J.size:
        sig[~atb] = np.sqrt(np.clip(np.diag(np.linalg.pinv(J.T@J)), 0, None))
    return x, sig, atb, float(2*best.cost)


def interp_a(T, a, la):
    x = np.log(max(a, 1e-6))
    j = int(np.clip(np.searchsorted(la, x), 1, la.size - 1))
    w = np.clip((x - la[j - 1])/(la[j] - la[j - 1]), 0, 1)
    return T[j - 1]*(1 - w) + T[j]*w


def main():
    D = np.load(os.path.join(TOP, "spectra", "halo_split_data.npz"))
    T = np.load(os.path.join(TOP, "model", "f21_galaxy_tables.npz"))
    NL = np.load(NLB)
    CT = np.load(os.path.join(V6, "halo_central_tables.npz"))
    SC = np.load(os.path.join(V6, "halo_satcoh_tables.npz"))
    SF = json.load(open(os.path.join(HERE, "split_fits.json")))
    kg = np.array(SF["kgrid"])
    model = F.TATTModel(halofit="takahashi")
    la = np.log(np.maximum(T["a_grid"], 1e-6))
    out = dict(about=__doc__.split("\n\n")[0], kgrid=kg.tolist(), kmin=KMIN, snaps=[])
    for i, z in enumerate(D["zs"]):
        z = float(z)
        k = D["k"][i]
        jn = int(np.argmin(np.abs(NL["zs"] - z)))
        assert abs(NL["zs"][jn] - z) < 1e-6
        idn = np.searchsorted(NL["k"], k)
        assert np.allclose(NL["k"][idn], k, rtol=1e-4)
        t6 = int(np.argmin(np.abs(CT["zs"] - z)))
        id6 = np.searchsorted(CT["k_all"], k)
        assert np.allclose(CT["k_all"][id6], k, rtol=1e-4) and abs(SC["zs"][t6] - z) < 1e-6
        Fz = model.cosmo["Om"]*F.C1RHOCRIT/model.D(z)
        plin = T["Plin"][i]
        I1 = T["I1m"][i]
        pnl = D["PNL"][i]
        mb = (k >= KB[0]) & (k <= KB[1])
        b1 = float(np.sqrt(np.mean(D["hh_2h"][i][mb]/(I1**2*plin)[mb])))
        pl_nl = NL["Plin"][jn][idn]
        gi_beta = pl_nl*(NL["bg_k"][jn][idn] + NL["Ib_gc"][jn][idn])
        ii_beta = pl_nl*(1 + NL["Ib_cc"][jn][idn])
        hh_beta = pl_nl*(NL["bg_k"][jn][idn]**2 + NL["Ib_gg"][jn][idn])
        kern = model.kernels(z, k)
        phh2 = D["hh_2h"][i]/b1**2
        pcg, pcs, pss = CT["Pc_g"][t6][id6], SC["Pcs"][t6][id6], SC["Pss"][t6][id6]
        Scs, Sss, SII = T["SgI_cs"][i], T["SgI_ss"][i], T["SII"][i]

        def m2(mdl, x):
            z0 = 0*k
            if mdl == "mm2h":
                P = I1**2*plin
                return np.array([-b1*x[0]*Fz*P, (x[0]*Fz)**2*P, z0])
            if mdl == "HMc":
                return np.array([-b1*x[0]*Fz*I1*plin, (x[0]*Fz)**2*plin, z0])
            if mdl == "alpha":
                a1, al = x
                return np.array([-b1*a1*Fz*(I1*plin + al*(pnl - I1*plin)), (a1*Fz)**2*(plin + al*(pnl - plin)), z0])
            if mdl == "betaNL":
                return np.array([-x[0]*Fz*gi_beta, (x[0]*Fz)**2*ii_beta, z0])
            if mdl == "hh2h":
                return np.array([-b1*x[0]*Fz*phh2, (x[0]*Fz)**2*phh2, z0])
            pr = model.predict(z, k, x[0], x[1], x[2], 1.0, K=kern, PNL=pnl, Ns=0.0)
            return np.array([b1*pr["dE"], pr["EE"], pr["BB"]])

        b2 = {"mm2h": ([-5], [30]), "HMc": ([-5], [30]), "alpha": ([-5, -1], [30, 2]), "betaNL": ([-5], [30]),
              "hh2h": ([-5], [30]), "TATT": ([-5, -10, -5], [30, 10, 5])}
        s2 = {"mm2h": [[4.0]], "HMc": [[4.0]], "betaNL": [[4.0]], "hh2h": [[4.0]],
              "alpha": [[4.0, a] for a in (0.0, 0.5, 1.0)], "TATT": [[4.0, a2, bt] for a2 in (-1, 0, 1) for bt in (0, 0.5)]}

        def m1(mdl, x):
            a1h = x[0]
            sg = interp_a(Scs + Sss, a1h, la)
            si = interp_a(SII, a1h, la)
            if mdl == "F21W":
                w = x[1]
                return np.array([-a1h*sg, a1h**2*si + w, 0*k + w])
            ac, as_ = x[1], x[2]
            w = x[3] if mdl == "cohW" else 0.0
            coh = ac*as_*pcs + as_**2*pss
            return np.array([-a1h*sg - ac*pcg, a1h**2*si + coh + w, coh + w])

        d2 = {"full": (D["full_2h"][i], D["full_2h_err"][i]),
              "cen": (np.array([D[q + "_2h"][i] for q in ("hEc", "EcEc", "BcBc")]),
                      np.array([D[q + "_2h_err"][i] for q in ("hEc", "EcEc", "BcBc")])),
              "sat": (np.array([D[q + "_2h"][i] for q in ("hEs", "EsEs", "BsBs")]),
                      np.array([D[q + "_2h_err"][i] for q in ("hEs", "EsEs", "BsBs")]))}
        y1, e1 = D["full_1h"][i], D["full_1h_err"][i]
        wsc = float(np.max(np.abs(y1[2][(k > 3) & (k < 9)]))) + 1e-6
        b1h = {"F21W": ([0, -2*wsc], [3, 5*wsc]), "coh": ([0, 0, 0], [3, 1, 2]), "cohW": ([0, 0, 0, -2*wsc], [3, 1, 2, 5*wsc])}
        s1h = {"F21W": [[a, 0.0] for a in (1e-3, 0.01, 0.05, 0.2)],
               "coh": [[a, ac, as_] for a in (0.01, 0.05) for ac in (0.1, 0.9) for as_ in (0.05, 0.3, 1.0)],
               "cohW": [[a, ac, as_, 0.0] for a in (0.01, 0.05) for ac in (0.1, 0.9) for as_ in (0.05, 0.3)]}
        mh = (k > 0.04) & (k < 2.5)
        rec = dict(z=z, sn=int(D["sns"][i]), b1=b1, hh_check=dict(
            k=k[mh].tolist(), betaNL=(D["hh_2h"][i]/hh_beta)[mh].tolist(), lin=(D["hh_2h"][i]/(b1**2*I1**2*plin))[mh].tolist()),
            fit2={m: {s: [] for s in d2} for m in M2H}, fit1={m: [] for m in M1H}, sum={}, ref=[])
        for kmax in kg:
            m = (k >= KMIN) & (k <= kmax*(1 + 1e-9))
            for mdl in M2H:
                for smp, (y, e) in d2.items():
                    lo, hi = (np.array(v, float) for v in b2[mdl])
                    x, sig, atb, c2 = lsq(lambda p: ((y - m2(mdl, p))/e)[:, m].ravel(), lo, hi, s2[mdl])
                    nu = int(3*m.sum() - NPAR2[mdl])
                    rec["fit2"][mdl][smp].append(dict(x=x.tolist(), sig=sig.tolist(), at_bound=atb.tolist(), chi2=c2, nu=nu,
                                                      p=float(chi2_dist.sf(c2, nu)) if nu > 0 else 1.0))
            for mdl in M1H:
                lo, hi = (np.array(v, float) for v in b1h[mdl])
                x, sig, atb, c2 = lsq(lambda p: ((y1 - m1(mdl, p))/e1)[:, m].ravel(), lo, hi, s1h[mdl])
                nu = int(3*m.sum() - len(x))
                rec["fit1"][mdl].append(dict(x=x.tolist(), sig=sig.tolist(), at_bound=atb.tolist(), chi2=c2, nu=nu,
                                             p=float(chi2_dist.sf(c2, nu)) if nu > 0 else 1.0))
            jj = len(rec["ref"])
            rec["ref"].append(SF["snaps"][i]["fits"]["REF"][jj]["chi2"])
            for c2m in ("betaNL", "alpha", "mm2h"):
                for c1m in M1H:
                    tot = m2(c2m, rec["fit2"][c2m]["full"][-1]["x"]) + m1(c1m, rec["fit1"][c1m][-1]["x"])
                    r = ((D["full"][i] - tot)/D["full_err"][i])[:, m]
                    rec["sum"].setdefault(f"{c2m}+{c1m}", []).append(dict(chi2=float(np.sum(r**2)), n=int(r.size)))
        for mdl in M2H:
            rec[f"cut2_{mdl}"] = {s: cut_rule([q["p"] for q in rec["fit2"][mdl][s]], kg) for s in d2}
        for mdl in M1H:
            rec[f"cut1_{mdl}"] = cut_rule([q["p"] for q in rec["fit1"][mdl]], kg)
        out["snaps"].append(rec)
    with open(os.path.join(HERE, "fit_alt.json"), "w") as fh:
        json.dump(out, fh, indent=1)

    J = {v: int(np.argmin(np.abs(kg - v))) for v in (0.16, 0.29, 0.52, 0.94, 1.69)}
    print("P_hh^2h check (no free parameter): measured / betaNL prediction and / b1^2 I1^2 P_lin")
    for r in out["snaps"]:
        print(f"  z {r['z']:.1f}  k {np.round(r['hh_check']['k'], 2)}")
        print(f"     betaNL {np.round(r['hh_check']['betaNL'], 2)}")
        print(f"     linear {np.round(r['hh_check']['lin'], 2)}")
    print("\nGOF cuts of the 2-halo models (full / cen / sat):")
    for mdl in M2H:
        print(f"  {mdl:7s} " + "  ".join(f"z{r['z']:.1f}: " + "/".join(f"{r[f'cut2_{mdl}'][s]:.2f}" for s in ("full", "cen", "sat"))
                                        for r in out["snaps"]))
    print("\nSummed chi2/nu of the 2-halo fits to the full sample:")
    print("  k_max  " + "  ".join(f"{m:>7s}" for m in M2H))
    for j, kx in enumerate(kg[1:], start=1):
        row = [sum(r["fit2"][m]["full"][j]["chi2"] for r in out["snaps"])/sum(r["fit2"][m]["full"][j]["nu"] for r in out["snaps"])
               for m in M2H]
        print(f"  {kx:5.2f}  " + "  ".join(f"{v:7.2f}" for v in row))
    print("\nParameters of the 2-halo fits (full sample):")
    for r in out["snaps"]:
        for jv in (0.16, 0.52, 0.94):
            j = J[jv]
            f = r["fit2"]
            print(f"  z {r['z']:.1f} k_max {kg[j]:.2f}: mm2h A1 {f['mm2h']['full'][j]['x'][0]:.2f}  HMc {f['HMc']['full'][j]['x'][0]:.2f}  "
                  f"alpha A1 {f['alpha']['full'][j]['x'][0]:.2f} alpha {f['alpha']['full'][j]['x'][1]:.2f}  "
                  f"betaNL A1 {f['betaNL']['full'][j]['x'][0]:.2f} (cen {f['betaNL']['cen'][j]['x'][0]:.2f}, sat {f['betaNL']['sat'][j]['x'][0]:.2f})  "
                  f"TATT {np.round(f['TATT']['full'][j]['x'], 2)}")
    print("\n1-halo fits (full sample): GOF cuts and summed chi2/nu")
    for mdl in M1H:
        print(f"  {mdl:5s} cuts " + " ".join(f"{r[f'cut1_{mdl}']:.2f}" for r in out["snaps"]))
    print("  k_max  " + "  ".join(f"{m:>7s}" for m in M1H))
    for j, kx in enumerate(kg[1:], start=1):
        row = [sum(r["fit1"][m][j]["chi2"] for r in out["snaps"])/sum(r["fit1"][m][j]["nu"] for r in out["snaps"]) for m in M1H]
        print(f"  {kx:5.2f}  " + "  ".join(f"{v:7.2f}" for v in row))
    print("  parameters at k_max 0.94 (a1h, a_c, a_s[, W]) and 1.69:")
    for r in out["snaps"]:
        print(f"   z {r['z']:.1f}: " + "  ".join(f"{m} {np.round(r['fit1'][m][J[0.94]]['x'], 4)} {np.round(r['fit1'][m][J[1.69]]['x'], 4)}"
                                               f"{'[B]' if any(r['fit1'][m][J[0.94]]['at_bound']) else ''}" for m in M1H))
    print("\nSum 2h + 1h against the full sample, summed chi2/N (REF = HMc+alpha direct fit):")
    keys = list(out["snaps"][0]["sum"])
    print("  k_max  " + "  ".join(f"{q:>13s}" for q in keys) + "      REF")
    for j, kx in enumerate(kg[1:], start=1):
        n = sum(r["sum"][keys[0]][j]["n"] for r in out["snaps"])
        row = [sum(r["sum"][q][j]["chi2"] for r in out["snaps"])/n for q in keys]
        ref = sum(r["ref"][j] for r in out["snaps"])/n
        print(f"  {kx:5.2f}  " + "  ".join(f"{v:13.2f}" for v in row) + f"  {ref:7.2f}")


if __name__ == "__main__":
    main()

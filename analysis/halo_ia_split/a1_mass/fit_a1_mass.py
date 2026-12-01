#!/usr/bin/env python3
"""Fits of A_1(M, z) = alpha_M (M/M0)^beta_M to the per-bin amplitudes of
measure_a1_mass.py (M = M200m of the central's host, M0 = 10^13.5 Msun as in
Herle et al. 2026), first per snapshot, then jointly over the core snapshots:

  per snapshot   alpha_M(z), beta_M(z)       (also A1 at the in-sample pivot 10^12 Msun)
  joint J1       alpha_M = a0 ((1+z)/1.62)^eta_a,  beta_M const
  joint J2       alpha_M = a0 ((1+z)/1.62)^eta_a,  beta_M = b0 + b1 ln((1+z)/1.62)

C1 already carries 1/D(z), so eta_a is redshift dependence beyond it.
Fiducial bins: completeness (central catalogue galaxies / SOAP centrals in the
bin) >= 0.5, because the catalogue keeps 10^10 <= M* <= 10^11 Msun and loses the
typical central of lighter and heavier halos. Checks: k_max 0.1 / 0.2 / 0.3,
completeness >= 0.8, and the bins with completeness < 0.5 against the fit.
Also fits the Herle-like z = 0 sample (measure_a1_herle_z0.py) with the same form.

    ~/cocoa/Cocoa/.local/bin/python fit_a1_mass.py > fit_log.txt   (seconds)
Writes a1_mass_fits.json.
"""
import json
import os

import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
LM0 = 13.5
LPIV = 12.0
ZP1 = 1.62
HERLE = dict(alpha=6.54, alpha_err=0.11, beta=0.77, beta_err=0.015)


def rows_for(snap, kmax, cmin, cmax=None):
    out = []
    for r in snap["rows"]:
        if "completeness" not in r:
            continue
        c = r["completeness"]
        if c < cmin or (cmax is not None and c >= cmax):
            continue
        q = r["all"][f"{kmax:.1f}"]
        out.append((r["logMh_mean"], q["A1"], q["A1_err"], c))
    return np.array(out).reshape(-1, 4)


def powerfit(lm, a, e):
    """A1 = alpha (M/M0)^beta, least squares in A1; returns params, cov, chi2, A1(10^12)."""
    def res(p):
        return (p[0]*10**(p[1]*(lm - LM0)) - a)/e
    s = least_squares(res, [5.0, 0.6])
    J = s.jac
    cov = np.linalg.inv(J.T@J)
    chi2 = float(np.sum(s.fun**2))
    al, be = s.x
    piv = al*10**(be*(LPIV - LM0))
    g = np.array([10**(be*(LPIV - LM0)), al*10**(be*(LPIV - LM0))*np.log(10)*(LPIV - LM0)])
    return dict(alpha=float(al), alpha_err=float(np.sqrt(cov[0, 0])), beta=float(be), beta_err=float(np.sqrt(cov[1, 1])),
                rho=float(cov[0, 1]/np.sqrt(cov[0, 0]*cov[1, 1])), chi2=chi2, ndof=len(a) - 2,
                A1_piv=float(piv), A1_piv_err=float(np.sqrt(g@cov@g)))


def joint(data, model):
    lm = np.concatenate([d[0] for d in data])
    a = np.concatenate([d[1] for d in data])
    e = np.concatenate([d[2] for d in data])
    x = np.concatenate([np.full(len(d[0]), np.log((1 + d[3])/ZP1)) for d in data])

    def pred(p):
        beta = p[2] if model == "J1" else p[2] + p[3]*x
        return p[0]*np.exp(p[1]*x)*10**(beta*(lm - LM0))
    p0 = [15.0, 1.0, 0.6] + ([0.0] if model == "J2" else [])
    s = least_squares(lambda p: (pred(p) - a)/e, p0)
    cov = np.linalg.inv(s.jac.T@s.jac)
    names = ["a0", "eta_a", "b0"] + (["b1"] if model == "J2" else [])
    out = {n: float(v) for n, v in zip(names, s.x)}
    out.update({n + "_err": float(np.sqrt(cov[i, i])) for i, n in enumerate(names)})
    out["chi2"] = float(np.sum(s.fun**2))
    out["ndof"] = len(a) - len(names)
    out["corr"] = (cov/np.sqrt(np.outer(np.diag(cov), np.diag(cov)))).tolist()
    out["resid"] = s.fun.tolist()
    return out


def main():
    d = json.load(open(os.path.join(HERE, "a1_mass.json")))
    fits = dict(M0="10^13.5 Msun", pivot="10^12 Msun", zp1=ZP1, herle=HERLE, per_snapshot=[], joint={})
    print("Per-snapshot fits  A1 = alpha (M/10^13.5 Msun)^beta  (bins with completeness >= 0.5)")
    print("Herle alpha_M at M0 needs extrapolation by 0.75 to 2 dex here: A1(1e12) is the robust number")
    print(" z     kmax  nbin  alpha            beta            rho    chi2/ndof  A1(1e12)       A1(1e13.5)/Herle")
    for s in d["snapshots"]:
        ent = dict(sn=s["sn"], z=s["z"], D=s["D"])
        for kmax in d["kmaxes"]:
            r = rows_for(s, kmax, 0.5)
            f = powerfit(r[:, 0], r[:, 1], r[:, 2])
            ent[f"k{kmax:.1f}"] = f
            print(f" {s['z']:.2f}  {kmax:.1f}  {len(r):4d}  {f['alpha']:6.2f}+-{f['alpha_err']:5.2f}  "
                  f"{f['beta']:5.3f}+-{f['beta_err']:.3f}  {f['rho']:+.2f}  {f['chi2']:5.1f}/{f['ndof']}  "
                  f"{f['A1_piv']:5.2f}+-{f['A1_piv_err']:.2f}  {f['alpha']/HERLE['alpha']:.2f}")
        # curvature check: A1 = A1(10^12) (M/10^12)^(beta12 + gamma log10(M/10^12))
        r = rows_for(s, 0.2, 0.5)
        x = r[:, 0] - LPIV
        sc = least_squares(lambda p: (p[0]*10**(p[1]*x + p[2]*x**2) - r[:, 1])/r[:, 2], [4.0, 0.6, 0.0])
        cv = np.linalg.inv(sc.jac.T@sc.jac)
        ent["curved"] = dict(A1_piv=float(sc.x[0]), beta12=float(sc.x[1]), gamma=float(sc.x[2]),
                             gamma_err=float(np.sqrt(cv[2, 2])), beta12_err=float(np.sqrt(cv[1, 1])),
                             chi2=float(np.sum(sc.fun**2)), ndof=len(r) - 3)
        c = ent["curved"]
        print(f"      curved: A1(1e12) {c['A1_piv']:.2f} slope at 1e12 {c['beta12']:.3f}+-{c['beta12_err']:.3f}"
              f" curvature {c['gamma']:+.3f}+-{c['gamma_err']:.3f} chi2 {c['chi2']:.1f}/{c['ndof']}")
        r = rows_for(s, 0.2, 0.8)
        ent["c0.8"] = powerfit(r[:, 0], r[:, 1], r[:, 2])
        f = ent["c0.8"]
        print(f"      compl>=0.8 ({len(r)} bins): alpha {f['alpha']:.2f}+-{f['alpha_err']:.2f} beta {f['beta']:.3f}+-{f['beta_err']:.3f}"
              f" chi2 {f['chi2']:.1f}/{f['ndof']}")
        # incomplete bins against the fiducial fit
        fid = ent["k0.2"]
        out = []
        for lm, a, e, c in rows_for(s, 0.2, 0.0, 0.5):
            m = fid["alpha"]*10**(fid["beta"]*(lm - LM0))
            out.append(dict(logM=lm, A1=a, err=e, compl=c, model=m, pull=(a - m)/e))
            print(f"      incomplete bin logM {lm:.2f} compl {c:.2f}: A1 {a:.2f}+-{e:.2f} vs fit {m:.2f} (pull {(a - m)/e:+.1f})")
        ent["incomplete"] = out
        fits["per_snapshot"].append(ent)

    data = []
    for s in d["snapshots"]:
        r = rows_for(s, 0.2, 0.5)
        data.append((r[:, 0], r[:, 1], r[:, 2], s["z"]))
    for model in ("J1", "J2"):
        j = joint(data, model)
        fits["joint"][model] = j
        txt = "  ".join(f"{n} {j[n]:.3f}+-{j[n + '_err']:.3f}" for n in ("a0", "eta_a", "b0", "b1") if n in j)
        print(f"Joint {model}: {txt}  chi2 {j['chi2']:.1f}/{j['ndof']}")
        a0z0 = j["a0"]*(1/ZP1)**j["eta_a"]
        b0z0 = j["b0"] + (j.get("b1", 0.0))*np.log(1/ZP1)
        print(f"   extrapolated to z = 0: alpha {a0z0:.2f}, beta {b0z0:.3f}  (Herle z = 0: 6.54, 0.77)")
        j["alpha_z0"] = float(a0z0)
        j["beta_z0"] = float(b0z0)

    h = json.load(open(os.path.join(HERE, "a1_herle_z0.json")))
    rr = np.array([(r["logMh_mean"], r["0.2"]["A1"], r["0.2"]["A1_err"]) for r in h["rows"] if "-" in r["name"]])
    fz = powerfit(rr[:, 0], rr[:, 1], rr[:, 2])
    fits["herle_like_z0"] = fz
    print(f"Herle-like z = 0 (M* > 4.05e11, SOAP 1 R_half non-iterative SIT): alpha {fz['alpha']:.2f}+-{fz['alpha_err']:.2f}"
          f"  beta {fz['beta']:.3f}+-{fz['beta_err']:.3f}  chi2 {fz['chi2']:.1f}/{fz['ndof']}"
          f"  (Herle 6.54+-0.11, 0.77+-0.015)")
    for km in ("0.1", "0.3"):
        rk = np.array([(r["logMh_mean"], r[km]["A1"], r[km]["A1_err"]) for r in h["rows"] if "-" in r["name"]])
        f = powerfit(rk[:, 0], rk[:, 1], rk[:, 2])
        fits[f"herle_like_z0_k{km}"] = f
        print(f"   kmax {km}: alpha {f['alpha']:.2f}+-{f['alpha_err']:.2f} beta {f['beta']:.3f}+-{f['beta_err']:.3f} chi2 {f['chi2']:.1f}/{f['ndof']}")
    with open(os.path.join(HERE, "a1_mass_fits.json"), "w") as fh:
        json.dump(fits, fh, indent=1)


if __name__ == "__main__":
    main()

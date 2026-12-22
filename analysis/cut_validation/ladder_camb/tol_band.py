#!/usr/bin/env python3
"""The IA error budget inside the production cuts, with errors that obey the linear-alignment limit.
Replaces tol_analysis.py's free errors at low k. No cosmolike; reads tol_tables.py's cells (resp, resid)
and cancel/map_*.npz. Shifts are (Omega_m, S8) in sigma, mu = M E; the refit of every parameter is in M.

The error model. eps_GI = delta P_GI/P_GI and eps_II = (delta P_II/P_II)/2, both errors of the alignment
amplitude (P_GI ~ A, P_II ~ A^2), on distinct pairs; compact pairs stay fixed in the data.
  * Linear limit: for k << KNL an error is an amplitude, one number per z. So correlations in k are
    a + (1 - a) exp(-(u-u')^2/2 Lu^2): a part a of the variance is one amplitude for all k, the rest
    loses memory over Lu. u = log10(1 + (k/KNL)^2)/2: below KNL the first corrections to linear alignment go as
    k^2, above it u is log10 k.
  * The same limit makes eps_GI = eps_II at low k. At higher k, eps_II = c(k) eps_GI + sqrt(1 - c^2) (an
    independent field), c = rho + (1 - rho)/(1 + (k/KNL)^2): 1 at low k, rho at high k.
  * In z: exp(-dx^2/2 Lz^2), x = ln(1 + z).
  Lu, KNL, a, Lz and rho (at 0.2 < k < 1.1) are fitted to the actual errors of the NLA and TATT fits at K0 = 0.35, weighted in z
  by the sensitivity (measure()), then varied (SCEN).
1. s        one rms of eps at every k and z. s68: the larger of the two rms shifts is 0.3 sigma (both shifts
            pass in about 68 percent of draws); s95: both pass in 95 percent. "left": the same with the
            fit's own bias included.
2. alone    the k dependence without spline nodes: an error only in a fixed window at k (Gaussian, WU in u),
            coherent in k inside it, random in z, for GI alone, II alone and both; the size that gives a
            0.3 sigma rms shift (Omega_m and S8 in quadrature). Every k alone may use the whole budget here.
   joint    the error budget of P_dI and P_II: each spectrum has its own band, rms(k) = f min(alone_X(k), CAP),
            both wrong at every k and z at once, one f from the shared budget (f68, f95 as in 1; "caps": f for
            other CAP). Bands are stored as fractions of P_dI and of P_II (P_II: 2 eps). "only": the f of
            one spectrum when the other is exact.
3. share    how much of the variance each k spends for eps of one size, and how much is left when an error
            exists only above or only below k.
Writes tolerance/band.json, tolerance/band_draws.npz (errors of one size s68, for tol_refit.py) and
tolerance/joint_draws.npz (errors as large as the joint band, "b0" to "b7").

    python tol_band.py
"""
import json
import os

import numpy as np
from scipy.optimize import least_squares

import tol_analysis as TA

OUTD, K0, FITS, LIM = TA.OUTD, TA.K0, TA.FITS, TA.LIM
WU = float(os.environ.get("WU", 0.25))               # window width in u, below the measured coherence Lu
CAP = 0.5                                            # largest eps in the joint bands (50 percent of P_dI, 100 percent of P_II)
LZ_GRID = 0.23                                       # mean spacing of the z nodes in ln(1 + z)
G2 = np.random.default_rng(3).normal(size=(50000, 2))
KF = np.geomspace(0.01, 10, 121)                     # band grid


def uofk(k, knl):
    return 0.5*np.log10(1 + (k/knl)**2)


def corrk(k, knl, Lu, a):
    """Correlation of the errors in k (the error model above)."""
    return a + (1 - a)*gauss(uofk(k, knl), Lu)


def gauss(x, L):
    return np.ones((len(x), len(x))) if np.isinf(L) else np.exp(-(x[:, None] - x)**2/(2*L**2))


def root(V):
    e, v = np.linalg.eigh(V)
    return v*np.sqrt(np.maximum(e, 0))


def pass95(V, mu):
    """The scale s of a zero-mean Gaussian shift (covariance s^2 V) added to mu at which both |shifts| < 0.3
    in 95 percent of draws; 0 if mu alone fails."""
    if np.max(np.abs(mu)) >= LIM:
        return 0.0
    x = G2 @ root(V).T                               # each draw passes up to s = min (0.3 - sign(x) mu)/|x|
    return np.quantile(np.min((LIM - np.sign(x)*mu)/np.maximum(np.abs(x), 1e-30), 1), 0.05)


def scales(V, mu):
    """[s68, s95, s68 left, s95 left]."""
    d = np.diag(V)
    return [float(np.min(LIM/np.sqrt(d))), float(pass95(V, np.zeros(2))),
            float(np.min(np.sqrt(np.maximum(LIM**2 - mu**2, 0)/d))), float(pass95(V, mu))]


class Field:
    """Correlations of (eps_GI, eps_II) on the cells, through the two independent fields (g, h):
    eps_GI = g, eps_II = c g + sqrt(1 - c^2) h."""

    def __init__(s, KN, ZN, knl, Lu, a, Lz, rho):
        s.Ck, s.Cz = corrk(KN, knl, Lu, a), gauss(np.log1p(ZN), Lz)
        s.c = rho + (1 - rho)/(1 + (KN/knl)**2)
        s.d = np.sqrt(np.maximum(1 - s.c**2, 0))

    def parts(s, A):
        """The shift per unit g and h, (2, k, z, axis)."""
        c, d = s.c[:, None, None], s.d[:, None, None]
        return np.array([A[0] + c*A[1], d*A[1]])

    def var(s, A):
        """2 x 2 covariance of the shifts, A[X, k, z, axis] the shift per unit eps."""
        P = s.parts(A)
        T = np.einsum("kl,xlzb->xkzb", s.Ck, np.einsum("zw,xlwb->xlzb", s.Cz, P))
        return np.einsum("xkza,xkzb->ab", P, T)

    def share(s, A):
        """(k, axis): the variance of each shift split over k, sum_z P (C P)."""
        P = s.parts(A)
        return (P*np.einsum("kl,zw,xlwb->xkzb", s.Ck, s.Cz, P, optimize=True)).sum((0, 2))

    def draw(s, rng):
        g = np.einsum("kl,zw,xlw->xkz", root(s.Ck), root(s.Cz), rng.normal(size=(2, len(s.Ck), len(s.Cz))), optimize=True)
        return np.array([g[0], s.c[:, None]*g[0] + s.d[:, None]*g[1]])


def shifts(p, m, K, R, only_e=False):
    """A[X, k, z, axis]: shift per unit eps_GI, eps_II (P_II moves by 2 eps, E and B together)."""
    M, mask, mu = TA.fitmap(p, m, K)
    ii = R["ee"] if only_e else R["ee"] + R["bb"]
    return np.array([TA.push(M, mask, R["gi"]), 2*TA.push(M, mask, ii)]), mu


def measure(KN, ZN, errs, A, kmax=1.6):
    """KNL, Lu, Lz, rho of the actual errors eps (kmax: past it the distinct-pair P_II nears zero at low z
    and its fractional error is not defined). Each error is divided by its weighted rms at each k, so that
    the growth of the errors with k is kept apart (rms) from their correlation."""
    ik = KN <= kmax
    k, x = KN[ik], np.log1p(ZN)
    Ck, rmsk, Cz, rho, per = [], {}, [], [], {}
    for f, e in errs.items():
        w = (A[f]**2).sum((0, 1, 3))
        w = w/w.sum()
        n = []
        for X in (0, 1):
            r = np.sqrt((e[X]**2*w).sum(1))
            rmsk[f"{f}|{'GI II'.split()[X]}"] = r.tolist()
            y = (e[X]/r[:, None])[ik]*np.sqrt(w)
            Ck.append(y @ y.T)
            q = (e[X]/r[:, None])[ik]
            q = q/np.sqrt(np.sum(q**2, 0))                      # each z normalized: the correlation between z
            Cz.append((q.T @ q, np.outer(w, w)))
            n.append(y)
        j = (k > 0.2) & (k < 1.1)
        rho.append(float(np.mean((n[0]*n[1]).sum(1)[j])))
        per[f] = rho[-1]
    Ck = np.array(Ck)
    fit = lambda th: (Ck - corrk(k, np.exp(th[0]), np.exp(th[1]), th[2])).ravel()
    s = least_squares(fit, [np.log(0.1), np.log(0.4), 0.2], bounds=([np.log(0.02), np.log(0.1), 0.0], [0.0, np.log(3.0), 0.9]))
    knl, Lu, a = np.exp(s.x[0]), np.exp(s.x[1]), s.x[2]
    each = []
    for C in Ck:
        q = least_squares(lambda th: (C - corrk(k, knl, np.exp(th[0]), a)).ravel(), np.log([0.5]), bounds=(np.log([0.05]), np.log([5.0])))
        each.append(float(np.exp(q.x[0])))
    lz = lambda cs: least_squares(lambda th: np.concatenate([(np.sqrt(W)*(C - gauss(x, np.exp(th[0])))).ravel() for C, W in cs]),
                                  [np.log(0.3)], bounds=([np.log(0.05)], [np.log(5)])).x[0]
    return dict(knl=float(knl), Lu=float(Lu), a=float(a), Lz=float(np.exp(lz(Cz))), Lz_each=[float(np.exp(lz([c]))) for c in Cz], rho=float(np.mean(rho)), Lu_each=each, rho_each=per,
                rms_k=rmsk, resid_k=float(np.sqrt(np.mean(s.fun**2))), Ck_mean=Ck.mean(0).tolist(), k=k.tolist())


def tshape(A, F, KN, knl, k):
    """(X, axis, k): rms shift per unit eps of an error in the window at k, coherent in k, random in z."""
    W = np.exp(-(uofk(k, knl)[:, None] - uofk(KN, knl))**2/(2*WU**2))
    b = np.einsum("qk,xkza->xqza", W, A)
    return np.sqrt(np.einsum("xqza,zw,xqwa->xaq", b, F.Cz, b, optimize=True))


def level(A, KN, ZN, par):
    """The joint bands at their tightest k, [P_dI 68, P_II 68, P_dI 95, P_II 95], for an error model par."""
    F = Field(KN, ZN, *par)
    sh = lambda k: np.minimum(LIM/np.sqrt((tshape(A, F, KN, par[0], k)**2).sum(1)), CAP)
    f = scales(F.var(A*sh(KN)[:, :, None, None]), np.zeros(2))
    m = sh(KF[KF < 1]).min(1)*[1, 2]
    return [*(f[0]*m), *(f[1]*m)]


def main():
    KN, ZN, R = TA.cells()
    E, A35 = {}, {}
    for p, m in FITS:
        e = TA.errors(p, m, 0.35, KN, ZN)
        E[f"{p}|{m}"], A35[f"{p}|{m}"] = np.array([e[0], e[1]/2]), shifts(p, m, 0.35, R)[0]
    ms = measure(KN, ZN, E, A35)
    print("measured", {q: ms[q] for q in ("knl", "Lu", "a", "Lz", "rho", "Lu_each", "Lz_each", "rho_each", "resid_k")}, flush=True)
    knl, Lu, a0, rho = (ms[q] for q in ("knl", "Lu", "a", "rho"))
    Lz = max(ms["Lz"], LZ_GRID)                      # the measured length is below what the z cells resolve
    SCEN = {"fiducial": (knl, Lu, a0, Lz, rho, False), "rougher in k": (knl, Lu/1.5, a0, Lz, rho, False), "smoother in k": (knl, Lu*1.5, a0, Lz, rho, False),
            "no common amplitude": (knl, Lu, 0.0, Lz, rho, False), "linear below k/2": (knl/2, Lu, a0, Lz, rho, False), "linear below 2k": (knl*2, Lu, a0, Lz, rho, False),
            "rougher in z": (knl, Lu, a0, Lz/2, rho, False), "smoother in z": (knl, Lu, a0, 2*Lz, rho, False),
            "GI, II independent at high k": (knl, Lu, a0, Lz, 0.0, False), "GI, II same error": (knl, Lu, a0, Lz, 1.0, False),
            "II error in E only": (knl, Lu, a0, Lz, rho, True), "amplitude only": (1e6, np.inf, 1.0, Lz, 1.0, False)}
    # the size of today's errors, sqrt(mean of eps_GI^2 and eps_II^2 over the two models), of each probe;
    # held above k = 1, where the distinct-pair P_II nears zero at low z
    grow = {p: np.sqrt(np.mean([E[f"{p}|{m}"]**2 for m in ("NLA", "TATT")], (0, 1))) for p in ("cs", "3x2")}
    for g in grow.values():
        g[KN > 1.05] = g[np.where(KN <= 1.05)[0][-1]]
    mins = json.load(open(os.path.join(TA.HERE, "results_step2_min.json")))["runs"]
    out = dict(about=__doc__, KN=KN.tolist(), ZN=ZN.tolist(), K0=K0, KF=KF.tolist(), measured=ms, Lz_used=Lz, grow={p: g.tolist() for p, g in grow.items()}, WU=WU, scen={q: list(v) for q, v in SCEN.items()}, fits={})
    jd = {}
    draws, rng = {}, np.random.default_rng(20261222)
    for p, m in FITS:
        for K in K0:
            A, mu = shifts(p, m, K, R)
            Ae = shifts(p, m, K, R, True)[0]
            mk = [v["flatprior"]["mu_map"] for q, v in mins.items() if q.startswith(f"{p}+cmb|{m}|{K:g}|")]
            row = dict(mu=mu.tolist(), mu_min=mk[0] if mk else None, s={})
            mb = np.array(mk[0]) if mk else mu
            for q, (*par, eo) in SCEN.items():
                row["s"][q] = scales(Field(KN, ZN, *par).var(Ae if eo else A), mb)
            F = Field(KN, ZN, knl, Lu, a0, Lz, rho)
            Vg = F.var(A*grow[p][None, :, :, None])
            row["grow"] = scales(Vg, mb)                                # factor on errors as large as today's
            row["grow_rms_shift"] = np.sqrt(np.diag(Vg)).tolist()
            t = tshape(A, F, KN, knl, KF)                               # (X, axis, k)
            tn = LIM/np.sqrt((t**2).sum(1))
            row["alone"] = dict(eps=tn.tolist(), response=t.tolist())
            tb = np.exp(-(uofk(KF, knl)[:, None] - uofk(KN, knl))**2/(2*WU**2))
            P = np.einsum("qk,xkza->xqza", tb, F.parts(A))              # GI and II errors together
            tt = np.einsum("xqza,zw,xqwa->aq", P, F.Cz, P, optimize=True)
            row["alone"]["both"] = (LIM/np.sqrt(tt.sum(0))).tolist()
            tn = LIM/np.sqrt((tshape(A, F, KN, knl, KN)**2).sum(1))      # (X, k): each spectrum's shape on the nodes
            band = lambda c, on=(1, 1): scales(F.var(A*(np.minimum(tn, c)*np.array(on)[:, None])[:, :, None, None]), mb)
            fc = {c: band(c) for c in (0.3, CAP, 1.0)}
            row["joint"] = dict(P_dI=row["alone"]["eps"][0], P_II=[2*x for x in row["alone"]["eps"][1]], nodes=np.minimum(tn, CAP).tolist(),
                                f68=fc[CAP][0], f95=fc[CAP][1], caps={str(c): v[:2] for c, v in fc.items()},
                                only=dict(P_dI=band(CAP, (1, 0))[:2], P_II=band(CAP, (0, 1))[:2]))
            row["level"] = {q: level(Ae if eo else A, KN, ZN, par) for q, (*par, eo) in SCEN.items() if q != "amplitude only"}
            row["share"] = (F.share(A)/np.diag(F.var(A))).tolist()
            # one z at a time: an error only at node z, over all k; with today's rms errors there (weighted in k)
            row["at_z"] = [float(LIM/np.sqrt(np.trace(F.var(A*(np.arange(len(ZN)) == i)[None, None, :, None])))) for i in range(len(ZN))]
            row["above"] = [scales(F.var(A*(KN >= k*0.99)[None, :, None, None]), mb)[:2] for k in KN]
            row["below"] = [scales(F.var(A*(KN <= k*1.01)[None, :, None, None]), mb)[:2] for k in KN]
            out["fits"][f"{p}|{m}|{K:g}"] = row
            print(f"{p:3s} {m:4s} {K:<4g} mu {np.round(mb, 3)} | " + "; ".join(f"{q} " + "/".join(f"{100*x:.1f}" for x in v[:2]) for q, v in row["s"].items())
                  + f" | today-like errors: rms shift {np.round(row['grow_rms_shift'], 2)}, factor {np.round(row['grow'], 2)}", flush=True)
            if K == 0.35:
                f = np.load(os.path.join(OUTD, f"resid_{p}_{m}_{K:g}.npz"))
                M, mask, _ = TA.fitmap(p, m, K)
                D = [TA.push(M, mask, f["gi"]), TA.push(M, mask, f["ee"] + f["bb"])]
                row["today"] = dict(by_z=[x.sum(0).tolist() for x in D], by_k=[x.sum(1).tolist() for x in D], by_kz=[x.tolist() for x in D])
                wk = (A**2).sum(3)                                      # (X, k, z)
                row["today"]["rms_z"] = np.sqrt((wk*E[f"{p}|{m}"]**2).sum(1)/wk.sum(1)).tolist()
                print("   today: from z >= 2", np.round(sum(x[:, ZN > 1.9].sum((0, 1)) for x in D), 3), "of", np.round(sum(x.sum((0, 1)) for x in D), 3),
                      "| allowed at each z", np.round(100*np.array(row["at_z"]), 1), "| rms today GI, II/2", np.round(100*np.array(row["today"]["rms_z"]), 1).tolist())
                s = row["s"]["fiducial"][0]
                for q in range(8):
                    e = s*F.draw(rng)
                    v = np.einsum("ij,ijd->d", e[0], R["gi"]) + 2*np.einsum("ij,ijd->d", e[1], R["ee"] + R["bb"])
                    draws[f"{p}|{m}|{K:g}|{q}"], draws[f"eps|{p}|{m}|{K:g}|{q}"] = v, e
                rj = np.random.default_rng(20261223)
                for q in range(8):
                    e = row["joint"]["f68"]*np.minimum(tn, CAP)[:, :, None]*F.draw(rj)
                    jd[f"{p}|{m}|{K:g}|b{q}"] = np.einsum("ij,ijd->d", e[0], R["gi"]) + 2*np.einsum("ij,ijd->d", e[1], R["ee"] + R["bb"])
                M, mask, _ = TA.fitmap(p, m, K)
                hz = -(f["gi"] + f["ee"] + f["bb"])[:, ZN > 1.9].sum((0, 1))    # the truth replaced by the model at z >= 2
                jd[f"{p}|{m}|{K:g}|bhiz"] = hz
                print("   without the errors at z >= 2:", np.round(mu + TA.push(M, mask, hz), 3), "| joint f", {q: np.round(v, 2).tolist() for q, v in row["joint"]["caps"].items()},
                      "only", {q: np.round(v, 2).tolist() for q, v in row["joint"]["only"].items()})
                print("   joint-band draws:", *[np.round(TA.push(M, mask, jd[f"{p}|{m}|{K:g}|b{q}"]), 2) for q in range(8)])
                e = np.zeros((2, len(KN), len(ZN)))
                e[:, KN < 0.04] = 0.05                                  # the low-k test: eps = 5 percent below k = 0.04 only
                draws[f"{p}|{m}|{K:g}|lowk"] = np.einsum("ij,ijd->d", e[0], R["gi"]) + 2*np.einsum("ij,ijd->d", e[1], R["ee"] + R["bb"])
                M, mask, _ = TA.fitmap(p, m, K)
                print("   linear shifts of the draws:", *[np.round(TA.push(M, mask, draws[f"{p}|{m}|{K:g}|{q}"]), 2) for q in [*range(8), "lowk"]])
    json.dump(out, open(os.path.join(OUTD, os.environ.get("BAND", "band") + ".json"), "w"), indent=1)
    if os.environ.get("DRAWS"):                      # not by default: running refits read this file
        np.savez(os.path.join(OUTD, os.environ.get("BAND", "band") + "_draws.npz"), **draws)
    np.savez(os.path.join(OUTD, os.environ.get("BAND", "") + "joint_draws.npz"), **jd)


if __name__ == "__main__":
    main()

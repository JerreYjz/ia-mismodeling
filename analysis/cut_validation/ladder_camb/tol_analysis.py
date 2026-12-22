#!/usr/bin/env python3
"""The redesigned IA tolerance: which k drive the bias, and one joint GI + II tolerance inside the
production cuts. No cosmolike; reads tol_tables.py's cells and cancel/map_*.npz.

Shifts are (Omega_m, S8) in sigma, mu = M E (cancel_maps.py). delta_X(k, z) is a fractional error of
the distinct-pair truth spectrum X, piecewise linear on the cells of tol_tables.py; an II error acts
on E and B together unless stated. Compact pairs stay fixed in the data.

1. sens     shift per +1% Gaussian bump (0.15 dex) at k, the same at every z.
2. build-up running sum over k of the shift from the actual truth-minus-model error.
3. budget   delta_GI and delta_II are zero-mean Gaussian fields with one common rms s, the same at every
            k from 0.01 to 10 h/Mpc, correlations exp(-dx^2/2L^2) in log10 k and in ln(1 + z). s follows from
                mu_i^2 + s^2 V_ii <= 0.3^2   (i = Omega_m, S8),
            with mu = 0 (whole budget) and with mu the fit's own bias (what is left).
   L_k, L_z and the GI-II correlation rho are measured on the actual errors of the fits at K0 = 0.35
   (measure()), and varied (SCEN) for the range.
4. actual   the rms of the actual errors, weighted by the cells' squared sensitivity.
Writes tolerance/tolerance.json and draws.npz (error vectors for tol_refit.py).

    python tol_analysis.py
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUTD = os.path.join(HERE, "tolerance")
CAN = os.path.join(HERE, "cancel")
K0 = [0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6]
FITS = [(p, m) for p in ("cs", "3x2") for m in ("NLA", "TATT")]
LIM = 0.3


def cells():
    r = np.load(os.path.join(OUTD, "resp.npz"))
    return r["KN"], r["ZN"], {X: r[X] for X in ("gi", "ee", "bb")}


def fitmap(p, m, K):
    f = np.load(os.path.join(CAN, f"map_{p}_{m}_{K:g}.npz"))
    return f["Mmap"], f["mask"], f["mu_ladder"]


def push(M, mask, V):
    """(..., 2): the shifts of the vectors V[..., data]."""
    return V[..., :len(mask)][..., mask] @ M.T


def corr(dx, L):
    return np.ones_like(dx) if np.isinf(L) else np.exp(-dx**2/(2*L**2))


def errors(p, m, K, KN, ZN):
    """delta_X = model/truth - 1 on the cells' nodes, X = GI, II (E mode, distinct pairs), z <= 3."""
    f = np.load(os.path.join(OUTD, f"resid_{p}_{m}_{K:g}.npz"))
    t = np.load(os.path.join(HERE, "data", "truth_tables.npz"))
    lk = np.log(f["KW"])
    out = []
    for i, q in enumerate(("gi", "ee")):
        d = f["M"][i]/t[f"T_dense_{q}"] - 1
        dz = np.array([d[np.argmin(abs(f["ZD"] - z))] for z in ZN])
        out.append(np.array([np.interp(np.log(KN), lk, x) for x in dz]).T)
    return np.array(out)                                         # (2, nk, nz)


def length(C, dx):
    """The Gaussian length through the first point where the correlation C(dx) falls below exp(-1/2)."""
    j = np.where(C < np.exp(-0.5))[0]
    if len(j) == 0:
        return np.inf
    j = j[0]
    return float(np.interp(-np.exp(-0.5), [-C[j - 1], -C[j]], [dx[j - 1], dx[j]]))


def measure(KN, ZN, fits, klo=0.03, khi=3.0, zhi=3.0):
    """Correlation lengths and rho of the actual errors, each fit's error normalized to unit rms."""
    ik = np.where((KN >= klo*0.99) & (KN <= khi*1.01))[0]
    iz = np.where(ZN <= zhi)[0]
    zf = np.log1p(ZN[iz])
    zu = np.linspace(zf[0], zf[-1], 15)
    ck, cz, rho, per = [], [], [], {}
    for name, D in fits.items():
        for X in (0, 1):
            d = D[X][np.ix_(ik, iz)]
            n = np.mean(d**2)
            c1 = np.array([np.mean(d[:len(ik) - s]*d[s:])/np.sqrt(np.mean(d[:len(ik) - s]**2)*np.mean(d[s:]**2)) for s in range(len(ik) - 3)])
            u = np.array([np.interp(zu, zf, r) for r in d])
            c2 = np.array([np.mean(u[:, :len(zu) - s]*u[:, s:])/np.sqrt(np.mean(u[:, :len(zu) - s]**2)*np.mean(u[:, s:]**2)) for s in range(len(zu) - 3)])
            ck.append(c1)
            cz.append(c2)
            per[f"{name}|{'GI II'.split()[X]}"] = dict(rms=float(np.sqrt(n)), Lk=length(c1, np.arange(len(c1))/6), Lz=length(c2, zu[:len(c2)] - zu[0]))
        a, b = (D[X][np.ix_(ik, iz)] for X in (0, 1))
        rho.append(float(np.sum(a*b)/np.sqrt(np.sum(a*a)*np.sum(b*b))))
    ck, cz = np.mean(ck, 0), np.mean(cz, 0)
    return dict(Lk=length(ck, np.arange(len(ck))/6), Lz=length(cz, zu[:len(cz)] - zu[0]), rho=float(np.mean(rho)),
                rho_each=dict(zip(fits, rho)), corr_k=ck.tolist(), corr_z=cz.tolist(), each=per)


def field_cov(KN, ZN, Lk, Lz, rho):
    x, z = np.log10(KN), np.log1p(ZN)
    C = np.kron(corr(x[:, None] - x, Lk), corr(z[:, None] - z, Lz))
    return np.block([[C, rho*C], [rho*C, C]])


def budget(A, C, mu):
    """(whole, left): the largest rms s [fraction] without and with the fit's own bias mu."""
    V = np.einsum("ai,ij,aj->a", A, C, A)
    return float(np.min(LIM/np.sqrt(V))), float(np.min(np.sqrt(np.maximum(LIM**2 - mu**2, 0)/V)))


def main():
    KN, ZN, R = cells()
    nk, nz = len(KN), len(ZN)
    E35 = {f"{p}|{m}": errors(p, m, 0.35, KN, ZN) for p, m in FITS}
    ms = measure(KN, ZN, E35)
    print("measured:", {q: ms[q] for q in ("Lk", "Lz", "rho", "rho_each")}, json.dumps(ms["each"], indent=1))
    Lk, Lz, rho = ms["Lk"], ms["Lz"], ms["rho"]
    SCEN = {"measured": (Lk, Lz, rho, "EB"), "L_k / 2": (Lk/2, Lz, rho, "EB"), "L_k x 2": (2*Lk, Lz, rho, "EB"),
            "L_z / 2": (Lk, Lz/2, rho, "EB"), "same at every z": (Lk, np.inf, rho, "EB"),
            "GI, II independent": (Lk, Lz, 0.0, "EB"), "II error in E only": (Lk, Lz, rho, "E")}
    mins = json.load(open(os.path.join(HERE, "results_step2_min.json")))["runs"]
    out = dict(about=__doc__, KN=KN.tolist(), ZN=ZN.tolist(), K0=K0, measured=ms, scen=list(SCEN), fits={})
    draws, rng = {}, np.random.default_rng(20261221)
    for p, m in FITS:
        for K in K0:
            M, mask, mu = fitmap(p, m, K)
            A = {X: push(M, mask, R[X]) for X in R}               # (nk, nz, 2)
            AII = {"EB": A["ee"] + A["bb"], "E": A["ee"]}
            mk = [v["flatprior"]["mu_map"] for q, v in mins.items() if q.startswith(f"{p}+cmb|{m}|{K:g}|")]
            row = dict(mu=mu.tolist(), mu_min=mk[0] if mk else None, budget={})
            for s, (lk, lz, r, eb) in SCEN.items():
                a = np.concatenate([A["gi"].reshape(-1, 2), AII[eb].reshape(-1, 2)]).T
                C = field_cov(KN, ZN, lk, lz, r)
                row["budget"][s] = budget(a, C, mu) + ((budget(a, C, np.array(mk[0]))[1],) if mk else ())
            w = {"GI": A["gi"], "II": AII["EB"]}
            row["sens"] = {X: [(v.sum(1).T @ np.exp(-0.5*((np.log10(KN) - x)/0.15)**2)*0.01).tolist()
                               for x in np.linspace(-2, 1, 61)] for X, v in w.items()}
            if K == 0.35:
                f = np.load(os.path.join(OUTD, f"resid_{p}_{m}_{K:g}.npz"))
                D = {X: push(M, mask, f[X]) for X in ("gi", "ee", "bb")}
                D = {"GI": D["gi"], "II": D["ee"] + D["bb"]}
                row["by_k"] = {X: v.sum(1).tolist() for X, v in D.items()}
                row["by_z"] = {X: v.sum(0).tolist() for X, v in D.items()}
                row["by_kz"] = {X: v.tolist() for X, v in D.items()}
                tot = sum(v.sum((0, 1)) for v in D.values())
                e = E35[f"{p}|{m}"]
                wt = {X: (w[X]**2).sum(2) for X in w}
                row["rms_actual"] = {X: float(np.sqrt(np.sum(wt[X]*e[i]**2)/np.sum(wt[X]))) for i, X in enumerate(w)}
                row["err_grid"] = {X: e[i].tolist() for i, X in enumerate(w)}
                print(f"{p} {m}: actual errors GI+II give {np.round(tot, 3)}, ladder {np.round(mu, 3)}; by z GI {np.round(D['GI'].sum(0)[:, 1], 2)}, "
                      f"II {np.round(D['II'].sum(0)[:, 1], 2)} (S8); weighted rms {row['rms_actual']}")
                # error vectors at the whole-budget rms, for the refits
                C = field_cov(KN, ZN, *SCEN["measured"][:3])
                s = row["budget"]["measured"][0]
                L = np.linalg.cholesky(C + 1e-9*np.eye(len(C)))
                for q in range(3):
                    d = s*(L @ rng.normal(size=len(C))).reshape(2, nk, nz)
                    v = np.einsum("ij,ijd->d", d[0], R["gi"]) + np.einsum("ij,ijd->d", d[1], R["ee"] + R["bb"])
                    draws[f"{p}|{m}|{K:g}|{q}"] = v
                    print(f"   draw {q}: linear shift {np.round(push(M, mask, v), 3)}")
            out["fits"][f"{p}|{m}|{K:g}"] = row
            b = row["budget"]
            print(f"{p:3s} {m:4s} {K:<4g} mu {np.round(mu, 3)} min {None if not mk else np.round(mk[0], 3)} | " + "; ".join(
                f"{s} " + "/".join(f"{100*x:.1f}" for x in v) for s, v in b.items()))
    json.dump(out, open(os.path.join(OUTD, "tolerance.json"), "w"), indent=1)
    np.savez(os.path.join(OUTD, "draws.npz"), **draws)


if __name__ == "__main__":
    main()

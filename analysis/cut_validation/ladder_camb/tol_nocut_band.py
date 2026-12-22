#!/usr/bin/env python3
"""The error budget of P_dI and P_II with no scale cut: how accurate the IA spectra must be if every
data point is used. The method of tol_band.py (same error model and correlations), with
  * the no-cut maps: cosmic shear with all 1080 xi_+- points (cancel/nocut_<model>.npz), 3x2pt with
    all points (tol_nocut.py map);
  * P_II = distinct plus compact pairs, E and B together (compact pairs are most of P_II above
    k = 0.4 h/Mpc and the models do not have them); NLA and TATT errors are against this P_II (E mode);
  * a smooth shape: the inverse square of the size each k allows alone, averaged in u with
    width WS, so that window and average together span the measured coherence length of IA errors in k
    (WU^2 + WS^2 = Lu^2). A window response goes through zero where the refit
    absorbs it (k = 0.07 and 0.5); the peak there is a property of the window, not a looser need.
    The common factor f is computed for the smoothed shape, so the total shift is exact.
The inverse-variance merge sets a shape only. Recalibrate its maximum marginal
RMS over both models. The two free envelopes need not give II twice the GI
fractional width at low k. See budget_check for a tied alternative.
Outputs use a checked_ prefix to preserve the inputs to the original memo.

    bash ../gbias_ia_test/cocoa_python.sh $PWD/tol_nocut_band.py
"""
import json
import os

import numpy as np

import tol_analysis as TA
import tol_band as TB

OUTD, KF, LIM = TA.OUTD, TB.KF, TA.LIM
PROBES = os.environ.get("PROBES", "cs 3x2").split()


def nomap(p, m):
    f = np.load(os.path.join(TA.CAN, f"nocut_{'3x2_' if p == '3x2' else ''}{m}.npz"))
    return f["Mmap"], (f["mask"] if p == "3x2" else np.ones(1080, bool)), f["mu_full"], dict(zip(f["names"].tolist(), f["ref"].tolist()))


def models(KN, ZN, p):
    """{probe p|model: (2, nk, nz)} model/truth - 1 of P_dI and of the E mode of P_II, distinct plus compact pairs."""
    fc = os.path.join(OUTD, f"nocut_models_{p}.npz")
    if not os.path.exists(fc):
        import cancel_tables as CT                              # cosmolike, for its P_NL and growth only
        import build_truth as BTR
        import fit_tatt_flamingo as FTF
        t = np.load(os.path.join(TA.HERE, "data", "truth_tables.npz"))
        P, tm, KW = CT.Projector(), FTF.TATTModel(halofit="takahashi"), t["KW"]
        T = [t["T_dense_gi"], t["T_dense_ee"] + t["T_dense_cpe"]]
        out = {}
        for m in ("NLA", "TATT"):
            M = CT.model_tables(P, tm, m, nomap(p, m)[3], KW)
            e = [M[i]/T[i] - 1 for i in range(2)]
            out[f"{p}|{m}"] = np.array([[np.interp(np.log(KN), np.log(KW), x[np.argmin(abs(BTR.ZD - z))]) for z in ZN] for x in e]).transpose(0, 2, 1)
        np.savez(fc, **out)
    return dict(np.load(fc))


def calibrate(kn, kf, candidate, responses, field):
    """Scale a pair of fractional spectrum envelopes against *every* scored fit.

    The response to the II amplitude already contains a factor two. Undo
    it when converting the candidate spectrum widths to amplitude widths.
    """
    widths = np.array([np.interp(np.log(kn), np.log(kf), y)
                       for y in candidate]) / np.array([[1.], [2.]])
    rms = {m: np.sqrt(np.diag(field.var(a * widths[:, :, None, None])))
           for m, a in responses.items()}
    peak = max(np.max(v) for v in rms.values())
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError("No finite nonzero response to the proposed band")
    factor = LIM / peak
    return candidate * factor, dict(scale=float(factor),
        rms={m: (v * factor).tolist() for m, v in rms.items()})


def main():
    KN, ZN, R = TA.cells()
    cp = np.zeros_like(R["ee"])
    c = np.load(os.path.join(OUTD, "resp_cp.npz"))["cp"]
    cp[:, :, :c.shape[2]] = c
    R["ii"] = R["ee"] + R["bb"] + cp
    ms = json.load(open(os.path.join(OUTD, "band.json")))
    Lz, ms = ms["Lz_used"], ms["measured"]
    knl, Lu, a, rho = (ms[q] for q in ("knl", "Lu", "a", "rho"))
    SCEN = {"fiducial": (knl, Lu, a, Lz, rho), "rougher in k": (knl, Lu/1.5, a, Lz, rho), "smoother in k": (knl, Lu*1.5, a, Lz, rho),
            "no common amplitude": (knl, Lu, 0.0, Lz, rho), "rougher in z": (knl, Lu, a, Lz/2, rho), "smoother in z": (knl, Lu, a, 2*Lz, rho),
            "GI, II independent at high k": (knl, Lu, a, Lz, 0.0), "GI, II same error": (knl, Lu, a, Lz, 1.0)}
    kx = np.geomspace(KN[0], KN[-1], 121)
    assert np.allclose(kx, KF)

    def shape(A, par, smooth=True):
        """(X, k): eps that each k alone allows (0.3 sigma), smoothed over WS in u."""
        w = (TB.tshape(A, TB.Field(KN, ZN, *par), KN, par[0], KF)**2).sum(1)
        if smooth:
            u = TB.uofk(KF, par[0])
            if par[1] <= TB.WU:
                raise ValueError("Window width must be shorter than the scenario coherence length")
            W = np.exp(-(u[:, None] - u)**2/(2*(par[1]**2 - TB.WU**2)))*np.gradient(u)
            w = w @ (W/W.sum(1)[:, None]).T
        return LIM/np.sqrt(w)
    res = dict(about=__doc__, k=KF.tolist(), fits={}, bands={}, **{"pass": {}})
    data = dict(about="No scale cut: error budget of P_dI and P_II (rms error, fraction of the spectrum; P_II distinct plus compact pairs) that shifts "
                "Omega_m or S8 by 0.3 sigma rms when both spectra are wrong at every k and z, NLA and TATT fits combined. errors: model/truth - 1 of the "
                "NLA and TATT fits without a cut, mean over z weighted by the sensitivity and range over 0.6 <= z <= 3. Written by "
                "ladder_camb/tol_nocut_band.py.", k=KF.tolist(), k_err=KN.tolist(), probes={})
    rng, dr, draws = np.random.default_rng(20261224), np.random.default_rng(20261225), {}
    for p in PROBES:
        E = models(KN, ZN, p)
        A, B, F = {}, {q: [] for q in SCEN}, TB.Field(KN, ZN, *SCEN["fiducial"])
        for m in ("NLA", "TATT"):
            M, mask, mu, _ = nomap(p, m)
            A[m] = np.array([TA.push(M, mask, R["gi"]), 2*TA.push(M, mask, R["ii"])])
            for q, par in SCEN.items():
                s = shape(A[m], par)
                f = TB.scales(TB.Field(KN, ZN, *par).var(A[m]*np.array([np.interp(np.log(KN), np.log(KF), x) for x in s])[:, :, None, None]), np.zeros(2))[0]
                B[q].append(f*s*np.array([1, 2])[:, None])
            raw = shape(A[m], SCEN["fiducial"], False)*np.array([1, 2])[:, None]
            f = TB.scales(F.var(A[m]), np.zeros(2))[0]
            res["fits"][f"{p}|{m}"] = dict(mu=mu.tolist(), alone_raw=raw.tolist(), band=B["fiducial"][-1].tolist(), one_size=f)
        band = {q: np.mean([b**-2 for b in v], 0)**-0.5 for q, v in B.items()}
        checks = res.setdefault("calibration", {}).setdefault(p, {})
        for q, par in SCEN.items():
            band[q], checks[q] = calibrate(KN, KF, band[q], A, TB.Field(KN, ZN, *par))
        res["bands"][p] = {q: v.tolist() for q, v in band.items()}
        b = band["fiducial"]
        i = [np.argmin(abs(KF - k)) for k in (0.01, 0.03, 0.1, 0.3, 1, 3, 10)]
        print(f"{p}: budget rms [%] at k = 0.01, 0.03, 0.1, 0.3, 1, 3, 10: P_dI {np.round(100*b[0][i], 1)}, P_II {np.round(100*b[1][i], 1)}")
        lo, hi = (g([v for v in band.values()], 0) for g in (np.min, np.max))
        print(f"   range over the error models: P_dI {np.round(100*lo[0][i], 1)} to {np.round(100*hi[0][i], 1)}, P_II {np.round(100*lo[1][i], 1)} to {np.round(100*hi[1][i], 1)}")
        n = np.array([np.interp(np.log(KN), np.log(KF), x) for x in b])/np.array([1, 2])[:, None]
        o = dict(band=dict(P_dI=b[0].tolist(), P_II=b[1].tolist()), errors={})
        for m in ("NLA", "TATT"):
            x = np.array([np.einsum("xkz,xkza->a", n[:, :, None]*F.draw(rng), A[m]) for _ in range(4000)])   # Monte Carlo of the drawn band
            res["pass"].setdefault(p, {})[m] = float(np.mean(np.abs(x).max(1) < LIM))
            print(f"   {m}: shifts of 4000 draws of the band, rms {np.round(x.std(0), 3)}, both within 0.3 sigma {np.mean(np.abs(x).max(1) < LIM):.2f}; "
                  f"mu of the fit itself {np.round(res['fits'][f'{p}|{m}']['mu'], 2)}")
            e = np.array([n[:, :, None]*F.draw(dr) for _ in range(400)])
            draws[f"{p}|{m}"] = np.einsum("nkz,kzd->nd", e[:, 0], R["gi"]) + 2*np.einsum("nkz,kzd->nd", e[:, 1], R["ii"])
            w = (A[m]**2).sum((0, 1, 3))
            iz = (ZN > 0.5) & (ZN < 3.1)
            e = E[f"{p}|{m}"]
            o["errors"][m] = {X: dict(mean=(q @ w/w.sum()).tolist(), lo=q[:, iz].min(1).tolist(), hi=q[:, iz].max(1).tolist()) for X, q in zip(("P_dI", "P_II"), e)}
            j = [np.argmin(abs(KN - k)) for k in (0.03, 0.1, 0.3, 1, 3)]
            print(f"      error [%] at k = 0.03, 0.1, 0.3, 1, 3: P_dI {np.round(100*np.array(o['errors'][m]['P_dI']['mean'])[j])}, P_II {np.round(100*np.array(o['errors'][m]['P_II']['mean'])[j])}")
        data["probes"][p] = o
    json.dump(res, open(os.path.join(OUTD, "checked_nocut_band.json"), "w"), indent=1)
    if len(PROBES) == 2:
        np.savez(os.path.join(OUTD, "checked_nocut_draws.npz"), **draws)
    d = os.path.join(TA.HERE, "..", "plots", "checked_tol_nocut")
    os.makedirs(d, exist_ok=True)
    json.dump(data, open(os.path.join(d, "data.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

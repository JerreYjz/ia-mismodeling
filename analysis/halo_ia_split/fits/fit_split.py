#!/usr/bin/env python3
"""Halo-model fits to the central and satellite IA spectra of FLAMINGO L1_m8
separately, and the stitched model against the full-sample spectra.

Model family: HMc + alpha (notes/flamingo_vs_tng300/fits/hmc_alpha_fit.py, the
halo model that fits FLAMINGO to k ~ 1), with its tables
(analysis/roman_dchi2/v6: halo_central_tables.npz, halo_tables.npz,
halo_satcoh_tables.npz) and
conventions (P_hE = b(k) P_dE, shear units, k_perp value; v2 b(k), P_NL).
F = c1rhocrit Om / D(z); P_a^GI = I1 P_lin + alpha (P_NL - I1 P_lin),
P_a^II = P_lin + alpha (P_NL - P_lin); TATT(a1, a2, bTA; P) as fit_tatt_flamingo.

  C   centrals (hEc, EcEc, BcBc), the central (2-halo) term:
        dE = TATT_dE(A1, A2, bTA; P_a^GI) f2h - a_c Pc_m / f_c^HOD
        EE = TATT_EE(A1, A2, bTA; P_a^II) f2h + Ns_c + W,  BB likewise
      free A1 [0, 20], A2 [-5, 5], bTA [0, 2], alpha [-1, 2], a_c [0, 1], W.
  S   satellites (hEs, EsEs, BsBs), the satellite (1-halo) term (F21 radial
      alignment, tables / f_s^HOD) plus a large-scale NLA amplitude A1s:
        dE = -A1s F P_a^GI f2h - a1h f1h S_dI(a1h) / f_s^HOD
        EE = (A1s F)^2 P_a^II f2h + a1h^2 f1h S_II(a1h) / f_s^HOD^2 + Ns_s + W
        BB = Ns_s + W
      free A1s [-5, 20], alpha [-1, 2], a1h [0, 3], W.
  Sc  S plus satellites coherently aligned with their host's shape (the HMcs
      satellites of v6 halo_satcoh.py, amplitude a_s [0, 2]):
        dE += -a_s Psm / f_s^HOD,  EE += a_s^2 Pss / f_s^HOD^2,  BB += a_s^2 Pss / f_s^HOD^2
  REF the published full-sample model (alpha_cap of hmc_alpha_fit.py) on the
      full spectra, a check of this code (must reproduce the stored chi2).
  Windows: f1h = 1 - exp(-(k/4)^2), f2h = exp(-(k/6)^2) (F21), or none
      ("_nw" variants of C and S): the k-stitching question.

Stitch (no new fit to the full sample): with f_c, f_s the measured fractions,
    P_hE = f_c b dE_C + f_s b dE_S
    P_EE = f_c^2 EE_C + f_s^2 EE_S + 2 f_c f_s X_EE,  P_BB likewise
    X_EE = A1s F [-TATT_dE(A1, A2, bTA; P_x^II)] f2h + Ns_x + W_x,  X_BB = Ns_x + W_x
    (P_x^II with alpha_x = (alpha_C + alpha_S)/2)
  ST0: W_x = 0 (pure prediction); ST1: W_x fitted to the measured cross
  (EcEs, BcBs). With Sc the cross also carries the coherent central x
  satellite term q Pcs / (2 f_c^HOD f_s^HOD), q = a_c a_s (E = B):
  STc0: q = 0, W_x = 0 (pure prediction); STc1: W_x fitted to the cross;
  STc2: q and W_x fitted to the cross. C and S taken at the same k_max as the comparison.
Ns_c, Ns_s, Ns_x: measured white plateaus (5 <= k <= 9), fixed.

    ~/cocoa/Cocoa/.local/bin/python fit_split.py > fit_log.txt   (several minutes)
Writes split_fits.json.
"""
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import chi2 as chi2_dist

HERE = os.path.dirname(os.path.abspath(__file__))
TOP = os.path.dirname(HERE)
REPO = os.path.expanduser("~/cocoa/ia_mismodeling")
CLONE = os.path.expanduser("~/cocoa/.claude/worktrees/online-env-code-dev-16edd0/ia_mismodeling")
V6 = os.path.join(CLONE, "analysis", "roman_dchi2", "v6")
STORED = os.path.join(CLONE, "notes", "flamingo_vs_tng300", "fits", "hmc_alpha_fits.json")
sys.path.insert(0, os.path.join(REPO, "analysis", "tatt_fit"))
import fit_tatt_flamingo as F  # noqa: E402

KMIN = 0.05
K1H, K2H = 4.0, 6.0
AT_BOUND = 1e-3
MODELS = ("C", "C_nw", "S", "S_nw", "Sc", "REF")
NAMES = {"C": ("A1", "A2", "bTA", "alpha", "a_c", "W"), "S": ("A1s", "alpha", "a1h", "W"),
         "Sc": ("A1s", "alpha", "a1h", "W", "a_s"),
         "REF": ("A1", "A2", "bTA", "a_1h", "a_c", "W", "alpha")}


def cut_rule(ok, kgrid):
    '''Last k_max before two consecutive failures (as hmc_alpha_fit.cut_rule).'''
    for j in range(len(kgrid) - 1):
        if not ok[j] and not ok[j + 1]:
            return float(kgrid[j - 1]) if j > 0 else float("nan")
    return float(kgrid[-1] if ok[-1] else kgrid[-2])


class Snap:
    def __init__(self, i, D, cen, sat, model, stored_k, coh):
        self.z = float(D["zs"][i])
        self.sn = int(D["sns"][i])
        self.k = D["k"][i]
        self.b, self.pnl = D["b"][i], D["PNL"][i]
        self.fc, self.fs = float(D["fc"][i]), float(D["fs"][i])
        self.ns = {x: float(D[f"Ns_{x}"][i]) for x in ("c", "s", "x")}
        self.ns_full = float(D["Ns_full"][i])
        self.y = {"C": np.array([D["hEc"][i], D["EcEc"][i], D["BcBc"][i]]),
                  "S": np.array([D["hEs"][i], D["EsEs"][i], D["BsBs"][i]]),
                  "X": np.array([D["EcEs"][i], D["BcBs"][i]]),
                  "REF": D["y_full"][i]}
        self.e = {"C": np.array([D["hEc_err"][i], D["EcEc_err"][i], D["BcBc_err"][i]]),
                  "S": np.array([D["hEs_err"][i], D["EsEs_err"][i], D["BsBs_err"][i]]),
                  "X": np.array([D["EcEs_err"][i], D["BcBs_err"][i]]),
                  "REF": D["err_full"][i]}
        t = int(np.argmin(np.abs(cen["zs"] - self.z)))
        assert abs(cen["zs"][t] - self.z) < 1e-6 and abs(sat["zs"][t] - self.z) < 1e-6
        idx = np.searchsorted(cen["k_all"], self.k)
        assert np.allclose(cen["k_all"][idx], self.k, rtol=1e-4)
        self.plin, self.i1, self.pc = cen["Plin"][t][idx], cen["I1m"][t][idx], cen["Pc_m"][t][idx]
        idx6 = np.searchsorted(sat["k_all"], self.k)
        assert np.allclose(sat["k_all"][idx6], self.k, rtol=1e-4)
        self.sdi, self.sii = sat["SdI"][t][:, idx6], sat["SII"][t][:, idx6]
        self.log_a = np.log(np.maximum(sat["a_grid"], 1e-6))
        self.fc_hod, self.fs_hod = float(sat["hod"][t][5]), float(sat["hod"][t][6])
        assert abs(coh["zs"][t] - self.z) < 1e-6
        idc = np.searchsorted(coh["k_all"], self.k)
        assert np.allclose(coh["k_all"][idc], self.k, rtol=1e-4)
        self.pcs, self.pss, self.psm = (coh[n][t][idc] for n in ("Pcs", "Pss", "Psm"))
        self.model = model
        self.kern = model.kernels(self.z, self.k)
        self.Fz = model.cosmo["Om"]*F.C1RHOCRIT/model.D(self.z)
        self.win = {True: (-np.expm1(-(self.k/K1H)**2), np.exp(-(self.k/K2H)**2)),
                    False: (np.ones_like(self.k), np.ones_like(self.k))}

    def sat_at(self, table, a1h):
        x = np.log(max(a1h, 1e-6))
        j = int(np.clip(np.searchsorted(self.log_a, x), 1, self.log_a.size - 1))
        w = np.clip((x - self.log_a[j - 1])/(self.log_a[j] - self.log_a[j - 1]), 0, 1)
        return table[j - 1]*(1 - w) + table[j]*w

    def pa(self, alpha):
        return (self.i1*self.plin + alpha*(self.pnl - self.i1*self.plin), self.plin + alpha*(self.pnl - self.plin))

    def tatt(self, a1, a2, bta, p):
        return self.model.predict(self.z, self.k, a1, a2, bta, 1.0, K=self.kern, PNL=p, Ns=0.0)

    def parts_C(self, x, win=True):
        a1, a2, bta, alpha, ac, w = x
        f1, f2 = self.win[win]
        pgi, pii = self.pa(alpha)
        gi, ii = self.tatt(a1, a2, bta, pgi), self.tatt(a1, a2, bta, pii)
        dE = gi["dE"]*f2 - ac*self.pc/self.fc_hod
        return dE, ii["EE"]*f2 + self.ns["c"] + w, ii["BB"]*f2 + self.ns["c"] + w

    def parts_S(self, x, win=True):
        a1s, alpha, a1h, w = x[:4]
        a_s = x[4] if len(x) > 4 else 0.0
        f1, f2 = self.win[win]
        pgi, pii = self.pa(alpha)
        coh = a_s**2*self.pss/self.fs_hod**2
        dE = -a1s*self.Fz*pgi*f2 - a1h*f1*self.sat_at(self.sdi, a1h)/self.fs_hod - a_s*self.psm/self.fs_hod
        EE = (a1s*self.Fz)**2*pii*f2 + a1h**2*f1*self.sat_at(self.sii, a1h)/self.fs_hod**2 + coh + self.ns["s"] + w
        return dE, EE, coh + self.ns["s"] + w

    def parts_REF(self, x):
        '''hmc_alpha_fit.Snapshot.parts with N_s = the full plateau.'''
        a1, a2, bta, a1h, ac, w, alpha = x
        f1, f2 = self.win[True]
        pgi, pii = self.pa(alpha)
        gi, ii = self.tatt(a1, a2, bta, pgi), self.tatt(a1, a2, bta, pii)
        dE = gi["dE"]*f2 - a1h*f1*self.sat_at(self.sdi, a1h) - ac*self.pc
        EE = ii["EE"]*f2 + a1h**2*f1*self.sat_at(self.sii, a1h) + self.ns_full + w
        return dE, EE, ii["BB"]*f2 + self.ns_full + w

    def predict(self, mdl, x):
        if mdl.startswith("C"):
            dE, EE, BB = self.parts_C(x, win=not mdl.endswith("_nw"))
        elif mdl.startswith("S"):
            dE, EE, BB = self.parts_S(x, win=not mdl.endswith("_nw"))
        else:
            dE, EE, BB = self.parts_REF(x)
        return np.array([self.b*dE, EE, BB])

    def cross(self, xc, xs, wx, win=True, q=0.0):
        '''Model of the shape cross (EcEs, BcBs) from the C and S parameters;
        q = a_c a_s, the coherent central x satellite term (E = B).'''
        a1, a2, bta, alpha_c = xc[:4]
        a1s, alpha_s = xs[:2]
        f1, f2 = self.win[win]
        _, pii = self.pa(0.5*(alpha_c + alpha_s))
        ee = -a1s*self.Fz*self.tatt(a1, a2, bta, pii)["dE"]*f2
        coh = q*self.pcs/(2*self.fc_hod*self.fs_hod)
        return np.array([ee + coh + self.ns["x"] + wx, coh + self.ns["x"] + wx])

    def stitch(self, xc, xs, wx, win=True, q=0.0, smdl="S"):
        tag = "" if win else "_nw"
        C = self.predict("C" + tag, xc)
        S = self.predict(smdl + tag, xs)
        X = self.cross(xc, xs, wx, win, q)
        fc, fs = self.fc, self.fs
        return np.array([fc*C[0] + fs*S[0], fc**2*C[1] + fs**2*S[1] + 2*fc*fs*X[0],
                         fc**2*C[2] + fs**2*S[2] + 2*fc*fs*X[1]])

    def bounds(self, mdl):
        wsc = abs(self.ns_full) + abs(self.ns["c" if mdl.startswith("C") else "s"])
        if mdl.startswith("C"):
            return np.array([0.0, -5.0, 0.0, -1.0, 0.0, -wsc]), np.array([20.0, 5.0, 2.0, 2.0, 1.0, 5*wsc])
        # satellites: the total white term Ns_s + W stays >= 0 (the coherent sat-sat
        # term still contributes at 5 to 9 h/Mpc, so Ns_s is an upper estimate)
        wlo = -max(self.ns["s"], 0.0)
        if mdl == "Sc":
            return np.array([-5.0, -1.0, 0.0, wlo, 0.0]), np.array([20.0, 2.0, 3.0, 5*wsc, 2.0])
        if mdl.startswith("S"):
            return np.array([-5.0, -1.0, 0.0, wlo]), np.array([20.0, 2.0, 3.0, 5*wsc])
        return (np.array([0.0, -5.0, 0.0, 0.0, 0.0, -self.ns_full, -1.0]),
                np.array([20.0, 5.0, 2.0, 3.0, 1.0, 5*self.ns_full, 2.0]))

    def starts(self, mdl):
        if mdl.startswith("C"):
            return [[a1, a2, bta, al, ac, 0.0] for a1 in (4.0,) for a2 in (-1.0, 0.0) for bta in (0.1, 0.5)
                    for al in (0.0, 0.5, 1.0) for ac in (0.0, 0.5)]
        if mdl == "Sc":
            return [[a1s, al, a1h, 0.0, a_s] for a1s in (3.0,) for al in (0.0, 0.5, 1.0) for a1h in (1e-3, 0.02, 0.3)
                    for a_s in (0.05, 0.3, 1.0)]
        if mdl.startswith("S"):
            return [[a1s, al, a1h, 0.0] for a1s in (0.0, 3.0) for al in (0.0, 0.5, 1.0) for a1h in (1e-3, 0.02, 0.3)]
        return [[a1, a2, bta, a1h, ac, w, al] for a1, a2, bta, a1h, ac in
                ([4.0, -1.0, 0.1, 1e-3, 0.0], [4.0, -1.0, 0.3, 0.02, 1.0], [4.0, 0.0, 0.5, 0.05, 0.5])
                for w in (0.0, 0.5*self.ns_full) for al in (0.0, 0.5, 1.0)]

    def fit(self, mdl, kmax, warm=None):
        key = "REF" if mdl == "REF" else mdl[0]
        lo, hi = self.bounds(mdl)
        m = (self.k >= KMIN) & (self.k <= kmax*(1 + 1e-9))
        y, e = self.y[key], self.e[key]

        def resid(x):
            return ((y - self.predict(mdl, x))/e)[:, m].ravel()
        best = None
        st = self.starts(mdl) + ([list(warm)] if warm is not None else [])
        for x0 in st:
            r = least_squares(resid, np.clip(np.array(x0, float), lo + 1e-9*(hi - lo), hi - 1e-9*(hi - lo)),
                              bounds=(lo, hi), x_scale="jac", max_nfev=400)
            if best is None or r.cost < best.cost:
                best = r
        x = best.x
        width = hi - lo
        atb = (x - lo < AT_BOUND*width) | (hi - x < AT_BOUND*width)
        act = np.where(~atb)[0]
        cov = np.linalg.pinv(best.jac[:, act].T@best.jac[:, act])
        sig = np.full(len(x), np.nan)
        sig[act] = np.sqrt(np.clip(np.diag(cov), 0, None))
        nu = int(3*m.sum() - len(x))
        c2 = float(2*best.cost)
        return dict(x=x.tolist(), sig=sig.tolist(), at_bound=atb.tolist(), chi2=c2, nu=nu,
                    p=float(chi2_dist.sf(c2, nu)) if nu > 0 else 1.0, nk=int(m.sum()))

    def fit_wx(self, xc, xs, kmax, win=True, fit_q=False):
        '''W_x (and q = a_c a_s when fit_q) fitted to the measured cross.'''
        m = (self.k >= KMIN) & (self.k <= kmax*(1 + 1e-9))
        wsc = abs(self.ns_full) + abs(self.ns["x"])

        def resid(p):
            return ((self.y["X"] - self.cross(xc, xs, p[0], win, p[1] if fit_q else 0.0))/self.e["X"])[:, m].ravel()
        lo, hi = [-5*wsc] + ([0.0] if fit_q else []), [5*wsc] + ([4.0] if fit_q else [])
        best = None
        for q0 in ((0.01, 0.3, 1.0) if fit_q else (None,)):
            r = least_squares(resid, [0.0] + ([q0] if fit_q else []), bounds=(lo, hi))
            if best is None or r.cost < best.cost:
                best = r
        return [float(v) for v in best.x], float(2*best.cost), int(2*m.sum() - len(best.x))

    def chi2_full(self, pred, kmax):
        m = (self.k >= KMIN) & (self.k <= kmax*(1 + 1e-9))
        r = ((self.y["REF"] - pred)/self.e["REF"])[:, m]
        return float(np.sum(r**2)), int(r.size), [float(np.sum(q**2)) for q in r]


def main():
    t0 = time.time()
    D = np.load(os.path.join(TOP, "spectra", "split_data.npz"))
    cen = np.load(os.path.join(V6, "halo_central_tables.npz"))
    sat = np.load(os.path.join(V6, "halo_tables.npz"))
    coh = np.load(os.path.join(V6, "halo_satcoh_tables.npz"))
    stored = json.load(open(STORED))
    kgrid = np.array(stored["kgrid"])
    model = F.TATTModel(halofit="takahashi")
    out = dict(about=__doc__.split("\n\n")[0], kgrid=kgrid.tolist(), kmin=KMIN, names=NAMES,
               zs=D["zs"].tolist(), sns=D["sns"].tolist(), snaps=[])
    for i in range(len(D["zs"])):
        s = Snap(i, D, cen, sat, model, kgrid, coh)
        rec = dict(z=s.z, sn=s.sn, fc=s.fc, fs=s.fs, fc_hod=s.fc_hod, fs_hod=s.fs_hod, Ns=s.ns, Ns_full=s.ns_full,
                   fits={m: [] for m in MODELS},
                   stitch={v: [] for v in ("ST0", "ST1", "ST0_nw", "ST1_nw", "STc0", "STc1", "STc2")},
                   wx={v: [] for v in ("win", "nw", "coh")})
        warm = {m: None for m in MODELS}
        for kmax in kgrid:
            for mdl in MODELS:
                r = s.fit(mdl, kmax, warm[mdl])
                warm[mdl] = r["x"]
                rec["fits"][mdl].append(r)
            for win, tag in ((True, ""), (False, "_nw")):
                xc = rec["fits"]["C" + tag][-1]["x"]
                xs = rec["fits"]["S" + tag][-1]["x"]
                (wx,), c2x, nux = s.fit_wx(xc, xs, kmax, win)
                rec["wx"]["win" if win else "nw"].append(dict(Wx=wx, chi2=c2x, nu=nux))
                for v, w in (("ST0", 0.0), ("ST1", wx)):
                    c2, n, per = s.chi2_full(s.stitch(xc, xs, w, win), kmax)
                    rec["stitch"][v + tag].append(dict(chi2=c2, n=n, per_probe=per))
            xc = rec["fits"]["C"][-1]["x"]
            xs = rec["fits"]["Sc"][-1]["x"]
            q0 = xc[4]*xs[4]
            (wx, q), c2x, nux = s.fit_wx(xc, xs, kmax, True, fit_q=True)
            (wx1,), c2x1, nux1 = s.fit_wx(xc, xs, kmax, True)
            rec["wx"]["coh"].append(dict(Wx=wx, q=q, q_pred=q0, chi2=c2x, nu=nux, Wx1=wx1, chi2_1=c2x1, nu_1=nux1))
            for v, w, qq in (("STc0", 0.0, 0.0), ("STc1", wx1, 0.0), ("STc2", wx, q)):
                c2, n, per = s.chi2_full(s.stitch(xc, xs, w, True, qq, "Sc"), kmax)
                rec["stitch"][v].append(dict(chi2=c2, n=n, per_probe=per))
        for mdl in MODELS:
            rec["cut_" + mdl] = cut_rule(np.array([r["p"] >= 0.05 for r in rec["fits"][mdl]]), kgrid)
        # the stored full-sample fit (alpha_cap) at the same snapshot, for the REF check
        j = stored["zs"].index(round(s.z, 2)) if round(s.z, 2) in stored["zs"] else None
        if j is not None:
            st = stored["variants"]["alpha_cap"]
            rec["stored_alpha_cap_chi2"] = st["chi2"][j]
            rec["stored_alpha_cap_x"] = st["x"][j]
        out["snaps"].append(rec)
        print(f"z = {s.z:.1f} done [{time.time() - t0:.0f} s]", flush=True)
    with open(os.path.join(HERE, "split_fits.json"), "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()

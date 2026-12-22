#!/usr/bin/env python3
"""The IA model error of the step-2 ladder fits split by spectrum and range of k, projected by
cosmolike from explicit tables (no response basis).

The step-2 truth (build_truth.py, data stitch at k_s = 0.1) enters the data through four table
sets on the dense z nodes ZD and the wide k grid KW: gi (P_dE), ee (P_EE), bb (P_BB, through the
E path with xi_- flipped) and the compact pairs cpe/cpb (xi_+- only, ell_max 1e6). A fit's model
at its reference point (results_step2.json "ref": D3A, Delta z = m = 0, b = B1_FLAM, the IA
parameters fitted at that cosmology) is written on the same grid:
    M_gi, M_ee, M_bb   the native NLA/TATT spectra of fit_tatt_flamingo.TATTModel.predict
                       (cosmolike's conventions: c1rhocrit 0.01389, pivot 1.62), with
                       cosmolike's own P_NL (the CAMB Takahashi of the truth) in the NLA terms
                       and its growth D(z) = sqrt(P_L(z)/P_L(0)) at k = 0.05/Mpc; the FAST-PT
                       kernels (k <= 30 h/Mpc) are held as ratios to P_NL above 30.
The model error of spectrum X is T_X - M_X (truth minus model, the sign of data minus model).
Each range r of RANGES gets the window W_r(k) = 1 on the KW nodes inside it, 0 elsewhere;
the W_r add up to 1 on every node and cosmolike interpolates the tables bilinearly in
(z, ln k), so the pieces add up exactly to the projection of the whole error (the k < 1e-4
power-law extrapolation reads only the lowest nodes, which only the first range holds).
    GI|r   proj_gi(W_r (T_gi - M_gi))
    II|r   proj_ee(W_r (T_ee - M_ee)) + flip(proj_bb(W_r (T_bb - M_bb))) + cp(W_r T_cp):
           II E+B as one spectrum (the model has no compact pairs)
The truth parts proj(W_r T_X) do not depend on the fit and are projected once
(cancel/truth_pieces.npz); the model parts per fit (cancel/pieces_<probe>_<model>_<K0>.npz).
Checks stored with each fit: model_native, cosmolike's own NLA/TATT IA vector at ref
(dv_native minus the zero-IA vector), against model_sim = sum_r proj(W_r M_X), the projection
of the Python model; and truth_sim = sum_r proj(W_r T_X) against truth_ia.npz step2_3x2.

    bash ../gbias_ia_test/cocoa_python.sh $PWD/cancel_tables.py [--truth] [probe model K0 ...]
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_truth as BTR                                       # noqa: E402  (sets the import paths)
from cosmolike_xi_ia import write_set                           # noqa: E402
from cosmolike_driver import Cosmolike                          # noqa: E402
from driver3x2 import Cosmolike3x2                              # noqa: E402
import fit_tatt_flamingo as FTF                                 # noqa: E402

OUTD = os.path.join(HERE, "cancel")
TAB = os.path.join(HERE, "tables", "cancel")                   # scratch table sets (not committed)
RES = os.path.join(HERE, "results_step2.json")
RANGES = [(0.0, 0.06), (0.06, 0.3), (0.3, np.inf)]
X0 = 1.62
KFPT = 30.0                                                      # top of the FAST-PT kernels [h/Mpc]
NXI, NGT = BTR.NXI, BTR.NGT
SN = list(range(1000, 1000 + len(BTR.ZD)))                      # the dense table ids of build_truth


def rname(lo, hi):
    return f"{lo:g}|{hi:g}"


def windows(KW):
    return {rname(lo, hi): ((KW >= lo) & (KW < hi)).astype(float) for lo, hi in RANGES}


def find_key(probe, mdl, K0):
    """The step-2 ladder key of (probe, model, K0)."""
    runs = json.load(open(RES))["runs"]
    pre = f"{probe}+cmb|{mdl}|{K0:g}|FLAMlinbEB|"
    keys = [k for k in runs if k.startswith(pre)]
    assert len(keys) == 1, (pre, keys)
    return keys[0], runs[keys[0]]


class Projector:
    """cosmolike's sim_IA path of build_truth.project at the truth's settings."""

    def __init__(self):
        self.cl = Cosmolike3x2(BTR.SO_SIM, BTR.DATA, lmax=100000, threads=8, **BTR.ACC)
        self.cx = None
        h = self.cl.h
        self.h = h
        self.t0 = time.time()
        self.x0 = None
        self.x0c = None

    def pnl(self, z, KW):
        return self.cl.PKNL.P(z, KW*self.cl.h)*self.cl.h**3

    def growth(self, z):
        P = self.cl.PKL
        return float(np.sqrt(P.P(z, 0.05)/P.P(0.0, 0.05)))

    def run(self, slot, PdE, PEE, KW):
        """The 3x2pt vector of the tables minus that of zero tables (slot: a reused table folder)."""
        d = write_set(TAB, slot, SN, PdE, PEE, k=KW)
        self.cl.use_sim_tables(d, SN, BTR.ZD, 1)
        v = np.asarray(self.cl.dv_sim(B1=BTR.B1_FLAM))
        if self.x0 is None and slot != "zero":
            raise RuntimeError("project the zero tables first")
        return v if slot == "zero" else v - self.x0

    def zero(self, KW):
        z = np.zeros((len(BTR.ZD), len(KW)))
        self.x0 = self.run("zero", z, z, KW)

    def cp(self, PEE, KW):
        """Compact pairs: xi_+- only, ell_max 1e6 (as build_truth), padded to the 3x2pt length."""
        if self.cx is None:
            self.cx = Cosmolike(BTR.SO_SIM, BTR.DATA, lmax=1000000, threads=8, **BTR.ACC)
            z = np.zeros((len(BTR.ZD), len(KW)))
            d = write_set(TAB, "cp_zero", SN, z, z, k=KW)
            self.cx.use_sim_tables(d, SN, BTR.ZD, 1)
            self.x0c = np.asarray(self.cx.xi_sim())
        z = np.zeros_like(PEE)
        d = write_set(TAB, "cp_work", SN, z, PEE, k=KW)
        self.cx.use_sim_tables(d, SN, BTR.ZD, 1)
        out = np.zeros(NXI + NGT + 120)
        out[:NXI] = np.asarray(self.cx.xi_sim()) - self.x0c
        return out


def truth_pieces(P, T, KW):
    """proj(W_r T_X) per range, and their sum."""
    W = windows(KW)
    out = {}
    for r, w in W.items():
        out[f"gi|{r}"] = P.run("work_gi", T["gi"]*w, 0*T["gi"], KW)
        out[f"ee|{r}"] = P.run("work_ee", 0*T["ee"], T["ee"]*w, KW)
        out[f"bb|{r}"] = BTR.flip_b(P.run("work_bb", 0*T["bb"], T["bb"]*w, KW))
    # the compact pairs last: the second cosmolike instance (ell_max 1e6, xi only) resets the
    # library's global state, after which the first one's gamma_t and w rows are wrong
    for r, w in W.items():
        e = P.cp(T["cpe"]*w, KW)
        b = P.cp(T["cpb"]*w, KW)
        b[NXI//2:NXI] *= -1                                       # B: xi_- flipped
        out[f"cp|{r}"] = e + b
        print(f"   truth {r}: {time.time() - P.t0:.0f} s", flush=True)
    out["truth_sim"] = sum(v for k, v in out.items())
    return out


def model_tables(P, tm, mdl, ref, KW):
    """(M_gi, M_ee, M_bb) of the native model at the reference IA parameters on (ZD, KW)."""
    tatt = mdl == "TATT"
    A1, e1 = ref["roman_A1_1"], ref["roman_A1_2"]
    A2, e2 = (ref["roman_A2_1"], ref["roman_A2_2"]) if tatt else (0.0, 0.0)
    bTA = ref["roman_BTA_1"] if tatt else 0.0
    lo = KW <= KFPT
    out = np.zeros((3, len(BTR.ZD), len(KW)))
    for s, z in enumerate(BTR.ZD):
        Pz = P.pnl(z, KW)
        tm._D = (lambda zz, d=P.growth: d(float(zz)))             # cosmolike's growth
        x = (1 + z)/X0
        a1, a2 = A1*x**e1, A2*x**e2
        p = tm.predict(z, KW[lo], a1, a2, bTA, 1.0, PNL=Pz[lo])
        for i, q in enumerate(("dE", "EE", "BB")):
            r = np.empty(len(KW))
            r[lo] = p[q]/Pz[lo]
            r[~lo] = r[lo][-1]                                    # ratio to P_NL held above 30
            out[i, s] = r*Pz
    return out


def model_pieces(P, tm, probe, mdl, K0, KW):
    key, row = find_key(probe, mdl, K0)
    ref = row["ref"]
    M = model_tables(P, tm, mdl, ref, KW)
    W = windows(KW)
    out = {}
    for r, w in W.items():
        out[f"gi|{r}"] = P.run("work_gi", M[0]*w, 0*M[0], KW)
        out[f"ee|{r}"] = P.run("work_ee", 0*M[1], M[1]*w, KW)
        out[f"bb|{r}"] = BTR.flip_b(P.run("work_bb", 0*M[2], M[2]*w, KW))
    out["model_sim"] = sum(v for v in out.values())
    # cosmolike's own model at ref, minus the zero-IA vector
    tatt = mdl == "TATT"
    A1 = [ref["roman_A1_1"], ref["roman_A1_2"]]
    A2 = [ref["roman_A2_1"], ref["roman_A2_2"]] if tatt else [0.0, 0.0]
    BTA = [ref["roman_BTA_1"]] if tatt else [0.0]
    v1 = P.cl.dv_native(ia_model=1 if tatt else 0, A1=A1, A2=A2, BTA=BTA, B1=BTR.B1_FLAM)
    v0 = P.cl.dv_native(ia_model=0, A1=[0.0, 0.0], A2=[0.0, 0.0], BTA=[0.0], B1=BTR.B1_FLAM)
    out["model_native"] = np.asarray(v1) - np.asarray(v0)
    return key, ref, out


def main():
    a = sys.argv[1:]
    os.makedirs(OUTD, exist_ok=True)
    os.makedirs(TAB, exist_ok=True)
    t = np.load(os.path.join(HERE, "data", "truth_tables.npz"))
    KW = t["KW"]
    P = Projector()
    # the truth tables were built with this cosmolike's P_NL: check before using them
    pn = np.array([P.pnl(z, KW) for z in BTR.ZD])
    dev = float(np.max(np.abs(pn/t["T_dense_P"] - 1)))
    print(f"P_NL against the truth tables' P: max |ratio - 1| = {dev:.2e}", flush=True)
    assert dev < 1e-6
    P.zero(KW)
    do_truth = "--truth" in a
    if do_truth:
        a.remove("--truth")
    tm = FTF.TATTModel(halofit="takahashi")
    for i in range(0, len(a), 3):
        probe, mdl, K0 = a[i], a[i + 1], float(a[i + 2])
        key, ref, out = model_pieces(P, tm, probe, mdl, K0, KW)
        n = NXI if probe == "cs" else len(out["model_native"])
        d = out["model_sim"][:n] - out["model_native"][:n]
        print(f"{key}: max |model_sim - model_native| / max|model_native| = "
              f"{np.abs(d).max()/np.abs(out['model_native'][:n]).max():.2e} "
              f"[{time.time() - P.t0:.0f} s]", flush=True)
        f = os.path.join(OUTD, f"pieces_{probe}_{mdl}_{K0:g}.npz")
        np.savez(f, **out, key=key, ref=json.dumps(ref), about=__doc__)
    if do_truth:       # last: its compact pairs spoil the main instance (truth_pieces)
        T = {q: t[f"T_dense_{q}"] for q in ("gi", "ee", "bb", "cpe", "cpb")}
        out = truth_pieces(P, T, KW)
        ref = np.load(os.path.join(HERE, "data", "truth_ia.npz"))["step2_3x2"]
        w = np.abs(ref).max()
        print(f"truth: max |sum of pieces - truth_ia step2_3x2| / max|truth| = "
              f"{np.abs(out['truth_sim'] - ref).max()/w:.2e}", flush=True)
        np.savez(os.path.join(OUTD, "truth_pieces.npz"), **out, about=__doc__)


if __name__ == "__main__":
    main()

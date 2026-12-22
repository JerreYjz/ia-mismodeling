#!/usr/bin/env python3
"""The spline error band of the IA spectra (v9/spline_budget.py, figure spline_band of the
error-budget note) on the step-2 ladder setup: the data-stitch truth (k_s = 0.1, direct P_dI,
E+B II with the Cm taper), CAMB, every parameter free with the Delta z and CMB priors,
cosmic shear with no scale cut.

Basis (as spline_budget.py): natural cubic cardinal splines B_i in ln k, nodes n per decade
through 0.2 h/Mpc (n = 2, 3), free for 0.2 <= k_i <= 2, the grid extended past 0.01 and
10 h/Mpc; B_i = 0 outside the grid. A coefficient p_i is the fractional error
    P_X(k, z) -> P_X(k, z) [1 + p_i B_i(k)]   at every z,
X = GI (the gi tables) or II (E and B together: ee, bb and the compact pairs). Its data
response is projected by cosmolike from the explicit truth tables (cancel_tables.Projector,
exact: the projection is linear in the tables), and its shift through the no-cut NLA map
(nocut_maps.py): A[:, i] = Mmap @ response_i, (Omega_m, S8) in sigma per unit p_i.
Budget (as spline_budget.py, TOL = 0.3, capped at 100%):
    node tolerance  t_i = TOL / max_p |A_pi|
    band            every coefficient wrong at once, independently, rms sigma_i = lam t_i,
                    lam = TOL / max_p sqrt(sum_i A_pi^2 t_i^2) (rms shift of the limiting
                    parameter TOL); b68(k) = sqrt(sum_i sigma_i^2 B_i(k)^2), 95%: 1.96 b68.
Models: P^model/P^truth - 1 of NLA and TATT at their no-cut references (nocut_maps.py: IA
fitted at the fiducial cosmology), GI: P_dE, II: the E mode (model EE over truth ee + compact
pairs E), at the snapshots 0.2 <= z <= 2 (truth tables T_snap_*), mean and range, on the 61 tents
0.01 to 10 h/Mpc. Writes cancel/spline_band.json and plots/ks01_spline_band/data.json.

    bash ../gbias_ia_test/cocoa_python.sh $PWD/spline_band.py
"""
import json
import os
import sys
import time

import numpy as np
from scipy.interpolate import CubicSpline

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cancel_tables as CT                                      # noqa: E402  (sets the import paths)
import build_truth as BTR                                       # noqa: E402
import fit_tatt_flamingo as FTF                                 # noqa: E402

OUTD = os.path.join(HERE, "cancel")
FIG = os.path.join(HERE, "..", "plots", "ks01_spline_band", "data.json")
FINE = np.logspace(-2, 1, 61)                                    # the 61 tents of the v9 base
K_LO, K_HI, K_REF = 0.2, 2.0, 0.2
DENSITIES = (2, 3)
KBAND = np.logspace(np.log10(0.03), 1, 241)
TOL, CAP = 0.3, 1.0
ZCORE = (0.2, 2.0)
NXI = BTR.NXI


def grid(n):
    """Nodes n per decade through K_REF, past both ends of the tents, and the free ones."""
    j0 = int(np.floor(n*np.log10(FINE[0]/K_REF))) - 1
    j1 = int(np.ceil(n*np.log10(FINE[-1]/K_REF))) + 1
    nodes = K_REF*10.0**(np.arange(j0, j1 + 1)/n)
    free = np.where((nodes >= K_LO*(1 - 1e-9)) & (nodes <= K_HI*(1 + 1e-9)))[0]
    return nodes, free


def cardinal(k, nodes, free):
    """(n_free, len(k)): natural cubic cardinal splines in ln k, zero outside the node grid."""
    out = []
    inside = (k >= nodes[0]) & (k <= nodes[-1])
    for i in free:
        e = np.zeros(len(nodes))
        e[i] = 1.0
        out.append(np.where(inside, CubicSpline(np.log(nodes), e, bc_type="natural")(np.log(k)), 0.0))
    return np.array(out)


def responses(P, T, KW):
    """{n: {X: (n_free, NXI)}}: xi_+- response of each unit coefficient."""
    out = {n: {"GI": [], "II": []} for n in DENSITIES}
    Bs = {n: cardinal(KW, *grid(n)) for n in DENSITIES}
    z = np.zeros_like(T["gi"])
    for n in DENSITIES:
        for B in Bs[n]:
            out[n]["GI"].append(P.run("work_gi", T["gi"]*B, z, KW)[:NXI])
            ee = P.run("work_ee", z, T["ee"]*B, KW)
            bb = BTR.flip_b(P.run("work_bb", z, T["bb"]*B, KW))
            out[n]["II"].append((ee + bb)[:NXI])
    # compact pairs last (their cosmolike instance spoils the main one)
    for n in DENSITIES:
        for i, B in enumerate(Bs[n]):
            e = P.cp(T["cpe"]*B, KW)
            b = P.cp(T["cpb"]*B, KW)
            b[NXI//2:NXI] *= -1
            out[n]["II"][i] = out[n]["II"][i] + (e + b)[:NXI]
    return {n: {X: np.array(v) for X, v in d.items()} for n, d in out.items()}


def model_errors(P, tm, t, KW):
    """{model: {X: (mean, lo, hi)}} of P^model/P^truth - 1 over the core snapshots, on FINE."""
    zs = t["zs"]
    core = np.where((zs >= ZCORE[0] - 1e-9) & (zs <= ZCORE[1] + 1e-9))[0]
    tru = {"GI": t["T_snap_gi"], "II": t["T_snap_ee"] + t["T_snap_cpe"]}
    out = {}
    for mdl in ("NLA", "TATT"):
        f = np.load(os.path.join(OUTD, f"nocut_{mdl}.npz"))
        ref = dict(zip(f["names"], f["ref"]))
        e = {"GI": [], "II": []}
        for s in core:
            z = float(zs[s])
            M = model_tables_z(P, tm, mdl, ref, z, KW)
            for X, i in (("GI", 0), ("II", 1)):
                r = M[i]/tru[X][s] - 1
                e[X].append(np.interp(np.log(FINE), np.log(KW), r))
        out[mdl] = {X: dict(mean=np.mean(v, 0).tolist(), lo=np.min(v, 0).tolist(), hi=np.max(v, 0).tolist())
                    for X, v in e.items()}
        out[mdl]["ref"] = {q: float(ref[q]) for q in ref if q.startswith("roman_A") or q.startswith("roman_BTA")}
    return out, zs[core].tolist()


def model_tables_z(P, tm, mdl, ref, z, KW):
    """(M_dE, M_EE, M_BB) at one z, as cancel_tables.model_tables."""
    tatt = mdl == "TATT"
    x = (1 + z)/CT.X0
    a1 = ref["roman_A1_1"]*x**ref["roman_A1_2"]
    a2 = ref["roman_A2_1"]*x**ref["roman_A2_2"] if tatt else 0.0
    bTA = ref["roman_BTA_1"] if tatt else 0.0
    tm._D = (lambda zz, d=P.growth: d(float(zz)))
    Pz = P.pnl(z, KW)
    lo = KW <= CT.KFPT
    p = tm.predict(z, KW[lo], a1, a2, bTA, 1.0, PNL=Pz[lo])
    out = []
    for q in ("dE", "EE", "BB"):
        r = np.empty(len(KW))
        r[lo] = p[q]/Pz[lo]
        r[~lo] = r[lo][-1]
        out.append(r*Pz)
    return out


def main():
    t0 = time.time()
    t = np.load(os.path.join(HERE, "data", "truth_tables.npz"))
    KW = t["KW"]
    P = CT.Projector()
    P.zero(KW)
    tm = FTF.TATTModel(halofit="takahashi")
    models, zcore = model_errors(P, tm, t, KW)
    T = {q: t[f"T_dense_{q}"] for q in ("gi", "ee", "bb", "cpe", "cpb")}
    R = responses(P, T, KW)
    f = np.load(os.path.join(OUTD, "nocut_NLA.npz"))
    Mmap = f["Mmap"]
    res = {"map": "nocut_NLA", "sigma": f["sig"].tolist(), "dens": {}}
    band = {}
    for n in DENSITIES:
        nodes, free = grid(n)
        Bp = cardinal(KBAND, nodes, free)
        res["dens"][str(n)] = {}
        band[str(n)] = {}
        for X in ("GI", "II"):
            A = Mmap @ R[n][X].T                                      # (2, n_free)
            tt = np.array([min(TOL/np.max(np.abs(A[:, i])), CAP) for i in range(A.shape[1])])
            lam = TOL/np.max(np.sqrt((A**2*tt[None, :]**2).sum(1)))
            sig_i = lam*tt
            b68 = np.sqrt((sig_i[:, None]**2*Bp**2).sum(0))
            res["dens"][str(n)][X] = dict(nodes=nodes[free].tolist(), shift=A.tolist(), node_tol=tt.tolist(),
                                          band_lambda=float(lam), band_sigma_i=sig_i.tolist())
            band[str(n)][X] = dict(b68=b68.tolist(), lam=float(lam), sigma_i=sig_i.tolist())
            print(f"n = {n}, {X}: nodes {np.round(nodes[free], 3).tolist()}, node tolerance "
                  f"{[round(100*v, 1) for v in tt]} %, band sigma_i {[round(100*v, 1) for v in sig_i]} %",
                  flush=True)
    for m in models:
        print(f"{m} no-cut reference {models[m]['ref']}; error at k = 0.2, 1: "
              + ", ".join(f"{X} {100*np.interp(0.2, FINE, models[m][X]['mean']):.1f}%, "
                          f"{100*np.interp(1.0, FINE, models[m][X]['mean']):.1f}%" for X in ("GI", "II")),
              flush=True)
    json.dump(dict(about=__doc__, budget=res, models=models, z_core=zcore),
              open(os.path.join(OUTD, "spline_band.json"), "w"), indent=1)
    os.makedirs(os.path.dirname(FIG), exist_ok=True)
    json.dump(dict(
        about=("ladder_camb/spline_band.py (cancel/spline_band.json). The error band on the spline basis, as "
               "v9/spline_budget.py: every coefficient p_i wrong at once, independently, with an rms sigma_i "
               "proportional to its one-node tolerance and scaled (lam) until the rms shift of Omega_m or S8 is "
               "0.3 sigma; delta(k) = sum p_i B_i(k) has rms b68(k) (fraction), its 68% band; the 95% band is "
               "1.96 b68. Same at every z. Step-2 ladder setup: data-stitch truth (k_s = 0.1, direct P_dI, E+B "
               "II with the Cm taper; II errors act on E and B together), CAMB, every parameter free with the "
               "Delta z and CMB priors (the NLA fit's Fisher at its reference), Roman xi_+- with no cut."),
        k=KBAND.tolist(), nodes={str(n): grid(n)[0][grid(n)[1]].tolist() for n in DENSITIES},
        k_range=[K_LO, K_HI], truths={"DS": {"none": band}},
        models_about=("P^model/P^truth - 1 of NLA and TATT fitted to the truth at the fiducial cosmology without "
                      "a cut (IA parameters only; ladder_camb/nocut_maps.py), GI: P_dE, II: E mode; mean and "
                      "range over the snapshots 0.2 <= z <= 2, on k_models (the 61 tents)"),
        k_models=FINE.tolist(), models={"DS": {m: {X: models[m][X] for X in ("GI", "II")} for m in models}}),
        open(FIG, "w"), indent=1)
    print(f"wrote {FIG} [{time.time() - t0:.0f} s]")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""data.json of the B-spline injection figures, at the power-spectrum level.

The split of spline_pieces.py injects, for node i of spectrum X at snapshot
s, the error piece B_i(k) c_rest[X, s, k], i.e. the spectrum
P_X^truth (1 - B_i c_rest) in place of P_X^truth, and maps the change of the
data vector to (Omega_m, S8) with the run's linear map (Fisher only, every
parameter free, CMB prior). c_rest = c - c_amp is the model error
1 - P^model/P^truth with its (A1, eta1) part projected out. Everything here
comes from spline_maps/<key>.npz (a, c, c_amp on the 61 tents, 13 snapshots)
and the stitched CP truth; nothing is recomputed with cosmolike.

plots/spline_inject_amplitude: one node (3 per decade; centre k = 3.98
h/Mpc for GI, 0.215 for II) injected at amplitude alpha = 0.5, 1, 2 (alpha B_i c_rest), shown as
P^inj/P_NL and as the fractional change at z = 1, and the S8 shift of every
node at each alpha. The shift is linear in alpha by construction: the data
vector is linear in P_GI and P_II and the map is the Fisher one.

plots/spline_inject_nodes: the same error cut into cubic B-spline nodes
with 2, 3 and 4 knots per decade in ln k (9, 12, 15 nodes on 0.01 to 10
h/Mpc): one node injected at each spacing (II: centred at k = 0.1 h/Mpc, a
knot at every spacing; GI: the node nearest 4.5 h/Mpc, 4.99, 3.98, 5.01)
at each spacing, P^truth (1 - B_i c_rest); every node's piece at z = 1, and every node's S8 shift summed over
snapshots, per unit ln k (shift / node width) so the three spacings compare.

plots/spline_inject_cancel: the cancellation ratio FoB(total)/rss over the
(X, s, i) pieces and the FoB of the six range pieces (GI, II E+B; a node goes
to the range that holds its centre) and the largest piece (the six and the
amplitude piece, the note's condition 2) against K0, for 2, 3 and 4 nodes per
decade with each node assigned whole to the range of its centre, and with the
knot-free split (spline_pieces.json "ranges": each node shared between the
ranges by where its weight lies); cosmic shear and 3x2pt (gamma_t at 0.3), NLA and TATT, truth CP.

    bash run_spline_inject.sh                  (cocoa env; P_NL from bias_pieces.tm)
"""
import json
import os
import sys

import numpy as np
from scipy.interpolate import BSpline

HERE = os.path.dirname(os.path.abspath(__file__))
RD = os.path.join(HERE, "..", "roman_dchi2")
sys.path.insert(0, os.path.join(RD, "v9"))
import bmode_tables as BT                                           # noqa: E402

KLO, KHI = 0.01, 10.0
NPDS = (2, 3, 4)
ALPHAS = (0.5, 1.0, 1.5)
Z_SHOW = 1.0
# centre [h/Mpc] of the injected node per spectrum: GI where its error is large
# (it is a few percent below 1 h/Mpc); II at 0.215, and at 0.1 for the spacing
# figure (a knot at every spacing of NPDS, so the node has the same centre)
NODE_K = {"GI": 4.0, "II": 0.215, "IIB": 0.215}
NODE_K_SPACING = {"GI": 4.5, "II": 0.1, "IIB": 0.1}


def nearest(kn, k):
    return int(np.argmin(abs(np.log(np.asarray(kn)/k))))
RANGES = [(0.0, 0.06), (0.06, 0.3), (0.3, np.inf)]
K0 = [0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6]
PS_KEY = "cs+cmb|NLA|0.25|CP|fisher"


def npz(key):
    return np.load(os.path.join(HERE, "spline_maps", key.replace("|", "_").replace("+", "p") + ".npz"))


def basis(k, npd):
    """(nb, nk) clamped cubic B-splines in ln k, npd knots per decade (spline_pieces.bspline_basis)."""
    br = np.linspace(np.log(KLO), np.log(KHI), int(round(npd*np.log10(KHI/KLO))) + 1)
    t = np.concatenate([[br[0]]*3, br, [br[-1]]*3])
    nb = len(t) - 4
    x = np.clip(np.log(k), br[0], br[-1] - 1e-12)
    B = np.nan_to_num(np.array([BSpline(t, np.eye(nb)[i], 3, extrapolate=False)(x) for i in range(nb)]))
    assert np.allclose(B.sum(0), 1, atol=1e-12)
    return B


def fob(mu, C2n):
    mu = np.atleast_2d(mu)
    return np.sqrt(np.einsum("...i,ij,...j->...", mu, np.linalg.inv(C2n), mu))


def split(m, npd):
    """Node pieces of one run at npd knots per decade."""
    a, c, ca, fine, C2n = m["a"], m["c"], m["c_amp"], m["fine"], m["C2n"]
    XS = [str(x) for x in m["spectra"]]
    cr = c - ca
    B = basis(fine, npd)
    contrib = np.einsum("ij,xsjp,xsj->xsip", B, a, cr)               # (X, s, i, 2)
    kn = np.exp(B @ np.log(fine)/B.sum(1))
    dlnk = np.gradient(np.log(fine))
    width = B @ dlnk                                                  # integral of B_i over ln k
    tot = contrib.sum((0, 1, 2))
    rss = np.sqrt(np.sum(fob(contrib.reshape(-1, 2), C2n)**2))
    by_xi = contrib.sum(1)                                            # (X, i, 2)
    ii = by_xi[XS.index("II")] + (by_xi[XS.index("IIB")] if "IIB" in XS else 0)
    rng = {}
    for lab, v in (("GI", by_xi[XS.index("GI")]), ("II", ii)):
        for lo, hi in RANGES:
            sel = (kn >= lo) & (kn < hi)
            rng[f"{lab}|{lo:g}|{hi:g}"] = float(fob(v[sel].sum(0), C2n)[0])
    rest_total = np.einsum("xsjp,xsj->p", a, cr)
    return dict(B=B, kn=kn, width=width, contrib=contrib, by_xi=by_xi, XS=XS, tot=tot,
                canc=float(fob(tot, C2n)[0]/rss), ranges=rng,
                sum_check=float(np.max(np.abs(tot - rest_total))))


def main():
    st = BT.load_truths(os.path.join(RD, "v3", "stitched_truths.npz"))
    SP = json.load(open(os.path.join(HERE, "spline_pieces.json")))["runs"]

    # the PS-level run
    m = npz(PS_KEY)
    fine, zs, c, ca, C2n = m["fine"], m["zs"], m["c"], m["c_amp"], m["C2n"]
    XS = [str(x) for x in m["spectra"]]
    s = int(np.argmin(abs(zs - Z_SHOW)))
    lk = np.log(fine)
    Rt = {"GI": np.interp(lk, np.log(st["k"]), st["R_CP"][s, 0]),
          "II": np.interp(lk, np.log(st["k"]), st["R_CP"][s, 1]),
          "IIB": np.interp(lk, np.log(st["k"]), st["R_CP_B"][s, 1])}
    cr = c - ca
    sp3 = split(m, 3)
    inode = {X: nearest(sp3["kn"], NODE_K[X]) for X in XS}
    # checks: npd 3 reproduces spline_pieces.json; amplitude piece adds back to c
    r = SP[PS_KEY]
    chk = dict(npd3_vs_json=float(np.max(np.abs(sp3["by_xi"].reshape(-1, 2)
                                                - np.array([r["nodes"]["by_spectrum_node"][f"{X}|{i}"]
                                                            for X in XS for i in range(len(sp3["kn"]))])))),
               canc_vs_json=abs(sp3["canc"] - r["nodes"]["cancellation"]["xsi"]))
    sys.path.insert(0, HERE)
    import bias_pieces as BP                                        # cocoa env: P_NL of the base's cosmology
    pnl = BP.tm().Pnl(float(zs[s]), fine)
    amp = dict(about=__doc__, key=PS_KEY, z=float(zs[s]), node=inode, k_node=sp3["kn"].tolist(), P_NL=pnl.tolist(),
               alphas=list(ALPHAS), k=fine.tolist(), spectra=XS, checks=chk, lines={})
    for x, X in enumerate(XS):
        piece = sp3["B"][inode[X]]*cr[x, s]
        amp["lines"][X] = dict(
            R_truth=Rt[X].tolist(), R_model=(Rt[X]*(1 - c[x, s])).tolist(),
            R_inj={f"{al:g}": (Rt[X]*(1 - al*piece)).tolist() for al in ALPHAS},
            frac_rest=(-cr[x, s]).tolist(),
            frac_inj={f"{al:g}": (-al*piece).tolist() for al in ALPHAS},
            dS8={f"{al:g}": (al*sp3["by_xi"][x, :, 1]).tolist() for al in ALPHAS},
            fob_total={f"{al:g}": al*float(fob(sp3["tot"], C2n)[0]) for al in ALPHAS})
    amp["cancellation"] = {f"{al:g}": sp3["canc"] for al in ALPHAS}
    out = os.path.join(HERE, "plots", "spline_inject_amplitude")
    os.makedirs(out, exist_ok=True)
    json.dump(amp, open(os.path.join(out, "data.json"), "w"), indent=1)

    # node spacing at the same run
    nod = dict(about=__doc__, key=PS_KEY, z=float(zs[s]), k=fine.tolist(), spectra=XS, npd=list(NPDS),
               range_edges=[0.06, 0.3], P_NL=pnl.tolist(),
               R_truth={X: Rt[X].tolist() for X in XS}, lines={})
    for npd in NPDS:
        sp = split(m, npd)
        nod["lines"][str(npd)] = dict(
            k_node=sp["kn"].tolist(), width=sp["width"].tolist(),
            pieces={X: (-(sp["B"]*cr[x, s][None, :])).tolist() for x, X in enumerate(XS)},
            node={X: nearest(sp["kn"], NODE_K_SPACING[X]) for X in XS},
            R_inj={X: (Rt[X]*(1 - sp["B"][nearest(sp["kn"], NODE_K_SPACING[X])]*cr[x, s])).tolist()
                   for x, X in enumerate(XS)},
            frac_rest={X: (-cr[x, s]).tolist() for x, X in enumerate(XS)},
            dS8={X: sp["by_xi"][x, :, 1].tolist() for x, X in enumerate(XS)},
            total_S8=float(sp["tot"][1]), fob_rest=float(fob(sp["tot"], C2n)[0]), cancellation=sp["canc"],
            ranges=sp["ranges"], sum_check=sp["sum_check"])
    out = os.path.join(HERE, "plots", "spline_inject_nodes")
    os.makedirs(out, exist_ok=True)
    json.dump(nod, open(os.path.join(out, "data.json"), "w"), indent=1)

    # cancellation and range pieces against K0, per spacing
    can = dict(about=__doc__, K0=K0, npd=list(NPDS), threshold=0.3, lines={})
    worst = 0.0
    for probe, pre in (("cs", "cs+cmb"), ("3x2", "3x2+cmb")):
        for mdl in ("NLA", "TATT"):
            L = {str(n): dict(cancellation=[], fob_rest=[], ranges={}, largest=[]) for n in NPDS}
            L["amplitude_fob"] = []
            L["largest_knot_free"] = []
            for K in K0:
                key = f"{pre}|{mdl}|{K:g}|CP|fisher"
                mm = npz(key)
                L["amplitude_fob"].append(SP[key]["amplitude"]["fob"])
                rf = SP[key]["ranges"]["fob"]
                ii = "II E+B" if "IIB" in [str(x) for x in mm["spectra"]] else "II"
                L["largest_knot_free"].append(max([SP[key]["amplitude"]["fob"]]
                                                  + [rf[f"{X}|{lo:g}|{hi:g}"] for X in ("GI", ii)
                                                     for lo, hi in RANGES]))
                for n in NPDS:
                    sp = split(mm, n)
                    worst = max(worst, sp["sum_check"])
                    L[str(n)]["cancellation"].append(sp["canc"])
                    L[str(n)]["fob_rest"].append(float(fob(sp["tot"], mm["C2n"])[0]))
                    for q, v in sp["ranges"].items():
                        L[str(n)]["ranges"].setdefault(q, []).append(v)
                    L[str(n)]["largest"].append(max(max(sp["ranges"].values()), L["amplitude_fob"][-1]))
                    if n == 3:
                        assert abs(sp["canc"] - SP[key]["nodes"]["cancellation"]["xsi"]) < 1e-10, key
            can["lines"][f"{probe}|{mdl}"] = L
    can["checks"] = dict(pieces_sum_max=worst)
    out = os.path.join(HERE, "plots", "spline_inject_cancel")
    os.makedirs(out, exist_ok=True)
    json.dump(can, open(os.path.join(out, "data.json"), "w"), indent=1)

    # printed summary
    print(f"run {PS_KEY}, z = {zs[s]:g}, nodes {dict((X, round(sp3['kn'][i], 3)) for X, i in inode.items())}; checks {chk}")
    for npd in NPDS:
        Ln = nod["lines"][str(npd)]
        print(f"npd {npd}: {len(Ln['k_node'])} nodes, S8 {Ln['total_S8']:+.4f}, FoB(rest) {Ln['fob_rest']:.3f}, "
              f"cancellation {Ln['cancellation']:.3f}; ranges "
              + " ".join(f"{q} {v:.3f}" for q, v in Ln["ranges"].items()))
    print("pieces sum, worst over runs:", worst)
    for lab, L in can["lines"].items():
        print(lab, " ".join(f"npd{n}:" + ",".join(f"{v:.2f}" for v in L[str(n)]["cancellation"]) for n in NPDS))
        print("  largest", " ".join(f"npd{n}:" + ",".join(f"{v:.2f}" for v in L[str(n)]["largest"]) for n in NPDS))
        print("  largest, knot-free", ",".join(f"{v:.3f}" for v in L["largest_knot_free"]))


if __name__ == "__main__":
    main()

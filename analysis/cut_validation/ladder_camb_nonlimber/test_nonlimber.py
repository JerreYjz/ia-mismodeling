#!/usr/bin/env python3
"""Checks of the non-Limber ladder before it is run on the cluster.

    vectors [--nonlimber]   the model vector of every model family of the ladder (NLA, TATT, NLAzp,
                            TATTzp, NLAz, and NLA with --oneloop) at D3A with IA on and IA off, 3x2pt,
                            CAMB, through fisher_minimize.Setup exactly as make_data.py and the fits
                            build it; with the wall time of one model evaluation.
                            -> data/test_vectors_{limber,nonlimber}.npz
    galaxy                  the step-2 and step-3 galaxy terms (make_galaxy.py) recomputed with
                            gamma_t and w non-Limber, against the stored Limber ones.
                            -> data/galaxy_terms_nonlimber.npz (read by make_data_nonlimber.py)
    compare                 reads both vector files: non-Limber / Limber - 1 by probe, the chi2 of the
                            difference inside the 3x2pt cuts at K0 = 0.2, the cost of one evaluation,
                            and the non-Limber part of NLA's gamma_t IA (what the FLAMINGO IA truth,
                            projected with Limber only, cannot carry).

Run in the cocoa environment:  bash ../gbias_ia_test/cocoa_python.sh $PWD/test_nonlimber.py vectors
Two cosmolike setups never share a process (the Limber switch is a global of the C library).
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CV = os.path.dirname(HERE)
sys.path.insert(0, CV)
import fisher_minimize as FM                       # noqa: E402

MODELS = [("NLA", False), ("TATT", False), ("NLAz", False), ("NLAzp", False), ("TATTzp", False), ("NLA", True)]


def setup_globals(nonlimber):
    FM.CAMB = True
    FM.NONLIMBER = nonlimber
    FM.MM, FM.PRIOR = [], {p: FM.PRIOR[p] for p in FM.DZ}       # --fix-m
    FM.B1_TRUE = list(FM.B1_FLAM)                                 # --flamb1


def vectors(nonlimber):
    setup_globals(nonlimber)
    out = {}
    for mdl, ol in MODELS:
        tag = mdl + ("_ol" if ol else "")
        t0 = time.time()
        S = FM.Setup(mdl, 0.2, "S1D", "3x2", cmb=True, gt=0.2, wc=0.2, w8=0.15, oneloop=ol)
        t_init = time.time() - t0
        ia = list(FM.IA_START[mdl])
        if mdl == "NLA":
            ia = [3.38, 0.86]                    # NLA's joint 3x2pt fit to the FLAMINGO truth
        th1 = S.theta(FM.FID, {}, ia)
        th0 = S.theta(FM.FID, {}, ia, zero_ia=True)
        v1, s8 = S.vector(th1)
        t1 = time.time()
        v0, _ = S.vector(th0)
        t_eval = time.time() - t1                # one evaluation at a new point (IA changed)
        th2 = th1.copy()
        th2[0] *= 1.001                          # a new cosmology: CAMB runs again
        t2 = time.time()
        S.vector(th2)
        t_cosmo = time.time() - t2
        out[f"{tag}_ia"], out[f"{tag}_noia"] = v1, v0
        out[f"{tag}_time"] = np.array([t_init, t_eval, t_cosmo])
        print(f"{tag:8s} {'non-Limber' if nonlimber else 'Limber':10s} init {t_init:6.1f} s, eval (IA) {t_eval:6.2f} s, "
              f"eval (cosmology) {t_cosmo:6.2f} s, S8 {s8:.5f}, {S.n} points, ia {ia}", flush=True)
    name = os.path.join(HERE, "data", f"test_vectors_{'nonlimber' if nonlimber else 'limber'}.npz")
    np.savez(name, **out, models=str(MODELS))
    print("wrote", name)


def galaxy():
    """make_galaxy.py's galaxy terms with gamma_t and w non-Limber (the driver's Limber switch off)."""
    sys.path.insert(0, os.path.join(CV, "flam_linb_test"))
    import make_fid_dv as MF
    GC = MF.GC
    base = GC.Cosmolike3x2
    acc = dict(accuracyboost=2.5, integration_accuracy=4, camb_boost=2.0)

    class NonLimber(base):
        def _data(self, ci, data_dir, so_dir):
            super()._data(ci, data_dir, so_dir)
            ci.init_adopt_limber_gs(adopt_limber_gs=0)
            ci.init_adopt_limber_gg(adopt_limber_gg=0)

    GC.Cosmolike3x2 = lambda so, data, threads=2, **kw: NonLimber(so, data, threads=8, **{**acc, **kw})
    dd = np.load(os.path.join(CV, "flam_linb_test", "data", "beta_dd_tables.npz"))
    s3 = np.load(os.path.join(CV, "flam_nlb_test", "data", "fid_dv_flam_nlb.npz"))
    old = np.load(os.path.join(CV, "ladder_camb", "data", "galaxy_terms.npz"))
    pairs = np.load(os.path.join(FM.RD, "v9", "ia_base_3x2_common.npz"))["pairs"]
    rb = np.array(FM.B1_FLAM)/np.array(FM.B1_FID)
    scale = np.ones(FM.NDV)
    scale[MF.GT] = rb[np.repeat(pairs[:, 0], 15)]
    scale[MF.W] = np.repeat(rb, 15)**2
    out = {}
    for step, tab in ((2, {"z": dd["z"], "k": dd["k"], "beta_gm": dd["T"], "beta_gg": dd["T"]}),
                      (3, {"z": s3["z"], "k": s3["k"], "beta_gm": s3["A_gm"], "beta_gg": s3["A_gg"]})):
        d, _ = MF.galaxy_beta(tab)
        d *= scale
        o = old[f"dgal_step{step}"]
        out[f"dgal_step{step}"] = d
        nz = np.abs(o) > 1e-3*np.abs(o).max()
        rel = np.abs(d[nz]/o[nz] - 1)
        print(f"step {step}: non-Limber / Limber galaxy term - 1: median {np.median(rel):.2e}, max {rel.max():.2e}, "
              f"max |diff| / max |term| {np.abs(d - o).max()/np.abs(o).max():.2e}", flush=True)
    name = os.path.join(HERE, "data", "galaxy_terms_nonlimber.npz")
    np.savez(name, **out)
    print("wrote", name)


def compare():
    L = np.load(os.path.join(HERE, "data", "test_vectors_limber.npz"))
    N = np.load(os.path.join(HERE, "data", "test_vectors_nonlimber.npz"))
    c = FM.common_masks_3x2()
    mask = np.concatenate([c["xi|0.2"], FM.gt_mask(c, 0.2) & c["behind"], FM.w_mask(c, 0.2, 0.15)]).astype(bool)
    cov = c["cov"][np.ix_(mask, mask)]
    icov = np.linalg.inv(cov)
    sl = {"xi": slice(0, FM.NXI), "gt": slice(FM.NXI, FM.NXI + 915), "w": slice(FM.NXI + 915, FM.NDV)}
    for k in sorted(x for x in L.files if x.endswith("_ia")):
        tag = k[:-3]
        a, b = L[k], N[k]
        rels = []
        for p, s in sl.items():
            m = mask[s] & (np.abs(a[s]) > 0)
            rels.append(f"{p} {np.abs(b[s][m]/a[s][m] - 1).max():.1e}")
        d = (b - a)[mask]
        tl, tn = L[f"{tag}_time"], N[f"{tag}_time"]
        print(f"{tag:8s} inside the cuts, max |NL/L - 1|: {', '.join(rels)}; chi2(NL - L) {d @ icov @ d:9.3f}; "
              f"eval (cosmology) {tl[2]:.1f} s -> {tn[2]:.1f} s, eval (IA) {tl[1]:.2f} s -> {tn[1]:.2f} s")
    # the non-Limber part of NLA's IA in gamma_t: (NL - L) of (IA on - IA off)
    dia = (N["NLA_ia"] - N["NLA_noia"]) - (L["NLA_ia"] - L["NLA_noia"])
    iaL = (L["NLA_ia"] - L["NLA_noia"])
    d = dia[mask]
    gm = mask.copy()
    gm[:FM.NXI] = False
    gm[FM.NXI + 915:] = False
    s = sl["gt"]
    big = np.abs(iaL[s]) > 0.05*np.abs(iaL[s][mask[s]]).max()
    print(f"NLA gamma_t IA (A1 3.38, eta1 0.86): non-Limber part chi2 inside the cuts {d @ icov @ d:.4f}; "
          f"largest |part / Limber IA| in the cut rows {np.abs(dia[s][mask[s] & big]/iaL[s][mask[s] & big]).max():.3f}")
    np.savez(os.path.join(HERE, "data", "test_nla_ia_nonlimber_part.npz"), dia=dia, ia_limber=iaL, mask=mask)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "vectors":
        vectors("--nonlimber" in sys.argv)
    elif cmd == "galaxy":
        galaxy()
    elif cmd == "compare":
        compare()

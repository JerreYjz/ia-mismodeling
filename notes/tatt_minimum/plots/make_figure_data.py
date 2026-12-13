#!/usr/bin/env python3
"""Write plots/<name>/data.json of every figure of the TATT-minimum note from
the analysis outputs (the only script that knows where they are):

    analysis/cut_validation/tatt_minimum/data/spectra_dd.npz     model and truth spectra (pieces.py)
    analysis/cut_validation/tatt_minimum/data/pieces_dd.json     shift split (pieces.py)
    analysis/cut_validation/tatt_minimum/data/basins_dd.json     chi2, mu of the references (basins.py)
    analysis/cut_validation/tatt_minimum/data/tatt_fits.json     TATT fits to FLAMINGO (tatt_fits.py)
    analysis/cut_validation/tatt_minimum/data/fid_dv_tatt_stitch.npz  TATT-stitched truth (tatt_stitch.py)
    analysis/cut_validation/tatt_minimum/data/fid_dv_data_stitch.npz, data_stitch_meas.npz  data-stitched truth
    analysis/cut_validation/tatt_minimum/results_ts.json, results_ts_a1only.json, results_ts_nla.json,
        results_ds.json   FoB on the TATT and data stitches
    analysis/cut_validation/flam_linb_test/results_dd_bta.json, results_dd.json   FoB on the NLA stitch

FoB = sqrt(dp C^-1 dp) in (Omega_m, S8), the "fob" of fisher_minimize.py: the
Fisher-only linear shift (flat priors as Gaussians, CMB prior). Spectra are P_X/P_NL divided by the S1D truth's value at
k = 0.01 h/Mpc (|P_GI| for GI, P_EE for II), so NLA is a horizontal line.

    python make_figure_data.py
"""
import json
import os

import numpy as np
from scipy.integrate import quad

HERE = os.path.dirname(os.path.abspath(__file__))
AN = os.path.join(HERE, "..", "..", "..", "analysis")
TM = os.path.join(AN, "cut_validation", "tatt_minimum")
LINB = os.path.join(AN, "cut_validation", "flam_linb_test")
ZSHOW = (0.3, 0.6, 1.0, 1.5)
CUTS = (0.4, 0.5, 0.6, 0.8)
KMAX_PLOT = 3.0
OM = 0.306
REFS = {"NLA": "NLA", "TATT_lowz": "TATT, low-z minimum", "TATT_nlalike": "TATT, NLA-like minimum"}


def growth(z):
    """Linear growth D(z)/D(0), flat LCDM at Omega_m = 0.306 (neutrinos neglected: the cut lines only)."""
    def d(a):
        E = lambda x: np.sqrt(OM/x**3 + 1 - OM)                       # noqa: E731
        return 2.5*OM*E(a)*quad(lambda x: 1/(x*E(x))**3, 1e-8, a)[0]
    return d(1/(1 + z))/d(1.0)


def k_t(st_w, k):
    return [float(np.exp(np.interp(0.5, w, np.log(k)))) for w in st_w]


def dump(name, d):
    os.makedirs(os.path.join(HERE, name), exist_ok=True)
    json.dump(d, open(os.path.join(HERE, name, "data.json"), "w"), indent=1)
    print("wrote", name)


def fob_rows(path, mdl, xs=None):
    """{K0: row} of the cosmic-shear Fisher rows of mdl (TATT: the --extra-starts rows)."""
    out = {}
    for k, r in json.load(open(path))["runs"].items():
        if r["probe"] != "cs" or r["model"] != mdl or not k.endswith("|fisher"):
            continue
        if xs is not None and (("|xs|" in k) != xs):
            continue
        out[r["K0"]] = r
    return out


def main():
    sp = np.load(os.path.join(TM, "data", "spectra_dd.npz"))
    ts = np.load(os.path.join(TM, "data", "fid_dv_tatt_stitch.npz"))
    ds = np.load(os.path.join(TM, "data", "fid_dv_data_stitch.npz"))
    dm = np.load(os.path.join(TM, "data", "data_stitch_meas.npz"))
    pieces = json.load(open(os.path.join(TM, "data", "pieces_dd.json")))
    fits = json.load(open(os.path.join(TM, "data", "tatt_fits.json")))
    zs, fine = sp["zs"], sp["fine"]
    sel = fine <= KMAX_PLOT
    kt = k_t(ts["w"], ts["k_s1"])
    iz = [int(np.argmin(np.abs(zs - z))) for z in ZSHOW]
    D = {z: growth(z) for z in ZSHOW}
    nGI = np.abs(sp["truth_GI"][:, 0])
    nEE = sp["truth_EE"][:, 0]

    # 1. spectra at each cut (truth and the three references), and the fractional residuals at each cut
    for K0 in CUTS:
        rows = []
        for z, s in zip(ZSHOW, iz):
            row = dict(z=float(zs[s]), k_uv=K0/D[z], k_t=kt[s],
                       truth=dict(GI=(-sp["truth_GI"][s, sel]/nGI[s]).tolist(),
                                  EE=(sp["truth_EE"][s, sel]/nEE[s]).tolist()),
                       models={}, resid={})
            for ref in REFS:
                tag = f"{K0:g}|{ref}"
                row["models"][ref] = dict(GI=(-sp[f"{tag}|GI"][s, sel]/nGI[s]).tolist(),
                                          EE=(sp[f"{tag}|EE"][s, sel]/nEE[s]).tolist(),
                                          BB=(sp[f"{tag}|BB"][s, sel]/nEE[s]).tolist())
                row["resid"][ref] = dict(GI=(sp[f"{tag}|GI"][s, sel]/sp["truth_GI"][s, sel] - 1).tolist(),
                                         EE=(sp[f"{tag}|EE"][s, sel]/sp["truth_EE"][s, sel] - 1).tolist())
            rows.append(row)
        refs = {r: dict(label=REFS[r], chi2=pieces["refs"][f"{K0:g}|{r}"]["chi2"],
                        mu=pieces["refs"][f"{K0:g}|{r}"]["mu"], ia=pieces["refs"][f"{K0:g}|{r}"]["ia"]) for r in REFS}
        about = (f"Cosmic shear, step-2 rerun data (S1D truth, GI times beta_gm), cut K0 = {K0:g}: P_X/P_NL of the "
                 "truth and of the three reference fits (IA fitted at D3A: NLA; TATT in its two minima), divided by "
                 "the truth's value at k = 0.01 h/Mpc (|P_GI| for GI, P_EE for EE and BB). k_uv = K0/D(z), k_t the "
                 "stitch scale (w = 0.5). resid: P_model/P_truth - 1. Written by notes/tatt_minimum/plots/"
                 "make_figure_data.py from analysis/cut_validation/tatt_minimum/data/spectra_dd.npz and pieces_dd.json.")
        lab = f"k0p{int(round(K0*10))}"
        dump(f"spectra_{lab}", dict(about=about, K0=K0, k=fine[sel].tolist(), rows=rows, refs=refs, kind="spectra"))
        if K0 == 0.6:
            dump(f"resid_{lab}", dict(about=about, K0=K0, k=fine[sel].tolist(), rows=rows, refs=refs, kind="resid"))

    # 2. chi2 and mu_Om of the three references against the cut, and the split of TATT_lowz - NLA
    groups = {"GI, z <= 0.75": ["GI|z <= 0.4", "GI|0.5 <= z <= 0.75"],
              "II, z <= 0.75": ["II|z <= 0.4", "II|0.5 <= z <= 0.75"],
              "z = 1 (GI + II)": ["GI|z = 1", "II|z = 1"],
              "z >= 1.5 (GI + II)": ["GI|z >= 1.5", "II|z >= 1.5"],
              "B mode": ["B|z <= 0.4", "B|0.5 <= z <= 0.75", "B|z = 1", "B|z >= 1.5"],
              "template remainder": ["remainder"]}
    cuts = [0.35] + list(CUTS)
    R = pieces["refs"]
    split = {g: [sum(R[f"{K:g}|TATT_lowz"]["mu_pieces"][p][0] - R[f"{K:g}|NLA"]["mu_pieces"][p][0] for p in ps)
                 for K in cuts] for g, ps in groups.items()}
    dump("basins", dict(
        about=("Cosmic shear, step-2 rerun data: chi2 at the reference (IA fitted at D3A) and mu_Om of NLA and of TATT "
               "in its two minima (low-z: A2 > 0, eta2 near -5; NLA-like: A2 <= 0, eta2 near +2), against the cut; "
               "split: mu_Om(TATT low-z) - mu_Om(NLA) split by the data-space residual of each snapshot group and term "
               "(pieces.py: the pieces add up to the difference). Written by notes/tatt_minimum/plots/"
               "make_figure_data.py from analysis/cut_validation/tatt_minimum/data/pieces_dd.json."),
        x=cuts, labels=REFS,
        chi2={r: [R[f"{K:g}|{r}"]["chi2"] for K in cuts] for r in REFS},
        mu_om={r: [R[f"{K:g}|{r}"]["mu"][0] for K in cuts] for r in REFS},
        mu_s8={r: [R[f"{K:g}|{r}"]["mu"][1] for K in cuts] for r in REFS},
        split=split,
        diff=[R[f"{K:g}|TATT_lowz"]["mu"][0] - R[f"{K:g}|NLA"]["mu"][0] for K in cuts]))

    # 3. TATT fitted to FLAMINGO per snapshot (k <= 0.3) against z, with the cs power laws
    zf = [float(z) for z in fits["zs"]]
    keep = [i for i, z in enumerate(zf) if z <= 3.0]
    F = [fits["fits"][f"{zf[i]:g}"]["0.3"] for i in keep]
    rts = fob_rows(os.path.join(TM, "results_ts.json"), "TATT")
    rdd = fob_rows(os.path.join(LINB, "results_dd_bta.json"), "TATT", xs=True)
    zz = np.linspace(0, 3, 61)

    def law(p):
        x = (1 + zz)/1.62
        return dict(a1=(p["roman_A1_1"]*x**p["roman_A1_2"]).tolist(),
                    a2=(p["roman_A2_1"]*x**p["roman_A2_2"]).tolist(),
                    bTA=np.full_like(zz, p["roman_BTA_1"]).tolist())
    dump("tatt_fits", dict(
        about=("TATT (a1, a2, b_TA and a white term) fitted per snapshot to the measured FLAMINGO P_hE, P_EE, P_BB at "
               "0.05 <= k <= 0.3 h/Mpc (tatt_fits.py), with 1-sigma errors; NLA a1 from P_hE alone (S1's stitch "
               "amplitude). Curves: the power laws a1 = A1 x^eta1, a2 = A2 x^eta2 (x = (1+z)/1.62), b_TA of the cosmic "
               "shear TATT reference at K0 = 0.6 on the NLA-stitched truth (low-z minimum) and on the TATT-stitched "
               "truth. chi2 of the per-snapshot fits in chi2/chi2_nla/dof. Written by notes/tatt_minimum/plots/"
               "make_figure_data.py from analysis/cut_validation/tatt_minimum/data/tatt_fits.json, results_ts.json "
               "and flam_linb_test/results_dd_bta.json."),
        z=[zf[i] for i in keep],
        a1=[f["a1"] for f in F], a2=[f["a2"] for f in F], bTA=[f["bTA"] for f in F],
        a1_err=[f["err"][0] for f in F], a2_err=[f["err"][1] for f in F], bTA_err=[f["err"][2] for f in F],
        a1_nla=[fits["fits"][f"{zf[i]:g}"]["nla_a1_hE"] for i in keep],
        chi2=[f["chi2"] for f in F], chi2_nla=[f["chi2_nla"] for f in F], dof=[f["dof"] for f in F],
        zz=zz.tolist(), law_nla_stitch=law(rdd[0.6]["ref"]), law_tatt_stitch=law(rts[0.6]["ref"])))

    # 4. the two truths: S1D (NLA stitch) and TS (TATT stitch), GI and EE (and TS's BB), with k_t
    rows = []
    for z, s in zip(ZSHOW, iz):
        rows.append(dict(z=float(zs[s]), k_t=kt[s],
                         GI={"NLA stitch": (-ts["R_GI_S1D"][s, sel]/nGI[s]).tolist(),
                             "TATT stitch": (-ts["R_GI_TS"][s, sel]/nGI[s]).tolist()},
                         EE={"NLA stitch": (ts["R_EE_S1D"][s, sel]/nEE[s]).tolist(),
                             "TATT stitch": (ts["R_EE_TS"][s, sel]/nEE[s]).tolist()},
                         BB={"TATT stitch": (ts["R_BB_TS"][s, sel]/nEE[s]).tolist()}))
        rows[-1]["GI"]["data stitch"] = (-ds["R_GI_DS"][s, sel]/nGI[s]).tolist()
        rows[-1]["EE"]["data stitch"] = (ds["R_EE_DS"][s, sel]/nEE[s]).tolist()
        # measured FLAMINGO ratios at 0.02 <= k <= 0.5, GI with the same factors as the truth (C(k), beta_gm)
        kd = dm["k"]
        pm = (kd >= 0.02) & (kd <= 0.5)
        bkd = np.interp(np.log(kd), np.log(fine), ds["beta_gm"][s])
        fgi = dm["C_k"][s]*bkd/nGI[s]
        rows[-1]["meas"] = dict(k=kd[pm].tolist(),
                                GI=(-dm["meas"][s, 0]*fgi)[pm].tolist(), GI_err=(dm["meas_err"][s, 0]*fgi)[pm].tolist(),
                                EE=(dm["meas"][s, 1]/nEE[s])[pm].tolist(), EE_err=(dm["meas_err"][s, 1]/nEE[s])[pm].tolist())
    dump("stitch_truths", dict(
        about=("The truth tables the cosmic-shear data carry, P_X/P_NL divided by the NLA-stitched (S1D) truth's value "
               "at k = 0.01 h/Mpc: NLA stitch (S1D, GI times beta_gm) and TATT stitch (tatt_stitch.py: TATT fitted at "
               "0.05 to 0.3 h/Mpc in place of NLA below k_t, same weight w, GI times beta_gm); BB of the TATT stitch "
               "(the NLA stitch has none); data stitch (data_stitch.py: FLAMINGO's spline down to k_s = 0.05, its "
               "measured level at 0.02 to 0.07 below, GI times C(k) and beta_gm); meas: the measured FLAMINGO ratios "
               "P_hE/(b P_NL) and (P_EE - N_s)/P_NL with mode-scatter errors, GI times C(k) beta_gm, same "
               "normalization. Written by notes/tatt_minimum/plots/make_figure_data.py from "
               "analysis/cut_validation/tatt_minimum/data/fid_dv_tatt_stitch.npz, fid_dv_data_stitch.npz and "
               "data_stitch_meas.npz."),
        k=fine[sel].tolist(), k_s=float(dm["ks"]), rows=rows))

    # 5. FoB against the cut: TATT on the NLA stitch, TATT on the TATT stitch (and the amplitude-only control)
    a1o = fob_rows(os.path.join(TM, "results_ts_a1only.json"), "TATT") \
        if os.path.exists(os.path.join(TM, "results_ts_a1only.json")) else {}
    rn = fob_rows(os.path.join(LINB, "results_dd.json"), "NLA")
    K = sorted(rdd)

    def fob(rows_, k):
        return float(rows_[k]["fob"]) if k in rows_ else None
    dump("fob_ts", dict(
        about=("Cosmic shear FoB (2D, (Omega_m, S8)) of TATT (Fisher-only shift from the reference, extra starts, "
               "b_TA in [-2, 2]) against the cut K0: on the NLA-stitched truth (step-2 rerun data, flam_linb_test/"
               "results_dd_bta.json) and on the TATT-stitched truth (tatt_minimum/results_ts.json); control: the NLA "
               "stitch at TATT's fitted a1 (results_ts_a1only.json). nla_on_nla_stitch: NLA on the NLA stitch "
               "(results_dd.json), quoted in the text only. Written by notes/tatt_minimum/plots/make_figure_data.py."),
        x=K, threshold=0.3,
        lines={"TATT, NLA-stitched truth": [fob(rdd, k) for k in K],
               "TATT, TATT-stitched truth": [fob(rts, k) for k in K]},
        control={"TATT, NLA stitch at TATT's $a_1$": [fob(a1o, k) for k in K]},
        nla_on_nla_stitch=[fob(rn, k) for k in K],
        ref_ts={f"{k:g}": rts[k]["ref"] for k in rts},
        starts_ts={f"{k:g}": sorted({round(s["chi2"], 3) for s in rts[k]["ref_restart"]["starts"]}) for k in rts},
        chi2_ts={f"{k:g}": rts[k]["chi2_ref"] for k in rts},
        chi2_dd={f"{k:g}": rdd[k]["chi2_ref"] for k in rdd},
        at_bound_ts={f"{k:g}": rts[k]["at_bound_ref"] for k in rts},
        a1only={f"{k:g}": dict(fob=fob(a1o, k), ref=a1o[k]["ref"], chi2=a1o[k]["chi2_ref"],
                               starts=sorted({round(s["chi2"], 3) for s in a1o[k]["ref_restart"]["starts"]}))
                for k in a1o}))

    # 6. FoB of NLA and TATT on the three truths
    rts_n = fob_rows(os.path.join(TM, "results_ts_nla.json"), "NLA")
    rds_n = fob_rows(os.path.join(TM, "results_ds.json"), "NLA")
    rds_t = fob_rows(os.path.join(TM, "results_ds.json"), "TATT")
    truths = {"NLA stitch": (rn, rdd), "TATT stitch": (rts_n, rts), "data stitch": (rds_n, rds_t)}
    dump("fob_stitches", dict(
        about=("Cosmic shear FoB (2D, (Omega_m, S8), Fisher-only shift from the reference) of NLA and TATT (extra "
               "starts, b_TA in [-2, 2]) against the cut K0, on three truths that differ only below the stitch scale: "
               "NLA stitch (S1D, step-2 rerun data; flam_linb_test/results_dd.json, results_dd_bta.json), TATT stitch "
               "(tatt_minimum/results_ts_nla.json, results_ts.json), data stitch (tatt_minimum/results_ds.json). "
               "mu: (mu_Om, mu_S8). noise_band_data_stitch: 16th to 84th percentile of the data stitch's FoB over "
               "FLAMINGO-noise draws of its large-scale level (noise_ds.py). zp_data_stitch: per-bin amplitudes "
               "(NLAzp, TATTzp) on the data stitch (results_ds_zp.json), quoted in the text. Written by notes/tatt_minimum/plots/make_figure_data.py."),
        x=K, threshold=0.3,
        panels={t: {"NLA": [fob(a_, k) for k in K], "TATT": [fob(b_, k) for k in K]} for t, (a_, b_) in truths.items()},
        mu={t: {"NLA": {f"{k:g}": a_[k]["mu"] for k in a_}, "TATT": {f"{k:g}": b_[k]["mu"] for k in b_}}
            for t, (a_, b_) in truths.items()},
        chi2={t: {"NLA": {f"{k:g}": a_[k]["chi2_ref"] for k in a_}, "TATT": {f"{k:g}": b_[k]["chi2_ref"] for k in b_}}
              for t, (a_, b_) in truths.items()},
        ref={t: {"NLA": {f"{k:g}": a_[k]["ref"] for k in a_}, "TATT": {f"{k:g}": b_[k]["ref"] for k in b_}}
             for t, (a_, b_) in truths.items()},
        at_bound={t: {"TATT": {f"{k:g}": b_[k]["at_bound_ref"] for k in b_}} for t, (a_, b_) in truths.items()},
        starts_tatt={t: {f"{k:g}": sorted({round(q["chi2"], 3) for q in b_[k]["ref_restart"]["starts"]}) for k in b_}
                     for t, (a_, b_) in truths.items()},
        noise_band_data_stitch=noise_band(),
        zp_data_stitch={m: {f"{k:g}": dict(fob=r["fob"], mu=r["mu"], chi2=r["chi2_ref"], at_bound=r["at_bound_ref"])
                            for k, r in fob_rows(os.path.join(TM, "results_ds_zp.json"), m).items()}
                        for m in ("NLAzp", "TATTzp")}))


def noise_band():
    """16th and 84th percentiles of the data stitch's FoB over FLAMINGO-noise draws of its large-scale level
    (noise_ds.py), per model and cut; TATT: the lowest-chi2 TATT reference of basins_ds."""
    nz = json.load(open(os.path.join(TM, "data", "noise_ds.json")))
    bm = json.load(open(os.path.join(TM, "data", "basins_ds.json")))
    out = {"NLA": {}, "TATT": {}}
    for tag, r in nz.items():
        k, name = tag.split("|")
        mdl = r["model"]
        if mdl == "TATT":
            best = min((t for t in bm if t.startswith(k + "|TATT")), key=lambda t: bm[t]["chi2"])
            if best != tag:
                continue
        out[mdl][k] = r["fob_p16_p84"]
    return out


if __name__ == "__main__":
    main()

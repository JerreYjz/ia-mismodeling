#!/usr/bin/env python3
"""Writes the data.json of every figure of analysis/halo_ia_split/plots from
the analysis outputs (the only place that knows where they are).

    ~/cocoa/Cocoa/.local/bin/python make_figure_data.py [name ...]
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TOP = os.path.dirname(HERE)


def a1_mass():
    d = json.load(open(os.path.join(TOP, "a1_mass", "a1_mass.json")))
    f = json.load(open(os.path.join(TOP, "a1_mass", "a1_mass_fits.json")))
    h = json.load(open(os.path.join(TOP, "a1_mass", "a1_herle_z0.json")))
    snaps = []
    for s, fs in zip(d["snapshots"], f["per_snapshot"]):
        bins = [dict(logM=r["logMh_mean"], A1=r["all"]["0.2"]["A1"], err=r["all"]["0.2"]["A1_err"],
                     completeness=r["completeness"], n=r["n"], logMstar_med=r["logMstar_med"])
                for r in s["rows"] if "completeness" in r]
        fit = fs["k0.2"]
        lm_fit = [b["logM"] for b in bins if b["completeness"] >= 0.5]
        snaps.append(dict(z=s["z"], bins=bins, alpha=fit["alpha"], beta=fit["beta"], beta_err=fit["beta_err"],
                          A1_1e12=fit["A1_piv"], A1_1e12_err=fit["A1_piv_err"], chi2=fit["chi2"], ndof=fit["ndof"],
                          fit_range=[min(lm_fit), max(lm_fit)]))
    hz = dict(bins=[dict(logM=r["logMh_mean"], A1=r["0.2"]["A1"], err=r["0.2"]["A1_err"], n=r["n"])
                    for r in h["rows"] if "-" in r["name"]],
              alpha=f["herle_like_z0"]["alpha"], beta=f["herle_like_z0"]["beta"])
    out = dict(about=("A_1 of FLAMINGO L1_m8 centrals against host M200m [Msun], NLA amplitude in the cosmolike / "
                      "Herle et al. 2026 convention, from 0.03 <= k <= 0.2 h/Mpc (ratio estimator against all "
                      "galaxies, analysis/halo_ia_split/a1_mass/measure_a1_mass.py). Power-law fits "
                      "A1 = alpha (M/10^13.5 Msun)^beta to bins with completeness >= 0.5 and joint fit J1 "
                      "alpha = a0 ((1+z)/1.62)^eta_a, beta const (fit_a1_mass.py). herle_like_z0: M* > 4.05e11 Msun "
                      "centrals at z = 0, SOAP 1 R_half non-iterative tensor (measure_a1_herle_z0.py). herle: the "
                      "z = 0 fit of Herle et al. 2026 (arXiv:2601.15851), L2p8_m9 centrals, M200m 10^12.2 to 10^15.8 Msun. "
                      "Producer: analysis/halo_ia_split/plots/make_figure_data.py."),
               lm0=13.5, lpiv=12.0, zp1=f["zp1"], snapshots=snaps, joint=f["joint"]["J1"],
               herle=dict(alpha=6.54, beta=0.77, logM_range=[12.2, 15.78]), herle_like_z0=hz)
    with open(os.path.join(HERE, "a1_mass", "data.json"), "w") as fh:
        json.dump(out, fh, indent=1)


def split_spectra():
    import numpy as np
    d = np.load(os.path.join(TOP, "spectra", "split_data.npz"))
    snaps = []
    for i in range(len(d["zs"])):
        e = {q: d[q][i].tolist() for q in ("hEc", "EcEc", "BcBc", "hEs", "EsEs", "BsBs", "EcEs", "BcBs")}
        e.update({q + "_err": d[q + "_err"][i].tolist() for q in ("hEc", "EcEc", "BcBc", "hEs", "EsEs", "BsBs",
                                                                     "EcEs", "BcBs")})
        e.update(z=float(d["zs"][i]), sn=int(d["sns"][i]), k=d["k"][i].tolist(), fc=float(d["fc"][i]),
                 fs=float(d["fs"][i]), full=d["y_full"][i].tolist(), full_err=d["err_full"][i].tolist(),
                 Ns_c=float(d["Ns_c"][i]), Ns_s=float(d["Ns_s"][i]), Ns_x=float(d["Ns_x"][i]),
                 Ns_full=float(d["Ns_full"][i]))
        snaps.append(e)
    out = dict(about=("FLAMINGO L1_m8 IA spectra of centrals (c), satellites (s), their shape cross and the full "
                      "sample, shear units (gamma = e/(2R), full-sample R), k_perp convention of "
                      "analysis/roman_dchi2/v2 (hE = 1.5 P_hE0/(2R); EE, BB = (P0 - 2.5 P2 + 27/8 P4)/(2R)^2/W2), "
                      "density = all galaxies, fold 1 below k = 1.2 and fold 4 above. Shape-noise floors removed "
                      "from the autos; Ns_x: white plateaus (median BB-type at 5 to 9 h/Mpc). Producer: "
                      "analysis/halo_ia_split/spectra/{measure_split_spectra,make_split_data}.py via "
                      "plots/make_figure_data.py."), snapshots=snaps)
    os.makedirs(os.path.join(HERE, "split_spectra"), exist_ok=True)
    with open(os.path.join(HERE, "split_spectra", "data.json"), "w") as fh:
        json.dump(out, fh)


def _snaps_and_fits():
    import numpy as np
    sys.path.insert(0, os.path.join(TOP, "fits"))
    import fit_split as FS
    D = np.load(os.path.join(TOP, "spectra", "split_data.npz"))
    cen = np.load(os.path.join(FS.V6, "halo_central_tables.npz"))
    sat = np.load(os.path.join(FS.V6, "halo_tables.npz"))
    coh = np.load(os.path.join(FS.V6, "halo_satcoh_tables.npz"))
    fits = json.load(open(os.path.join(TOP, "fits", "split_fits.json")))
    model = FS.F.TATTModel(halofit="takahashi")
    snaps = [FS.Snap(i, D, cen, sat, model, None, coh) for i in range(len(D["zs"]))]
    return np, FS, snaps, fits


def split_fits(kshow=0.940565):
    np, FS, snaps, fits = _snaps_and_fits()
    j = int(np.argmin(np.abs(np.array(fits["kgrid"]) - kshow)))
    out = dict(about=("Central and satellite IA spectra of FLAMINGO L1_m8 against their halo-model fits at k_max = "
                      f"{fits['kgrid'][j]:.2f} h/Mpc (0.05 <= k <= k_max): C = HMc+alpha central model (2-halo TATT on "
                      "alpha-mixed power + central 1-halo), S = F21 radial satellites + satellite NLA 2-halo, Sc = S + "
                      "satellites coherently aligned with the host (HMcs tables). Ratios data/model and model/model, "
                      "shear units, k_perp convention. Producer: analysis/halo_ia_split/fits/fit_split.py via "
                      "plots/make_figure_data.py."), kmax=fits["kgrid"][j], snapshots=[])
    for s, rec in zip(snaps, fits["snaps"]):
        xc, xs, xsc = (rec["fits"][m][j]["x"] for m in ("C", "S", "Sc"))
        mc, ms, msc = s.predict("C", xc), s.predict("S", xs), s.predict("Sc", xsc)
        e = dict(z=s.z, k=s.k.tolist(), chi2={m: [rec["fits"][m][j]["chi2"], rec["fits"][m][j]["nu"]] for m in ("C", "S", "Sc")})
        e["cen"] = dict(data=s.y["C"].tolist(), err=s.e["C"].tolist(), C=mc.tolist())
        e["sat"] = dict(data=s.y["S"].tolist(), err=s.e["S"].tolist(), S=ms.tolist(), Sc=msc.tolist())
        out["snapshots"].append(e)
    os.makedirs(os.path.join(HERE, "split_fits"), exist_ok=True)
    with open(os.path.join(HERE, "split_fits", "data.json"), "w") as fh:
        json.dump(out, fh)


def split_stitch(kshow=1.6919):
    np, FS, snaps, fits = _snaps_and_fits()
    kg = fits["kgrid"]
    j = int(np.argmin(np.abs(np.array(kg) - kshow)))
    gof = {}
    for v in ("ST0", "ST1", "STc0", "STc1"):
        gof[v] = [sum(r["stitch"][v][i]["chi2"] for r in fits["snaps"])/sum(r["stitch"][v][i]["n"] for r in fits["snaps"])
                  for i in range(1, len(kg))]
    gof["REF"] = [sum(r["fits"]["REF"][i]["chi2"] for r in fits["snaps"])/sum(r["stitch"]["ST0"][i]["n"] for r in fits["snaps"])
                  for i in range(1, len(kg))]
    out = dict(about=("Stitched halo model against the FLAMINGO L1_m8 full-sample spectra. Stitch: P_hE = f_c C + f_s S, "
                      "P_EE = f_c^2 C + f_s^2 S + 2 f_c f_s X (BB likewise), X = 2-halo product + white close-pair term "
                      "(Ns_x + W_x). ST0/ST1: F21 satellites, W_x = 0 / fitted to the measured cross; STc0/STc1: with "
                      "coherent satellites (Sc). REF: the HMc+alpha model fitted directly to the full sample "
                      "(7 parameters). gof: chi2 / N_data summed over z = 0.2, 0.5, 1, 1.5, 2, each component fitted at "
                      f"the same k_max. ratio: full data / model at k_max = {kg[j]:.2f} h/Mpc. Producer: "
                      "analysis/halo_ia_split/fits/fit_split.py via plots/make_figure_data.py."),
               kmax_grid=kg[1:], gof=gof, kshow=kg[j], snapshots=[])
    for s, rec in zip(snaps, fits["snaps"]):
        xc, xsc, xr = (rec["fits"][m][j]["x"] for m in ("C", "Sc", "REF"))
        wx = rec["wx"]["coh"][j]["Wx1"]
        st = s.stitch(xc, xsc, wx, True, 0.0, "Sc")
        ref = s.predict("REF", xr)
        out["snapshots"].append(dict(z=s.z, k=s.k.tolist(), data=s.y["REF"].tolist(), err=s.e["REF"].tolist(),
                                     STc1=st.tolist(), REF=ref.tolist()))
    os.makedirs(os.path.join(HERE, "split_stitch"), exist_ok=True)
    with open(os.path.join(HERE, "split_stitch", "data.json"), "w") as fh:
        json.dump(out, fh)


def sat_origin():
    d = json.load(open(os.path.join(TOP, "sat_origin", "sat_large_scale.json")))
    out = dict(about=("Large-scale A1 (0.03 <= k <= 0.2 h/Mpc, Part 1 ratio estimator) of FLAMINGO L1_m8 satellites in "
                      "bins of r/R200m of the host, split into the part inherited from the host halo's projected DM shape "
                      "(kappa e_h, kappa = per-object regression of the galaxy on the host shape) and the rest; centrals "
                      "for reference. Producer: analysis/halo_ia_split/sat_origin/sat_large_scale.py via "
                      "plots/make_figure_data.py."), snapshots=[])
    for s in d["snapshots"]:
        rows = {r["name"]: r for r in s["rows"]}
        rb = [r for n, r in rows.items() if n.startswith("sat r/R200m")]
        out["snapshots"].append(dict(z=s["z"], r_med=[r["r_med"] for r in rb], r_bins=[r["name"].split()[-1] for r in rb],
                                     A1=[r["A1"] for r in rb], A1_host=[r["A1_host"] for r in rb],
                                     A1_resid=[r["A1_resid"] for r in rb], kappa=[r["kappa"] for r in rb],
                                     centrals=dict((q, rows["centrals"][q]) for q in ("A1", "A1_host", "A1_resid", "kappa")),
                                     satellites=dict((q, rows["satellites"][q]) for q in ("A1", "A1_host", "A1_resid", "kappa"))))
    with open(os.path.join(HERE, "sat_origin", "data.json"), "w") as fh:
        json.dump(out, fh, indent=1)


def f21_halo(k2=0.161479, k1=0.701321):
    import numpy as np
    D = np.load(os.path.join(TOP, "spectra", "halo_split_data.npz"))
    T = np.load(os.path.join(TOP, "model", "f21_galaxy_tables.npz"))
    R = json.load(open(os.path.join(TOP, "fits", "f21_halo_fits.json")))
    kg = np.array(R["kgrid"])
    j2 = int(np.argmin(np.abs(kg - k2)))
    j1 = int(np.argmin(np.abs(kg - k1)))
    la = np.log(np.maximum(T["a_grid"], 1e-6))

    def ia(tab, a):
        x = np.log(max(a, 1e-6))
        jj = int(np.clip(np.searchsorted(la, x), 1, la.size - 1))
        w = np.clip((x - la[jj - 1])/(la[jj] - la[jj - 1]), 0, 1)
        return tab[jj - 1]*(1 - w) + tab[jj]*w
    out = dict(about=("FLAMINGO L1_m8 full-sample IA spectra split into measured 2-halo and 1-halo parts (halo "
                      f"shuffling, {int(D['nshuf'])} shuffles), with the F21 terms fitted to each part, the 2h term at "
                      f"k_max = {kg[j2]:.2f} and the 1h term at k_max = {kg[j1]:.2f} h/Mpc: 2h = NLA on P_mm^2h = I1^2 P_lin (P_hE^2h = -b1 A1 F P_mm^2h, "
                      "P_EE^2h = (A1 F)^2 P_mm^2h), 1h = F21 radial satellites against the galaxy density "
                      "(-a1h S_gI; a1h^2 S_II + W). Shear units, k_perp convention. Producer: "
                      "analysis/halo_ia_split/fits/fit_f21_halo.py via plots/make_figure_data.py."),
               kmax2=float(kg[j2]), kmax1=float(kg[j1]), snapshots=[])
    for i, rec in enumerate(R["snaps"]):
        k = D["k"][i]
        f2, f1 = rec["fit2h"]["full"][j2], rec["fit1h"]["full"][j1]
        p2 = T["Pmm2h"][i]
        m2 = np.array([-rec["b1"]*f2["A1"]*rec["Fz"]*p2, (f2["A1"]*rec["Fz"])**2*p2])
        m1 = np.array([-f1["a1h"]*ia(T["SgI_cs"][i] + T["SgI_ss"][i], f1["a1h"]),
                       f1["a1h"]**2*ia(T["SII"][i], f1["a1h"]) + f1["W"]])
        out["snapshots"].append(dict(z=rec["z"], k=k.tolist(), A1=f2["A1"], a1h=f1["a1h"], W=f1["W"],
                                     full=D["full"][i][:2].tolist(), full_err=D["full_err"][i][:2].tolist(),
                                     d2h=D["full_2h"][i][:2].tolist(), e2h=D["full_2h_err"][i][:2].tolist(),
                                     d1h=D["full_1h"][i][:2].tolist(), e1h=D["full_1h_err"][i][:2].tolist(),
                                     m2h=m2.tolist(), m1h=m1.tolist()))
    os.makedirs(os.path.join(HERE, "f21_halo"), exist_ok=True)
    with open(os.path.join(HERE, "f21_halo", "data.json"), "w") as fh:
        json.dump(out, fh)


def alt_models():
    R = json.load(open(os.path.join(TOP, "fits", "fit_alt.json")))
    kg = R["kgrid"][1:]
    m2 = ("mm2h", "alpha", "betaNL", "TATT", "hh2h")
    m1 = ("F21W", "coh")

    def summed(get, models):
        return {m: [sum(get(r, m, j)["chi2"] for r in R["snaps"])/sum(get(r, m, j)["nu"] for r in R["snaps"])
                    for j in range(1, len(R["kgrid"]))] for m in models}
    out = dict(about=("Earlier halo models tested term by term on the FLAMINGO L1_m8 measured 2-halo and 1-halo IA spectra "
                      "(halo shuffling). hh_check: measured P_hh^2h divided by the beta_NL halo-model prediction "
                      "P_lin [b_g(k)^2 + I^beta_gg] (no free parameter) and by b1^2 I1^2 P_lin. gof2: chi2/nu of the 2-halo "
                      "fits (full sample: P_hE, P_EE, P_BB) summed over z = 0.2 to 2 against k_max; models mm2h (F21 on "
                      "P_mm^2h; HMc identical), alpha (HMc+alpha), betaNL (nonlinear halo bias), TATT (on P_NL), hh2h "
                      "(measured P_hh^2h). gof1: the same for the 1-halo fits, F21W (F21 radial + white) and coh (F21 radial "
                      "+ coherent central/satellite terms of HMcs/HMc). Producer: analysis/halo_ia_split/fits/fit_alt.py "
                      "via plots/make_figure_data.py."),
               kmax=kg, gof2=summed(lambda r, m, j: r["fit2"][m]["full"][j], m2),
               gof1=summed(lambda r, m, j: r["fit1"][m][j], m1),
               hh_check=[dict(z=r["z"], **r["hh_check"]) for r in R["snaps"]])
    os.makedirs(os.path.join(HERE, "alt_models"), exist_ok=True)
    with open(os.path.join(HERE, "alt_models", "data.json"), "w") as fh:
        json.dump(out, fh, indent=1)


def alt_halo(k2=0.522928, k1=0.701321):
    """Model curves of the earlier halo models (fits/fit_alt.json) on the measured 2h and 1h parts."""
    import numpy as np
    sys.path.insert(0, os.path.expanduser("~/cocoa/ia_mismodeling/analysis/tatt_fit"))
    import fit_tatt_flamingo as F
    clone = os.path.expanduser("~/cocoa/.claude/worktrees/online-env-code-dev-16edd0/ia_mismodeling/analysis")
    D = np.load(os.path.join(TOP, "spectra", "halo_split_data.npz"))
    T = np.load(os.path.join(TOP, "model", "f21_galaxy_tables.npz"))
    NL = np.load(os.path.join(clone, "halo_nlbias", "nlbias_tables.npz"))
    CT = np.load(os.path.join(clone, "roman_dchi2", "v6", "halo_central_tables.npz"))
    SC = np.load(os.path.join(clone, "roman_dchi2", "v6", "halo_satcoh_tables.npz"))
    R = json.load(open(os.path.join(TOP, "fits", "fit_alt.json")))
    kg = np.array(R["kgrid"])
    j2, j1 = int(np.argmin(np.abs(kg - k2))), int(np.argmin(np.abs(kg - k1)))
    model = F.TATTModel(halofit="takahashi")
    la = np.log(np.maximum(T["a_grid"], 1e-6))

    def ia(tab, a):
        x = np.log(max(a, 1e-6))
        jj = int(np.clip(np.searchsorted(la, x), 1, la.size - 1))
        w = np.clip((x - la[jj - 1])/(la[jj] - la[jj - 1]), 0, 1)
        return tab[jj - 1]*(1 - w) + tab[jj]*w
    out = dict(about=("FLAMINGO L1_m8 full-sample IA spectra split into measured 2-halo and 1-halo parts (halo shuffling), "
                      "with the earlier halo models fitted to each part: 2-halo models fitted to k_max = "
                      f"{kg[j2]:.2f}, 1-halo models to k_max = {kg[j1]:.2f} h/Mpc (fits/fit_alt.py). 2h: mm2h = F21 on "
                      "P_mm^2h (= HMc here), alpha = HMc+alpha (NLA form), betaNL = nonlinear halo bias (Dark Emulator), "
                      "TATT = TATT on P_NL. 1h: F21W = F21 radial + white, coh = F21 radial + coherent HMcs/HMc terms. "
                      "Ratios: full data / (2h model + coh). Shear units, k_perp convention. Producer: "
                      "analysis/halo_ia_split/plots/make_figure_data.py."),
               kmax2=float(kg[j2]), kmax1=float(kg[j1]), snapshots=[])
    for i, rec in enumerate(R["snaps"]):
        z = rec["z"]
        k = D["k"][i]
        Fz = model.cosmo["Om"]*F.C1RHOCRIT/model.D(z)
        b1, plin, I1, pnl = rec["b1"], T["Plin"][i], T["I1m"][i], D["PNL"][i]
        jn = int(np.argmin(np.abs(NL["zs"] - z)))
        idn = np.searchsorted(NL["k"], k)
        pl = NL["Plin"][jn][idn]
        gib, iib = pl*(NL["bg_k"][jn][idn] + NL["Ib_gc"][jn][idn]), pl*(1 + NL["Ib_cc"][jn][idn])
        t6 = int(np.argmin(np.abs(CT["zs"] - z)))
        id6 = np.searchsorted(CT["k_all"], k)
        pcg, pcs, pss = CT["Pc_g"][t6][id6], SC["Pcs"][t6][id6], SC["Pss"][t6][id6]
        kern = model.kernels(z, k)
        x = {m: rec["fit2"][m]["full"][j2]["x"] for m in ("mm2h", "alpha", "betaNL", "TATT")}
        m2 = {"mm2h": [-b1*x["mm2h"][0]*Fz*I1**2*plin, (x["mm2h"][0]*Fz)**2*I1**2*plin],
              "alpha": [-b1*x["alpha"][0]*Fz*(I1*plin + x["alpha"][1]*(pnl - I1*plin)),
                        (x["alpha"][0]*Fz)**2*(plin + x["alpha"][1]*(pnl - plin))],
              "betaNL": [-x["betaNL"][0]*Fz*gib, (x["betaNL"][0]*Fz)**2*iib]}
        pr = model.predict(z, k, *x["TATT"], 1.0, K=kern, PNL=pnl, Ns=0.0)
        m2["TATT"] = [b1*pr["dE"], pr["EE"]]
        Sg, Si = T["SgI_cs"][i] + T["SgI_ss"][i], T["SII"][i]
        xw, xc = rec["fit1"]["F21W"][j1]["x"], rec["fit1"]["coh"][j1]["x"]
        m1 = {"F21W": [-xw[0]*ia(Sg, xw[0]), xw[0]**2*ia(Si, xw[0]) + xw[1]],
              "coh": [-xc[0]*ia(Sg, xc[0]) - xc[1]*pcg, xc[0]**2*ia(Si, xc[0]) + xc[1]*xc[2]*pcs + xc[2]**2*pss]}
        out["snapshots"].append(dict(
            z=z, k=k.tolist(),
            full=D["full"][i][:2].tolist(), full_err=D["full_err"][i][:2].tolist(),
            d2h=D["full_2h"][i][:2].tolist(), e2h=D["full_2h_err"][i][:2].tolist(),
            d1h=D["full_1h"][i][:2].tolist(), e1h=D["full_1h_err"][i][:2].tolist(),
            m2h={m: np.array(v).tolist() for m, v in m2.items()}, m1h={m: np.array(v).tolist() for m, v in m1.items()},
            par2={m: list(v) for m, v in x.items()}, par1={"F21W": xw, "coh": xc}))
    os.makedirs(os.path.join(HERE, "alt_halo"), exist_ok=True)
    with open(os.path.join(HERE, "alt_halo", "data.json"), "w") as fh:
        json.dump(out, fh)


FIGS = {"alt_halo": alt_halo, "alt_models": alt_models, "f21_halo": f21_halo, "sat_origin": sat_origin, "a1_mass": a1_mass, "split_spectra": split_spectra, "split_fits": split_fits, "split_stitch": split_stitch}

if __name__ == "__main__":
    for n in (sys.argv[1:] or FIGS):
        FIGS[n]()
        print("wrote", n)

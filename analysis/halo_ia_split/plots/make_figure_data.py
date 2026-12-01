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


FIGS = {"sat_origin": sat_origin, "a1_mass": a1_mass, "split_spectra": split_spectra, "split_fits": split_fits, "split_stitch": split_stitch}

if __name__ == "__main__":
    for n in (sys.argv[1:] or FIGS):
        FIGS[n]()
        print("wrote", n)

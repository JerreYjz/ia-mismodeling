"""data.json of notes/tatt_minimum/plots/fob_ks_scan and fob_ksD_scan: cosmic-shear FoB of NLA and TATT against
the cut for each stitch scale of the data stitch, constant k_s (fob_ks_scan) or k_s(z) = k_s0/D(z) (fob_ksD_scan).
Constant k_s = 0.05 (the fiducial until 2026-12-14) from ../results_ds_ks0.05.json, everything else from
results.json (run.sh, run_growth.sh); k_s = 0.1 is the fiducial since 2026-12-14. FoB is the 2D one of the tatt_minimum note, sqrt(mu C^-1 mu) in (Omega_m, S8), Fisher-only."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PLOTS = os.path.join(HERE, "..", "..", "..", "..", "notes", "tatt_minimum", "plots")
KS = (0.03, 0.04, 0.05, 0.06, 0.07, 0.085, 0.1, 0.12)
KSD = (0.02, 0.03, 0.04, 0.05)
UNIT = r"\,h\,{\rm Mpc}^{-1}"


def rows(path, label):
    """{model: {K0: row}} of the cosmic-shear Fisher rows of one truth label (TATT: the --extra-starts rows)."""
    out = {"NLA": {}, "TATT": {}}
    for k, r in json.load(open(path))["runs"].items():
        if r["truth"] != label or r["probe"] != "cs" or not k.endswith("|fisher"):
            continue
        if r["model"] == "TATT" and "|xs|" not in k:
            continue
        if r["model"] in out:
            out[r["model"]][r["K0"]] = r
    return out


def collect(sets):
    """sets: [(key, results file, truth label, panel label)] -> the data.json fields."""
    panels, mu, at_bound, chi2, labels = {}, {}, {}, {}, []
    K = None
    for t, path, label, lab in sets:
        R = rows(path, label)
        K = K or sorted(R["NLA"])
        assert sorted(R["NLA"]) == K and sorted(R["TATT"]) == K, (label, sorted(R["NLA"]), sorted(R["TATT"]))
        panels[t] = {m: [float(R[m][k]["fob"]) for k in K] for m in R}
        mu[t] = {m: [R[m][k]["mu_linear"] for k in K] for m in R}
        chi2[t] = {m: [R[m][k]["chi2_ref"] for k in K] for m in R}
        at_bound[t] = {m: [R[m][k].get("at_bound_ref") for k in K] for m in R}
        labels.append(lab)
    return dict(x=K, keys=[s[0] for s in sets], labels=labels, threshold=0.3, panels=panels, mu=mu, chi2=chi2,
                at_bound=at_bound)


def dump(name, about, d):
    os.makedirs(os.path.join(PLOTS, name), exist_ok=True)
    path = os.path.join(PLOTS, name, "data.json")
    json.dump(dict(about=about, **d), open(path, "w"), indent=1)
    print("wrote", os.path.abspath(path))


def main():
    res = os.path.join(HERE, "results.json")
    tail = (" Written by analysis/cut_validation/tatt_minimum/ks_scan/make_figure_data.py; data vectors from "
            "data_stitch.py (logistic width 0.3 in ln k, large-scale level from 0.02 to 0.07 h/Mpc at every k_s). "
            "mu: (mu_Om, mu_S8) linear; chi2: chi2 at the reference; at_bound: IA parameters at a prior bound at "
            "the reference.")
    sets = [(f"{k:g}", os.path.join(HERE, "..", "results_ds_ks0.05.json") if k == 0.05 else res,
             "FLAMlinbDS" if k == 0.05 else f"FLAMlinbDSks{k:g}",
             rf"$k_{{\rm s}} = {k:g}{UNIT}$" + (" (fiducial)" if k == 0.1 else "")) for k in KS]
    dump("fob_ks_scan", __doc__ + " This file: constant k_s." + tail, collect(sets))
    setsD = [(f"D{k:g}", res, f"FLAMlinbDSksD{k:g}", rf"$k_{{\rm s}}(z) = {k:g}{UNIT}/D(z)$") for k in KSD]
    dump("fob_ksD_scan", __doc__ + " This file: k_s(z) = k_s0/D(z), D(0) = 1." + tail, collect(setsD))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Write models/<model>.yaml, the cobaya model of every entry of design.yaml.

Cosmology, nuisance parameters and theory blocks are the text of
../NLA_on_flam_k0p2.yaml; the likelihood is combo_3x2pt with the Gaussian 3x2pt
covariance. 2x2pt and 3x2pt use the same file: fisher_minimize.py --yaml masks
xi_+- for 2x2pt and applies the cuts and the data vector itself.

    python make_yamls.py          (cocoa Python)"""
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import fisher_minimize as FM

LATEX = {"A1": "A_1", "A2": "A_2", "BTA": "b_\\mathrm{TA}"}


def flat(name, lo, hi, loc, scale, prop, latex, width):
    return (f"  {name + ':':<{width}} {{prior: {{min: {lo:g}, max: {hi:g}}}, ref: {{dist: norm, loc: {loc:g}, "
            f"scale: {scale:g}}}, proposal: {prop:g}, latex: '{latex}'}}\n")


def ia_block(ia):
    out = "  # ---- IA: flat priors, all other IA parameters 0 ----\n"
    free = FM.IA[ia]["free"]
    start = dict(zip(free, FM.IA_START[ia]))
    shared = "roman_BTA" in free
    evo = FM.IA[ia]["evo"]
    for q in FM.ALL_IA:
        kind, i = q.split("_")[1:]
        src = "roman_BTA" if shared and q == "roman_BTA_1" else q
        if src in free:
            lo, hi, _ = free[src]
            lat = (f"{LATEX[kind]}^{i}" if evo in (2, 4) and kind != "BTA" else
                   {"A1_2": "\\eta_1", "A2_2": "\\eta_2"}.get(f"{kind}_{i}", LATEX[kind]))
            out += flat(q, lo, hi, start[src], 0.1, 0.1, lat, 13)
        elif shared and kind == "BTA":
            out += f"  {q + ':':<13} {{value: 'lambda roman_BTA_1: roman_BTA_1'}}\n"
        else:
            out += f"  {q + ':':<13} {{value: 0.0}}\n"
    for q in free:               # the shared slopes of evo 4 (roman_A1_ETA, roman_A2_ETA)
        if q.endswith("_ETA"):
            lo, hi, _ = free[q]
            out += flat(q, lo, hi, start[q], 0.1, 0.1, "\\eta_" + q[7], 13)
    return out


def bias_block(bias):
    out = "  # ---- linear bias of the lens bins, ref at the data's values ----\n"
    for i, b in enumerate(FM.B1_FID, 1):
        out += flat(f"roman_B1_{i}", 0.4, 4, b, 0.03, 0.03, f"b_1^{i}", 12)
    out += "  # ---- second-order bias ----\n"
    for i, b in enumerate(FM.B1_FID, 1):
        out += (flat(f"roman_B2_{i}", -5, 5, round(FM.lazeyras(b), 3), 0.1, 0.1, f"b_2^{i}", 12)
                if bias == "oneloop" else f"  roman_B2_{i}:  {{value: 0.0}}\n")
    return out


def build(name, ia, bias):
    base = open(os.path.join(HERE, "..", "NLA_on_flam_k0p2.yaml")).read()
    cosmo = base[base.index("params:"):base.index("  # ---- IA:")]
    theory = base[base.index("theory:"):base.index("sampler:")].rstrip() + "\n"
    ol = bias == "oneloop"
    return f"""# Galaxy-bias and IA test: {name} ({ia}, {'one-loop' if ol else 'linear'} galaxy bias).
# Written by make_yamls.py from design.yaml. Read by fisher_minimize.py --yaml,
# which sets the data vector, the cuts and (2x2pt) masks xi_+-: not for cobaya-run,
# the data_file is the all-points placeholder that carries the 3x2pt covariance.
timing: False
debug: False
stop_at_error: False

likelihood:
  roman_real.combo_3x2pt:
    use_emulator: 2
    path: ./projects/roman_real/data
    data_file: cutval_3x2_ones.dataset
    print_datavector: False
    accuracyboost: 1.0
    integration_accuracy: 0
    lmax: 100000
    kmax_boltzmann: 5.0
    non_linear_emul: 2                    # 2 = Halofit (emulmps w0wa_halofit_npce)
    IA_model: {FM.IA[ia]['model']}                           # 0 = NLA, 1 = TATT
    IA_code: 0                            # cosmolike C FAST-PT
    IA_redshift_evolution: {FM.IA[ia]['evo']}              # 3 = power law, 2 = one amplitude per source bin
    bias_model: {'[0, 0, 1, 1, 0, 0]' if ol else '[0, 0, 0, 1, 0, 0]'}        # [b1, b2, bs2, b3, bmag, bK]; {'bs2 = -4/7 (b1 - 1), b3 = b1 - 1' if ol else 'b2 = 0: the one-loop terms are off'}
    adopt_limber_gs: 1
    adopt_limber_gg: 1
    ggl_exclude: [[6, 0], [7, 0], [7, 1]]
    debug: false
    use_baryon_pca: false
    create_baryon_pca: false
    external_baryon_suppression: False

{cosmo}{ia_block(ia)}{bias_block(bias)}  # lens Delta z = source Delta z, no magnification, no point mass: the
  # defaults of roman_real/likelihood/params_lens.yaml

{theory}"""


def main():
    d = yaml.safe_load(open(os.path.join(HERE, "design.yaml")))
    os.makedirs(os.path.join(HERE, "models"), exist_ok=True)
    for name, m in d["models"].items():
        open(os.path.join(HERE, "models", name + ".yaml"), "w").write(build(name, m["ia"], m["bias"]))
        print("wrote models/" + name + ".yaml")


if __name__ == "__main__":
    main()

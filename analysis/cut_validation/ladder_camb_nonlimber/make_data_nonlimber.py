#!/usr/bin/env python3
"""The data vectors of the non-Limber CAMB ladder: ladder_camb/make_data.py with gamma_t and w computed
without the Limber approximation below l = 150 (cosmolike adopt_limber_gs = adopt_limber_gg = 0).

    step 1   cosmolike's TATT (A1 = 2, eta1 = 0.8, A2 = 1, eta2 = 0.8, b_TA = 1), non-Limber: exact.
    step 2   base (IA off) non-Limber + galaxy term + FLAMINGO IA truth (as projected, Limber gamma_t)
    step 3   the same with step 3's galaxy term and gamma_t IA

How each piece becomes non-Limber:
  base      the fitter's own model at D3A, IA off, recomputed with --nonlimber.
  galaxy    the galaxy terms are D(P_NL beta) - D(P_NL). cosmolike's non-Limber C_l is
            C_FFTLog(P_lin) + C_Limber(P_NL) - C_Limber(P_lin), so a change of P_NL alone is the same in
            both: test_nonlimber.py galaxy recomputed them non-Limber and finds the Limber ones to 2e-7
            of their size. The recomputed ones are used (data/galaxy_terms_nonlimber.npz).
  IA truth  projected from the FLAMINGO tables (sim_IA), which cosmolike allows only with Limber
            gamma_t (C_gs_tomo refuses IA_code = sim), and whose FFTLog part would carry no IA anyway
            (its source kernel has IA only through the NLA amplitude C1). The truth's xi_+- are exact
            (xi_+- are Limber in both). Its gamma_t lacks the non-Limber part of the IA term, which the
            models (NLA, TATT and the per-bin variants, whose C1 enters the FFTLog kernel) do get.
            Yijie's choice (2026-12-19): the truth's IA is used exactly as projected, without a correction.
  IA correction   (off by default; --ia-correction adds it) that missing part: [NL - L] of (NLA IA on - IA off) in gamma_t, NLA at the truth's
            large-scale amplitude (the step's own 3x2pt NLA reference fit at K0 = 0.2 of the Limber ladder,
            A1 3.64, eta1 0.63). It acts only at l < 150, i.e. linear scales, where the truth's GI is an
            NLA term of that amplitude. Size: chi2 0.04 inside the 3x2pt cuts at K0 = 0.2, at most 8% of
            the gamma_t IA. Without --ia-correction the key "ia_corr" holds zeros.

    bash ../gbias_ia_test/cocoa_python.sh $PWD/make_data_nonlimber.py --nla-limber   (the Limber half)
    bash ../gbias_ia_test/cocoa_python.sh $PWD/make_data_nonlimber.py               (everything else)
        -> data/fid_dv_step{1,2,3}.npz ("cs", "3x2", and every piece)
Two cosmolike setups never share a process (the Limber switch is a global of the C library), so the Limber
NLA vectors are made by a separate call first (data/nla_ia_limber.npz).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CV = os.path.dirname(HERE)
LIMBER = os.path.join(CV, "ladder_camb")
sys.path.insert(0, CV)
import fisher_minimize as FM                       # noqa: E402

IA_TRUE = dict(roman_A1_1=2.0, roman_A1_2=0.8, roman_A2_1=1.0, roman_A2_2=0.8, roman_BTA_1=1.0)
NGT = 915


def nla_truth_amplitude(step):
    """(A1, eta1) of the step's 3x2pt NLA reference fit at K0 = 0.2 in the Limber ladder."""
    runs = json.load(open(os.path.join(LIMBER, f"results_step{step}.json")))["runs"]
    for k, v in runs.items():
        if v["probe"] == "3x2" and v["model"] == "NLA" and abs(v["K0"] - 0.2) < 1e-9 and k.endswith("|fisher"):
            return v["ref"]["roman_A1_1"], v["ref"]["roman_A1_2"]
    raise KeyError(f"no NLA 3x2pt K0 0.2 run in step {step}")


def setup_globals(nonlimber):
    FM.CAMB = True
    FM.NONLIMBER = nonlimber
    FM.MM, FM.PRIOR = [], {p: FM.PRIOR[p] for p in FM.DZ}       # m held at 0 (--fix-m)
    FM.B1_TRUE = list(FM.B1_FLAM)                                 # the data's linear bias (--flamb1)


def nla_ia(step_amps):
    """NLA IA on and off, 3x2pt, at each step's truth amplitude, with the current Limber setting."""
    S = FM.Setup("NLA", 0.3, "S1D", "3x2")
    out = {}
    for step, (a1, eta) in step_amps.items():
        v1, _ = S.vector(S.theta(FM.FID, {}, [a1, eta]))
        v0, _ = S.vector(S.theta(FM.FID, {}, [a1, eta], zero_ia=True))
        out[step] = v1 - v0
    return out


def main():
    amps = {s: nla_truth_amplitude(s) for s in (2, 3)}
    if "--nla-limber" in sys.argv:
        setup_globals(False)
        ia = nla_ia(amps)
        np.savez(os.path.join(HERE, "data", "nla_ia_limber.npz"), **{f"step{s}": v for s, v in ia.items()},
                 amps=json.dumps(amps))
        print("wrote data/nla_ia_limber.npz", amps)
        return
    setup_globals(True)
    use_corr = "--ia-correction" in sys.argv
    lim = np.load(os.path.join(HERE, "data", "nla_ia_limber.npz"))
    assert json.loads(str(lim["amps"])) == {str(s): list(a) for s, a in amps.items()}, "rerun --nla-limber"
    ia_nl = nla_ia(amps)
    corr = {}
    for s in (2, 3):
        d = ia_nl[s] - lim[f"step{s}"]
        assert np.abs(d[:FM.NXI]).max() == 0.0 and np.abs(d[FM.NXI + NGT:]).max() == 0.0, "IA correction off gamma_t"
        corr[s] = d if use_corr else np.zeros_like(d)
        print(f"step {s}: NLA (A1 {amps[s][0]:.3f}, eta1 {amps[s][1]:.3f}) gamma_t IA, non-Limber part up to "
              f"{np.abs(d).max()/np.abs(lim[f'step{s}'][FM.NXI:FM.NXI + NGT]).max():.3f} of the largest IA row"
              + (" (added: --ia-correction)" if use_corr else " (not added)"), flush=True)
    truth = np.load(os.path.join(LIMBER, "data", "truth_ia.npz"))
    gal = np.load(os.path.join(HERE, "data", "galaxy_terms_nonlimber.npz"))
    assert np.allclose(truth["B1"], FM.B1_FLAM)
    vec = {}
    for probe in ("cs", "3x2"):
        S = FM.Setup("TATT", 0.3, "S1D", probe)
        th0 = S.theta(FM.FID, {}, list(IA_TRUE.values()), zero_ia=True)
        th1 = S.theta(FM.FID, {}, list(IA_TRUE.values()))
        p = dict(zip(S.names, th1))
        assert all(p[q] == 0.0 for q in FM.DZ) and not any(q.startswith("roman_M") for q in S.names)
        v0, s80 = S.vector(th0)
        v1, _ = S.vector(th1)
        vec[probe] = (v0, v1)
        print(f"{probe}: S8 {s80:.5f}", flush=True)
    v0c, v1c = vec["cs"]
    v03, v13 = vec["3x2"]
    old = {s: np.load(os.path.join(LIMBER, "data", f"fid_dv_step{s}.npz")) for s in (1, 2, 3)}
    out = {
        1: dict(cs=v1c, **{"3x2": v13}, ia_cs=v1c - v0c, ia_3x2=v13 - v03, base_cs=v0c, base_3x2=v03),
        2: dict(cs=v0c + truth["cs"], **{"3x2": v03 + gal["dgal_step2"] + truth["step2_3x2"] + corr[2]},
                base_cs=v0c, base_3x2=v03, dgal=gal["dgal_step2"], ia_3x2=truth["step2_3x2"], ia_corr=corr[2]),
        3: dict(cs=v0c + truth["cs"], **{"3x2": v03 + gal["dgal_step3"] + truth["step3_3x2"] + corr[3]},
                base_cs=v0c, base_3x2=v03, dgal=gal["dgal_step3"], ia_3x2=truth["step3_3x2"], ia_corr=corr[3]),
    }
    for step, v in out.items():
        assert np.all(np.isfinite(v["cs"])) and np.all(np.isfinite(v["3x2"]))
        # checks against the Limber ladder: cosmic shear and the xi_+- of 3x2pt are unchanged
        dcs = np.abs(v["cs"]/old[step]["cs"] - 1).max()
        dxi = np.abs(v["3x2"][:FM.NXI]/old[step]["3x2"][:FM.NXI] - 1).max()
        r = v["3x2"][FM.NXI:]/old[step]["3x2"][FM.NXI:] - 1
        print(f"step {step}: vs Limber data, cs {dcs:.1e}, 3x2 xi {dxi:.1e}, gamma_t up to {np.abs(r[:NGT]).max():.3f}, "
              f"w up to {np.abs(r[NGT:]).max():.3f}", flush=True)
        assert dcs < 1e-10 and dxi < 1e-10, "xi_+- changed"
        name = os.path.join(HERE, "data", f"fid_dv_step{step}.npz")
        np.savez(name, **v, B1=np.array(FM.B1_FLAM), camb=str(FM.CAMB_SETTINGS), nonlimber=True,
                 ia_corr_amps=json.dumps(amps), ia_corr_used=use_corr, about=__doc__)
        print("wrote", name)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""The data vectors of the CAMB rerun of the IA bias ladder (steps 1 to 3), noise free.

Every vector starts from the fitter's own model (fisher_minimize --camb: CAMB Takahashi Halofit,
AccuracyBoost 2, k_per_logint 15; cosmolike accuracyboost 2.5, integration_accuracy 4) at D3A,
Delta z = 0, m = 0, linear bias B1_FLAM (FLAMINGO's large-scale bias):
    step 1   cosmolike's TATT at A1 = 2, eta1 = 0.8, A2 = 1, eta2 = 0.8, b_TA = 1 (its own E and
             B modes; tatt_fid_test/make_fid_dv.py), no FLAMINGO term
    step 2   GG (+ gm, gg at B1_FLAM) with IA off, plus the galaxy term of step 2 (gm, gg on P_dd,
             make_galaxy.py) and the FLAMINGO IA truth (build_truth.py: GI from the direct P_dI,
             II E and B, gI = b1 P_GI)
    step 3   as step 2 with step 3's galaxy term (measured b_gm, b_gg) and gI = b_gI P_dI
Cosmic shear is the same in steps 2 and 3 (no galaxy term).

    bash ../gbias_ia_test/cocoa_python.sh $PWD/make_data.py [--test]
        -> data/fid_dv_step1.npz, data/fid_dv_step2.npz, data/fid_dv_step3.npz ("cs", "3x2")
--test reads truth_ia_test.npz and writes *_test.npz.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import fisher_minimize as FM                       # noqa: E402

TEST = "--test" in sys.argv
SUF = "_test" if TEST else ""
IA_TRUE = dict(roman_A1_1=2.0, roman_A1_2=0.8, roman_A2_1=1.0, roman_A2_2=0.8, roman_BTA_1=1.0)


def main():
    FM.CAMB = True
    FM.MM, FM.PRIOR = [], {p: FM.PRIOR[p] for p in FM.DZ}       # m held at 0 (--fix-m)
    FM.B1_TRUE = list(FM.B1_FLAM)                                 # the data's linear bias (--flamb1)
    ia = np.load(os.path.join(HERE, "data", f"truth_ia{SUF}.npz"))
    gal = np.load(os.path.join(HERE, "data", "galaxy_terms.npz"))
    assert np.allclose(ia["B1"], FM.B1_FLAM) and np.allclose(gal["B1"], FM.B1_FLAM)
    vec = {}
    for probe in ("cs", "3x2"):
        S = FM.Setup("TATT", 0.3, "S1D", probe)
        th0 = S.theta(FM.FID, {}, list(IA_TRUE.values()), zero_ia=True)
        th1 = S.theta(FM.FID, {}, list(IA_TRUE.values()))
        p = dict(zip(S.names, th1))
        assert all(p[q] == 0.0 for q in FM.DZ) and not any(q.startswith("roman_M") for q in S.names)
        if probe == "3x2":
            assert np.allclose([p[q] for q in FM.BB], FM.B1_FLAM)
        v0, s80 = S.vector(th0)
        v1, s81 = S.vector(th1)
        vec[probe] = (v0, v1)
        print(f"{probe}: S8 {s80:.5f}; TATT IA / total on xi_+ up to {np.abs((v1 - v0)/v1)[:540].max():.3f}", flush=True)
    v0c, v1c = vec["cs"]
    v03, v13 = vec["3x2"]
    rel = np.abs(v03[:FM.NXI]/v0c - 1)
    print(f"xi_+- of the 3x2 and cs likelihoods (lmax 1e5 vs 75000): max rel diff {rel.max():.2e}")
    out = {
        1: dict(cs=v1c, **{"3x2": v13}, ia_cs=v1c - v0c, ia_3x2=v13 - v03, base_cs=v0c, base_3x2=v03),
        2: dict(cs=v0c + ia["cs"], **{"3x2": v03 + gal["dgal_step2"] + ia["step2_3x2"]}, base_cs=v0c, base_3x2=v03,
                dgal=gal["dgal_step2"], ia_3x2=ia["step2_3x2"]),
        3: dict(cs=v0c + ia["cs"], **{"3x2": v03 + gal["dgal_step3"] + ia["step3_3x2"]}, base_cs=v0c, base_3x2=v03,
                dgal=gal["dgal_step3"], ia_3x2=ia["step3_3x2"]),
    }
    for step, v in out.items():
        assert np.all(np.isfinite(v["cs"])) and np.all(np.isfinite(v["3x2"]))
        name = os.path.join(HERE, "data", f"fid_dv_step{step}{SUF}.npz")
        if step == 1 and os.path.exists(name):
            # step 1 has no FLAMINGO term: an existing file (which running fits may be reading) is
            # compared, never rewritten
            old = np.load(name)
            d = max(np.abs(old[p]/v[p] - 1).max() for p in ("cs", "3x2"))
            print(f"kept {name}: max rel diff to a fresh build {d:.1e}")
            assert d < 1e-6, "step-1 data changed: move the old file away by hand"
            continue
        np.savez(name, **v, B1=np.array(FM.B1_FLAM), camb=str(FM.CAMB_SETTINGS), about=__doc__)
        print("wrote", name)


if __name__ == "__main__":
    main()

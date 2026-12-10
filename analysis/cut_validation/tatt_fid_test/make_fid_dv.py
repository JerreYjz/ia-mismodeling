#!/usr/bin/env python3
"""The fiducial data vector of the TATT test (step 1): cosmolike's own TATT
model at fixed, chosen parameters, noise free.

    cosmology  FLAMINGO D3A (fisher_minimize.FID), w = -1, wa = 0, mnu = 0.06 eV
    IA         TATT, A(z) = A ((1+z)/1.62)^eta (IA_redshift_evolution 3):
               A1 = 2, eta1 = 0.8, A2 = 1, eta2 = 0.8, b_TA = 1
    bias       linear, b1 per lens bin = FLAMINGO's B1_FLAM (fisher_minimize.py)
    nuisance   Delta z = 0 (sources and lenses), m = 0, b2 = 0, no magnification

Both vectors come from the same cobaya model as the fits (emulmps Halofit +
cosmolike, fisher_minimize.Setup with m held at 0): "cs" (xi_+-, 1080 points,
cosmic_shear likelihood) and "3x2" (xi_+-, gamma_t, w, 2115 points,
combo_3x2pt with Limber gamma_t and w). The IA-only parts (vector minus the
same vector at zero IA) are stored for the checks and the plot.

    bash ../gbias_ia_test/cocoa_python.sh make_fid_dv.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import fisher_minimize as FM  # noqa: E402

# the injected TATT parameters, in the order of FM.IA["TATT"]["free"]
IA_TRUE = dict(roman_A1_1=2.0, roman_A1_2=0.8, roman_A2_1=1.0, roman_A2_2=0.8, roman_BTA_1=1.0)
OUT = os.path.join(HERE, "data", "fid_dv_tatt.npz")


def main():
    FM.MM, FM.PRIOR = [], {p: FM.PRIOR[p] for p in FM.DZ}    # m held at 0 (as --fix-m)
    FM.B1_TRUE = list(FM.B1_FLAM)                             # data's linear bias (as --flamb1)
    assert list(FM.IA["TATT"]["free"]) == list(IA_TRUE)
    out = {}
    for probe in ("cs", "3x2"):
        S = FM.Setup("TATT", 0.3, "S1D", probe)
        th = S.theta(FM.FID, {}, list(IA_TRUE.values()))
        p = dict(zip(S.names, th))
        assert all(p[q] == 0.0 for q in FM.DZ) and not any(q.startswith("roman_M") for q in S.names)
        if probe == "3x2":
            assert np.allclose([p[q] for q in FM.BB], FM.B1_FLAM)
        v, s8 = S.vector(th)
        v0, _ = S.vector(S.theta(FM.FID, {}, list(IA_TRUE.values()), zero_ia=True))
        out[probe], out[f"ia_{probe}"], out[f"S8_{probe}"] = v, v - v0, s8
        print(f"{probe}: {v.size} points, S8 = {s8:.5f}, finite {np.isfinite(v).all()}, "
              f"max |IA/total| on xi_+ {np.abs((v - v0)/v)[:540].max():.3f}", flush=True)
    # the xi_+- of the two likelihoods should agree (same model, lmax 75000 vs 100000)
    d = np.abs(out["3x2"][:FM.NXI] - out["cs"])/np.abs(out["cs"])
    print(f"xi_+- of 3x2 vs cs: max rel diff {d.max():.2e}, median {np.median(d):.2e}")
    np.savez(OUT, **out, B1=np.array(FM.B1_FLAM), cosmo=np.array([FM.FID[q] for q in FM.COSMO]),
             cosmo_names=np.array(FM.COSMO), ia=np.array(list(IA_TRUE.values())),
             ia_names=np.array(list(IA_TRUE)), about=__doc__)
    print("wrote", OUT)


if __name__ == "__main__":
    main()

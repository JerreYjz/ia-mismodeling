#!/usr/bin/env python3
"""Cost of one posterior evaluation of each chain configuration (1 OpenMP
thread, as one MPI chain gets): a step that moves the cosmology (emulators
and cosmolike) and a step that moves only the IA parameters (cosmolike
only, the emulators cached). Also the resident memory of the process.

    OMP_NUM_THREADS=1 bash ../../gbias_ia_test/cocoa_python.sh time_like.py
"""
import os
import resource
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import fisher_minimize as FM  # noqa: E402

CONFIGS = [("cs", 0.2), ("2x2", 0.25), ("3x2", 0.2)]


def main():
    FM.MM, FM.PRIOR = [], {p: FM.PRIOR[p] for p in FM.DZ}
    FM.B1_TRUE = list(FM.B1_FLAM)
    FM.DATA = os.path.join(HERE, "..", "data", "fid_dv_tatt.npz")
    rng = np.random.default_rng(0)
    for probe, K0 in CONFIGS:
        for mdl, ia in (("NLA", [2.0, 0.8]), ("TATT", [2.0, 0.8, 1.0, 0.8, 1.0])):
            S = FM.Setup(mdl, K0, "TATTfid", probe, cmb=True, gt=0.2 if probe == "3x2" else K0, wc=0.2, w8=0.15)
            th0 = S.theta(FM.FID, {}, ia)
            S.vector(th0)
            ic = [S.names.index(p) for p in FM.COSMO]
            iia = list(range(len(S.names) - len(ia), len(S.names)))
            out = {}
            for kind, idx in (("cosmo", ic), ("IA", iia)):
                t = time.time()
                for _ in range(10):
                    th = th0.copy()
                    th[idx] += 0.2*S.h[idx]*rng.standard_normal(len(idx))
                    S.vector(th)
                out[kind] = (time.time() - t)/10
            mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**30
            print(f"{probe} {mdl}: {len(S.names)} params, {S.mask.sum()} pts; cosmology step {out['cosmo']:.3f} s, "
                  f"IA step {out['IA']:.3f} s; max RSS {mem:.2f} GB", flush=True)


if __name__ == "__main__":
    main()

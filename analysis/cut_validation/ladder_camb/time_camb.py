"""Timing and sanity test of fisher_minimize --camb: one cs and one 3x2 model vector at D3A
(TATT, IA on), CAMB versus the emulator pipeline, and S8."""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import fisher_minimize as FM

FM.MM, FM.PRIOR = [], {p: FM.PRIOR[p] for p in FM.DZ}
out = {}
for camb in (False, True):
    FM.CAMB = camb
    for probe in ("cs", "3x2"):
        t0 = time.time()
        S = FM.Setup("TATT", 0.3, "S1D", probe)
        t1 = time.time()
        th = S.theta(FM.FID, {}, [1.0, 0.5, 0.5, 0.5, 0.5])
        v, s8 = S.vector(th)
        t2 = time.time()
        th2 = th.copy(); th2[S.names.index("omegam")] += 0.002
        v2, _ = S.vector(th2)
        t3 = time.time()
        th3 = th.copy(); th3[S.names.index("roman_A1_1")] += 0.03
        S.vector(th3)
        t4 = time.time()
        out[(camb, probe)] = v
        print(f"camb={camb} {probe}: setup {t1-t0:.1f} s, first vector {t2-t1:.1f} s, new cosmology {t3-t2:.1f} s, "
              f"IA-only step {t4-t3:.1f} s, S8 {s8:.5f}", flush=True)
for probe in ("cs", "3x2"):
    a, b = out[(False, probe)], out[(True, probe)]
    S = FM.Setup("NLA", 0.6, "S1D", probe) if False else None
    r = np.abs(b/a - 1)
    print(f"{probe}: CAMB / emulator - 1: median {np.median(r):.2e}, max {r.max():.2e}")

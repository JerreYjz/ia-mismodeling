"""Cosmic-shear version of the S1D truth: v9/ia_base_S1D.npz from v9/ia_base_S1.npz.

build_truth.py corrected P_GI of the 3x2pt truth only. The cosmic-shear truth S1 (1080 xi_+- points) is
exactly the xi_+- block of the 3x2pt one (same xi_ia and the same GI and II responses), so the same GI ratio
of data/correction.npz is applied in the same way:
    xi_ia,new = xi_ia + sum_{s,j} R_GI[s,j] (ratio[s,j] - 1),     R_GI,new = R_GI ratio
II is unchanged. Check: the result equals the first 1080 entries of v9/ia_base_3x2_S1D.npz.

    python build_truth_cs.py
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
V9 = os.path.join(HERE, "..", "roman_dchi2", "v9")
NXI = 1080

b = dict(np.load(os.path.join(V9, "ia_base_S1.npz"), allow_pickle=True))
c = np.load(os.path.join(HERE, "data", "correction.npz"))
assert np.allclose(c["zs"], b["zs"]) and np.allclose(c["fine"], b["fine"])

ratio = c["ratio"]
out = dict(b)
out["xi_ia"] = b["xi_ia"] + np.einsum("sj,sjn->n", ratio - 1, b["R_GI"])
out["R_GI"] = b["R_GI"]*ratio[:, :, None]
out["truth"] = np.array("S1D")
out["about"] = np.array(__doc__)

# the GI and II responses still add up to the IA vector
tot = out["R_GI"].sum((0, 1)) + out["R_II"].sum((0, 1))
print("responses vs xi_ia: max |diff| / max |xi_ia| = %.1e" % (np.abs(tot - out["xi_ia"]).max()/np.abs(out["xi_ia"]).max()))
# same as the xi_+- block of the 3x2pt S1D truth
t = np.load(os.path.join(V9, "ia_base_3x2_S1D.npz"))
d = np.abs(out["xi_ia"] - t["xi_ia"][:NXI]).max()/np.abs(t["xi_ia"][:NXI]).max()
print("vs the xi block of ia_base_3x2_S1D: max |diff| / max = %.1e" % d)
assert d < 1e-12
np.savez(os.path.join(V9, "ia_base_S1D.npz"), **out)
print("wrote v9/ia_base_S1D.npz")

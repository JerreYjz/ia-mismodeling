"""Where in k the cosmic-shear IA signal inside each xi_+- cut comes from (truth S1D, no cobaya needed).

The truth is P_X = (1 - w) P_NLA + w P_sim with w a logistic in ln k centered on k_t(z) (KT of
fit_stitched_kmax.py, width 0.30), so it differs from NLA only where w > 0. The IA vector is linear in the
spectra, xi_ia = sum_{s,j} R_GI[s,j] + R_II[s,j] over the redshift nodes s and fine k bins j of
v9/ia_base_S1D.npz. Inside each cut this splits the IA signal into k < k_t(z) and k > k_t(z) and gives the
signal-to-noise squared chi2 = x^T C^-1 x of the whole IA term, of its part above k_t, of its part above
k = 1 h/Mpc, and of w times the IA signal (the share that leans on the simulation). Output: data/stitch_share.json.

    python stitch_share.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RD = os.path.join(HERE, "..", "..", "roman_dchi2")
sys.path.insert(0, os.path.join(HERE, "..", "..", "tatt_fit"))
from fit_stitched_kmax import KT  # noqa: E402
from fit_tatt_flamingo import SNAPSHOTS  # noqa: E402

K0 = [0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6]

b = np.load(os.path.join(RD, "v9", "ia_base_S1D.npz"))
R = b["R_GI"] + b["R_II"]                                  # (z node, fine k, point)
zs, k = b["zs"], b["fine"]
kt_of_z = {SNAPSHOTS[sn][0]: kt for sn, kt in KT.items()}
kt = np.array([kt_of_z[round(float(z), 2)] for z in zs])
above_kt = k[None, :] > kt[:, None]                        # (z node, fine k)
xi_hi = np.einsum("sj,sjn->n", above_kt.astype(float), R)
xi_k1 = R[:, k > 1.0, :].sum((0, 1))
# the IA signal weighted by the stitch weight w: the part of the truth that leans on the simulation
w = 1.0/(1.0 + np.exp(-(np.log(k)[None, :] - np.log(kt)[:, None])/0.30))
xi_w = np.einsum("sj,sjn->n", w, R)
assert np.allclose(R.sum((0, 1)), b["xi_ia"], rtol=0, atol=1e-6*np.abs(b["xi_ia"]).max())

m = np.load(os.path.join(RD, "cocoa", "run", "cosmolike_xi_ia.npz"))
cov = np.load(os.path.join(RD, "cocoa", "analysis", "cov_example1_xi.npy"))
rows = []
for K in K0:
    mask = m["masks_n1"][int(np.argmin(np.abs(m["K_n1"] - K)))].astype(bool)
    Ci = np.linalg.inv(cov[np.ix_(mask, mask)])

    def chi2(x):
        return float(x[mask] @ Ci @ x[mask])
    rows.append(dict(K0=K, npts=int(mask.sum()), chi2_ia=chi2(b["xi_ia"]), chi2_above_kt=chi2(xi_hi),
                     chi2_above_k1=chi2(xi_k1), chi2_w=chi2(xi_w)))
    print("K0 %.2f  %3d pts  chi2(IA) %8.1f  chi2(IA from k > k_t) %7.2f  chi2(IA from k > 1) %6.3f  chi2(w x IA) %7.2f" %
          (K, rows[-1]["npts"], rows[-1]["chi2_ia"], rows[-1]["chi2_above_kt"], rows[-1]["chi2_above_k1"], rows[-1]["chi2_w"]))
os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
json.dump(dict(about=__doc__, kt=dict(zip(map(float, zs), map(float, kt))), rows=rows),
          open(os.path.join(HERE, "data", "stitch_share.json"), "w"), indent=1)

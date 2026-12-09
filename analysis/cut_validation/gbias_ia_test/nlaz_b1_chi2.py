"""Why the NLAz 3x2pt fit leaves the true b1 (design_flamb1.yaml: FLAMINGO's b1
in the data, S1D, K0 0.2, gamma_t 0.2, +CMB). From the stored reference point
(true cosmology and b1, the IA fitted), the linear step of Eq. (shift) is taken
with four sets of free parameters: the IA alone, IA and cosmology (b1 fixed),
IA and b1 (cosmology fixed), and all. For each: chi2 predicted by the step,
chi2 evaluated exactly at the stepped point, the Omega_m shift and b_i/b_i - 1.
Writes nlaz_b1_chi2.json. Run through run_py.sh (cosmolike)."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fisher_minimize as FM

FM.B1_TRUE = list(FM.B1_FLAM)          # as --flamb1
key = "3x2+cmb|NLAz|0.2|S1D|gt0.2|w8:0.15|fb1|fisher"
row = json.load(open(os.path.join(HERE, "results_flamb1.json")))["runs"][key]
S = FM.Setup("NLAz", 0.2, "S1D", "3x2", True, 0.2, 0.2, None, False, 0.15,
             yaml=os.path.join(HERE, "models", row["yaml"]))
ref = np.array([row["ref"][q] for q in S.names])
r = S.resid(ref)
assert abs(r @ r - row["chi2_ref"]) < 1e-3*max(1, row["chi2_ref"])
J, _ = S.jac(ref)
n = len(S.names)
ib = [S.names.index(q) for q in FM.BB]
iia = list(range(n - len(FM.IA["NLAz"]["free"]), n))
icos = [S.names.index(q) for q in FM.COSMO]
wflat = np.where(np.isfinite(S.lo), (S.hi - S.lo)**2/12, np.inf)
for q in ("ns", "H0", "omegab"):         # these carry the CMB priors
    wflat[S.names.index(q)] = np.inf
P = np.where(np.isfinite(wflat), 1/wflat, 0.0)
iom = S.names.index("omegam")
nuis = [i for i in range(n) if i not in ib + iia + icos]      # photo-z, shear calibration
sets = {"IA": iia, "IA+nuisance+cosmology": iia + nuis + icos, "IA+b1": iia + ib, "all": list(range(n))}
out = dict(about=__doc__, key=key, chi2_ref=float(r @ r), steps={})
for lab, keep in sets.items():
    keep = np.array(sorted(keep))
    Jk = J[:, keep]
    F = Jk.T @ Jk + np.diag(P[keep])
    d = -np.linalg.solve(F, Jk.T @ r)
    th = ref.copy()
    th[keep] += d
    out["steps"][lab] = dict(chi2_pred=float(r @ r - (Jk.T @ r) @ np.linalg.solve(F, Jk.T @ r)),
                             chi2_exact=float(np.sum(S.resid(th)**2)), dOm=float(th[iom] - ref[iom]),
                             db1_rel=((th[ib] - ref[ib])/ref[ib]).tolist())
    print(lab, {k: (np.round(v, 4) if not isinstance(v, list) else np.round(v, 4).tolist()) for k, v in out["steps"][lab].items()}, flush=True)
json.dump(out, open(os.path.join(HERE, "nlaz_b1_chi2.json"), "w"), indent=1)
print("DONE")

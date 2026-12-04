"""Cosmic-shear xi_+- masks at K0 = 0.05 and 0.1 h/Mpc, the recipe of roman_dchi2/cocoa/cosmolike_xi_ia.py.

The stored masks (masks_n1 of roman_dchi2/cocoa/run/cosmolike_xi_ia.npz) start at K0 = 0.15. This reruns only
their IR/UV step for the n = 1 family: with P_lin and P_NL truncated above k_UV(z) = K0/D(z) (ln P - 70), a
point is kept when the UV part of the baseline vector (GG + NLA with A1 0.6, eta -1.5) is below 5% of
|UV| + |IR|; within each source pair and xi_+ or xi_-, every angle below the largest failing one is dropped.
Check: the stored masks at K0 = 0.15 and 0.2 are rebuilt and compared point by point.
Output: data/masks_lowk.npz (K, masks, 1080 points each).

    bash ../gbias_ia_test/cocoa_python.sh make_masks_lowk.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
COCOA_DIR = os.path.join(HERE, "..", "..", "roman_dchi2", "cocoa")
sys.path.insert(0, COCOA_DIR)
from cosmolike_driver import Cosmolike  # noqa: E402
from cosmolike_xi_ia import LN_FLOOR, mask_rows  # noqa: E402

ROMAN = os.path.expanduser("~/cocoa/Cocoa/projects/roman_real")
K_NEW = [0.05, 0.1]
K_CHECK = [0.15, 0.2]

cl = Cosmolike(os.path.join(ROMAN, "interface"), os.path.join(ROMAN, "data"))
# the IR/UV step of cosmolike_xi_ia.py, unchanged
cl.ci.init_IA(ia_model=0, ia_redshift_evolution=3, ia_code=0)
hh = cl.h
k = 10.0**cl.lk/hh
z2 = cl.z2
lnPL = np.log(cl.PKL.P(z2, 10.0**cl.lk)) + np.log(hh**3)
lnPNL = np.log(cl.PKNL.P(z2, 10.0**cl.lk)) + np.log(hh**3)
lnPLcb = np.log(cl.PKLcb.P(z2, 10.0**cl.lk)) + np.log(hh**3)
zg = cl.z1[cl.z1 <= z2[-1]]
G = np.sqrt(cl.PKL.P(zg, 0.05)/cl.PKL.P(0, 0.05))*(1 + zg)
G = np.asarray(G/(np.sqrt(cl.PKL.P(z2[-1], 0.05)/cl.PKL.P(0, 0.05))*(1 + z2[-1]))).ravel()
Dz = np.sqrt(cl.PKL.P(z2, 1e-3)/cl.PKL.P(0, 1e-3)).ravel()


def dv_with(lnL, lnN):
    cl.ci.set_cosmology(omegam=cl.cosmo["omegam"], omegab=cl.cosmo["omegab"], omegan2=cl.omegan2,
                        H0=cl.cosmo["H0"], log10k_2D=cl.lk - np.log10(hh), z_2D=z2,
                        lnP_linear=lnL.flatten(order="F"), lnP_linear_cb=lnPLcb.flatten(order="F"),
                        lnP_nonlinear=lnN.flatten(order="F"), G=G, z_G=zg, z_1D=cl.z1,
                        chi=cl.res.comoving_radial_distance(cl.z1)*hh)
    cl._nuisance([0.6, -1.5], [0.0], [0.0])
    return cl.xi_vector()


full = dv_with(lnPL, lnPNL)


def mask(K):
    kc = K/Dz                                  # n = 1 family
    keep = k[None, :] <= kc[:, None]
    ir = dv_with(np.where(keep, lnPL, lnPL + LN_FLOOR), np.where(keep, lnPNL, lnPNL + LN_FLOOR))
    uv = full - ir
    den = np.abs(uv) + np.abs(ir)
    frac = np.where(den > 0, np.abs(uv)/np.where(den > 0, den, 1), 0)
    return mask_rows(frac)


old = np.load(os.path.join(COCOA_DIR, "run", "cosmolike_xi_ia.npz"))
base_diff = np.abs(full - old["xi_mask_baseline"]).max()/np.abs(old["xi_mask_baseline"]).max()
print(f"baseline vector vs stored: max |diff| / max = {base_diff:.1e}")
for K in K_CHECK:
    m_old = old["masks_n1"][int(np.argmin(np.abs(old["K_n1"] - K)))].astype(bool)
    m_new = mask(K)
    print(f"K0 {K}: stored {m_old.sum()} pts, rebuilt {m_new.sum()} pts, points that differ {int((m_old != m_new).sum())}")
masks = np.array([mask(K) for K in K_NEW])
m15 = old["masks_n1"][int(np.argmin(np.abs(old["K_n1"] - 0.15)))].astype(bool)
for K, m in zip(K_NEW, masks):
    print(f"K0 {K}: {m.sum()} pts, inside the K0 0.15 mask: {bool(np.all(m <= m15))}")
for K, m in zip(K_NEW, masks):     # which points survive: (xi_+ or xi_-, source pair, angle index)
    print(f"K0 {K} kept:", [(('+', '-')[n // 540], (n % 540) // 15, n % 15) for n in np.where(m)[0]])
print("nested 0.05 in 0.1:", bool(np.all(masks[0] <= masks[1])), " 0.1 in 0.15:", bool(np.all(masks[1] <= m15)))
np.savez(os.path.join(HERE, "data", "masks_lowk.npz"), K=np.array(K_NEW), masks=masks, about=np.array(__doc__))
print("wrote data/masks_lowk.npz")

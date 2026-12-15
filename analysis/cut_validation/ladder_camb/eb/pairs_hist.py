"""Projected-separation histograms of the catalog pair terms, so their E and B power
is known at any transverse k (the pilot's pairs*.npz hold it only on the 27-point grid).

Same selection, weights and conventions as ../pairs.py: every same-host pair and every
different-host pair with 3D r < 2 Mpc/h (periodic minimum image), projected separation R
on the x-y plane (z line of sight) rounded to 0.001 Mpc/h, and

    P_E,B(k) = sum_R [ a0(R) J0(kR) +- a4(R) J4(kR) ],
    a0 = pref Re(e_i e_j*),  a4 = pref Re(e_i e_j exp(-4i phi)),  pref = V / [N^2 (2 resp)^2].

Classes: host (0 same, 1 different) x 3D shell (edges below) x central count (0, 1, 2).
Writes data/hist<sn>.npz: a0, a4 with shape (2, 7, 3, nR) on R = 0.001 i, plus the pair counts.
Where the pilot's pairs<sn>.npz exists (sn 14, 18, 38, 48), checks that the histograms give back
its table on its k grid; elsewhere the check is the recombination in build_ii.py.
Copied from ~/cocoa/ia_review/highz/eb_truth/pairs_hist.py (the z = 2, 3 validation) for all
13 snapshots of the production truth (ladder_camb).

    python pairs_hist.py 78 76 ...
"""
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import j0, jv

HERE = Path(__file__).resolve().parent
PILOT = Path.home()/"cocoa/ia_review/highz"
CAT = Path.home()/"ia_power_flamingo/run_L1_m8_particles/results"
EDGES = np.array([0, .01, .03, .1, .3, 1, 2, np.inf])
DR = 0.001                                         # projected-separation resolution [Mpc/h]
RCAP = 15.0                                        # histogram length [Mpc/h]


def measure(sn):
    pf = PILOT/f"pairs{sn}.npz"
    ref = np.load(pf) if pf.exists() else None
    with h5py.File(CAT/f"Galaxies/galaxies_{sn}.hdf5") as g, h5py.File(CAT/f"SOAP_halos/halos_{sn}.hdf5") as h:
        L = float(g.attrs["BoxSize"])
        pos = g["Position"][:].astype(float) % L
        cen = g["IsCentral"][:].astype(bool)
        e = g["e1z"][:].astype(float) + 1j*g["e2z"][:]
        host = h["galaxies/host_row"][:].astype("int64")
        z = float(h.attrs["z"])
    good = np.isfinite(e)
    pos, cen, e, host = [a[good] for a in (pos, cen, e, host)]
    N = len(e)
    rms = np.sqrt(np.mean(abs(e)**2)/2)
    if ref is not None:
        assert N == ref["N"] and np.isclose(rms, ref["rms"])
    pref = L**3/N**2/(2*(1 - round(rms, 3)**2))**2      # the pilot's normalization, unchanged
    nR = int(round(RCAP/DR)) + 2                       # same-host pairs never reach RCAP (asserted)
    a0 = np.zeros((2, 7, 3, nR))
    a4 = np.zeros((2, 7, 3, nR))
    counts = np.zeros((2, 7, 3), int)
    rmax = 0.0

    def add(i, j, t):
        nonlocal rmax
        d = pos[i] - pos[j]
        d -= L*np.rint(d/L)
        r = np.linalg.norm(d, axis=1)
        R = np.hypot(d[:, 0], d[:, 1])
        dot = (e[i]*e[j].conj()).real*pref
        spin = (e[i]*e[j]*np.exp(-4j*np.arctan2(d[:, 1], d[:, 0]))).real*pref
        shell = np.searchsorted(EDGES, r, side="right") - 1
        nc = cen[i].astype(int) + cen[j].astype(int)
        u = np.rint(R/DR).astype(int)
        rmax = max(rmax, R.max())
        assert rmax < RCAP
        flat = (shell*3 + nc)*nR + u
        a0[t] += np.bincount(flat, weights=dot, minlength=7*3*nR).reshape(7, 3, nR)
        a4[t] += np.bincount(flat, weights=spin, minlength=7*3*nR).reshape(7, 3, nR)
        counts[t] += np.bincount(shell*3 + nc, minlength=21).reshape(7, 3)

    order = host.argsort()
    hs = host[order]
    count = np.bincount(host)
    for n in range(1, count.max()):
        ids = np.flatnonzero(hs[:-n] == hs[n:])
        if len(ids):
            add(order[ids], order[ids + n], 0)
    other = cKDTree(pos, boxsize=L).query_pairs(2., output_type="ndarray")
    i, j = other.T
    keep = host[i] != host[j]
    i, j = i[keep], j[keep]
    for a in range(0, len(i), 500000):
        add(i[a:a + 500000], j[a:a + 500000], 1)
    used = int(np.ceil(rmax/DR)) + 2
    a0, a4 = a0[..., :used], a4[..., :used]
    dev = float("nan")
    if ref is not None:      # against the pilot's table on its k grid (same rounding, so to round-off)
        assert np.array_equal(counts, ref["counts"])
        dev = float(np.max(np.abs(power(a0, a4, ref["k"]) - ref["table"])))
        assert dev < 1e-9
    print(f"sn {sn} (z {z:g}): N {N}, rms {rms:.4f}, same-host pairs {counts[0].sum():,}, "
          f"different-host r<2 pairs {counts[1].sum():,}, max projected R {rmax:.3f} Mpc/h, "
          f"|table - pilot| max {dev:.1e}", flush=True)
    np.savez(HERE/"data"/f"hist{sn}.npz", a0=a0, a4=a4, dR=DR, edges=EDGES, counts=counts, z=z, N=N, rms=rms)


def power(a0, a4, k):
    """E and B power of histograms a0, a4 (..., nR) at transverse k: shape (..., nk, 2)."""
    R = np.arange(a0.shape[-1])*DR
    kr = np.outer(k, R)
    J0, J4 = j0(kr), jv(4, kr)
    p = a0 @ J0.T
    v = a4 @ J4.T
    return np.stack([p + v, p - v], axis=-1)


if __name__ == "__main__":
    for sn in sys.argv[1:]:
        measure(int(sn))

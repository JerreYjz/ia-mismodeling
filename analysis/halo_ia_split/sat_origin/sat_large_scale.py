#!/usr/bin/env python3
"""Where does the large-scale alignment of FLAMINGO L1_m8 satellites come from?

For each galaxy, its own projected shape e (catalogue e1z, e2z) and the projected
DM shape of its HOST halo, e_h (SOAP SO/200_mean DarkMatterInertiaTensorNoniterative,
the same (Ixx - Iyy)/(Ixx + Iyy), 2 Ixy/(Ixx + Iyy) definition), placed at the
galaxy's position. Per sample (centrals; satellites, also split by host M200m and
by halocentric distance r/R200m):
    kappa = <e . e_h> / <e_h . e_h>              (per-object regression)
    A1(e)         the large-scale amplitude of the galaxy shapes
    A1(kappa e_h) the part inherited from the host halo's orientation
    A1(e - kappa e_h)  the rest (direct tidal alignment not carried by the host shape)
A1 with the Part 1 ratio estimator (a1_mass/measure_a1_mass.py): tracer = all
galaxies, 0.03 <= k <= 0.2 h/Mpc, gamma = e/(2R) with the sample's own R for all
three fields (so the decomposition is linear), NLA convention c1rhocrit Om / D.

    ~/cocoa/Cocoa/.local/bin/python sat_large_scale.py   (about 2 minutes)
Writes sat_large_scale.json next to this file.
"""
import json
import os
import time

import h5py
import numpy as np
from scipy.integrate import quad

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.expanduser("~/ia_power_flamingo/run_L1_m8_particles/results")
PMM = os.path.expanduser("~/cocoa/ia_mismodeling/flamingo/data/flamingo_pmm")
SNAPS = [74, 58, 38]
PS_INDEX = {74: 118, 58: 102, 38: 82}
NG = 256
KMIN, KMAX = 0.03, 0.2
H, OM, C1RHOCRIT = 0.681, 0.306, 0.01389
MBINS = [(11.25, 12.5), (12.5, 13.5), (13.5, 16.0)]      # log10 host M200m [Msun]
RBINS = [(0.0, 0.3), (0.3, 0.6), (0.6, 1.0), (1.0, 10.0)]  # r / R200m


def growth(z):
    def d(a):
        e = np.sqrt(OM/a**3 + 1 - OM)
        return 2.5*OM*e*quad(lambda x: 1.0/(x*np.sqrt(OM/x**3 + 1 - OM))**3, 1e-8, a)[0]
    return d(1/(1 + z))/d(1.0)


def proj_e(t):
    s = t[:, 0] + t[:, 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        return (t[:, 0] - t[:, 1])/s, 2*t[:, 3]/s


def main():
    t00 = time.time()
    out = dict(about=__doc__.split("\n\n")[0], kmin=KMIN, kmax=KMAX, snapshots=[])
    for sn in SNAPS:
        with h5py.File(os.path.join(RUN, "Galaxies", f"galaxies_{sn}.hdf5"), "r") as f:
            box, z = float(f.attrs["BoxSize"]), float(f.attrs["Redshift"])
            pos = f["Position"][:]
            cen = f["IsCentral"][:].astype(bool)
            e1, e2 = f["e1z"][:], f["e2z"][:]
            T = f["Tensor"][:2000]
            c1, c2 = proj_e(T)
            assert np.allclose(c1, e1[:2000], atol=1e-6) and np.allclose(c2, e2[:2000], atol=1e-6), "e1z definition"
        with h5py.File(os.path.join(RUN, "SOAP_halos", f"halos_{sn}.hdf5"), "r") as hf:
            hr = hf["galaxies/host_row"][:]
            m200 = hf["halos/M200m"][:][hr]/H
            r200 = hf["halos/R200m"][:][hr]
            hcen = hf["halos/centre"][:][hr]
            h1, h2 = proj_e(hf["halos/so_tensor"][:].astype(np.float64))
        h1, h2 = h1[hr], h2[hr]
        okh = np.isfinite(h1) & np.isfinite(h2)
        dpos = (pos - hcen + box/2) % box - box/2
        rr = np.sqrt(np.sum(dpos**2, axis=1))/r200
        lmh = np.log10(m200)
        D = growth(z)
        F = C1RHOCRIT*OM/D
        V = box**3
        dx = box/NG
        i3 = np.floor(pos/box*NG).astype(np.int64) % NG
        idx = (i3[:, 0]*NG + i3[:, 1])*NG + i3[:, 2]
        kf = 2*np.pi/box
        kx = np.fft.fftfreq(NG, 1/NG)*kf
        kz = np.fft.rfftfreq(NG, 1/NG)*kf
        KX, KY, KZ = np.meshgrid(kx, kx, kz, indexing="ij")
        K = np.sqrt(KX**2 + KY**2 + KZ**2)
        sel = (K >= KMIN) & (K <= KMAX) & ((KX**2 + KY**2) > 0)
        wt = np.full(K.shape, 2.0)
        wt[..., 0] = 1.0
        wt[..., -1] = 1.0
        wt = wt[sel]
        k = K[sel]
        mu2 = (KZ[sel]/k)**2
        phi = np.arctan2(KY[sel], KX[sel])
        cc, ss = np.cos(2*phi), np.sin(2*phi)
        W2 = (np.sinc(KX[sel]*dx/2/np.pi)*np.sinc(KY[sel]*dx/2/np.pi)*np.sinc(KZ[sel]*dx/2/np.pi))**2
        norm = V/NG**6
        dp = np.loadtxt(os.path.join(PMM, f"power_matter_{PS_INDEX[sn]:04d}.txt"))
        Pmm = np.exp(np.interp(np.log(k), np.log(dp[:, 1]/H), np.log(dp[:, 2]*H**3)))

        def fft(w, m, nbar, dens=False):
            g = np.bincount(idx[m], weights=w, minlength=NG**3).reshape(NG, NG, NG)/nbar
            return np.fft.rfftn(g - 1.0 if dens else g)[sel]

        n_all = len(pos)
        Dt = fft(None, np.ones(n_all, bool), n_all/NG**3, dens=True)
        Ptt = (np.abs(Dt)**2*norm - V/n_all)/W2
        Ptt_tot = np.abs(Dt)**2*norm/W2
        bt = float(np.sqrt(np.sum(wt*Ptt)/np.sum(wt*Pmm)))
        S_tt = np.sum(wt*(1 - mu2)*Ptt)/wt.sum()

        def a1(w1, w2, m, R):
            nb = m.sum()
            E = cc*fft(w1/(2*R), m, nb/NG**3) + ss*fft(w2/(2*R), m, nb/NG**3)
            PtE = np.real(Dt*np.conj(E))*norm/W2
            PEE = np.abs(E)**2*norm/W2
            sig = np.sqrt(np.sum(wt*Ptt_tot)/wt.sum()*np.sum(wt*PEE)/wt.sum()/(wt.sum()/2))
            return float(-bt*np.sum(wt*PtE)/wt.sum()/(F*S_tt)), float(bt*sig/(F*S_tt))

        samples = [("centrals", cen), ("satellites", ~cen)]
        samples += [(f"sat logM {lo}-{hi}", ~cen & (lmh >= lo) & (lmh < hi)) for lo, hi in MBINS]
        samples += [(f"sat r/R200m {lo}-{hi}", ~cen & (rr >= lo) & (rr < hi)) for lo, hi in RBINS]
        rows = []
        print(f"z = {z:.1f}: b_tracer {bt:.3f}")
        print("   sample                 n        kappa  e_rms_h   A1(gal)       A1(kappa e_h)   A1(gal - kappa e_h)  inherited")
        for name, m in samples:
            m = m & okh
            nb = int(m.sum())
            if nb < 2000:
                continue
            g1, g2, q1, q2 = e1[m], e2[m], h1[m], h2[m]
            kap = float(np.sum(g1*q1 + g2*q2)/np.sum(q1**2 + q2**2))
            R = 1 - 0.5*np.mean(g1**2 + g2**2)
            mm = np.zeros(n_all, bool)
            mm[np.flatnonzero(m)] = True
            ag = a1(g1, g2, mm, R)
            ah = a1(kap*q1, kap*q2, mm, R)
            ar = a1(g1 - kap*q1, g2 - kap*q2, mm, R)
            rows.append(dict(name=name, n=nb, kappa=kap, erms_h=float(np.sqrt(0.5*np.mean(q1**2 + q2**2))),
                             logMh_med=float(np.median(lmh[m])), r_med=float(np.median(rr[m])),
                             A1=ag, A1_host=ah, A1_resid=ar))
            print(f"   {name:20s} {nb:8d}  {kap:6.3f}  {rows[-1]['erms_h']:.3f}   {ag[0]:5.2f}+-{ag[1]:.2f}   "
                  f"{ah[0]:5.2f}+-{ah[1]:.2f}      {ar[0]:5.2f}+-{ar[1]:.2f}         {ah[0]/ag[0]:.2f}", flush=True)
        out["snapshots"].append(dict(sn=sn, z=z, b_tracer=bt, rows=rows))
    with open(os.path.join(HERE, "sat_large_scale.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"total {time.time() - t00:.0f} s")


if __name__ == "__main__":
    main()

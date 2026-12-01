#!/usr/bin/env python3
"""Herle-like sample at z = 0 in FLAMINGO L1_m8: A_1 of massive centrals
(M* > 4.05e11 Msun, SOAP BoundSubhalo/StellarInertiaTensorNoniterative, i.e.
the simple inertia tensor of bound stars within 1 R_half, non-iterative) in
bins of host M200m, for a direct comparison with Herle et al. 2026 (L2p8_m9,
M* > 2.2e11 Msun, SIT within R_half, alpha_M = 6.54, beta_M = 0.77).

Inputs (local): the restest catalogue ~/ia_power_flamingo/restest_soap_m9_vs_m8/
L1_m8/Galaxies/galaxies_78.hdf5 (shapes), SOAP SO/200_mean TotalMass and
IsCentral of every SOAP row (SOAP_halos/cache_78), the tracer = all galaxies of
run_L1_m8_particles galaxies_78.hdf5, SWIFT P_mm at z = 0.
Estimator identical to measure_a1_mass.py (see there).

    ~/cocoa/Cocoa/.local/bin/python measure_a1_herle_z0.py   (about 1 minute)
Writes a1_herle_z0.json.
"""
import json
import os

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.expanduser("~/ia_power_flamingo/run_L1_m8_particles/results")
HIGH = os.path.expanduser("~/ia_power_flamingo/restest_soap_m9_vs_m8/L1_m8/Galaxies/galaxies_78.hdf5")
PMM = os.path.expanduser("~/cocoa/ia_mismodeling/flamingo/data/flamingo_pmm/power_matter_0122.txt")
NG = 256
KMIN = 0.03
KMAXES = [0.1, 0.2, 0.3]
H = 0.681
OM = 0.306
C1RHOCRIT = 0.01389
EDGES = [12.75, 13.25, 13.5, 13.75, 14.0, 14.25, 14.5, 15.5]


def main():
    with h5py.File(os.path.join(RUN, "Galaxies", "galaxies_78.hdf5"), "r") as f:
        box = float(f.attrs["BoxSize"])
        tpos = f["Position"][:]
    with h5py.File(HIGH, "r") as f:
        assert float(f.attrs["Redshift"]) == 0.0
        pos = f["Position"][:]
        cen = f["IsCentral"][:].astype(bool)
        sidx = f["SOAPIndex"][:]
        e1a, e2a = f["e1z"][:], f["e2z"][:]
        mstar = f["Mass"][:]*1e10/H
    cache = os.path.join(RUN, "SOAP_halos", "cache_78")
    m200 = np.load(os.path.join(cache, "SO__200_mean__TotalMass.npy"))*1e10        # Msun
    iscen = np.load(os.path.join(cache, "InputHalos__IsCentral.npy")).astype(bool)
    hosti = np.load(os.path.join(cache, "SOAP__HostHaloIndex.npy"))
    assert np.all(iscen[sidx[cen]])
    host = np.where(cen, sidx, hosti[sidx])            # a satellite takes its host's M200m
    assert np.all(iscen[host])
    lmh = np.log10(m200[host])
    V = box**3
    dx = box/NG
    F = C1RHOCRIT*OM            # D(0) = 1
    kf = 2*np.pi/box
    kx = np.fft.fftfreq(NG, 1/NG)*kf
    kz = np.fft.rfftfreq(NG, 1/NG)*kf
    KX, KY, KZ = np.meshgrid(kx, kx, kz, indexing="ij")
    K = np.sqrt(KX**2 + KY**2 + KZ**2)
    sel = (K >= KMIN) & (K <= max(KMAXES)) & ((KX**2 + KY**2) > 0)
    wt = np.full(K.shape, 2.0)
    wt[..., 0] = 1.0
    wt[..., -1] = 1.0
    wt = wt[sel]
    k = K[sel]
    mu2 = (KZ[sel]/k)**2
    phi = np.arctan2(KY[sel], KX[sel])
    c2, s2 = np.cos(2*phi), np.sin(2*phi)
    W2 = (np.sinc(KX[sel]*dx/2/np.pi)*np.sinc(KY[sel]*dx/2/np.pi)*np.sinc(KZ[sel]*dx/2/np.pi))**2
    norm = V/NG**6
    d = np.loadtxt(PMM)
    Pmm = np.exp(np.interp(np.log(k), np.log(d[:, 1]/H), np.log(d[:, 2]*H**3)))

    def grid(p):
        i3 = np.floor(p/box*NG).astype(np.int64) % NG
        return (i3[:, 0]*NG + i3[:, 1])*NG + i3[:, 2]

    def fft(ii, w=None, nbar=1.0, dens=False):
        g = np.bincount(ii, weights=w, minlength=NG**3).reshape(NG, NG, NG)/nbar
        return np.fft.rfftn(g - 1.0 if dens else g)[sel]

    tidx = grid(tpos)
    nt = len(tpos)
    Dt = fft(tidx, nbar=nt/NG**3, dens=True)
    shot = V/nt
    Ptt_tot = np.abs(Dt)**2*norm/W2
    Ptt = Ptt_tot - shot/W2
    kmask = {km: (k <= km) for km in KMAXES}
    bt = {km: float(np.sqrt(np.sum(wt[m]*Ptt[m])/np.sum(wt[m]*Pmm[m]))) for km, m in kmask.items()}
    gidx = grid(pos)
    rows = []
    samples = [("all_massive", np.ones(len(pos), bool)), ("centrals_massive", cen)]
    samples += [(f"{lo:.2f}-{hi:.2f}", cen & (lmh >= lo) & (lmh < hi)) for lo, hi in zip(EDGES[:-1], EDGES[1:])]
    for name, m in samples:
        nb = int(m.sum())
        e1, e2 = e1a[m], e2a[m]
        erms = float(np.sqrt(0.5*np.mean(e1**2 + e2**2)))
        R = 1 - erms**2
        nbar = nb/NG**3
        E = c2*fft(gidx[m], e1/(2*R), nbar) + s2*fft(gidx[m], e2/(2*R), nbar)
        G = fft(gidx[m], None, nbar, dens=True)
        PtE = np.real(Dt*np.conj(E))*norm/W2
        PEE_tot = np.abs(E)**2*norm/W2
        # cross shot noise between tracer and bin: objects in both (none: different catalogues
        # may share galaxies of 10^11 < M* < 10^11; the tracer is capped at M* = 1e11 Msun)
        Pts = np.real(Dt*np.conj(G))*norm/W2
        row = dict(name=name, n=nb, logMh_mean=float(np.mean(lmh[m])), logMh_med=float(np.median(lmh[m])),
                   logMstar_med=float(np.median(np.log10(mstar[m]))), erms=erms)
        for km, mk in kmask.items():
            w = wt[mk]
            nm = w.sum()
            S_tE = np.sum(w*PtE[mk])/nm
            S_tt = np.sum(w*(1 - mu2[mk])*Ptt[mk])/nm
            sig = np.sqrt(np.sum(w*Ptt_tot[mk])/nm*np.sum(w*PEE_tot[mk])/nm/(nm/2))
            row[f"{km:.1f}"] = dict(A1=float(-bt[km]*S_tE/(F*S_tt)), A1_err=float(bt[km]*sig/(F*S_tt)),
                                    b=float(bt[km]*np.sum(w*Pts[mk])/np.sum(w*Ptt[mk])))
        rows.append(row)
        r = row["0.2"]
        herle = 6.54*10**(0.77*(row["logMh_mean"] - 13.5))
        print(f"{name:17s} n {nb:6d} logMh {row['logMh_med']:5.2f} logM* {row['logMstar_med']:5.2f} e_rms {erms:.3f}"
              f"  A1 {r['A1']:6.2f}+-{r['A1_err']:.2f} (k<.1 {row['0.1']['A1']:6.2f}, k<.3 {row['0.3']['A1']:6.2f})"
              f"  b {r['b']:5.2f}  Herle {herle:6.2f}")
    out = dict(about=__doc__.split("\n\n")[0], b_tracer=bt, n_tracer=nt, kmin=KMIN, edges=EDGES, rows=rows,
               mass_unit="log10 M200m [Msun]")
    with open(os.path.join(HERE, "a1_herle_z0.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("b_tracer", bt)


if __name__ == "__main__":
    main()

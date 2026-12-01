#!/usr/bin/env python3
"""Large-scale NLA amplitude A_1 of FLAMINGO L1_m8 central galaxies in bins of
host halo mass M200m, at the core snapshots (z = 0.2, 0.5, 1, 1.5, 2).

Inputs (local, no download):
  galaxies_<sn>.hdf5   positions, shapes, IsCentral (particle_shapes.py)
  halos_<sn>.hdf5      SOAP SO/200_mean TotalMass of every galaxy's host
                       (galaxies/host_row; a central is its own host)
  power_matter_<ps>.txt  SWIFT on-the-fly matter P(k) of the same run

Estimator (one tracer for every bin, as flamingo/resolution_check):
  tracer t = ALL selected galaxies; for a bin s of centrals, per Fourier mode
  with k_perp > 0 (line of sight z), NGP window deconvolved,
      P_tE_s = Re[delta_t E_s^*],  E = cos2phi g1 + sin2phi g2,  g = e/(2R)
  NLA with linear tracer bias b_t and nonlinear matter power:
      P_tE_s = -b_t A1_s F(z) (1 - mu^2) P_mm,   F = c1rhocrit Omega_m / D(z)
  (cosmolike / Herle et al. 2026 convention, D(0) = 1). Using the measured
  tracer auto P_tt = b_t^2 P_mm (shot noise V/N removed) mode by mode,
      A1_s = - b_t sum P_tE_s / (F sum (1 - mu^2) P_tt),   b_t^2 = sum P_tt / sum P_mm
  so cosmic variance of the modes cancels in the ratio; b_t uses the SWIFT
  P_mm of the same volume. Summed over KMIN <= k <= KMAX (three KMAX).
  Bin bias b_s = b_t sum P_t,s / sum P_tt (cross shot noise V/N_t removed).
  Errors: Gaussian, sigma(<P_tE>) = sqrt(<P_tt^tot><P_EE^tot>/(N_modes/2))
  (conservative: ignores the cancellation of cosmic variance), and a
  random-rotation null at one snapshot (shape noise only).

Shapes: e1z/e2z (unreduced tensor, all bound stars; the fiducial of the IA
spectra) and e1z_2re/e2z_2re (within 2 R_half), the latter as a check of the
shape definition for the comparison with Herle et al. (SIT within R_half).

    ~/cocoa/Cocoa/.local/bin/python measure_a1_mass.py   (about 5 minutes)

Writes a1_mass.json next to this file.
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
SNAPS = [74, 68, 58, 48, 38]
PS_INDEX = {78: 122, 74: 118, 68: 112, 58: 102, 48: 92, 38: 82}
NG = 256
KMIN = 0.03
KMAXES = [0.1, 0.2, 0.3]
KFID = 0.2
H = 0.681
OM = 0.306
C1RHOCRIT = 0.01389            # cosmolike nuisance.c1rhocrit_ia
EDGES = [11.25, 11.5, 11.75, 12.0, 12.25, 12.5, 12.75, 13.0, 13.5]   # log10 M200m [Msun]
NMIN = 500
NROT = 10                       # random rotations for the null test
ROT_SN = 58
SHAPES = {"all": ("e1z", "e2z"), "2re": ("e1z_2re", "e2z_2re")}


def growth(z):
    """Linear growth of flat LCDM (Omega_m = 0.306), D(0) = 1."""
    def d(a):
        e = np.sqrt(OM/a**3 + 1 - OM)
        return 2.5*OM*e*quad(lambda x: 1.0/(x*np.sqrt(OM/x**3 + 1 - OM))**3, 1e-8, a)[0]
    return d(1/(1 + z))/d(1.0)


def pmm_h(sn):
    d = np.loadtxt(os.path.join(PMM, f"power_matter_{PS_INDEX[sn]:04d}.txt"))
    return d[:, 1]/H, d[:, 2]*H**3          # h/Mpc, (Mpc/h)^3


def main():
    t00 = time.time()
    rng = np.random.default_rng(1)
    out = dict(kmin=KMIN, kmaxes=KMAXES, kfid=KFID, ng=NG, edges=EDGES, c1rhocrit=C1RHOCRIT, Om=OM,
               h=H, mass_unit="log10 M200m [Msun] (SOAP SO/200_mean TotalMass / h)", snapshots=[])
    for sn in SNAPS:
        t0 = time.time()
        with h5py.File(os.path.join(RUN, "Galaxies", f"galaxies_{sn}.hdf5"), "r") as f:
            box, z = float(f.attrs["BoxSize"]), float(f.attrs["Redshift"])
            pos = f["Position"][:]
            cen = f["IsCentral"][:].astype(bool)
            mstar = f["Mass"][:]*1e10/H
            sidx = f["SOAPIndex"][:]
            ell = {s: (f[a][:], f[b][:]) for s, (a, b) in SHAPES.items()}
        with h5py.File(os.path.join(RUN, "SOAP_halos", f"halos_{sn}.hdf5"), "r") as hf:
            hr = hf["galaxies/host_row"][:]
            m200_all = hf["halos/M200m"][:]/H
            soap = hf["halos/soap_index"][:]
        assert np.all(soap[hr[cen]] == sidx[cen]), "central is not its own host"
        lmh = np.log10(m200_all[hr])
        lm_halos = np.log10(m200_all)          # every SOAP central >= 10^11.3 Msun/h, completeness
        n_all = len(pos)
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
        kp, pp = pmm_h(sn)
        Pmm = np.exp(np.interp(np.log(k), np.log(kp), np.log(pp)))

        def fft_sel(w=None, m=None, nbar=None):
            ii = idx if m is None else idx[m]
            g = np.bincount(ii, weights=w, minlength=NG**3).reshape(NG, NG, NG)
            if w is None:
                g = g/nbar - 1.0
            else:
                g = g/nbar
            return np.fft.rfftn(g)[sel]

        Dt = fft_sel(nbar=n_all/NG**3)
        shot = V/n_all
        Ptt_tot = np.abs(Dt)**2*norm/W2
        Ptt = Ptt_tot - shot/W2
        kmask = {km: (k <= km) for km in KMAXES}
        bt = {km: float(np.sqrt(np.sum(wt[m]*Ptt[m])/np.sum(wt[m]*Pmm[m]))) for km, m in kmask.items()}

        def measure(m, shape, rot=None):
            nb = int(m.sum())
            e1, e2 = ell[shape][0][m], ell[shape][1][m]
            if rot is not None:
                c, s = np.cos(2*rot), np.sin(2*rot)
                e1, e2 = c*e1 - s*e2, s*e1 + c*e2
            erms = float(np.sqrt(0.5*np.mean(e1**2 + e2**2)))
            R = 1.0 - erms**2
            nbar = nb/NG**3
            E = c2*fft_sel(e1/(2*R), m, nbar) + s2*fft_sel(e2/(2*R), m, nbar)
            PtE = np.real(Dt*np.conj(E))*norm/W2
            PEE_tot = np.abs(E)**2*norm/W2
            res = dict(erms=erms, R=R)
            if rot is None:
                G = fft_sel(None, m, nbar)
                Pts = np.real(Dt*np.conj(G))*norm/W2 - shot/W2
            for km, mk in kmask.items():
                w = wt[mk]
                nm = w.sum()
                S_tE = np.sum(w*PtE[mk])/nm
                S_tt = np.sum(w*(1 - mu2[mk])*Ptt[mk])/nm
                sig = np.sqrt(np.sum(w*Ptt_tot[mk])/nm*np.sum(w*PEE_tot[mk])/nm/(nm/2))
                A1 = -bt[km]*S_tE/(F*S_tt)
                A1e = bt[km]*sig/(F*S_tt)
                r = dict(A1=float(A1), A1_err=float(A1e), nmodes=float(nm))
                if rot is None:
                    bs = bt[km]*np.sum(w*Pts[mk])/np.sum(w*Ptt[mk])
                    r["b"] = float(bs)
                res[f"{km:.1f}"] = r
            return res

        samples = [("all", np.ones(n_all, bool)), ("centrals", cen)]
        for lo, hi in zip(EDGES[:-1], EDGES[1:]):
            samples.append((f"{lo:.2f}-{hi:.2f}", cen & (lmh >= lo) & (lmh < hi)))
        rows = []
        for name, m in samples:
            nb = int(m.sum())
            if nb < NMIN:
                print(f"  {name}: n = {nb} < {NMIN}, skipped")
                continue
            row = dict(name=name, n=nb, logMh_mean=float(np.mean(lmh[m])), logMh_med=float(np.median(lmh[m])),
                       logMstar_med=float(np.median(np.log10(mstar[m]))),
                       logMstar_p16=float(np.percentile(np.log10(mstar[m]), 16)),
                       logMstar_p84=float(np.percentile(np.log10(mstar[m]), 84)))
            if "-" in name:
                lo, hi = (float(x) for x in name.split("-"))
                nh = int(np.sum((lm_halos >= lo) & (lm_halos < hi)))
                row["n_halos"] = nh
                row["completeness"] = nb/nh if nh else None
            for s in SHAPES:
                row[s] = measure(m, s)
            if sn == ROT_SN:
                nul = [measure(m, "all", rot=rng.uniform(0, np.pi, nb))[f"{KFID:.1f}"]["A1"] for _ in range(NROT)]
                row["rot_null"] = dict(mean=float(np.mean(nul)), std=float(np.std(nul, ddof=1)), n=NROT)
            rows.append(row)
            r = row["all"][f"{KFID:.1f}"]
            extra = f"  compl {row['completeness']:.2f}" if row.get("completeness") else ""
            nl = f"  rot-null {row['rot_null']['mean']:+.2f} sd {row['rot_null']['std']:.2f}" if "rot_null" in row else ""
            print(f"  {name:12s} n {nb:8d} logMh {row['logMh_med']:5.2f} logM* {row['logMstar_med']:5.2f}"
                  f"  A1 {r['A1']:6.2f}+-{r['A1_err']:.2f}  b {r['b']:5.2f}  A1/b {r['A1']/r['b']:5.2f}"
                  f"  A1(2re) {row['2re'][f'{KFID:.1f}']['A1']:6.2f}"
                  f"  A1(k<.1) {row['all']['0.1']['A1']:6.2f} A1(k<.3) {row['all']['0.3']['A1']:6.2f}{extra}{nl}", flush=True)
        out["snapshots"].append(dict(sn=sn, z=z, D=D, F=F, b_tracer=bt, n_tracer=n_all, rows=rows))
        print(f"sn {sn} z {z:.2f} D {D:.4f} b_t {bt[KFID]:.3f} [{time.time() - t0:.0f} s]", flush=True)
    with open(os.path.join(HERE, "a1_mass.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"total {time.time() - t00:.0f} s")


if __name__ == "__main__":
    main()

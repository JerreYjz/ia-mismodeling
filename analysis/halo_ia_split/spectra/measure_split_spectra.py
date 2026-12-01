#!/usr/bin/env python3
"""IA power spectra of FLAMINGO L1_m8 centrals and satellites separately, and
their cross, in exactly the conventions of the full-sample spectra
(~/ia_power_flamingo galaxy_ds_field.py + ia_power.py, ng = 1024, NGP, folds).

Fields (one snapshot, one fold), NGP on the folded box, FFT normalised 1/ng^3:
    h        delta of ALL galaxies (n/<n> - 1), as the full-sample P_hE
    e1c,e2c  sum over centrals of e1z, e2z, times ng^3 / N_c
    e1s,e2s  the same for satellites, times ng^3 / N_s
so the full-sample shape field is e = f_c e_c + f_s e_s (f = N_sub/N_all) and
    P_hE   = f_c P_hEc + f_s P_hEs
    P_EE   = f_c^2 P_EcEc + 2 f_c f_s P_EcEs + f_s^2 P_EsEs
exactly (also for the shape-noise floors, which are subtracted from the
autos only: (V/N_sub) (e1_rms^2 + e2_rms^2)/2; the cross has none).
E = e1 cos 2phi + e2 sin 2phi, B = -e1 sin 2phi + e2 cos 2phi, LOS = z,
Legendre multipoles 0, 2, 4 in mu = k_z/k, ia_power.py binning (30 log bins,
0.003 to 20 h/Mpc), weights 1/2 on the k_z = 0 plane, Nyquist plane dropped.
Spectra are in ellipticity units (no 1/(2R), no window correction), like
the PS files; the conversion to shear units is done by the analysis.

The validation (validate_split.py) rebuilds P_hh, P_hE, P_EE, P_BB of the full
sample from the split and compares them with flamingo/data/PS.

Output: PS/<name><ell>_sn<sn>_nfold<nf>.dat (k P sigma N_modes) for
name in hh, hEc, hBc, hEs, hBs, EcEc, BcBc, EcBc, EsEs, BsBs, EsBs, EcEs, BcBs,
EcBs, BcEs; PS/info_sn<sn>_nfold<nf>.json (counts, e_rms, noise floors).
Bins are written only up to KLOOP[nf] (k ranges the analysis uses: nfold 1
to 1.2, nfold 4 to 9 h/Mpc).

    ~/cocoa/Cocoa/.local/bin/python measure_split_spectra.py <sn> <nfold> [...]
Grids (4.3 GB each) go to a scratch folder and are deleted after each run.
"""
import json
import os
import sys
import time

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import grid_common as G  # noqa: E402
from binned import BinnedData  # noqa: E402

CAT = os.path.expanduser("~/ia_power_flamingo/run_L1_m8_particles/results/Galaxies")
SCRATCH = os.environ.get("SPLIT_SCRATCH", "/private/tmp/claude-501/-Users-yijiezhu-cocoa/"
                         "02d7be1c-81cb-4e88-9ebc-5e21bd9cb90b/scratchpad/grids")
# SHUFFLE_SEED set: every host halo (with all its galaxies and their shapes) is
# moved by its own random offset in the box (periodic). Pairs inside a halo are
# kept, pairs between halos are randomised, so the spectra are the 1-halo term
# (plus the noise of the random placement); outputs go to PS_shuf<seed>/.
SEED = os.environ.get("SHUFFLE_SEED")
HALOS = os.path.expanduser("~/ia_power_flamingo/run_L1_m8_particles/results/SOAP_halos")
OUT = os.path.join(HERE, "PS" if SEED is None else f"PS_shuf{SEED}")
NG = 1024
KMIN, KMAX, NBIN = 0.003, 20.0, 30
KLOOP = {1: 1.3, 4: 9.5, 16: 20.0}
FIELDS = ("h", "e1c", "e2c", "e1s", "e2s")
PAIRS = [("h", "h"), ("h", "Ec"), ("h", "Bc"), ("h", "Es"), ("h", "Bs"),
         ("Ec", "Ec"), ("Bc", "Bc"), ("Ec", "Bc"), ("Es", "Es"), ("Bs", "Bs"), ("Es", "Bs"),
         ("Ec", "Es"), ("Bc", "Bs"), ("Ec", "Bs"), ("Bc", "Es")]


def signed_index(n, ng):
    n = np.asarray(n)
    return np.where(n > ng // 2, n - ng, n).astype(np.float64)


def build(sn, nfold):
    """Write the five Fourier grids; return their paths and the counts."""
    with h5py.File(os.path.join(CAT, f"galaxies_{sn}.hdf5"), "r") as f:
        box = float(f.attrs["BoxSize"])
        pos = f["Position"][:]
        cen = f["IsCentral"][:] == 1
        e1, e2 = f["e1z"][:], f["e2z"][:]
    ok = np.isfinite(e1) & np.isfinite(e2)
    if SEED is not None:
        with h5py.File(os.path.join(HALOS, f"halos_{sn}.hdf5"), "r") as hf:
            hr = hf["galaxies/host_row"][:]
        hosts, inv = np.unique(hr, return_inverse=True)
        off = np.random.default_rng(int(SEED)*1000 + sn).uniform(0.0, box, (hosts.size, 3))
        pos = (pos + off[inv]) % box
    pos, cen, e1, e2 = pos[ok], cen[ok], e1[ok], e2[ok]
    boxlen = box/nfold
    cell = G.periodic_index(pos*(NG/boxlen) + 1e-10, NG)
    rowlen = 2*(NG//2 + 1)
    flat = (cell[:, 0]*NG + cell[:, 1])*rowlen + cell[:, 2]
    n_all, n_c = len(pos), int(cen.sum())
    n_s = n_all - n_c
    info = dict(sn=sn, nfold=nfold, box=box, N_all=n_all, N_c=n_c, N_s=n_s, f_c=n_c/n_all, f_s=n_s/n_all)
    for tag, m in (("c", cen), ("s", ~cen)):
        info[f"e1rms_{tag}"] = float(np.sqrt(np.mean(e1[m]**2)))
        info[f"e2rms_{tag}"] = float(np.sqrt(np.mean(e2[m]**2)))
        info[f"noise_{tag}"] = box**3/m.sum()*(info[f"e1rms_{tag}"]**2 + info[f"e2rms_{tag}"]**2)/2
    info["e1rms_all"] = float(np.sqrt(np.mean(e1**2)))
    info["e2rms_all"] = float(np.sqrt(np.mean(e2**2)))
    info["noise_all"] = box**3/n_all*(info["e1rms_all"]**2 + info["e2rms_all"]**2)/2
    os.makedirs(SCRATCH, exist_ok=True)
    paths = {}
    specs = {"h": (None, n_all, True), "e1c": (np.where(cen, e1, 0.0), n_c, False),
             "e2c": (np.where(cen, e2, 0.0), n_c, False), "e1s": (np.where(~cen, e1, 0.0), n_s, False),
             "e2s": (np.where(~cen, e2, 0.0), n_s, False)}
    for name, (w, n, sub1) in specs.items():
        t0 = time.time()
        grid = G.new_grid(NG)
        flatg = grid.reshape(-1)
        np.add.at(flatg, flat, np.ones(n_all, np.float32) if w is None else w.astype(np.float32))
        real = grid[..., :NG]
        real *= np.float32(float(NG)**3/n)
        if sub1:
            real -= np.float32(1.0)
        cg = G.fft_r2c_inplace(grid)
        p = os.path.join(SCRATCH, f"{name}_sn{sn}_nf{nfold}_s{SEED}.bin")
        cg.tofile(p)
        paths[name] = p
        del grid, cg, real, flatg
        G.log(f"  field {name} [{time.time() - t0:.0f} s]")
    return paths, info


def power(paths, info, nfold):
    boxlen = info["box"]/nfold
    kf = 2*np.pi/boxlen
    vol = info["box"]**3
    kmax = KLOOP[nfold]
    shape = (NG, NG, NG//2 + 1)
    F = {n: np.memmap(p, dtype=np.complex64, mode="r", shape=shape) for n, p in paths.items()}
    spec = {(a, b, ell): BinnedData(NBIN, KMIN, KMAX, True) for a, b in PAIRS for ell in (0, 2, 4)
            if not (a == "h" and b == "h" and ell > 0)}
    jidx = np.arange(NG)
    jidx = jidx[np.abs(signed_index(jidx, NG))*kf <= kmax]
    kidx = np.arange(NG//2)
    kidx = kidx[kidx*kf <= kmax]
    jj = signed_index(jidx, NG)[:, None]
    kk = kidx.astype(np.float64)[None, :]
    weight = np.broadcast_to(np.where(kk == 0, 0.5, 1.0), (len(jidx), len(kidx))).ravel()
    for i in range(NG):
        ii = float(signed_index(i, NG))
        if abs(ii)*kf > kmax:
            continue
        kperp2 = ii*ii + jj*jj
        ktot2 = (kperp2 + kk*kk).ravel()
        kperp2 = np.broadcast_to(kperp2, (len(jidx), len(kidx))).ravel()
        valid = ktot2 > 0
        ktot2, kperp2, w = ktot2[valid], kperp2[valid], weight[valid]
        knorm = kf*np.sqrt(ktot2)
        jjf = np.broadcast_to(jj, (len(jidx), len(kidx))).ravel()[valid]
        mu2 = (np.broadcast_to(kk, (len(jidx), len(kidx))).ravel()[valid])**2/ktot2
        leg = {0: 1.0, 2: 0.5*(3.0*mu2 - 1.0), 4: 0.125*((35.0*mu2 - 30.0)*mu2 + 3.0)}
        with np.errstate(invalid="ignore", divide="ignore"):
            fe = np.where(kperp2 == 0, 1.0, (ii*ii - jjf*jjf)/kperp2)
            fb = np.where(kperp2 == 0, 0.0, 2.0*ii*jjf/kperp2)
        pl = {n: np.asarray(F[n][i][np.ix_(jidx, kidx)], dtype=np.complex128).ravel()[valid] for n in FIELDS}
        pl["Ec"] = pl["e1c"]*fe + pl["e2c"]*fb
        pl["Bc"] = -pl["e1c"]*fb + pl["e2c"]*fe
        pl["Es"] = pl["e1s"]*fe + pl["e2s"]*fb
        pl["Bs"] = -pl["e1s"]*fb + pl["e2s"]*fe
        bins = spec[("h", "h", 0)].get_bin(knorm)
        for a, b in PAIRS:
            cr = vol*(pl[a].real*pl[b].real + pl[a].imag*pl[b].imag)
            for ell in (0, 2, 4):
                if (a, b, ell) in spec:
                    spec[(a, b, ell)].push_data(knorm, cr*leg[ell], w, bins=bins)
    # shape-noise floors on the auto monopoles (as ia_power.py)
    for tag in ("c", "s"):
        for f in ("E", "B"):
            spec[(f + tag, f + tag, 0)].ysum -= info[f"noise_{tag}"]*spec[(f + tag, f + tag, 0)].num
    del F
    return spec


def dump(spec, sn, nfold):
    os.makedirs(OUT, exist_ok=True)
    kmax = KLOOP[nfold]
    for (a, b, ell), bd in spec.items():
        name = f"P{a}{b}{'' if (a, b) == ('h', 'h') else ell}_sn{sn}_nfold{nfold}.dat"
        xm, ym, sig, num = bd.means()
        with open(os.path.join(OUT, name), "w") as f:
            for n in range(bd.nbin):
                if num[n] == 0 or bd.xmax[n] > kmax:
                    continue
                f.write(f"{xm[n]:g}  {ym[n]:g}  {sig[n]:g}  {num[n]:g}\n")


def main():
    args = [int(a) for a in sys.argv[1:]]
    for sn, nfold in zip(args[0::2], args[1::2]):
        t0 = time.time()
        G.log(f"snapshot {sn} nfold {nfold}")
        paths, info = build(sn, nfold)
        spec = power(paths, info, nfold)
        dump(spec, sn, nfold)
        info["seconds"] = time.time() - t0
        with open(os.path.join(OUT, f"info_sn{sn}_nfold{nfold}.json"), "w") as fh:
            json.dump(info, fh, indent=1)
        for p in paths.values():
            os.remove(p)
        G.log(f"snapshot {sn} nfold {nfold} done [{time.time() - t0:.0f} s]  "
              f"N_c {info['N_c']} N_s {info['N_s']} f_s {info['f_s']:.3f}")


if __name__ == "__main__":
    main()

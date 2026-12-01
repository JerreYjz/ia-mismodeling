#!/usr/bin/env python3
"""Sum-rule check of the split spectra against the full-sample PS files.

Rebuilds the full-sample spectra from the central / satellite parts,
    P_hE = f_c P_hEc + f_s P_hEs
    P_EE = f_c^2 P_EcEc + 2 f_c f_s P_EcEs + f_s^2 P_EsEs   (same for BB, EB)
and prints the largest relative difference to flamingo/data/PS per spectrum
(in units of the PS error bar too). Equal to float32 rounding when the grids,
fold, binning and noise floors match.

    ~/cocoa/Cocoa/.local/bin/python validate_split.py <sn> <nfold> [...]
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SPL = os.path.join(HERE, "PS")
FULL = os.path.expanduser("~/cocoa/ia_mismodeling/flamingo/data/PS")


def rd(d, name, sn, nf):
    return np.loadtxt(os.path.join(d, f"{name}_sn{sn}_nfold{nf}.dat"))


def main():
    a = [int(x) for x in sys.argv[1:]]
    worst = 0.0
    for sn, nf in zip(a[0::2], a[1::2]):
        info = json.load(open(os.path.join(SPL, f"info_sn{sn}_nfold{nf}.json")))
        fc, fs = info["f_c"], info["f_s"]
        rebuild = {"Phh": lambda e: rd(SPL, "Phh", sn, nf)}
        for ell in (0, 2, 4):
            rebuild[f"PhE{ell}"] = (lambda l: lambda: fc*rd(SPL, f"PhEc{l}", sn, nf) + fs*rd(SPL, f"PhEs{l}", sn, nf))(ell)
            rebuild[f"PhB{ell}"] = (lambda l: lambda: fc*rd(SPL, f"PhBc{l}", sn, nf) + fs*rd(SPL, f"PhBs{l}", sn, nf))(ell)
            for X in ("E", "B"):
                rebuild[f"P{X}{X}{ell}"] = (lambda l, X: lambda: fc**2*rd(SPL, f"P{X}c{X}c{l}", sn, nf)
                                            + 2*fc*fs*rd(SPL, f"P{X}c{X}s{l}", sn, nf)
                                            + fs**2*rd(SPL, f"P{X}s{X}s{l}", sn, nf))(ell, X)
            rebuild[f"PEB{ell}"] = (lambda l: lambda: fc**2*rd(SPL, f"PEcBc{l}", sn, nf)
                                    + fc*fs*(rd(SPL, f"PEcBs{l}", sn, nf) + rd(SPL, f"PBcEs{l}", sn, nf))
                                    + fs**2*rd(SPL, f"PEsBs{l}", sn, nf))(ell)
        print(f"sn {sn} nfold {nf}: f_s = {fs:.4f}")
        for name, fn in rebuild.items():
            r = fn() if name != "Phh" else rd(SPL, "Phh", sn, nf)
            f = rd(FULL, name, sn, nf)
            n = len(r)
            assert np.allclose(r[:, 0], f[:n, 0], rtol=1e-5), f"{name}: k grids differ"
            assert np.allclose(r[:, 3], f[:n, 3]), f"{name}: mode counts differ"
            if name != "Phh":
                # the split weights sum to the full: the k and mode columns are shared
                r = np.column_stack([r[:, 0], r[:, 1]])
            d = np.abs(r[:, 1] - f[:n, 1])
            rel = np.max(d/np.maximum(np.abs(f[:n, 1]), 1e-30))
            sig = np.max(d/f[:n, 2])
            worst = max(worst, sig)
            print(f"   {name:6s} bins {n:2d}  max |rel diff| {rel:.2e}  max |diff|/sigma {sig:.2e}")
    print(f"worst |diff|/sigma over all: {worst:.2e}")


if __name__ == "__main__":
    main()

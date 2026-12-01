#!/usr/bin/env python3
"""Linear growth factor D(z) of flat LCDM at the D3A matter density, for the
appendix on the redshift factors of the IA amplitudes.

D(a) = E(a) int_0^a da' / [a' E(a')]^3 (Heath 1977), E = H/H0, radiation
and the neutrino mass neglected, normalized to D(1) = 1 as cosmolike's
growfac. Prints D(z), the ratio D/a at high z, 1/D(2) and 1/D(2)^2.

    ~/cocoa/Cocoa/.local/bin/python growth_factor.py
"""
import numpy as np
from scipy.integrate import quad

OM = 0.306
ZS = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0)


def E(a):
    return np.sqrt(OM/a**3 + 1 - OM)


def D(a):
    return E(a)*quad(lambda x: 1.0/(x*E(x))**3, 0, a, epsabs=0, epsrel=1e-10)[0]


def main():
    d0 = D(1.0)
    for z in ZS:
        print(f"z = {z:4.2f}  D = {D(1/(1+z))/d0:.3f}")
    print(f"D/a at a = 1e-4: {D(1e-4)/d0/1e-4:.3f}")
    print(f"1/D(2) = {d0/D(1/3):.2f}   1/D(2)^2 = {(d0/D(1/3))**2:.2f}")


if __name__ == "__main__":
    main()

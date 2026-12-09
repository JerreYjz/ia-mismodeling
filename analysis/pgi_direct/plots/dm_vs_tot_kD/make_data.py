"""Data for dm_vs_tot_kD: does k/D(z) carry the z = 1.5 dark-vs-total P_GI difference to z = 0?

The difference is sqrt(P_tot/P_dm) - 1 (../dm_vs_tot/data.json: 'fac' at z = 1.5 on the P_GI bins, 'z0' from
the SWIFT spectra at z = 0). The z = 1.5 curve is moved to z = 0 by holding k/D(z) fixed, k_0 = k_1.5 D(0)/D(1.5),
with D the linear growth of flat LCDM, Omega_m = 0.306 (neutrinos and radiation ignored).
    ~/cocoa/Cocoa/.local/bin/python make_data.py
"""
import json, os
import numpy as np
from scipy.integrate import quad

HERE = os.path.dirname(os.path.abspath(__file__))
OM = 0.306


def growth(z):
    """Linear growth D(z) of flat LCDM (Heath integral), D -> a in matter domination."""
    E = lambda a: np.sqrt(OM/a**3 + 1 - OM)
    a = 1/(1 + z)
    return 2.5*OM*E(a)*quad(lambda x: 1/(x*E(x))**3, 1e-8, a)[0]


src = json.load(open(os.path.join(HERE, '..', 'dm_vs_tot', 'data.json')))
dratio = growth(1.5)/growth(0.0)                    # D(1.5)/D(0)
k15, f15 = np.array(src['k']), np.array(src['fac']) - 1
k0, f0 = np.array(src['z0']['k']), np.array(src['z0']['fac']) - 1


def crossing(k, f, t):
    """First k where the difference falls below -t (log-linear between the two bins around it)."""
    i = np.argmax(f < -t)
    return float(np.exp(np.interp(t, [-f[i - 1], -f[i]], np.log([k[i - 1], k[i]]))))


rows = {'%g' % t: dict(k15=crossing(k15, f15, t), kD=crossing(k15, f15, t)/dratio, z0=crossing(k0, f0, t))
        for t in (0.01, 0.02, 0.03, 0.04, 0.05)}
out = dict(about='Producer: analysis/pgi_direct/plots/dm_vs_tot_kD/make_data.py. Differences are fractions; k in h/Mpc. '
                 'rows: k where the difference first passes -t, at z = 1.5, mapped by k/D, and measured at z = 0.',
           D_ratio=dratio, k15=k15.tolist(), f15=f15.tolist(), k0=k0.tolist(), f0=f0.tolist(), rows=rows)
json.dump(out, open(os.path.join(HERE, 'data.json'), 'w'), indent=1)
print('D(1.5)/D(0) = %.4f' % dratio)
for t, r in rows.items():
    print('%s: z=1.5 %.2f  k/D -> %.2f  z=0 SWIFT %.2f' % (t, r['k15'], r['kD'], r['z0']))

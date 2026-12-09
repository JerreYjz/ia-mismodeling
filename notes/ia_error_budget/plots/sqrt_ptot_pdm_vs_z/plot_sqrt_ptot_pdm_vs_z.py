"""sqrt(P_tot/P_dm) - 1 at z = 0 to 3 from the raw SWIFT spectra: the relative difference of the total-matter and
the dark-matter-only P_GI. One line per snapshot, colored by redshift (viridis, monotonic in lightness, so the
order also reads in grayscale); the dashed line is -1%. Redraws from data.json alone:
    python plot_sqrt_ptot_pdm_vs_z.py
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams['mathtext.fontset'] = 'stix'
matplotlib.rcParams['font.family'] = 'STIXGeneral'
matplotlib.rcParams['axes.linewidth'] = '1.0'
matplotlib.rcParams['xtick.direction'] = 'in'
matplotlib.rcParams['ytick.direction'] = 'in'
matplotlib.rcParams['savefig.bbox'] = 'tight'

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = os.path.basename(HERE)
d = json.load(open(os.path.join(HERE, 'data.json')))['z']
zs = sorted(d, key=float)
cmap, norm = plt.get_cmap('viridis'), matplotlib.colors.Normalize(0, 3)

fig, ax = plt.subplots(figsize=(3.5, 2.6))
ax.axhline(0, color='0.5', lw=0.8)
ax.axhline(-1, color='#D55E00', lw=1.0, ls='--')               # the 1% level
for z in zs:
    k, rel = np.array(d[z]['k']), np.array(d[z]['rel'])
    s = (k >= 0.01) & (k <= 10)              # beyond 10 h/Mpc (baryon cooling, rel > 0) left out of the plot
    ax.plot(k[s], 100*rel[s], color=cmap(norm(float(z))), lw=1.2)
ax.set(xscale='log', xlim=(0.01, 10), xlabel=r'$k$ [$h\,{\rm Mpc}^{-1}$]',
       ylabel=r'$\sqrt{P_{\rm tot}/P_{\rm dm}}-1$ [%]')
cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, pad=0.02)
cb.set_label('z')
for e in ('pdf', 'png'):
    fig.savefig(os.path.join(HERE, NAME + '.' + e), dpi=300)

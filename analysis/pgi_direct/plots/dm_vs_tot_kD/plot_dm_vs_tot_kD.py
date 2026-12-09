"""sqrt(P_tot/P_dm) - 1 at z = 1.5, the same curve moved to z = 0 by fixed k/D(z), and the SWIFT value at z = 0.
Redraws from data.json alone: python plot_dm_vs_tot_kD.py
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
d = json.load(open(os.path.join(HERE, 'data.json')))
k15, f15, k0, f0 = (np.array(d[q]) for q in ('k15', 'f15', 'k0', 'f0'))

fig, ax = plt.subplots(figsize=(3.5, 2.6))
ax.axhline(0, color='0.5', lw=0.8)
ax.plot(k15, 100*f15, color='k', lw=2.2, ls='-', label='z = 1.5, measured')
ax.plot(k15/d['D_ratio'], 100*f15, color='#D55E00', lw=1.5, ls='--', label=r'z = 1.5 moved to z = 0 at fixed $k/D$')
ax.plot(k0, 100*f0, color='#0072B2', lw=1.5, ls=':', label='z = 0, SWIFT')
ax.set(xscale='log', xlim=(0.02, 9), ylim=(-9, 0.5), xlabel=r'$k$ [$h\,{\rm Mpc}^{-1}$]',
       ylabel=r'$\sqrt{P_{\rm tot}/P_{\rm dm}}-1$ [%]')
ax.legend(loc='lower left', frameon=False, fontsize=8)
for e in ('pdf', 'png'):
    fig.savefig(os.path.join(HERE, NAME + '.' + e), dpi=300)

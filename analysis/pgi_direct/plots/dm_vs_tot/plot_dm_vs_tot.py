"""Direct P_GI of dark matter alone against the same spectrum moved to total matter; redraws from data.json alone.
Top: -P_GI for both. Bottom: their relative difference, which is sqrt(P_tot/P_dm) - 1.
Run from any folder: python plot_dm_vs_tot.py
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
k, dm, tot, err = (np.array(d[q]) for q in ('k', 'dm', 'tot', 'err'))

fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.5, 4.2), sharex=True,
                             gridspec_kw=dict(height_ratios=(2, 1), hspace=0.05))
# top: P_GI is negative, so -P_GI is drawn on log axes; the band is the mode-scatter error of the dark-matter one
a1.fill_between(k, -dm - err, -dm + err, color='#0072B2', alpha=0.25, lw=0)
a1.plot(k, -dm, color='#0072B2', lw=2.2, ls='-', label=r'dark matter: $P_{mE}^{\rm dm}/W^2$')
a1.plot(k, -tot, color='#D55E00', lw=1.3, ls='--',
        label=r'total matter: $\times\sqrt{P_{\rm tot}/P_{\rm dm}}$')
a1.set(xscale='log', yscale='log', ylabel=r'$-P_{GI}(k)$ [$(h^{-1}{\rm Mpc})^3$]')
a1.legend(loc='lower left', frameon=False, fontsize=8.5)
a1.text(0.96, 0.92, 'z = %g' % d['z'], transform=a1.transAxes, ha='right', va='top')

# bottom: relative difference (total - dark)/dark in percent
a2.axhline(0, color='0.5', lw=0.8)
a2.plot(k, 100*(tot/dm - 1), color='k', lw=1.5)
a2.set(xlabel=r'$k$ [$h\,{\rm Mpc}^{-1}$]', ylabel=r'tot/dm $-$ 1 [%]', xlim=(0.02, 9))
for e in ('pdf', 'png'):
    fig.savefig(os.path.join(HERE, NAME + '.' + e), dpi=300)

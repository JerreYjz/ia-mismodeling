"""P_gI/b against the direct dark-matter P_GI; redraws from data.json alone."""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)) + '/'
plt.rcParams.update({'mathtext.fontset': 'stix', 'font.family': 'STIXGeneral', 'axes.linewidth': 1.0, 'font.size': 10.5,
                     'xtick.direction': 'in', 'ytick.direction': 'in'})
d = json.load(open(HERE + 'data.json'))['snaps']
fig, ax = plt.subplots(1, 3, figsize=(11, 3.7), sharey=True, gridspec_kw=dict(wspace=.07))
for a, s in zip(ax, ('48', '38', '18')):
    v = d[s]
    a.axvspan(.05, .3, color='0.92', lw=0)
    a.axhline(1, color='0.5', lw=.8)
    a.errorbar(v['k'], v['method'], v['err'], color='#0072B2', marker='s', ls='--', lw=1.5, ms=5, mfc='w', capsize=2,
               label=r'method: $(P_{gI}/b)/P_{GI}$, same dark matter')
    a.plot(v['k'], v['pipe'], color='#D55E00', marker='^', ls='-', lw=1.5, ms=5,
           label=r'pipeline: $b$ from Halofit, total matter')
    a.plot(v['k'], v['r'], color='k', ls=':', lw=1.5, label=r'galaxy-matter $r(k)$')
    a.set_xscale('log')
    a.set(xlim=(.018, 3), ylim=(.8, 1.2), title=f"z = {v['z']:g}", xlabel=r'$k$ [$h\,$Mpc$^{-1}$]')
ax[0].set_ylabel(r'ratio to direct $P_{GI}$')
fig.legend(*ax[0].get_legend_handles_labels(), ncol=3, loc='upper center', frameon=False, bbox_to_anchor=(.5, 1.08))
for e in ('pdf', 'png'):
    fig.savefig(HERE + 'pgi_test.' + e, dpi=300, bbox_inches='tight')

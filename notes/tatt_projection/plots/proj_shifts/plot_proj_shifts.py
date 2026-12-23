"""Redraw proj_shifts.pdf and .png from data.json alone.

Shift of the posterior mean from the best fit, in posterior sigma, for Omega_m (left) and S8 (right).
Blue circles: TATT; orange squares: NLA control (step-1 chains). Open diamonds: for the FLAMINGO data, the
mean from the true cosmology (projection plus mismodeling). Error bars: chain-to-chain scatter. Dotted: 0.3 sigma.
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

matplotlib.rcParams['mathtext.fontset'] = 'stix'
matplotlib.rcParams['font.family'] = 'STIXGeneral'
matplotlib.rcParams['mathtext.rm'] = 'Bitstream Vera Sans'
matplotlib.rcParams['mathtext.it'] = 'Bitstream Vera Sans:italic'
matplotlib.rcParams['mathtext.bf'] = 'Bitstream Vera Sans:bold'
matplotlib.rcParams['xtick.bottom'] = True
matplotlib.rcParams['xtick.top'] = False
matplotlib.rcParams['ytick.right'] = False
matplotlib.rcParams['axes.edgecolor'] = 'black'
matplotlib.rcParams['axes.linewidth'] = '1.0'
matplotlib.rcParams['axes.labelsize'] = 'medium'
matplotlib.rcParams['axes.grid'] = True
matplotlib.rcParams['grid.linewidth'] = '0.0'
matplotlib.rcParams['grid.alpha'] = '0.18'
matplotlib.rcParams['grid.color'] = 'lightgray'
matplotlib.rcParams['legend.labelspacing'] = 0.77
matplotlib.rcParams['savefig.bbox'] = 'tight'
matplotlib.rcParams['savefig.format'] = 'pdf'

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = os.path.basename(HERE)
BLUE, ORANGE, BLACK = '#0072B2', '#E69F00', '#000000'

ROWS = [('3x2pt', [('A1_3x2', 'TATT data, step-1 truth'), ('C2_3x2', r'   same, $b_{\rm TA}$ in (0, 2)'),
                   ('A2_3x2', 'TATT data, FLAMINGO-like'), ('C1_3x2', r'   same, $\eta_1, \eta_2$ in ($-$10, 10)'),
                   ('B_3x2', 'FLAMINGO data'), ('NLA_3x2', 'NLA control')]),
        ('2x2pt', [('A1_2x2', 'TATT data, step-1 truth'), ('A2_2x2', 'TATT data, FLAMINGO-like'),
                   ('B_2x2', 'FLAMINGO data'), ('NLA_2x2', 'NLA control')]),
        ('cosmic\nshear', [('A2_cs', 'TATT data, FLAMINGO-like'), ('B_cs', 'FLAMINGO data')])]


def main():
    data = json.load(open(os.path.join(HERE, 'data.json')))
    runs, lim = data['runs'], data['threshold']
    rows = [(p, [(k, l) for k, l in rr if k in runs]) for p, rr in ROWS]
    n = [len(rr) for _, rr in rows]
    fig, axes = plt.subplots(3, 2, figsize=(6.4, 0.27*sum(n) + 0.5), sharex=True, sharey='row',
                             gridspec_kw={'height_ratios': n, 'hspace': 0.08, 'wspace': 0.05})
    for (probe, rr), axr in zip(rows, axes):
        for i, ax in enumerate(axr):
            ax.axvline(0, color='0.6', lw=0.8)
            for s in (-lim, lim):
                ax.axvline(s, color='0.1', ls=':', lw=1.1)
            for y, (k, _) in enumerate(rr):
                nla = k.startswith('NLA')
                c, m = (ORANGE, 's') if nla else (BLUE, 'o')
                if k.startswith('B'):
                    ax.plot(runs[k]['from_truth'][i], y, 'D', ms=5, mfc='white', mec=BLACK, mew=1.1, zorder=4)
                ax.errorbar(runs[k]['shift'][i], y, xerr=runs[k]['err'][i], fmt=m, ms=5, color=c, lw=1.4, zorder=5)
            ax.set_ylim(len(rr) - 0.4, -0.6)
            ax.set_xlim(-0.5, 0.5)
            ax.set_xticks([-0.4, -0.2, 0, 0.2, 0.4])
            ax.tick_params(axis='y', length=0)
        axr[0].set_yticks(range(len(rr)), [l for _, l in rr], fontsize=8.5)
        axr[1].yaxis.set_label_position('right')
        axr[1].set_ylabel(probe, fontsize=10)
    axes[2, 0].set_xlabel(r'$\Omega_{\rm m}$ shift [$\sigma$]')
    axes[2, 1].set_xlabel(r'$S_8$ shift [$\sigma$]')
    h = [Line2D([], [], color=BLUE, marker='o', ls='', ms=5), Line2D([], [], color=ORANGE, marker='s', ls='', ms=5),
         Line2D([], [], mfc='white', mec=BLACK, marker='D', ls='', ms=5)]
    fig.legend(h, ['TATT, mean $-$ best fit', 'NLA, mean $-$ best fit', 'TATT, mean $-$ true cosmology'], ncol=3, fontsize=8.5,
               frameon=False, loc='lower center', bbox_to_anchor=(0.5, 0.9), handletextpad=0.2, columnspacing=1.4)
    fig.savefig(os.path.join(HERE, NAME + '.pdf'))
    fig.savefig(os.path.join(HERE, NAME + '.png'), dpi=300)


if __name__ == '__main__':
    main()

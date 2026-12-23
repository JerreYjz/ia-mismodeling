"""Redraw proj_ia.pdf and .png from data.json alone.

Marginalized TATT parameters from 3x2pt on TATT data (peak 1). Top: step-1 truth; bottom: the FLAMINGO-like
truth. Blue solid: default priors; orange dashed: the changed prior (top, b_TA in (0, 2); bottom, eta_1 and
eta_2 in (-10, 10)). Dotted: the input value.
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

PAR = [('roman_A1_1', r'$A_1$'), ('roman_A1_2', r'$\eta_1$'), ('roman_A2_1', r'$A_2$'), ('roman_A2_2', r'$\eta_2$'), ('roman_BTA_1', r'$b_{\rm TA}$')]
XLIM = {'roman_A1_1': (1, 4.6), 'roman_A1_2': (-0.6, 2), 'roman_A2_1': (-5, 5), 'roman_A2_2': (-10, 10), 'roman_BTA_1': (-2, 2)}
TICKS = {'roman_A1_1': (2, 3, 4), 'roman_A1_2': (0, 1), 'roman_A2_1': (-3, 0, 3), 'roman_A2_2': (-5, 0, 5), 'roman_BTA_1': (-1, 0, 1)}
ROWS = [('A1_3x2', 'C2_3x2', 'step-1 truth', r'$b_{\rm TA}$ in (0, 2)'), ('A2_3x2', 'C1_3x2', 'FLAMINGO-like', r'$\eta_1, \eta_2$ in ($-$10, 10)')]


def main():
    runs = json.load(open(os.path.join(HERE, 'data.json')))['runs']
    fig, axes = plt.subplots(2, 5, figsize=(7.0, 3.0), sharex='col', sharey=True, gridspec_kw={'hspace': 0.42, 'wspace': 0.08})
    for axr, (base, var, name, change) in zip(axes, ROWS):
        for ax, (p, lab) in zip(axr, PAR):
            ax.axvline(runs[base]['truth'][p], color='0.1', ls=':', lw=1.3)
            for r, kw in ((base, dict(color=BLUE, lw=2.0)), (var, dict(color=ORANGE, lw=1.5, ls='--'))):
                c = runs[r]['curves'][p]
                lo, hi = runs[r]['ranges'][p]
                x, y = np.array(c['x']), np.array(c['y'])
                ok = (x >= lo) & (x <= hi)
                x, y = x[ok], y[ok]
                # a posterior cut by its prior bound falls straight to zero there
                if y[0] > 0.02:
                    x, y = np.r_[lo, x], np.r_[0, y]
                if y[-1] > 0.02:
                    x, y = np.r_[x, hi], np.r_[y, 0]
                ax.plot(x, y, **kw)
            ax.set_xlim(*XLIM[p])
            ax.set_xticks(TICKS[p])
            ax.set_ylim(0, 1.08)
            ax.set_yticks([])
            ax.tick_params(labelsize=8, labelbottom=True)
        axr[-1].yaxis.set_label_position('right')
        axr[-1].set_ylabel(name, fontsize=9.5)
        axr[0].legend([Line2D([], [], color=BLUE, lw=2.0), Line2D([], [], color=ORANGE, lw=1.5, ls='--')], ['default priors', change],
                      ncol=2, fontsize=8.5, frameon=False, loc='lower left', bbox_to_anchor=(-0.03, 0.97), borderaxespad=0.1)
    for ax, (_, lab) in zip(axes[1], PAR):
        ax.set_xlabel(lab)
    fig.supylabel('posterior (peak 1)', x=0.09, fontsize=9.5)
    fig.savefig(os.path.join(HERE, NAME + '.pdf'))
    fig.savefig(os.path.join(HERE, NAME + '.png'), dpi=300)


if __name__ == '__main__':
    main()

"""Redraw proj_contours.pdf and .png from data.json alone, and the same figure split by data vector:
proj_contours_tatt (fit to the TATT data only) and proj_contours_flamingo (fit to the FLAMINGO data only).
Panels: 3x2pt, 2x2pt and cosmic shear, on the same axes.

TATT posteriors in Omega_m and S8 (68 and 95 percent): blue filled, fitted to its own best-fit data vector;
orange dashed, fitted to the FLAMINGO data. Circle and square: their means. Star: the best fit to the FLAMINGO
data. Dotted cross: the true cosmology, which is also the best fit to the TATT data.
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



def draw(data, tatt, flamingo, name):
    """One figure, a panel per probe, with the TATT-data fit, the FLAMINGO-data fit, or both."""
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.9), sharex=True, sharey=True, gridspec_kw={'wspace': 0.05})
    for ax, probe in zip(axes, ('3x2', '2x2', 'cs')):
        ax.axvline(data['truth'][0], color='0.1', ls=':', lw=1.1, zorder=3)
        ax.axhline(data['truth'][1], color='0.1', ls=':', lw=1.1, zorder=3)
        a, b = data['runs']['A2_' + probe], data['runs']['B_' + probe]
        if tatt:
            lv = sorted(a['levels'])
            ax.contourf(a['omegam'], a['S8'], a['P'], levels=lv + [1.01], colors=['#CFE3F0', '#8FBEDD'])
            ax.contour(a['omegam'], a['S8'], a['P'], levels=lv, colors=BLUE, linewidths=1.2)
            ax.plot(*a['mean'], 'o', color=BLUE, mec='white', ms=6.5, zorder=7)
        if flamingo:
            ax.contour(b['omegam'], b['S8'], b['P'], levels=sorted(b['levels']), colors='#B87A00', linewidths=1.7, linestyles='--')
            ax.plot(*b['mean'], 's', color=ORANGE, mec='black', mew=0.7, ms=5.5, zorder=6)
            ax.plot(*b['best'], '*', color='white', mec='black', mew=0.9, ms=10, zorder=5)
        ax.text(0.04, 0.05, 'cosmic shear' if probe == 'cs' else probe + 'pt', transform=ax.transAxes, fontsize=11)
        ax.set_xlabel(r'$\Omega_{\rm m}$')
    axes[0].set_ylabel(r'$S_8$')
    axes[0].set_xlim(0.268, 0.348)
    axes[0].set_ylim(0.778, 0.848)
    h = [Line2D([], [], color=BLUE, marker='o', mec='white', ms=6.5, lw=1.2),
         Line2D([], [], color='#B87A00', ls='--', lw=1.7, marker='s', mfc=ORANGE, mec='black', mew=0.7, ms=5.5),
         Line2D([], [], color='white', mec='black', marker='*', ls='', ms=10),
         Line2D([], [], color='0.1', ls=':', lw=1.1)]
    labels = ['TATT data: posterior, mean', 'FLAMINGO data: posterior, mean', 'FLAMINGO data: best fit', 'fiducial cosmology']
    keep = [0]*tatt + [1, 2]*flamingo + [3]*(not (tatt and flamingo))   # the note's caption names it in the combined figure
    fig.legend([h[i] for i in keep], [labels[i] for i in keep], ncol=len(keep),
               fontsize=8.5, frameon=False, loc='lower center', bbox_to_anchor=(0.5, 0.88), handlelength=2.6, columnspacing=1.2)
    fig.savefig(os.path.join(HERE, name + '.pdf'))
    fig.savefig(os.path.join(HERE, name + '.png'), dpi=300)
    plt.close(fig)


def main():
    data = json.load(open(os.path.join(HERE, 'data.json')))
    draw(data, True, True, NAME)
    draw(data, True, False, NAME + '_tatt')
    draw(data, False, True, NAME + '_flamingo')


if __name__ == '__main__':
    main()

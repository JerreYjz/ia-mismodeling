"""Redraw min_check.pdf and .png from data.json alone.

FoB = max(|mu_Om|, |mu_S8|) of the bounded minimizer (filled) against the linear Fisher shift (open)
for the 32 fits of steps 1 to 3 of the non-Limber ladder checked with it (non-Limber gamma_t and w).
Dotted: the 0.3 reference.

Run from any folder: python plot_min_check.py
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Figure style of the whole note: the shared plotting functions never
# change rcParams, so these lines set every font, tick and grid default.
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

NAMES = {'cs': 'cosmic shear', '2x2': '2x2pt', '3x2': '3x2pt'}
WIDTH, ROW = 3.5, 0.16          # one column [in]; height of one row [in]


def main():
    with open(os.path.join(HERE, 'data.json')) as f:
        data = json.load(f)
    fits = data['fits']
    # one row per fit, top to bottom, with an empty row between the steps
    y, pos = [], 0.0
    for i, q in enumerate(fits):
        if i and q['step'] != fits[i - 1]['step']:
            pos += 0.8
        y.append(pos)
        pos += 1.0
    fig, ax = plt.subplots(figsize=(WIDTH, ROW*(pos + 1.5)))
    ax.axvline(data['threshold'], color='0.1', ls=':', lw=1.1, zorder=1)
    for yi, q in zip(y, fits):
        ax.plot([q['fob_fisher'], q['fob_min']], [yi, yi], color='0.6', lw=1.0, zorder=2)
    ax.plot([q['fob_fisher'] for q in fits], y, 'o', ms=5.5, mfc='white', mec='#0072B2', mew=1.2, zorder=3,
            label='Fisher')
    ax.plot([q['fob_min'] for q in fits], y, 's', ms=3.6, color='#E69F00', zorder=4, label='minimizer')
    ax.set_yticks(y)
    ax.set_yticklabels([f"step {q['step']}, {NAMES[q['probe']]}, {q['model']}, {q['K0']:g}" for q in fits], fontsize=8)
    ax.set_ylim(pos - 0.3, -0.7)
    v = [q[k] for q in fits for k in ('fob_fisher', 'fob_min')]
    ax.set_xlim(min(0.1, min(v) - 0.03), max(0.4, max(v) + 0.04))
    ax.grid(False, axis='y')
    ax.set_xlabel('figure of bias')
    # above the panel, outside the data
    ax.legend(loc='lower left', bbox_to_anchor=(0.0, 1.01), ncol=2, frameon=False, borderaxespad=0.0, fontsize=8)
    fig.savefig(os.path.join(HERE, NAME + '.pdf'))
    fig.savefig(os.path.join(HERE, NAME + '.png'), dpi=300)
    plt.close(fig)


if __name__ == '__main__':
    main()

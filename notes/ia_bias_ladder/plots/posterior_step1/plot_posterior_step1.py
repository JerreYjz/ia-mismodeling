"""(Omega_m, S_8) posterior of NLA and TATT (linear bias) fitted to the TATT
data vector of step 1, for cosmic shear, 2x2pt and 3x2pt at the cut of each
run: 68% and 95% contours of the smoothed weighted histogram, the posterior
means and the truth. PROVISIONAL: the chains are not converged (R-1 0.04 to
0.09 against 0.01), and the figure is redrawn after the rerun.

Run from any folder: python plot_posterior_step1.py
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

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

# The IA models keep the encoding of every note: TATT blue, filled and
# thick; NLA orange, unfilled and thin, so they stay apart in grayscale.
MODEL_STYLE = {
    'TATT': {'color': '#0072B2', 'lw': 1.8, 'marker': 'o'},
    'NLA': {'color': '#E69F00', 'lw': 1.2, 'marker': 's'},
}
TRUTH_STYLE = {'marker': '*', 'ms': 9, 'mfc': 'black', 'mec': 'white', 'mew': 0.5, 'ls': 'none'}
PROBE_LABEL = {'cs': 'cosmic shear', '2x2': '2x2pt', '3x2': '3x2pt'}
# two columns of a two-column paper [in]; the panel height [in]
WIDTH, HEIGHT = 7.0, 2.5
CORNERS = ('upper left', 'upper right', 'lower left', 'lower right')
TEXT_AT = {'upper left': (0.04, 0.95, 'left', 'top'), 'upper right': (0.96, 0.95, 'right', 'top'),
           'lower left': (0.04, 0.05, 'left', 'bottom'), 'lower right': (0.96, 0.05, 'right', 'bottom')}


def data_points(ax):
    '''Every drawn contour vertex and marker of a panel, in display coordinates.'''
    pts = []
    for c in ax.collections:
        for p in c.get_paths():
            pts.append(ax.transData.transform(p.vertices))
    for ln in ax.lines:
        xy = np.column_stack(ln.get_data())
        pts.append(ax.transData.transform(xy))
    return np.vstack(pts)


def touches(artist, pts, fig, pad=2.0):
    '''True if the artist's box (grown by pad pixels) contains a data point.'''
    bb = artist.get_window_extent(fig.canvas.get_renderer()).expanded(1, 1).padded(pad)
    return bool(np.any((pts[:, 0] > bb.x0) & (pts[:, 0] < bb.x1) & (pts[:, 1] > bb.y0) & (pts[:, 1] < bb.y1)))


def place_text(ax, fig, text, taken):
    '''Put the panel label in the first free corner that touches no data.'''
    pts = data_points(ax)
    for corner in CORNERS:
        if corner in taken:
            continue
        x, y, ha, va = TEXT_AT[corner]
        t = ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=8)
        fig.canvas.draw()
        if not touches(t, pts, fig):
            return corner
        t.remove()
    raise RuntimeError(f'no free corner for the label {text!r}')


def main():
    with open(os.path.join(HERE, 'data.json')) as f:
        D = json.load(f)
    T = D['truth']
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, HEIGHT))
    for ax, (probe, P) in zip(axes, D['probes'].items()):
        for m in ('NLA', 'TATT'):
            st, R = MODEL_STYLE[m], P[m]
            x, y, h = np.array(R['x']), np.array(R['y']), np.array(R['density'])
            lev = R['levels'] + [h.max()*1.01]
            if m == 'TATT':
                ax.contourf(x, y, h, levels=lev, colors=[st['color']], alpha=0.0)
                ax.contourf(x, y, h, levels=lev[:2], colors=[st['color']], alpha=0.25)
                ax.contourf(x, y, h, levels=lev[1:], colors=[st['color']], alpha=0.55)
            ax.contour(x, y, h, levels=R['levels'], colors=[st['color']],
                       linewidths=st['lw'], linestyles=['--', '-'])
            ax.plot(*R['mean'], marker=st['marker'], ms=4.5, mfc=st['color'], mec='black', mew=0.5, ls='none')
        ax.plot(T['omegam'], T['S8'], **TRUTH_STYLE)
        ax.set_xlim(P['xrange'])
        ax.set_ylim(P['yrange'])
        ax.set_xlabel(r'$\Omega_{\rm m}$')
        ax.tick_params(labelsize=7)
        ax.locator_params(nbins=4)
    axes[0].set_ylabel(r'$S_8$')
    fig.tight_layout(w_pad=0.8, rect=(0, 0, 1, 0.84))
    fig.canvas.draw()
    handles = [(Patch(fc=MODEL_STYLE['TATT']['color'], alpha=0.55, ec=MODEL_STYLE['TATT']['color'])),
               Line2D([], [], color=MODEL_STYLE['NLA']['color'], lw=MODEL_STYLE['NLA']['lw']),
               Line2D([], [], **TRUTH_STYLE)]
    for ax, probe in zip(axes, D['probes']):
        place_text(ax, fig, PROBE_LABEL[probe], [])
    # the legend sits above the panels, outside every data region
    fig.legend(handles, ['TATT', 'NLA', 'truth'], loc='upper center', bbox_to_anchor=(0.5, 0.925),
               ncol=3, fontsize=8, frameon=False, handlelength=1.6, columnspacing=2.0)
    fig.text(0.5, 0.985, 'PROVISIONAL: chains not converged (R$-$1 = 0.04 to 0.09); may change after the rerun',
             ha='center', va='top', color='#D55E00', fontsize=8.5, fontweight='bold')
    fig.savefig(os.path.join(HERE, f'{NAME}.pdf'))
    fig.savefig(os.path.join(HERE, f'{NAME}.png'), dpi=300)
    print('wrote', NAME)


if __name__ == '__main__':
    main()

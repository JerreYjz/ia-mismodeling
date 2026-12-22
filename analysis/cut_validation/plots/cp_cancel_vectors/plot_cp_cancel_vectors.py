"""Bias cancellation drawn as a walk in the (Omega_m, S8) plane.

Columns: NLA and TATT in cosmic shear and in 3x2pt (gamma_t at 0.3); rows:
the xi_+- cut K0 = 0.25 (the reliable cut) and K0 = 0.4. Truth CP, every
parameter free, CMB prior, shifts in units of sigma. Each colored arrow is
the shift one piece of the model error causes alone (linear, the pieces of
plot_cp_cancel_signed.py), drawn tip to tail in the order amplitude, GI
(k < 0.06, 0.06 to 0.3, > 0.3 h/Mpc), II E+B (same ranges). Gray: the
remainder (snapshot interpolation of the tent base) that closes the walk on
the step-2 Fisher total, the black arrow from the origin. Dotted circle: the
0.3 sigma threshold. A walk that leaves the circle and returns is a
cancellation.
Run from any folder: python plot_cp_cancel_vectors.py
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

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

# The pieces keep the encoding of plot_cp_cancel_signed.py: color by
# spectrum, line style and width by range of k.
PIECE_STYLE = {
    'z|amplitude': dict(color='#009E73', lw=1.6, ls='-', label=r'amplitude ($A_1$, $\eta_1$)'),
    'GI|0|0.06': dict(color='#0072B2', lw=1.0, ls=':', label=r'GI, $k<0.06$'),
    'GI|0.06|0.3': dict(color='#0072B2', lw=1.1, ls='-', label=r'GI, 0.06 to 0.3'),
    'GI|0.3|inf': dict(color='#0072B2', lw=1.0, ls='--', label=r'GI, $k>0.3$'),
    'II|0|0.06': dict(color='#D55E00', lw=1.2, ls=':', label=r'II E+B, $k<0.06$'),
    'II|0.06|0.3': dict(color='#D55E00', lw=1.4, ls='-', label=r'II E+B, 0.06 to 0.3'),
    'II|0.3|inf': dict(color='#D55E00', lw=1.2, ls='--', label=r'II E+B, $k>0.3$'),
}
TOTAL_STYLE = dict(color='black', lw=2.0, ls='-', label='total (Fisher)')
REMAINDER_STYLE = dict(color='0.55', lw=0.9, ls='-', label='remainder')
THRESHOLD_STYLE = {'color': '0.1', 'ls': ':', 'lw': 1.0}
MODEL_NAME = {'NLA': 'NLA', 'TATT': 'TATT'}
PROBE_NAME = {'cs': 'cosmic shear', '3x2': '3x2pt'}
# arrow heads are drawn only on vectors longer than this [sigma]
MIN_HEAD = 0.04
# head size [pt]
HEAD = 7.0


def arrow(ax, start, end, st, z=3):
    '''A straight segment from start to end in the style st, with a solid
    head at end when the segment is long enough to carry one.'''
    ax.plot([start[0], end[0]], [start[1], end[1]], color=st['color'], lw=st['lw'],
            ls=st['ls'], solid_capstyle='butt', zorder=z)
    if np.hypot(end[0] - start[0], end[1] - start[1]) > MIN_HEAD:
        ax.annotate('', xy=end, xytext=start, zorder=z,
                    arrowprops=dict(arrowstyle='-|>', color=st['color'], lw=0.0,
                                    mutation_scale=HEAD, shrinkA=0, shrinkB=0,
                                    # the head alone: the shaft is the line above
                                    patchA=None, patchB=None, linestyle='-'))


def walk(panel, order):
    '''Vertices of the tip-to-tail walk: origin, after each piece, after the
    remainder (= the total).'''
    pts = [np.zeros(2)]
    for q in order:
        pts.append(pts[-1] + np.asarray(panel['pieces'][q], dtype=float))
    pts.append(pts[-1] + np.asarray(panel['remainder'], dtype=float))
    return np.array(pts)


def row_box(walk_list, r, pad=0.08):
    '''A square (x0, x1, y0, y1) holding every walk vertex and the circle of
    radius r about the origin, padded by pad of its side.'''
    pts = np.vstack(walk_list + [np.array([[-r, -r], [r, r]])])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    c, half = 0.5*(lo + hi), 0.5*(hi - lo).max()*(1 + 2*pad)
    return c[0] - half, c[0] + half, c[1] - half, c[1] + half


def check_clear(fig, artists):
    '''Raise when two of the given text artists (legend, titles, row labels)
    overlap, or one of them overlaps an axes it does not belong to.'''
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    boxes = [a.get_window_extent(r) for a in artists]
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i].overlaps(boxes[j]):
                raise RuntimeError(f'{NAME}: text artists {i} and {j} overlap')
    for b in boxes:
        for ax in fig.axes:
            if b.overlaps(ax.get_window_extent(r)):
                raise RuntimeError(f'{NAME}: a label overlaps a panel')


def draw(data):
    order = data['order']
    cols = [(p, m) for p in data['probes'] for m in data['models']]
    cuts = data['cuts']
    walks = {k: walk(v, order) for k, v in data['panels'].items()}
    fig, axes = plt.subplots(len(cuts), len(cols), figsize=(7.0, 3.9),
                             gridspec_kw={'hspace': 0.18, 'wspace': 0.08})
    for i, cut in enumerate(cuts):
        for j, (p, m) in enumerate(cols):
            ax = axes[i, j]
            panel = data['panels'][f'{p}|{m}|{cut}']
            W = walks[f'{p}|{m}|{cut}']
            ax.add_patch(Circle((0, 0), data['threshold'], fill=False, **THRESHOLD_STYLE))
            ax.axhline(0.0, color='0.8', lw=0.5, zorder=0)
            ax.axvline(0.0, color='0.8', lw=0.5, zorder=0)
            for n, q in enumerate(order):
                arrow(ax, W[n], W[n + 1], PIECE_STYLE[q])
            arrow(ax, W[-2], W[-1], REMAINDER_STYLE)
            arrow(ax, np.zeros(2), np.asarray(panel['total']), TOTAL_STYLE, z=5)
            ax.set_aspect('equal')
            ax.grid(False)
        # one square range per row, fitted to that row's walks and the circle,
        # so the arrows of a row compare directly; the circle is the scale
        # shared between the rows
        x0, x1, y0, y1 = row_box([walks[f'{p}|{m}|{cut}'] for p, m in cols], data['threshold'])
        for j, ax in enumerate(axes[i]):
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
            if j > 0:
                ax.tick_params(labelleft=False)
    texts = []
    for j, (p, m) in enumerate(cols):
        texts.append(axes[0, j].set_title(f'{MODEL_NAME[m]}, {PROBE_NAME[p]}', fontsize=8.5))
        axes[-1, j].set_xlabel(r'$\Delta\Omega_{\rm m}/\sigma$')
    for i, cut in enumerate(cuts):
        axes[i, 0].set_ylabel(r'$\Delta S_8/\sigma$')
        pos = axes[i, -1].get_position()
        texts.append(fig.text(pos.x1 + 0.012, 0.5*(pos.y0 + pos.y1), rf'$K_0 = {cut}$',
                              rotation=270, ha='left', va='center', fontsize=9))
    h = [Line2D([], [], color=TOTAL_STYLE['color'], lw=TOTAL_STYLE['lw'])]
    h += [Line2D([], [], color=st['color'], lw=st['lw'], ls=st['ls']) for st in PIECE_STYLE.values()]
    h += [Line2D([], [], color=REMAINDER_STYLE['color'], lw=REMAINDER_STYLE['lw']),
          Line2D([], [], **THRESHOLD_STYLE)]
    lab = [TOTAL_STYLE['label']] + [st['label'] for st in PIECE_STYLE.values()]
    lab += [REMAINDER_STYLE['label'], r'$0.3\sigma$']
    fig.canvas.draw()
    top = max(t.get_window_extent(fig.canvas.get_renderer()).y1 for t in texts[:len(cols)])
    leg = fig.legend(h, lab, loc='lower center', ncol=5, frameon=False, fontsize=7.5,
                     handlelength=2.6, columnspacing=1.0,
                     bbox_to_anchor=(0.5, top/fig.bbox.height + 0.01))
    check_clear(fig, [leg] + texts)
    return fig


def main():
    with open(os.path.join(HERE, 'data.json')) as f:
        data = json.load(f)
    fig = draw(data)
    fig.savefig(os.path.join(HERE, NAME + '.pdf'))
    fig.savefig(os.path.join(HERE, NAME + '.png'), dpi=300)
    plt.close(fig)


if __name__ == '__main__':
    main()

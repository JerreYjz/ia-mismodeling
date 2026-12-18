"""Redraw shifts_step3.png (and .pdf with --pdf) from data.json alone.

Step 3 of the IA bias ladder rerun with CAMB (FLAMINGO IA, nonlinear galaxy bias), NLA and TATT only:
four quantities in a 2x2 layout, each a stack of the two probes against the cut K0 of the varied probe:
  top     the signed shifts mu_Om and mu_S8 in posterior sigma (linear Fisher shift)
  bottom  their 2D distance, and the chi2 with the cosmology at the truth and the IA and b2 parameters fitted
Gray band with dashed edges: +-0.3 (0 to 0.3 for the distance). The chi2 axis stops at 5, with dashed lines
at 0.2 and 2: lines above 5 leave the panels at the top. No other value is cut off.

Run from any folder: python plot_shifts_step3.py [--pdf]
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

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

# The IA models keep one encoding in every note: color, line width and
# marker, so they stay apart in grayscale.
MODEL_STYLE = {
    'TATT': {'color': '#0072B2', 'lw': 2.2, 'marker': 'o'},
    'NLA': {'color': '#E69F00', 'lw': 1.5, 'marker': 's'},
    'HMc': {'color': '#CC79A7', 'lw': 1.1, 'marker': 'D'},
}
# marker size [pt]
MARKER_SIZE = 3.6
# dash and gap lengths [pt]; matplotlib scales a dash pattern by the line
# width, so dividing by it keeps the dashes visible on the thinnest line
DASH = (4.5, 2.5)

# Variants of a model: base solid with filled markers; z dashed with open
# markers; zp dash-dot with open triangles (dash and gap lengths in pt).
VARIANT = {'base': {'ls': None, 'open': False, 'marker': None},
           'z': {'ls': (4.5, 2.5), 'open': True, 'marker': None},
           'zp': {'ls': (5.0, 1.8, 1.2, 1.8), 'open': True, 'marker': '^'}}


def line_style(model, variant):
    '''Plot keywords for a model family (NLA, TATT) and a variant (base, z, zp).'''
    st, v = MODEL_STYLE[model], VARIANT[variant]
    ls = '-' if v['ls'] is None else (0, tuple(q/st['lw'] for q in v['ls']))
    return {'color': st['color'], 'lw': st['lw'], 'ls': ls, 'marker': v['marker'] or st['marker'],
            'ms': MARKER_SIZE, 'mfc': 'white' if v['open'] else st['color'], 'mec': st['color']}


def as_array(values):
    '''A list of numbers and None as a float array, NaN (a gap) for None.'''
    return np.array([np.nan if v is None else float(v) for v in values])


def line_points(ax):
    '''Display coordinates of points densely sampled along every line drawn
    in ax (reference lines included), inside the axes only.

    Each line's own transform maps its data to the display (an axhline keeps
    x in axes units), and segments are sampled in display space, where a
    segment is straight on any axis scale.'''
    box = ax.get_window_extent()
    pts = [np.zeros((0, 2))]
    for line in ax.get_lines():
        xy = np.column_stack([np.asarray(v, dtype=float) for v in line.get_data()])
        if len(xy) == 0:
            continue
        disp = line.get_transform().transform(xy)
        ok = np.all(np.isfinite(disp), axis=1)
        pts.append(disp[ok])
        t = np.linspace(0.0, 1.0, 60)[:, None]
        for i in range(len(disp) - 1):
            if ok[i] and ok[i + 1]:
                pts.append(disp[i] + t*(disp[i + 1] - disp[i]))
    for coll in ax.collections:   # error bars and scatter points
        for path in coll.get_paths():
            v = coll.get_transform().transform(path.vertices) if len(path.vertices) else path.vertices
            if len(v):
                pts.append(v[np.all(np.isfinite(v), axis=1)])
    pts = np.vstack(pts)
    inside = ((pts[:, 0] >= box.x0) & (pts[:, 0] <= box.x1)
              & (pts[:, 1] >= box.y0) & (pts[:, 1] <= box.y1))
    return pts[inside]


def touches_lines(box, axes):
    '''True when a display box, padded by 3% / 8%, contains a drawn point.'''
    padded = box.expanded(1.03, 1.08)
    for ax in axes:
        pts = line_points(ax)
        hit = ((pts[:, 0] > padded.x0) & (pts[:, 0] < padded.x1)
               & (pts[:, 1] > padded.y0) & (pts[:, 1] < padded.y1))
        if np.any(hit):
            return True
    return False


def check_clear(fig, axes, artists):
    '''Raise when a legend or text touches a drawn line or another artist.'''
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [a.get_window_extent(renderer) for a in artists]
    for box, artist in zip(boxes, artists):
        if touches_lines(box, axes):
            raise RuntimeError(f'{NAME}: {type(artist).__name__} touches a line')
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i].overlaps(boxes[j]):
                raise RuntimeError(f'{NAME}: artists {i} and {j} overlap')


def shared_ylabel(fig, axes, text, pad_pt=4.0, fontsize=11):
    '''One y label for a stack of panels, placed left of the widest y tick
    label (measured after drawing), so it can never overlap a tick label.'''
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    left = min(t.get_window_extent(renderer).x0 for ax in axes
               for t in ax.get_yticklabels() if t.get_text() and t.get_visible())
    x = (left - pad_pt*fig.dpi/72.0)/fig.bbox.width
    top = axes[0].get_position().y1
    bottom = axes[-1].get_position().y0
    return fig.text(x, 0.5*(top + bottom), text, rotation=90, ha='right', va='center',
                    fontsize=fontsize)


# references: dashed lines, their y tick labels in the same color; +-0.3 also as a shaded band
REF = '#B22222'
BAND_STYLE = {'color': '0.88', 'lw': 0, 'zorder': 0}
EDGE_STYLE = {'color': REF, 'ls': (0, (5, 3)), 'lw': 1.0, 'zorder': 1.5}
NAMES = {'cs': 'cosmic shear', '2x2': '2x2pt', '3x2': '3x2pt'}
LINES = [('NLA', 'base', 'NLA'), ('TATT', 'base', 'TATT')]
# quantity, y label, y range, y ticks, reference lines, shaded band (None: no band)
SHIFT_AXIS = ((-0.55, 0.85), (-0.3, 0, 0.3, 0.6), (-0.3, 0.3), (-0.3, 0.3))
QUANTITIES = [
    ('mu_om', r'$\mu_{\Omega_m}$ [$\sigma$]', *SHIFT_AXIS),
    ('mu_s8', r'$\mu_{S_8}$ [$\sigma$]', *SHIFT_AXIS),
    ('d2d', r'2D distance in $(\Omega_m, S_8)$', (-0.06, 1.0), (0, 0.3, 0.6, 0.9), (0.3,), (0.0, 0.3)),
    ('chi2', r'$\chi^2$', (-0.25, 5.0), (0.2, 1, 2, 3, 4, 5), (0.2, 2), None)]
# quantities whose values may run off the top of the panel
CUT_AT_TOP = ('chi2',)


def draw_stack(axes, data, quantity, ylim, ticks, refs, band):
    '''One quantity for the three probes, one panel each.'''
    x = as_array(data['x'])
    for ax, panel in zip(axes, data['panels']):
        if band:
            ax.axhspan(*band, **BAND_STYLE)
        for ref in refs:
            ax.axhline(ref, **EDGE_STYLE)
        ax.axhline(0.0, color='0.6', lw=0.6, zorder=1)
        for fam, var, name in LINES:
            y = as_array(panel[quantity][name])
            if np.nanmin(y) < ylim[0] or (np.nanmax(y) > ylim[1] and quantity not in CUT_AT_TOP):
                raise RuntimeError(f'{NAME}: {quantity} of {name} leaves the y range')
            # the line may run off the top; markers are drawn whole, only for values inside the range
            z, st = 3 if fam == 'TATT' else 2.5, line_style(fam, var)
            ax.plot(x, y, zorder=z, **dict(st, marker=''))
            ax.plot(x, np.where(y <= ylim[1], y, np.nan), zorder=z, clip_on=False, **dict(st, ls=''))
        ax.grid(False)
        ax.set_xlim(0.02, 0.63)
        ax.set_xticks(np.arange(1, 7)/10)
        ax.set_ylim(*ylim)
        ax.set_yticks(ticks)
        ax.set_yticklabels([f'{t:g}'.replace('-', '−') for t in ticks])
        for t, label in zip(ticks, ax.get_yticklabels()):
            if t in refs:
                label.set_color(REF)
        ax.tick_params(labelsize=8, labelbottom=ax is axes[-1])
        ax.yaxis.set_label_position('right')
        ax.set_ylabel(NAMES[panel['probe']], rotation=90, fontsize=9, labelpad=5)
    axes[-1].set_xlabel(r'$K_0$ of the varied cut [$h\,\mathrm{Mpc}^{-1}$]', fontsize=9.5)


def draw(data):
    n = len(data['panels'])
    fig = plt.figure(figsize=(7.1, 5.4))
    outer = fig.add_gridspec(2, 2, hspace=0.25, wspace=0.34)
    stacks = []
    for spec, (q, label, ylim, ticks, refs, band) in zip(outer, QUANTITIES):
        inner = spec.subgridspec(n, 1, hspace=0.08)
        axes = [fig.add_subplot(inner[i]) for i in range(n)]
        draw_stack(axes, data, q, ylim, ticks, refs, band)
        stacks.append((axes, label))
    handles = [Line2D([], [], **line_style(f, v)) for f, v, _ in LINES]
    leg = stacks[0][0][0].legend(handles, [m for _, _, m in LINES], loc='lower left', bbox_to_anchor=(0.0, 1.03),
                                 ncol=2, frameon=False, borderaxespad=0.0, fontsize=9)
    check_clear(fig, [a for axes, _ in stacks for a in axes], [leg])
    for axes, label in stacks:
        shared_ylabel(fig, axes, label)
    return fig


def main():
    with open(os.path.join(HERE, 'data.json')) as f:
        data = json.load(f)
    fig = draw(data)
    fig.savefig(os.path.join(HERE, NAME + '.png'), dpi=300)
    if '--pdf' in sys.argv[1:]:
        fig.savefig(os.path.join(HERE, NAME + '.pdf'))
    plt.close(fig)


if __name__ == '__main__':
    main()

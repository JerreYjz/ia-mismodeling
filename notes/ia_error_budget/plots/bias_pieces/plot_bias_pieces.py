"""Where the bias comes from: the signed shift each piece of the model error causes alone.

Stitched FLAMINGO truth, every parameter free, CMB prior, Fisher-only shift
of (Omega_m, S8) in units of the marginalized errors. The model error
1 - P^model/P^truth is split into seven pieces whose shifts add up to the
total: the part a change of A1 and eta1 would absorb (amplitude, black),
then GI (blue) and II (vermillion, E plus TATT's B modes) in three k ranges,
k < 0.06 (dotted, down triangles), 0.06 to 0.3 (solid, circles) and above
0.3 h/Mpc (dashed, up triangles). Pieces of opposite sign cancel; the total
is not drawn. Columns: the Omega_m and S8 shifts. Rows: cosmic shear and
3x2pt (gamma_t at 0.5, w at 0.2), NLA and TATT. Dotted: +-0.3.

Run from any folder: python plot_<name>.py"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerTuple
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
# thresholds and references: thin, black, dotted, no legend entry
THRESHOLD_STYLE = {'color': '0.1', 'ls': ':', 'lw': 1.1}
# one column of a two-column paper [in]; the height of one stacked panel [in]
WIDTH = 3.5
PANEL_HEIGHT = 1.2
# the legend corners tried in order, then the y headroom grown in steps of
# HEADROOM_STEP (fraction of the range) at most HEADROOM_TRIES times
CORNERS = ('upper left', 'upper right', 'lower right', 'lower left', 'upper center')
HEADROOM_STEP = 0.08
HEADROOM_TRIES = 12


def line_style(model, variant):
    '''Plot keywords for a model: the base variant solid with filled
    markers, the other variant dashed with open markers.'''
    st = MODEL_STYLE[model]
    dashed = variant != 'base'
    ls = (0, (DASH[0]/st['lw'], DASH[1]/st['lw'])) if dashed else '-'
    return {'color': st['color'], 'lw': st['lw'], 'ls': ls, 'marker': st['marker'],
            'ms': MARKER_SIZE, 'mfc': 'white' if dashed else st['color'], 'mec': st['color']}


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


def place_legend(fig, ax, handles, labels, axes, others=(), above_ncol=2,
                 max_headroom=HEADROOM_TRIES, **kw):
    '''Put the legend where it touches no line and none of the artists in
    others, trying in order: the corners of ax; above ax, outside the panel,
    in above_ncol columns (the usual home in short stacked panels); the
    corners again while the top of the y range grows by the least amount,
    at most max_headroom steps. Raise when nothing works.'''
    def clear(leg):
        try:
            check_clear(fig, axes, [leg, *others])
            return True
        except RuntimeError:
            leg.remove()
            return False

    for loc in CORNERS:
        leg = ax.legend(handles, labels, loc=loc, frameon=False, **kw)
        if clear(leg):
            return leg
    leg = ax.legend(handles, labels, loc='lower left', bbox_to_anchor=(0.0, 1.02),
                    ncol=above_ncol, frameon=False, borderaxespad=0.0, **kw)
    if clear(leg):
        return leg
    lo, hi = ax.get_ylim()
    for attempt in range(1, max_headroom + 1):
        ax.set_ylim(lo, hi + attempt*HEADROOM_STEP*(hi - lo))
        for loc in CORNERS:
            leg = ax.legend(handles, labels, loc=loc, frameon=False, **kw)
            if clear(leg):
                return leg
    ax.set_ylim(lo, hi)
    raise RuntimeError(f'{NAME}: no legend position clears the data')


def trim_top_tick(axes, margin=0.04):
    '''In a stack of panels sharing y, drop the labeled y ticks within margin
    (fraction of the range) of the top, so the top label of one panel never
    collides with the bottom label of the panel above. Call after the final
    set_ylim. Linear axes only.'''
    lo, hi = axes[0].get_ylim()
    ticks = [t for t in axes[0].get_yticks() if lo - 1e-12 <= t <= hi - margin*(hi - lo)]
    for ax in axes:
        ax.set_yticks(ticks)
        ax.set_ylim(lo, hi)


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


COMP = {'amplitude': dict(color='0.15', lw=1.1, ls='-', marker='x', ms=4.0, label=r'amplitude ($A_1$, $\eta_1$)')}
RANGE_STYLE = {'0|0.06': dict(ls=(0, (1.2, 1.2)), marker='v'), '0.06|0.3': dict(ls='-', marker='o'),
               '0.3|inf': dict(ls=(0, (4, 1.8)), marker='^')}
RANGE_NAME = {'0|0.06': r'$k < 0.06$', '0.06|0.3': '0.06 to 0.3', '0.3|inf': r'$k > 0.3$'}
SPEC = {'GI': dict(color='#0072B2', lw=1.4), 'II': dict(color='#D55E00', lw=1.4)}
PANEL = {'cs': 'cosmic shear', '3x2 gt0.5': r'3x2pt, $\gamma_t$ 0.5'}


def style(p):
    if p in COMP:
        st = dict(COMP[p])
        st.pop('label')
        return st
    X, lo, hi = p.split('|')
    return dict(color=SPEC[X]['color'], lw=SPEC[X]['lw'], ms=3.2, mfc='white' if X == 'II' else SPEC[X]['color'],
                mec=SPEC[X]['color'], **RANGE_STYLE[f'{lo}|{hi}'])


def draw(data):
    K = as_array(data['K0'])
    panels = [(su, m) for su in data['setups'] for m in data['models']]
    fig, axes = plt.subplots(len(panels), 2, figsize=(7.0, len(panels)*PANEL_HEIGHT + 1.0), sharex=True,
                             sharey=True, gridspec_kw={'hspace': 0.08, 'wspace': 0.06})
    top = 0.0
    for r, (su, m) in enumerate(panels):
        L = data['lines'][f'{su}|{m}']
        for c in range(2):
            ax = axes[r, c]
            for t in (data['threshold'], -data['threshold']):
                ax.axhline(t, **THRESHOLD_STYLE)
            ax.axhline(0.0, color='0.6', lw=0.6)
            for p in data['pieces']:
                y = np.array([np.nan if v is None else v[c] for v in L[p]['mu']])
                top = max(top, np.nanmax(np.abs(y)))
                ax.plot(K, y, clip_on=False, **style(p))
            ax.grid(False, axis='x')
        axes[r, 1].yaxis.set_label_position('right')
        axes[r, 1].set_ylabel(f'{PANEL[su]}\n{m}', fontsize=7.5, labelpad=6)
    lim = 1.08*max(top, data['threshold'])
    axes[0, 0].set_ylim(-lim, lim)
    axes[0, 0].set_title(r'$\Delta\Omega_{\rm m}/\sigma$', fontsize=10)
    axes[0, 1].set_title(r'$\Delta S_8/\sigma$', fontsize=10)
    for ax in axes[-1]:
        ax.set_xlabel(r'$K_0$ of the $\xi_\pm$ cut [$h\,\mathrm{Mpc}^{-1}$]')
        ax.set_xlim(0.13, 0.62)
    h = [Line2D([], [], **style('amplitude'))]
    lab = [COMP['amplitude']['label']]
    for X in ('GI', 'II'):
        for rr in RANGE_STYLE:
            h.append(Line2D([], [], **style(f'{X}|{rr}')))
            lab.append(f'{X}, {RANGE_NAME[rr]}')
    leg = fig.legend(h, lab, loc='lower center', bbox_to_anchor=(0.5, axes[0, 0].get_position().y1 + 0.035),
                     ncol=4, frameon=False, fontsize=7.5, handlelength=2.6, columnspacing=1.2)
    shared_ylabel(fig, list(axes[:, 0]), 'shift of one piece [$\\sigma$]')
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

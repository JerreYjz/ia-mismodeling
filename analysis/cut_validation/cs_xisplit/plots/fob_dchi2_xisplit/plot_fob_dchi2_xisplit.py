"""Figure of bias and Delta chi2 of cosmic shear with xi_+ and xi_- fitted together and apart, from data.json alone.

Roman cosmic shear with a CMB prior, truth S1D, every parameter free, Fisher-only shift of (Omega_m, S8) with flat
priors as Gaussians. Rows: NLA, TATT. Left: figure of bias (dotted: 0.3). Right: Delta chi2 of the best-fitting IA
model against the truth (log scale; thin grey line: 0.2). Solid: xi_+ and xi_- together; dashed: xi_+ alone;
dotted: xi_- alone. Each is its own fit, with its own nuisance and IA parameters, inside the same K0 cut.
Run from any folder: python plot_<name>.py"""
import json
import os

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


VARIANTS = {'both': (r'$\xi_+$ and $\xi_-$', '-'), 'plus': (r'$\xi_+$ alone', (0, (4, 2))), 'minus': (r'$\xi_-$ alone', (0, (1, 1.5)))}
COLS = [('fob', 'figure of bias'), ('dchi2', r'$\Delta\chi^2$')]
FOB_MAX = 1.1
# reference level of Delta chi2: a thin grey line, no legend entry
DCHI2_REF = 0.2
DCHI2_REF_STYLE = {'color': '0.6', 'ls': '-', 'lw': 0.6}


def draw(data):
    models = data['models']
    fig, axes = plt.subplots(len(models), 2, figsize=(7.0, 2.0*len(models)), sharex=True, sharey='col',
                             gridspec_kw={'hspace': 0.35, 'wspace': 0.32})
    K = as_array(data['K0'])
    dch = [v for q in data['lines'].values() for v in q['dchi2'] if v is not None]
    for row, m in enumerate(models):
        for col, (qty, ylab) in enumerate(COLS):
            ax = axes[row, col]
            ax.axhline(data['threshold'] if qty == 'fob' else DCHI2_REF,
                       **(THRESHOLD_STYLE if qty == 'fob' else DCHI2_REF_STYLE))
            for v in data['variants']:
                st = MODEL_STYLE[m]
                ax.plot(K, as_array(data['lines'][f'{m}|{v}'][qty]), color=st['color'], lw=st['lw'],
                        ls=VARIANTS[v][1], marker=st['marker'], ms=MARKER_SIZE,
                        mfc=st['color'] if v == data['variants'][0] else 'white', mec=st['color'])
            if qty == 'fob':
                ax.set_ylim(0, FOB_MAX)
                ax.set_yticks([0.0, 0.3, 0.6, 0.9])
            else:
                ax.set_yscale('log')
                ax.set_ylim(0.5*min(dch), 2.0*max(dch))
            ax.grid(False, axis='x')
            if row == len(models) - 1:
                ax.set_xlabel(r'$K_0$ of the $\xi_\pm$ cut [$h\,\mathrm{Mpc}^{-1}$]')
            ax.set_xlim(0.18, 0.62)
            ax.set_xticks([0.2, 0.3, 0.4, 0.5, 0.6], ['.2', '.3', '.4', '.5', '.6'])
    # one title per row, centred over its panels
    titles = []
    for row, m in enumerate(models):
        left, right = axes[row, 0].get_position(), axes[row, -1].get_position()
        titles.append(fig.text(0.5*(left.x0 + right.x1), left.y1 + 0.015, 'cosmic shear, truth S1D, ' + m, ha='center',
                               va='bottom', fontsize=9))
    # legend: line style only (gray), the color is the row's model
    h = [Line2D([], [], color='0.3', lw=1.5, ls=VARIANTS[v][1]) for v in data['variants']]
    leg = fig.legend(h, [VARIANTS[v][0] for v in data['variants']], loc='lower center',
                     bbox_to_anchor=(0.5, axes[0, 0].get_position().y1 + 0.07), ncol=len(h), frameon=False, fontsize=8)
    for ax in axes.flat:                 # one y label per panel: a shared one would cross the row titles
        ax.set_ylabel(COLS[0][1] if ax in axes[:, 0] else COLS[1][1])
    check_clear(fig, list(axes.flat), [leg, *titles])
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

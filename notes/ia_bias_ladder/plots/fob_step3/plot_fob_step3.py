"""FoB = max(|mu_Om|, |mu_S8|) of NLA, TATT and their z (one amplitude per
source bin) and zp (per bin times a shared power law) variants, step 3 of the
IA bias ladder: the data carry FLAMINGO's IA and its measured scale-dependent
galaxy bias on the dark matter (gm = b_gm P_dd, gg = b_gg^2 P_dd + RSD,
gI = b_gI P_dI^F, GI = P_dI^F; analysis/cut_validation/flam_nlb_test/
make_fid_dv.py), the models cosmolike's one-loop bias (b2 free per lens bin).
Against the cut K0 of the varied probe: cosmic shear (xi_+- cut; no galaxy
term, the step-2 rerun), 2x2pt (gamma_t cut, w at 0.2) and 3x2pt (xi_+- cut,
gamma_t at 0.2). Fisher linear shift. Same layout as the step-2 figure
fob_flam_linb_dd. Values above the y range are drawn at its top and written in
the panel.

Run from any folder: python plot_fob_step3.py
"""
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


YMAX = 0.6                       # the largest FoB is 0.48; the cut decisions sit near 0.3
YTICKS = [0.0, 0.2, 0.4]
NAMES = {'cs': 'cosmic shear', '2x2': '2x2pt', '3x2': '3x2pt'}
LINES = [('NLA', 'base', 'NLA'), ('NLA', 'z', 'NLAz'), ('NLA', 'zp', 'NLAzp'),
         ('TATT', 'base', 'TATT'), ('TATT', 'z', 'TATTz'), ('TATT', 'zp', 'TATTzp')]


def draw(data):
    x = as_array(data['x'])
    panels = data['panels']
    fig, axes = plt.subplots(len(panels), 1, figsize=(WIDTH, 1.45*len(panels)),
                             sharex=True, sharey=True, gridspec_kw={'hspace': 0.08})
    texts = []
    for ax, panel in zip(axes, panels):
        ax.axhline(float(data['threshold']), **THRESHOLD_STYLE)
        off = []
        for fam, var, name in LINES:
            y = as_array(panel['fob'][name])
            ax.plot(x, np.minimum(y, YMAX), clip_on=False, zorder=3 if fam == 'TATT' else 2,
                    **line_style(fam, var))
            ks = [k for k, v in zip(x, y) if v > YMAX]
            if ks:
                off.append(f'{name} > {YMAX:g} from {min(ks):g}')
        if off:
            texts.append(ax.text(0.97, 0.06, '\n'.join(off), transform=ax.transAxes,
                                 ha='right', va='bottom', fontsize=6.5))
        ax.grid(False, axis='x')
        ax.yaxis.set_label_position('right')
        ax.set_ylabel(NAMES[panel['probe']], rotation=90, fontsize=9, labelpad=5)
    axes[0].set_ylim(0, YMAX)
    axes[0].set_yticks(YTICKS)
    axes[-1].set_xlim(0, 0.84)
    axes[-1].set_xlabel(r'$K_0$ of the varied cut [$h\,\mathrm{Mpc}^{-1}$]')
    handles = [Line2D([], [], **line_style(f, v)) for f, v, _ in LINES]
    labels = [n for _, _, n in LINES]
    leg = place_legend(fig, axes[0], handles, labels, list(axes), others=texts, fontsize=7.5,
                       above_ncol=3, max_headroom=0)
    check_clear(fig, list(axes), [leg, *texts])
    shared_ylabel(fig, list(axes), 'FoB')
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

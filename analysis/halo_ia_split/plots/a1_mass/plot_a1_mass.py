"""Redraw a1_mass.pdf and a1_mass.png from data.json alone.

Top: A_1 of FLAMINGO L1_m8 centrals against host M200m at z = 0.2 to 2 (filled:
bins with completeness >= 0.5, used in the fits; open: incomplete bins), with
the per-snapshot power laws over their fit range; black: the Herle-like z = 0
sample (M* > 4e11 Msun, 1 R_half tensor) with its power law, and the z = 0 fit of
Herle et al. 2026 (dashed). Bottom: A_1 at 10^12 Msun and the slope beta_M per
snapshot, with the joint fit J1. Run from any folder: python plot_a1_mass.py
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


ZSTYLE = [('#0072B2', 'o'), ('#E69F00', 's'), ('#CC79A7', 'D'), ('#56B4E9', '^'), ('#D55E00', 'v')]


def draw(data):
    lm0, lpiv, zp1 = data['lm0'], data['lpiv'], data['zp1']
    fig = plt.figure(figsize=(WIDTH, 4.9))
    gs = fig.add_gridspec(3, 1, height_ratios=[2.5, 1.05, 1.05], hspace=0.06)
    ax = fig.add_subplot(gs[0])
    bx = fig.add_subplot(gs[1])
    cx = fig.add_subplot(gs[2], sharex=bx)
    handles, labels = [], []
    for s, (col, mk) in zip(data['snapshots'], ZSTYLE):
        lm = as_array([b['logM'] for b in s['bins']])
        a = as_array([b['A1'] for b in s['bins']])
        e = as_array([b['err'] for b in s['bins']])
        ok = as_array([b['completeness'] for b in s['bins']]) >= 0.5
        ax.errorbar(lm[ok], a[ok], e[ok], ls='none', marker=mk, ms=MARKER_SIZE, color=col, mfc=col, lw=0.9)
        ax.errorbar(lm[~ok], a[~ok], e[~ok], ls='none', marker=mk, ms=MARKER_SIZE, color=col, mfc='white', lw=0.9)
        x = np.linspace(*s['fit_range'], 30)
        ax.plot(x, s['alpha']*10**(s['beta']*(x - lm0)), color=col, lw=1.1)
        handles.append(Line2D([], [], color=col, marker=mk, ms=MARKER_SIZE, lw=1.1))
        labels.append(f"$z = {s['z']:.1f}$")
    hz = data['herle_like_z0']
    lm = as_array([b['logM'] for b in hz['bins']])
    ax.errorbar(lm, as_array([b['A1'] for b in hz['bins']]), as_array([b['err'] for b in hz['bins']]),
                ls='none', marker='X', ms=MARKER_SIZE + 0.8, color='k', lw=0.9)
    x = np.linspace(lm.min(), lm.max(), 30)
    ax.plot(x, hz['alpha']*10**(hz['beta']*(x - lm0)), color='k', lw=1.1)
    handles.append(Line2D([], [], color='k', marker='X', ms=MARKER_SIZE + 0.8, lw=1.1))
    labels.append(r'$z = 0$, $M_* > 4\times10^{11}M_\odot$')
    he = data['herle']
    x = np.linspace(he['logM_range'][0], 15.0, 30)
    ax.plot(x, he['alpha']*10**(he['beta']*(x - lm0)), color='0.35', lw=1.3, ls=(0, (4.5/1.3, 2.5/1.3)))
    handles.append(Line2D([], [], color='0.35', lw=1.3, ls=(0, (4.5/1.3, 2.5/1.3))))
    labels.append('Herle+26, $z = 0$')
    ax.set_yscale('log')
    ax.set_ylim(0.5, 300)
    ax.set_xlim(11.3, 15.0)
    ax.set_ylabel(r'$A_1$')
    ax.set_xlabel(r'$\log_{10}\,M_{\rm 200m}$ [$M_\odot$]', labelpad=1)
    ax.xaxis.set_label_position('top')
    ax.xaxis.tick_top()
    ax.tick_params(axis='x', top=True, bottom=False)
    ax.grid(False)
    # two legends: the redshifts upper left, the z = 0 samples lower right
    l1 = ax.legend(handles[:5], labels[:5], loc='upper left', ncol=2, fontsize=7, frameon=False,
                   handlelength=1.6, labelspacing=0.3, columnspacing=0.8)
    ax.add_artist(l1)
    l2 = ax.legend(handles[5:], labels[5:], loc='lower right', fontsize=7, frameon=False,
                   handlelength=2.2, labelspacing=0.3)
    check_clear(fig, [ax], [l1, l2])
    # bottom panels: A1 at the pivot and beta against z, joint fit J1
    z = as_array([s['z'] for s in data['snapshots']])
    j = data['joint']
    zz = np.linspace(0.15, 2.05, 60)
    for s, (col, mk) in zip(data['snapshots'], ZSTYLE):
        bx.errorbar(s['z'], s['A1_1e12'], s['A1_1e12_err'], marker=mk, ms=MARKER_SIZE, color=col, ls='none', lw=0.9)
        cx.errorbar(s['z'], s['beta'], s['beta_err'], marker=mk, ms=MARKER_SIZE, color=col, ls='none', lw=0.9)
    bx.plot(zz, j['a0']*((1 + zz)/zp1)**j['eta_a']*10**(j['b0']*(lpiv - lm0)), color='k', lw=1.1)
    cx.plot(zz, np.full_like(zz, j['b0']), color='k', lw=1.1)
    bx.set_ylabel(r'$A_1(10^{12}M_\odot)$', fontsize=9)
    cx.set_ylabel(r'$\beta_M$', fontsize=10)
    bx.set_ylim(2.8, 7.2)
    cx.set_ylim(0.5, 0.75)
    plt.setp(bx.get_xticklabels(), visible=False)
    cx.set_xlabel(r'$z$')
    for a_ in (bx, cx):
        a_.grid(False)
    t = cx.text(0.03, 0.1, 'joint fit: black', transform=cx.transAxes, fontsize=7)
    check_clear(fig, [cx], [t])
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

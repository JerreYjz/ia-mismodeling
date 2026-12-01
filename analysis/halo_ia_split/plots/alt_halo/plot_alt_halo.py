"""Redraw alt_halo.pdf and alt_halo.png from data.json alone.

Same layout as f21_halo: FLAMINGO L1_m8 full-sample -P_hE (top) and P_EE
(second row) at z = 0.2, 1, 2, split into the measured 2-halo part (dark gray
circles) and 1-halo part (light gray squares, open where negative). Solid lines:
the earlier 2-halo models fitted to the 2-halo part up to k_max^2h (dotted);
dashed lines: the 1-halo models fitted to the 1-halo part up to k_max^1h
(dash-dot). Bottom rows: full data / (2-halo model + coherent 1-halo), for P_hE
and P_EE, one marker per 2-halo model. The beta_NL curve turns over and
zigzags above k ~ 1.5: that is the Dark Emulator beta_NL table (halo exclusion
and its high-k noise), not the data. Run from any folder: python plot_alt_halo.py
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


ZSHOW = (0.2, 1.0, 2.0)
M2 = {'mm2h': ('#000000', 'o', 1.0, r'F21 on $P^{2h}_{mm}$ (= HMc)'),
      'alpha': ('#E69F00', 's', 1.5, r'HMc + $\alpha$'),
      'betaNL': ('#0072B2', 'D', 2.2, r'$\beta_{\rm NL}$'),
      'TATT': ('#CC79A7', '^', 1.5, r'TATT on $P_{\rm NL}$')}
M1 = {'F21W': ('#D55E00', 1.4, (0, (4.5/1.4, 2.5/1.4)), 'F21 radial + white'),
      'coh': ('#56B4E9', 2.0, (0, (1.5/2.0, 1.5/2.0)), 'F21 radial + coherent')}


def draw(data):
    snaps = [s for s in data['snapshots'] if round(s['z'], 2) in ZSHOW]
    fig, axes = plt.subplots(4, len(snaps), figsize=(6.4, 7.0), sharex=True, sharey='row',
                             gridspec_kw={'hspace': 0.06, 'wspace': 0.06, 'height_ratios': [1.3, 1.3, 0.75, 0.75]})
    for c, s in enumerate(snaps):
        k = as_array(s['k'])
        m = (k >= 0.05) & (k <= 9.0)
        for r in range(2):
            ax = axes[r, c]
            sg = -1.0 if r == 0 else 1.0
            for key, ekey, col, mk in (('d2h', 'e2h', '0.25', 'o'), ('d1h', 'e1h', '0.6', 's')):
                y = sg*as_array(s[key][r])
                e = as_array(s[ekey][r])
                pos = (y > 0) & m
                neg = (y <= 0) & m
                ax.errorbar(k[pos], y[pos], e[pos], ls='none', marker=mk, ms=2.6, lw=0.7, color=col)
                ax.plot(k[neg], np.abs(y[neg]), ls='none', marker=mk, ms=2.6, color=col, mfc='white')
            for mdl, (col, mk, lw, lab) in M2.items():
                ax.plot(k[m], np.abs(sg*as_array(s['m2h'][mdl][r]))[m], color=col, lw=lw)
            for mdl, (col, lw, ls, lab) in M1.items():
                ax.plot(k[m], np.abs(sg*as_array(s['m1h'][mdl][r]))[m], color=col, lw=lw, ls=ls)
            ax.axvline(data['kmax2'], **THRESHOLD_STYLE)
            ax.axvline(data['kmax1'], color='0.1', ls='-.', lw=0.9)
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.grid(False)
        for r in range(2):
            a = axes[2 + r, c]
            a.axhspan(0.9, 1.1, color='0.88', lw=0)
            a.axhline(1.0, color='0.3', lw=0.6)
            a.axvline(data['kmax2'], **THRESHOLD_STYLE)
            a.axvline(data['kmax1'], color='0.1', ls='-.', lw=0.9)
            d, e = as_array(s['full'][r]), as_array(s['full_err'][r])
            for mdl, (col, mk, lw, lab) in M2.items():
                mod = as_array(s['m2h'][mdl][r]) + as_array(s['m1h']['coh'][r])
                a.plot(k[m], (d/mod)[m], ls='-', lw=0.8, marker=mk, ms=2.4, color=col)
            a.set_ylim(0.5, 2.0)
            a.set_yticks([0.5, 1.0, 1.5])
            a.grid(False)
        axes[-1, c].set_xlabel(r'$k$ [$h\,{\rm Mpc}^{-1}$]')
        axes[0, c].set_title(f"$z = {s['z']:.1f}$", fontsize=10)
    axes[0, 0].set_ylabel(r'$-P_{hE}$', fontsize=10)
    axes[1, 0].set_ylabel(r'$P_{EE}$', fontsize=10)
    axes[2, 0].set_ylabel(r'$P_{hE}$ ratio', fontsize=8)
    axes[3, 0].set_ylabel(r'$P_{EE}$ ratio', fontsize=8)
    for r in range(2):
        lo, hi = axes[r, 0].get_ylim()
        axes[r, 0].set_ylim(max(lo, hi*1e-6), hi)
    handles = [Line2D([], [], color='0.25', marker='o', ms=2.6, ls='none'),
               Line2D([], [], color='0.6', marker='s', ms=2.6, ls='none')]
    labels = ['2-halo data', '1-halo data']
    for mdl, (col, mk, lw, lab) in M2.items():
        handles.append(Line2D([], [], color=col, lw=lw, marker=mk, ms=2.4))
        labels.append('2h: ' + lab)
    for mdl, (col, lw, ls, lab) in M1.items():
        handles.append(Line2D([], [], color=col, lw=lw, ls=ls))
        labels.append('1h: ' + lab)
    fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 0.905),
               columnspacing=1.0)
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

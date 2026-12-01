"""Redraw split_stitch.pdf and split_stitch.png from data.json alone.

Top: chi2 per data point of the stitched halo model against the FLAMINGO L1_m8
full-sample spectra (P_hE, P_EE, P_BB), summed over z = 0.2 to 2, against k_max
(the components fitted to the central, satellite and cross spectra at that
k_max), with the HMc+alpha model fitted directly to the full sample (black).
Bottom: full-sample data / stitched model (STc1, points) and data / direct fit
(black line) at one k_max (dotted), for P_hE and P_EE at z = 0.2, 1, 2.
Run from any folder: python plot_split_stitch.py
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
GSTY = {'STc1': ('#CC79A7', 'D', 1.6, '-', 'stitch, coherent sat. (STc1)'),
        'ST1': ('#E69F00', 's', 1.3, '-', 'stitch, F21 sat. (ST1)'),
        'STc0': ('#CC79A7', 'D', 1.0, 'dash', 'STc1 without cross white term'),
        'REF': ('k', 'o', 1.6, '-', 'direct full-sample fit')}


def draw(data):
    fig = plt.figure(figsize=(6.4, 5.4))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.5, 1.0, 1.0], hspace=0.08, wspace=0.06)
    ax = fig.add_subplot(gs[0, :])
    kg = as_array(data['kmax_grid'])
    for v, (c, mk, lw, ls, lab) in GSTY.items():
        lsx = (0, (4.5/lw, 2.5/lw)) if ls == 'dash' else '-'
        ax.plot(kg, as_array(data['gof'][v]), color=c, marker=mk, ms=3.2, lw=lw, ls=lsx,
                mfc='white' if ls == 'dash' else c, label=lab)
    ax.axhline(1.0, **THRESHOLD_STYLE)
    ax.axvline(data['kshow'], **THRESHOLD_STYLE)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_ylim(0.25, 30)
    ax.set_xticks([0.1, 0.2, 0.5, 1.0, 2.0, 3.0])
    ax.set_xticklabels(['0.1', '0.2', '0.5', '1', '2', '3'])
    ax.minorticks_off()
    ax.set_xlabel(r'$k_{\rm max}$ [$h\,{\rm Mpc}^{-1}$]', labelpad=7)
    ax.xaxis.set_label_position('top')
    ax.xaxis.tick_top()
    ax.set_ylabel(r'$\chi^2 / N_{\rm data}$')
    ax.grid(False)
    h, l = ax.get_legend_handles_labels()
    place_legend(fig, ax, h, l, [ax], fontsize=7.5)
    snaps = [s for s in data['snapshots'] if round(s['z'], 2) in ZSHOW]
    axs = np.array([[fig.add_subplot(gs[r + 1, c]) for c in range(3)] for r in range(2)])
    for c, s in enumerate(snaps):
        k = as_array(s['k'])
        m = (k >= 0.05) & (k <= 3.1)
        for r, (p, lab) in enumerate(((0, r'$P_{hE}$'), (1, r'$P_{EE}$'))):
            a = axs[r, c]
            d, e = as_array(s['data'][p]), as_array(s['err'][p])
            st, ref = as_array(s['STc1'][p]), as_array(s['REF'][p])
            a.axhspan(0.9, 1.1, color='0.88', lw=0)
            a.axhline(1.0, color='0.3', lw=0.6)
            a.axvline(data['kshow'], **THRESHOLD_STYLE)
            a.errorbar(k[m], (d/st)[m], (e/np.abs(st))[m], ls='none', marker='D', ms=2.6, lw=0.8, color='#CC79A7')
            a.plot(k[m], (d/ref)[m], color='k', lw=1.2)
            a.set_xscale('log')
            a.set_ylim(0.6, 1.4)
            a.grid(False)
            if c > 0:
                a.set_yticklabels([])
            else:
                a.set_ylabel('data / model', fontsize=8)
            if c == 2:
                a.yaxis.set_label_position('right')
                a2 = a.twinx()
                a2.set_yticks([])
                a2.set_ylabel(lab, fontsize=9)
            if r == 0:
                a.set_xticklabels([])
                a.text(0.04, 0.84, f"$z = {s['z']:.1f}$", transform=a.transAxes, fontsize=8)
            else:
                a.set_xlabel(r'$k$ [$h\,{\rm Mpc}^{-1}$]')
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

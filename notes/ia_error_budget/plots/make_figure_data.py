#!/usr/bin/env python3
"""Write data.json of the note's bias figures from the analysis outputs.

Truth: the stitched FLAMINGO IA spectra (key "S1" in the analysis files).
Every shift is the Fisher-only shift of (Omega_m, S8) (Kable, Addison &
Bennett 2019, arXiv:1908.01626): every parameter free, CMB prior, flat
priors as Gaussians; in units of the marginalized errors.

    fob_k0scan    the figure of bias against the xi_+- cut K0, for NLA and
                  TATT (power law in z) and NLAz and TATTz (one amplitude
                  per source bin), in cosmic shear, 3x2pt with gamma_t cut
                  at 0.3 and 0.5 (w at 0.2) and 2x2pt (gamma_t at K0, w at 0.2)
                  (analysis/cut_validation/fisher_minimize.json, keys
                  "<probe>+cmb|<model>|<K0>|S1[|gt0.5]|fisher": fob, sigma,
                  at_bound_ref, ref_restart).
    bias_pieces   the signed (Omega_m, S8) shift, in sigma, and the figure of
                  bias of each piece of the model error alone,
                  NLA and TATT, cosmic shear and 3x2pt (gamma_t at 0.5)
                  (analysis/cut_validation/spline_pieces.json: amplitude.fob,
                  ranges.fob; II is E plus TATT's B modes, which the
                  stitched truth does not have; the pieces add up to the total
                  up to the tent base's snapshot interpolation).
    data_blocks   the shift split by data block (xi_+, xi_-, gamma_t) in
                  3x2pt with gamma_t at 0.5, all four models
                  (spline_pieces.json: data_blocks.block, direct.mu).

The six figures of the cosmic-shear section (fob_dchi2_cs, acc_cs_pm,
fob_dchi2_xisplit, fob_dchi2_stitch, acc_stitch_pm, noise_stitch) are not
written here: each folder is a copy of
analysis/cut_validation/cs_{s1d,xisplit,stitch}/plots/<name>/, whose
make_data.py writes its data.json.

    python make_figure_data.py          (any python with the standard library)
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CV = os.path.join(HERE, '..', '..', '..', 'analysis', 'cut_validation')
TRUTH = 'S1'
K0 = [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6]
MODELS = ['NLA', 'TATT', 'NLAz', 'TATTz']
SETUPS = {'cs': ('cs+cmb', ''), '3x2 gt0.3': ('3x2+cmb', ''), '3x2 gt0.5': ('3x2+cmb', '|gt0.5'),
          '2x2': ('2x2+cmb', '')}
RANGES = [(0.0, 0.06), (0.06, 0.3), (0.3, 'inf')]


def key(pre, m, K, suf):
    return f'{pre}|{m}|{K:g}|{TRUTH}{suf}|fisher'


def write(name, data):
    os.makedirs(os.path.join(HERE, name), exist_ok=True)
    with open(os.path.join(HERE, name, 'data.json'), 'w') as f:
        json.dump(data, f, indent=1)
    print('wrote', name)


def fob_k0scan(R):
    lines = {}
    for su, (pre, suf) in SETUPS.items():
        for m in MODELS:
            row = {q: [] for q in ('fob', 'sigma_S8', 'chi2_ref', 'at_bound', 'restart')}
            for K in K0:
                r = R.get(key(pre, m, K, suf))
                row['fob'].append(None if r is None else r['fob'])
                row['sigma_S8'].append(None if r is None or not r.get('sigma') else r['sigma'][1])
                row['chi2_ref'].append(None if r is None else r['chi2_ref'])
                row['at_bound'].append(None if r is None else [p.replace('roman_', '') for p in r['at_bound_ref']])
                rs = None if r is None else r.get('ref_restart')
                row['restart'].append(None if not rs else dict(param=rs['param'], first=rs['first'],
                                                               value=rs['value'], used=rs['used']))
            lines[f'{su}|{m}'] = row
    write('fob_k0scan', dict(about=__doc__, K0=K0, threshold=0.3, setups=list(SETUPS), models=MODELS,
                             lines=lines))


def bias_pieces(SP):
    pieces = ['amplitude'] + [f'{X}|{lo:g}|{hi}' for X in ('GI', 'II') for lo, hi in RANGES]
    lines = {}
    for su in ('cs', '3x2 gt0.5'):
        pre, suf = SETUPS[su]
        for m in ('NLA', 'TATT'):
            L = {p: dict(mu=[], fob=[]) for p in pieces}
            for K in K0:
                r = SP.get(key(pre, m, K, suf))
                for p in pieces:
                    if r is None or 'ranges' not in r:
                        L[p]['mu'].append(None)
                        L[p]['fob'].append(None)
                    elif p == 'amplitude':
                        L[p]['mu'].append(r['amplitude']['mu'])
                        L[p]['fob'].append(r['amplitude']['fob'])
                    else:
                        X, rest = p.split('|', 1)
                        src = 'II E+B' if X == 'II' and f'II E+B|{rest}' in r['ranges']['mu'] else X
                        L[p]['mu'].append(r['ranges']['mu'][f'{src}|{rest}'])
                        L[p]['fob'].append(r['ranges']['fob'][f'{src}|{rest}'])
            lines[f'{su}|{m}'] = L
    write('bias_pieces', dict(about=__doc__, K0=K0, threshold=0.3, pieces=pieces, setups=['cs', '3x2 gt0.5'],
                              models=['NLA', 'TATT'], params=['Omega_m', 'S8'], lines=lines))


def data_blocks(SP):
    pre, suf = SETUPS['3x2 gt0.5']
    lines = {}
    for m in MODELS:
        L = dict(total=[], blocks={b: [] for b in ('xi+', 'xi-', 'gt')})
        for K in K0:
            r = SP.get(key(pre, m, K, suf))
            L['total'].append(None if r is None else r['direct']['mu'])
            for b in L['blocks']:
                L['blocks'][b].append(None if r is None else r['data_blocks']['block'].get(b, [0.0, 0.0]))
        lines[m] = L
    write('data_blocks', dict(about=__doc__, K0=K0, threshold=0.3, models=MODELS, lines=lines))


def main():
    R = json.load(open(os.path.join(CV, 'fisher_minimize.json')))['runs']
    SP = json.load(open(os.path.join(CV, 'spline_pieces.json')))['runs']
    fob_k0scan(R)
    bias_pieces(SP)
    data_blocks(SP)


if __name__ == '__main__':
    main()

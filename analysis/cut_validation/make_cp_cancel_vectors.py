#!/usr/bin/env python3
"""data.json of plots/cp_cancel_vectors from plots/cp_cancel_signed/data.json.

The figure draws the signed (Omega_m, S8) shift of every piece of the model
error tip to tail, at two xi_+- cuts: K0 = 0.25 (the reliable cut of the CP
rerun) and K0 = 0.4 (where the II pieces are largest). The numbers are those
of cp_cancel_signed (make_cp_pieces_figures.py, from spline_pieces.json):
truth CP, every parameter free, CMB prior, flat priors as Gaussians, every
shift in units of its sigma. The pieces add up to the tent base's total; the
step-2 Fisher total differs from that sum by the base's snapshot
interpolation, kept here as the vector "remainder" = total - sum of pieces.

    python make_cp_cancel_vectors.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, 'plots', 'cp_cancel_signed', 'data.json')
OUT = os.path.join(HERE, 'plots', 'cp_cancel_vectors', 'data.json')
CUTS = ['0.25', '0.4']


def main():
    with open(SRC) as f:
        src = json.load(f)
    K0 = [str(k) for k in src['K0']]
    panels = {}
    for key, L in src['lines'].items():
        probe, model, truth = key.split('|')
        for cut in CUTS:
            i = K0.index(cut)
            pieces = {q: L['pieces'][q]['mu'][i] for q in src['pieces']}
            total = L['mu_map'][i]
            summed = [sum(v[j] for v in pieces.values()) for j in range(2)]
            panels[f'{probe}|{model}|{cut}'] = {
                'pieces': pieces,
                'total': total,
                'remainder': [total[j] - summed[j] for j in range(2)],
                'fob_total': L['total'][i],
            }
    out = {
        'about': ('make_cp_cancel_vectors.py from plots/cp_cancel_signed/data.json '
                  '(make_cp_pieces_figures.py, spline_pieces.json). Truth CP, every '
                  'parameter free, CMB prior; shifts [Omega_m, S8] in sigma. "total" '
                  'is the step-2 Fisher shift, "remainder" = total minus the sum of '
                  'the pieces (snapshot interpolation of the tent base).'),
        'threshold': src['threshold'],
        'order': src['pieces'],
        'probes': src['probes'],
        'models': src['models'],
        'cuts': CUTS,
        'panels': panels,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w') as f:
        json.dump(out, f, indent=1)
    print('wrote', OUT)


if __name__ == '__main__':
    main()

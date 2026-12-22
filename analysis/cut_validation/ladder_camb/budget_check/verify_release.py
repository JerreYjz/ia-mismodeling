"""Check the numerical claims used in the report after all full runs complete."""
import json
import numpy as np
from score import HERE, PROBES, MODELS, BAR

def read(name):
    return json.loads((HERE/name).read_text())

def verify():
    result=read('comparison.json')
    for p in PROBES:
        assert abs(result[p]['band_multiplier']-1)<1e-10
        for m in MODELS:
            for build in ['stock','tight']:
                row=result[p]['fits'][m][build]
                assert max(row['checked_rms'])<=BAR+1.e-10
                if p=='3x2':
                    suffix='_tight' if build=='tight' else ''
                    f=read(f'finite_3x2_{m}_0{suffix}.json')
                    np.testing.assert_allclose(f['chi2'],min(t['chi2'] for t in f['calls']))
    stock,tight=[read('precision_'+b+'.json') for b in ('stock','tight')]
    assert stock['baseline_difference']<1e-5
    for a,b in zip(stock['steps'][1:],tight['steps'][1:]):
        assert b['slope_change']<a['slope_change']/50
    refresh=read('refresh.json')
    print('Final nuisance refresh',refresh['calls'][-1],refresh['projected_step'])
    print('Checks passed for stock and tight maps and the paired Halofit runs.')

if __name__=='__main__':
    verify()

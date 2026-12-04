"""data.json of the figure, from ../../data/compare.json."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__)) + '/'
R = json.load(open(HERE + '../../data/compare.json'))
d = {sn: {q: R[sn][q] for q in ('z', 'k', 'method', 'err', 'pipe', 'epipe', 'r')} for sn in ('48', '38', '18')}
about = ('From analysis/pgi_direct/compare_pgi.py. method: (P_gI/b)/P_GI with b from the same dark matter; pipe: b from Halofit, '
         'P_GI scaled to total matter and corrected for the grid window; r: galaxy-matter correlation coefficient.')
json.dump(dict(about=about, snaps=d), open(HERE + 'data.json', 'w'), indent=1)

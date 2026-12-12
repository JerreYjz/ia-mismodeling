# chi2 of the low-z TATT residual when one piece is swapped for NLA's (indicative attribution of the chi2 gain)
import json, numpy as np, sys
sys.path.insert(0, '.')
import pieces as P
B = np.load('data/basins_dd.npz', allow_pickle=True); meta = json.loads(str(B['meta']))
t = np.load('../tatt_templates_cs_S1.npz'); s1 = np.load('../../roman_dchi2/v9/ia_base_S1.npz')
st = np.load('../../roman_dchi2/v3/stitched_truths.npz'); zs, fine = s1['zs'], s1['fine']
R1f = np.array([[np.interp(np.log(fine), np.log(st['k']), st['R_S1'][s, i]) for i in (0, 1)] for s in range(13)])
TB = np.einsum('sjn,msj->msn', P.flip_b(s1['R_II']), t['term_BB']/R1f[None, :, 1]); TE = t['T_II'] - TB
cov = np.load('../../roman_dchi2/cocoa/analysis/cov_example1_xi.npy')
for K in ('0.4', '0.6', '0.8'):
    m = B[f'{K}|TATT_lowz|mask']; L = np.linalg.inv(np.linalg.cholesky(cov[np.ix_(m, m)]))
    def parts(name):
        cg, ci = P.coeffs(meta[f'{K}|{name}']['ia'], zs)
        return np.einsum('ms,msn->sn', cg, t['T_GI']), np.einsum('ms,msn->sn', ci, TE), np.einsum('ms,msn->sn', ci, TB)
    gl, el, bl = parts('TATT_lowz'); gn, en, bn = parts('NLA')
    e = B[f'{K}|TATT_lowz|e']; c0 = float((L @ e) @ (L @ e))
    out = []
    for lab, (lo, hi) in {'z<=0.4': (0, 0.45), '0.5-0.75': (0.45, 0.8), 'z=1': (0.8, 1.2), 'z>=1.5': (1.2, 9)}.items():
        ss = [i for i, z in enumerate(zs) if lo <= z < hi]
        for q, (a, b) in {'GI': (gl, gn), 'II': (el, en), 'B': (bl, bn)}.items():
            d = (a[ss] - b[ss]).sum(0)[m]          # model change lowz -> NLA in this piece: residual gains +d
            e2 = e + d
            out.append((lab + ' ' + q, float((L @ e2) @ (L @ e2)) - c0))
    print(K, 'chi2 lowz %.3f NLA %.3f;' % (c0, meta[f'{K}|NLA']['chi2']), ', '.join(f'{a} {b:+.2f}' for a, b in out if abs(b) > 0.03))

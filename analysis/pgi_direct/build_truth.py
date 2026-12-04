"""IA truth with P_GI corrected to the direct dark-matter measurement: v9/ia_base_3x2_S1D.npz from v9/ia_base_3x2_S1.npz.

C(k,z) = direct P_GI / (P_gI/b of the pipeline), compare_pgi.py, z = 1.5, 2, 3; linear in z between, held outside. Per z a smoothing
spline in ln k (errors + 0.3%), and Cbar = inverse-variance mean over 0.05 < k < 0.3. S1 is (1 - w) NLA + w spline with the NLA
amplitude fitted to P_gI/b at 0.05-0.3, so its NLA part takes Cbar and the rest takes C(k):
    P_GI,new = (1 - w) R_NLA Cbar + [R_S1 - (1 - w) R_NLA] C(k)
The data vector is linear in P_GI, so xi_ia gains sum_{s,j} R_GI[s,j] (ratio - 1). II, galaxy bias and the matter are unchanged.
Run in the cocoa environment (bash ../cut_validation/gbias_ia_test/cocoa_python.sh build_truth.py)."""
import sys, json, os
import numpy as np
from scipy.interpolate import UnivariateSpline
HERE = os.path.dirname(os.path.abspath(__file__)) + '/'
A = HERE + '../'
V9 = A + 'roman_dchi2/v9/'
R = json.load(open(HERE + 'data/compare.json'))
b = np.load(V9 + 'ia_base_3x2_S1.npz', allow_pickle=True)
zs, fine = b['zs'], b['fine']
st = np.load(A + 'roman_dchi2/v3/stitched_truths.npz')
ks, R1, wst = st['k'], st['R_S1'][:, 0], st['w']
Z = np.array([1.5, 2., 3.])
C, CB = [], []
for sn in ('48', '38', '18'):
    d = R[sn]
    k, y = np.array(d['k']), 1/np.array(d['pipe'])
    e = np.array(d['epipe'])*y**2
    s = (k > .045) & (k < 8)
    u = UnivariateSpline(np.log(k[s]), y[s], w=1/np.hypot(e[s], .003), k=3, s=float(s.sum()))
    C.append((u, k[s][0], k[s][-1]))
    f = (k > .05) & (k < .3)
    CB.append(float((y[f]/e[f]**2).sum()/(1/e[f]**2).sum()))
Cf = lambda q: np.array([u(np.log(np.clip(q, lo, hi))) for u, lo, hi in C])
ratio = np.zeros((len(zs), len(fine)))
for s, z in enumerate(zs):
    zz = np.clip(z, 1.5, 3.)
    wz = np.array([np.interp(zz, Z, np.eye(3)[i]) for i in range(3)])
    c, cb = wz @ Cf(ks), wz @ np.array(CB)
    nla = R1[s][0]
    num = (1 - wst[s])*nla*cb + (R1[s] - (1 - wst[s])*nla)*c
    ratio[s] = np.interp(np.log(fine), np.log(ks), num/R1[s])
dx = np.einsum('sj,sjn->n', ratio - 1, b['R_GI'])
out = {q: b[q] for q in b.files}
out['xi_ia'] = b['xi_ia'] + dx
out['R_GI'] = b['R_GI']*ratio[:, :, None]
out['about'] = np.array(__doc__)
tot = out['R_GI'].sum((0, 1)) + out['R_II'].sum((0, 1))
sg = np.sqrt(np.diag(np.load(V9 + 'ia_base_3x2_common.npz')['cov']))
print('closure max |sum R - xi_ia|/sigma %.1e' % np.abs((tot - out['xi_ia'])/sg).max())
print('GI ratio at z = 0.5:', np.round(ratio[5][::10], 4), ' z = 3:', np.round(ratio[11][::10], 4))
print('Cbar', np.round(CB, 4), ' changed rows', int((dx != 0).sum()))
np.savez(V9 + 'ia_base_3x2_S1D.npz', **out)
np.savez(HERE + 'data/correction.npz', ratio=ratio, dx=dx, zs=zs, fine=fine, Cbar=CB)

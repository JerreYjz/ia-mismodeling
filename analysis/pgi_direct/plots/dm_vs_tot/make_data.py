"""Data for dm_vs_tot: the direct P_GI of dark matter alone against the same spectrum moved to total matter.

    P_GI^dm  = P_mE^dm / W^2                          (dark-matter grid x galaxy shapes, NGP window removed)
    P_GI^tot = P_mE^dm / W^2 * sqrt(P_tot / P_dm)     (what the S1D truth uses)

The direct dark-matter grid exists at z = 1.5, 2, 3 only (snapshots 48, 38, 18), so the figure is at z = 1.5,
the lowest of them. The factor sqrt(P_tot/P_dm) is the one of compare_pgi.py (flamingo_beta.py 'bary' =
P_dm/P_tot from the SWIFT spectra). The same factor at z = 0, read from the SWIFT spectra directly, is stored
under 'z0' for reference; P_mE^dm at z = 0 does not exist.
    bash ../../run.sh plots/dm_vs_tot/make_data.py
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
A = os.path.abspath(os.path.join(HERE, '..', '..', '..')) + '/'
S = A + 'pgi_direct/data/'
sys.path.insert(0, A + 'tatt_fit')
sys.path.insert(0, A + 'cut_validation/galaxy_bias')
import fit_tatt_flamingo as F
import flamingo_beta as B

SN, Z = 48, 1.5
ROWS = json.load(open(A + 'cut_validation/galaxy_bias/plots/beta/data.json'))['rows']


def load(sn):
    """Stitched P_mE with its mode-scatter error and the NGP window: fold 1 below k = 1.2, fold 4 up to 9."""
    k, mE, err, W2 = [], [], [], []
    for fo, lo, hi in ((1, .02, 1.2), (4, 1.2, 9.)):
        d = json.load(open(S + f'pgi_sn{sn}_f{fo}.json'))
        kk, w = np.array(d['k']), np.array(d['w'])
        s = (np.array(d['num']) > 0) & (kk >= lo) & (kk < hi)
        m, m2, w = np.array(d['mE'])[s], np.array(d['mE2'])[s], w[s]
        k.append(kk[s]); mE.append(m)
        err.append(np.sqrt(np.maximum(m2/w - m**2, 0)/w))              # error of the mean over the modes
        W2.append(F.ngp_w2_avg(kk[s], F.BOX_HMPC/(fo*d['ng'])))
    return [np.concatenate(x) for x in (k, mE, err, W2)]


k, mE, err, W2 = load(SN)
kb = np.array(ROWS['%g' % Z]['k'])
fac = 1/np.sqrt(np.interp(np.log(k), np.log(kb), ROWS['%g' % Z]['bary']))   # sqrt(P_tot/P_dm)
dm = mE/W2

# the same factor at z = 0, straight from the SWIFT spectra (cdm already in total mean density)
kc, pc = B.swift(0.0, 'cdm'); km, pm = B.swift(0.0, 'matter')
f0 = np.sqrt(np.interp(np.log(kc), np.log(km), pm)/pc)
s0 = (kc > .01) & (kc < 9)

out = dict(about='Producer: analysis/pgi_direct/plots/dm_vs_tot/make_data.py. FLAMINGO L1_m8, snapshot 48. '
                 'P in (Mpc/h)^3, k in h/Mpc. dm = P_mE/W^2, tot = dm*sqrt(P_tot/P_dm), err = mode scatter of dm.',
           z=Z, k=k.tolist(), dm=dm.tolist(), tot=(dm*fac).tolist(), err=(err/W2).tolist(), fac=fac.tolist(),
           z0=dict(k=kc[s0].tolist(), fac=f0[s0].tolist()))
json.dump(out, open(os.path.join(HERE, 'data.json'), 'w'))
for kk in (.05, .1, .3, 1, 3, 8):
    print('k %.2f  z=1.5 fac-1 %+.4f   z=0 fac-1 %+.4f' % (kk, np.interp(np.log(kk), np.log(k), fac) - 1,
                                                          np.interp(np.log(kk), np.log(kc[s0]), f0[s0]) - 1))
print('sign of P_mE:', np.sign(mE).min(), np.sign(mE).max())

"""Reproject held-out perturbations at table resolution and on the response grid."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.interpolate import RegularGridInterpolator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import cancel_tables as ct
import tol_analysis as ta
from tol_nocut_band import nomap


def main():
    t = np.load(HERE.parent / 'data/truth_tables.npz')
    ct.TAB = str(HERE / 'cache' / 'tables')
    k, z, cells = ta.cells()
    K, Z = t['KW'], ct.BTR.ZD
    n = ct.NXI
    cp = np.load(HERE.parent / 'tolerance/resp_cp.npz')['cp']
    maps = {p+'_'+m: nomap(p,m)[:2] for p,m in ta.FITS}
    P = ct.Projector()
    P.zero(K)
    tests = {}
    for i in range(4):
        def field(kk, zz):
            x = np.log10(kk[None,:])
            u = np.log1p(zz[:,None])
            if i == 0:
                return np.ones_like(x+u)
            if i == 1:
                return np.cos(2*x + 3*u)
            return np.exp(-.5*(((x+.6)/.30)**2+((u-.70)/(.23 if i==2 else .115))**2))
        y = field(k,z)
        weights = RegularGridInterpolator((z,np.log(k)),y)(
            (Z[:,None],np.log(K.clip(k.min(),k.max()))[None,:]))
        tests[i] = (y.T,weights,field(K,Z))
    vectors = {}
    for q in ('gi','ee','bb','cpe','cpb'):
        T = t['T_dense_'+q]
        for i,(_,coarse,fine) in tests.items():
            for r,w in enumerate([coarse,fine]):
                if q.startswith('cp'):
                    v = P.cp(T*w,K)
                else:
                    zero = np.zeros_like(T)
                    v = P.run(q,T*w if q=='gi' else zero,zero if q=='gi' else T*w,K)
                if q in ('bb','cpb'):
                    v[n//2:n] *= -1
                vectors[q,i,r] = v
    report = []
    for i,(W,_,_) in tests.items():
        for q,terms in [('gi',['gi']),('ii',['ee','bb','cpe','cpb'])]:
            cell = cells['gi'] if q=='gi' else cells['ee']+cells['bb']
            v = np.einsum('ij,ijd->d',W,cell)
            if q=='ii':
                v[:n] += np.einsum('ij,ijd->d',W,cp)
            a,b = [sum(vectors[j,i,r] for j in terms) for r in (0,1)]
            diff = np.linalg.norm(a-v)/np.linalg.norm(v)
            assert diff < 1.e-6, (q,i,diff)
            row = dict(mode=i,field=q,closure=float(diff),shifts={})
            for name,(M,mask) in maps.items():
                row['shifts'][name] = [(.01*M@x[:len(mask)][mask]).tolist() for x in (a,b)]
            report.append(row)
            print(i,q,diff,flush=True)
    (HERE/'injections.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    main()

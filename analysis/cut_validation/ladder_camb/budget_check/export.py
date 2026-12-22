"""Compress the local response tables and save a portable linear audit input."""
import json
import sys
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
import tol_analysis as ta
from tol_nocut_band import nomap

def main():
    k, z, r = ta.cells()
    cp = np.load(OUT.parent/'tolerance/resp_cp.npz')['cp']
    r['cp'] = np.zeros_like(r['ee'])
    r['cp'][:,:,:cp.shape[-1]] = cp
    b = json.loads((OUT.parent/'tolerance/band.json').read_text())
    field = [b['measured'][q] for q in ('knl','Lu','a')] + [b['Lz_used'],b['measured']['rho']]
    out = dict(k=k,z=z,field=field)
    rd = OUT.parents[2]/'roman_dchi2'
    covs = {'cs': np.load(rd/'cocoa/analysis/cov_example1_xi.npy'),
            '3x2': np.load(rd/'v9/ia_base_3x2_common.npz')['cov']}
    for probe, fit in ta.FITS:
        for cut in ['none']+[f'{v:g}' for v in ta.K0]:
            key = f'{probe}_{fit}_{cut}'
            if cut == 'none':
                M, mask, drift, _ = nomap(probe,fit)
            else:
                M, mask, drift = ta.fitmap(probe,fit,float(cut))
            out[key+'_mask'] = mask
            out[key+'_M'] = M
            C = covs[probe][np.ix_(mask,mask)]
            # Rows of W=M C^1/2 in Cholesky coordinates.
            L = np.linalg.cholesky(C)
            W = M@L
            out[key+'_gram'] = W@W.T
            out[key+'_sd'] = np.sqrt(C.diagonal())
            # Adversarial residual that saturates the most sensitive row.
            i = np.argmax(np.diag(W@W.T))
            delta = 0.3*C@M[i]/(W[i]@W[i])
            assert abs(np.max(abs(M@delta))-.3)<1e-8
            out[key+'_worst'] = delta
            # Unit FRACTIONAL spectrum response, without an IA amplitude factor.
            out[key+'_A'] = np.stack([v[:,:,:len(mask)][:,:,mask] @ M.T for v in r.values()])
            out[key+'_mu'] = drift
    assert list(r) == ['gi','ee','bb','cp']
    np.savez_compressed(OUT/'response.npz', **out)

if __name__ == '__main__':
    main()

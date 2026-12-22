"""Hold the sky perturbation fixed and calibrate across both derivative settings."""
import json
import numpy as np
from score import HERE, F, PROBES, MODELS, K, BAR, operator, readbands, kernel, cov, rms


def main():
    b=readbands('checked_nocut_band.json')
    C=kernel(F['field'])
    amp=np.stack([np.ones_like(K),2*np.ones_like(K)])
    out={}
    for p in PROBES:
        row={}
        for m in MODELS:
            name=f'{p}_{m}_none'
            f=np.load(HERE/f'tight_{p}_{m}.npz')
            old=F[name+'_M']
            a0=operator(name)
            values=dict(relative_map=float(np.linalg.norm(f['M']-old)/np.linalg.norm(old)))
            for key,A in [('stock',a0),('tight',f['A'])]:
                values[key]=dict(checked_rms=rms(cov(A,C,b[p])).tolist(),
                                 amp_limit=BAR/max(rms(cov(A,C,amp))))
            if p=='3x2':
                mock=np.load(HERE/'mocks.npz')[f'3x2|{m}'][0,F[name+'_mask']]
                for setting,M,suffix in [('stock',old,''),('tight',f['M'],'_tight')]:
                    r=json.loads((HERE/f'finite_{p}_{m}_0{suffix}.json').read_text())
                    np.testing.assert_allclose(M@mock,r['linear'],atol=1e-8)
                    values[setting]['refit']=r['calls'][-1]['shift']
                    values[setting]['linear']=r['linear']
            row[m]=values
        limit=min(row[m][t]['amp_limit'] for m in MODELS for t in ['stock','tight'])
        scale=BAR/max(max(row[m][t]['checked_rms']) for m in MODELS for t in ['stock','tight'])
        out[p]=dict(fits=row,amp_limit=limit,band_multiplier=scale,
                    nodes=K.tolist(),GI=(b[p][0]*scale).tolist(),II=(b[p][1]*scale).tolist())
        print(p,'scale',scale,'amplitude',limit,'fits',row)
    (HERE/'comparison.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':
    main()

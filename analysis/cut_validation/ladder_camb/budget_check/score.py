"""Portable, independent covariance calculation for the Roman IA tolerance test."""
from pathlib import Path
import json
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
F = np.load(HERE/'response.npz')
K, Z = F['k'], F['z']
BAR = 0.3
MODELS = ('NLA', 'TATT')
PROBES = ('cs','3x2')
CUTS = ('none','0.2','0.25','0.3','0.35','0.4','0.5','0.6')


def kernel(field, independent=False):
    """Full two-field covariance in (spectrum, k, z) order."""
    knl, lu, a, lz, rho = field
    u = .5*np.log10(1+(K/knl)**2)
    def corr(x,l):
        return np.exp(-.5*((x[:,None]-x)/l)**2)
    base = np.kron(a+(1-a)*corr(u,lu),corr(np.log1p(Z),lz))
    c = np.repeat(rho+(1-rho)/(1+(K/knl)**2),len(Z))
    if independent:
        c[:] = 0
    d = np.sqrt(1-c*c)
    return np.block([[base,base*c],[base*c[:,None],base*(np.outer(c,c)+np.outer(d,d))]])


def operator(key, compact=True):
    g,e,b,p = F[key+'_A']
    return np.array([g,e+b+p*compact])


def cov(A, C, shape):
    U = (A*shape[:,:,None,None]).reshape(-1,2)
    return U.T@C@U


def rms(V):
    return np.sqrt(np.diag(V))


def box(V, scale):
    """Probability of both systematic shifts inside the box, zero drift."""
    a,b = rms(V)*scale
    rho = V[0,1]/np.prod(rms(V))
    den = np.sqrt(1-rho*rho)
    xlim = min(10.,BAR/a)
    def integrand(x):
        return np.exp(-x*x/2)/np.sqrt(2*np.pi)*(
            ndtr((BAR/b-rho*x)/den)-ndtr((-BAR/b-rho*x)/den))
    return quad(integrand,-xlim,xlim,epsabs=1.e-10)[0]


def assess(V,mu):
    r = rms(V)
    scale = BAR/r.max()
    feasible = np.max(abs(mu)) <= BAR
    left = np.min(np.sqrt(np.maximum(0,BAR**2-mu**2))/r) if feasible else None
    return dict(rms=r.tolist(),cov=V.tolist(),zero=scale,left=left,
                box_at_zero=box(V,scale),
                scale95=brentq(lambda x:box(V,x)-.95,scale*.05,scale))


def readbands(filename):
    b=json.loads((HERE.parent/'tolerance'/filename).read_text())
    return {p:np.array([np.interp(np.log(K),np.log(b['k']),row)
                        for row in b['bands'][p]['fiducial']]) for p in PROBES}


def main():
    C = kernel(F['field'])
    assert np.linalg.eigvalsh(C).min()>-1e-9
    old = readbands('nocut_band.json')
    fixed = readbands('checked_nocut_band.json')
    result = {}
    one = np.ones_like(K)
    amplitude = np.stack([one,2*one])
    # Same draws for every fit. Check both fits simultaneously, without
    # treating their inferences from the same injected sky as independent.
    rng=np.random.default_rng(1222)
    for p in PROBES:
        for cut in CUTS:
            for m in MODELS:
                key = f'{p}_{m}_{cut}'
                mu=F[key+'_mu']
                A=operator(key)
                V=cov(A,C,amplitude)
                row=dict(drift=mu.tolist(),amp=assess(V,mu),
                         held=assess(cov(operator(key,False),C,amplitude),mu))
                if cut=='none':
                    row['old']=assess(cov(A,C,old[p]),mu)
                    row['checked']=assess(cov(A,C,fixed[p]),mu)
                    row['checked_pass']=box(np.array(row['checked']['cov']),1.)
                    row['controls']={}
                    for label,w in [('GI', [1,0]),('II',[0,1]),('equal',[1,1])]:
                        row['controls'][label]=BAR/rms(cov(A,C,np.outer(w,one))).max()
                    for label,c in [('independent',kernel(F['field'],True)),
                                    ('coherent_z',kernel([*F['field'][:3],np.inf,F['field'][4]]))]:
                        row['controls'][label]=BAR/rms(cov(A,c,amplitude)).max()
                    for label,window in [('core',(.2<=K)&(K<=2)),('low',K<=2),('high',K>=.2)]:
                        row['controls'][label]=BAR/rms(cov(A,C,amplitude*window)).max()
                    assert max(row['checked']['rms'])<=BAR+1.e-10
                result[key]=row
    joint={}
    for p in PROBES:
        a=np.concatenate([operator(f'{p}_{m}_none') for m in MODELS],axis=-1)
        joint[p]={}
        for name,b in [('amp',amplitude),('checked',fixed[p])]:
            R=(a*b[:,:,None,None]).reshape(-1,4)
            V=R.T@C@R
            scale=BAR/rms(V).max()
            x=rng.multivariate_normal(np.zeros(4),V,size=200000)
            peak=np.max(np.abs(x),axis=1)
            joint[p][name]=dict(scale=scale,scale95=BAR/np.quantile(peak,.95),
                                 pass_at_rms=np.mean(peak*scale<=BAR),cov=V.tolist())
            if name=='checked':
                np.testing.assert_allclose(scale,1.,atol=1.e-10)
    (HERE/'scores.json').write_text(json.dumps(dict(rows=result,joint=joint),indent=2,allow_nan=False)+'\n')
    for k,v in result.items():
        if k.endswith('none') or k.endswith('0.35'):
            print(k, 'amp, left %',100*v['amp']['zero'],100*(v['amp']['left'] or 0),
                  'old',v.get('old',{}).get('rms'),'new',v.get('checked',{}).get('rms'))
            print({q:round(x*100,3) for q,x in v.get('controls',{}).items()})
    for p in joint:
        for q,v in joint[p].items():
            print(p,q,{k:round(x,5) for k,x in v.items() if k!='cov'})

if __name__=='__main__':
    main()

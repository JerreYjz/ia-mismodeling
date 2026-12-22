"""Check the tight TATT fit with refreshed nuisance derivatives at accepted iterates."""
from precision import HERE, use_backend, setup
import json
import numpy as np
from scipy.optimize import least_squares


def run():
    use_backend('tight')
    S,ref,w,_=setup('3x2','TATT')
    f=np.load(HERE/'cache/3x2_TATT_tight.npz')
    v,s=S.vector(ref)
    np.testing.assert_allclose(f['data'],v,atol=1e-15)
    S.d=v+np.load(HERE/'mocks.npz')['3x2|TATT'][0]
    T=np.vstack([f['J'],np.diag(w)])
    G=np.zeros((2,len(ref)))
    G[0,4],G[1]=1.,f['g']
    sig=np.linalg.norm(G@np.linalg.pinv(T),axis=1)
    def fun(x):
        return np.r_[S.resid(x),w*(x-ref)]
    def jac(x):
        # CAMB cosmology columns fixed. All 21 nuisance columns updated.
        B=T.copy()
        if np.any(x!=ref):
            B[:len(f['J']),5:]=S.jac(x,range(5,len(x)))[0][:,5:]
        return B
    out=[]
    def record(x):
        r=fun(x)
        z=np.array([x[4]-ref[4],S.vector(x)[1]-s])/sig
        row=dict(chi2=float(r@r),shift=z.tolist())
        print(row,flush=True)
        out.append(row)
        return r
    opt=least_squares(record,ref,jac=jac,bounds=(S.lo,S.hi),x_scale=1/np.linalg.norm(T,axis=0),
                      max_nfev=10,xtol=1.e-7,ftol=1.e-6,gtol=1.e-6)
    r=record(opt.x)
    B=jac(opt.x)
    result=dict(status=opt.message,calls=out,
                projected_step=float(np.linalg.norm(B@np.linalg.lstsq(B,r,rcond=None)[0])))
    (HERE/'refresh.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    run()

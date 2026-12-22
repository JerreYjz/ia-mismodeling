"""Recompute no-cut maps at the old reference using the isolated tight backend."""
from precision import HERE, setup, use_backend
import sys
import numpy as np
from tol_nocut_refit import TS
import tol_analysis as ta

def run(p,m):
    use_backend('tight')
    S,ref,w,old=setup(p,m)
    v,s=S.vector(ref)
    assert (HERE/'cache/tight') in __import__('pathlib').Path(sys.modules['camb'].__file__).resolve().parents
    path=HERE/'cache'/f'{p}_{m}_tight.npz'
    if not path.exists():
        J,g=S.jac(ref)
        np.savez(path,J=J,g=g,ref=ref,data=v)
    f=np.load(path)
    np.testing.assert_allclose(f['ref'],ref)
    np.testing.assert_allclose(f['data'],v,atol=1.e-15)
    M,sig=TS.linmap(S,f['J'],f['g'],w)
    k,z,R=ta.cells()
    ii=R['ee']+R['bb']
    ii[:,:,:1080]+=np.load(HERE.parent/'tolerance/resp_cp.npz')['cp']
    A=np.stack([ta.push(M,S.mask,v) for v in (R['gi'],ii)])
    np.savez_compressed(HERE/f'tight_{p}_{m}.npz',M=M,sig=sig,A=A,ref=ref)
    print(p,m,np.linalg.norm(M-old)/np.linalg.norm(old),flush=True)

if __name__=='__main__':
    run(*sys.argv[1:])

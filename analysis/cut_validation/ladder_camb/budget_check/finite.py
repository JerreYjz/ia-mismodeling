"""Independent local refit of the original matched mock. Run via cocoa_python.sh."""
import sys
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from tol_nocut_refit import setup, TS


def run(probe, model, draw, tight=False):
    suffix = '_tight' if tight else ''
    if tight:
        from precision import use_backend
        use_backend('tight')
    S, ref, w, old = setup(probe, model)
    path = HERE / 'cache' / f'{probe}_{model}{suffix}.npz'
    path.parent.mkdir(exist_ok=True)
    X = np.load(HERE/'mocks.npz')[f'{probe}|{model}'][:, :len(S.mask)]
    data, s8 = S.vector(ref)
    if not path.exists():
        J, g = S.jac(ref)
        np.savez(path, J=J, g=g, ref=ref, data=data)
    with np.load(path) as f:
        np.testing.assert_allclose(ref, f['ref'])
        np.testing.assert_allclose(data, f['data'], atol=1.e-15)
        J, g = f['J'], f['g']
    M, sig = TS.linmap(S, J, g, w)
    mismatch = np.linalg.norm(M-old)/np.linalg.norm(old)
    print('map mismatch', mismatch, flush=True)
    if not tight:
        assert mismatch < 1.e-3
    else:
        assert (HERE/'cache'/'tight') in Path(sys.modules['camb'].__file__).resolve().parents
    # Report the original and candidate band shifts under the recomputed map.
    import score
    key = f'{probe}_{model}_none'
    # Reproject cells with the changed model derivatives, holding truth responses fixed.
    import tol_analysis as ta
    k,z,r = ta.cells()
    ii = r['ee']+r['bb']
    ii[:,:,:1080] += np.load(HERE.parent/'tolerance/resp_cp.npz')['cp']
    A = np.stack([ta.push(M,S.mask,col) for col in (r['gi'],ii)])
    C = score.kernel(score.F['field'])
    checked = score.readbands('checked_nocut_band.json')[probe]
    band_rms = score.rms(score.cov(A,C,checked))
    amp_rms = score.rms(score.cov(A,C,np.stack([np.ones_like(k),2*np.ones_like(k)])))
    if not tight:
        np.testing.assert_allclose(A,score.operator(key),atol=1.e-7)
    S.d = data + X[draw]
    lin = M @ X[draw, S.mask]
    # Full forward model, with an approximate trust-region Jacobian.
    # Use secant corrections in whitened model coordinates on accepted steps.
    T = np.vstack([J, np.diag(w)])
    scales = np.linalg.norm(T,axis=0)
    state = {}
    calls = []
    def fun(x):
        r = np.r_[S.resid(x), w*(x-ref)]
        z = np.array([x[S.names.index('omegam')]-ref[S.names.index('omegam')], S.vector(x)[1]-s8])/sig
        calls.append(dict(chi2=float(r@r), shift=z.tolist()))
        print(len(calls), calls[-1], flush=True)
        return r
    def jac(x):
        r = np.r_[S.resid(x), w*(x-ref)]
        if state:
            dx = x-state['x']
            dt = T@dx
            if dt@dt > 1.e-6:
                state['B'] += np.outer(r-state['r']-state['B']@dx, dt@T)/(dt@dt)
        else:
            state['B'] = T.copy()
        state.update(x=x.copy(),r=r)
        return state['B'].copy()
    opt = least_squares(fun, ref, jac=jac, bounds=(S.lo,S.hi), x_scale=1/scales,
                        max_nfev=14, ftol=1e-6, xtol=1e-7, gtol=1e-6)
    final = fun(opt.x)
    result = dict(probe=probe,model=model,draw=draw,linear=lin.tolist(),calls=calls,
                  map_relative_error=float(mismatch), checked_rms=band_rms.tolist(), amp_limit=float(.3/max(amp_rms)),status=opt.message,chi2=float(final@final),
                  approximate_step_norm=float(np.linalg.norm(T@np.linalg.lstsq(T,final,rcond=None)[0])))
    (HERE/f'finite_{probe}_{model}_{draw}{suffix}.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    run(sys.argv[1],sys.argv[2],int(sys.argv[3]),'tight' in sys.argv)

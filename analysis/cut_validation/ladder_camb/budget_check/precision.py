"""Paired finite differences along the exact same NLA parameter direction."""
from pathlib import Path
import sys
import json
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from tol_nocut_refit import setup, FM

def use_backend(version):
    path = HERE/'cache'/version
    original = FM.Setup.use_camb
    def use(info,L):
        original(info,L)
        info['theory']['camb']['path'] = str(path)
    FM.Setup.use_camb = staticmethod(use)
    sys.path.insert(0,str(path))

def run(version):
    use_backend(version)
    S, ref, w, _ = setup('3x2','NLA')
    v,s = S.vector(ref)
    assert (HERE/'cache'/version) in Path(sys.modules['camb'].__file__).resolve().parents
    f = np.load(HERE/'cache/3x2_NLA.npz')
    e = np.load(HERE/'mocks.npz')['3x2|NLA'][0]
    S.d = v+e
    def residual(x):
        return np.r_[S.resid(x),w*(x-ref)]
    r = residual(ref)
    T = np.vstack([f['J'],np.diag(w)])
    d = -np.linalg.pinv(T)@r
    out = dict(baseline_difference=float(np.linalg.norm(S.Lw@(v-f['data'])[S.mask])),steps=[])
    print(out,flush=True)
    if version=='stock':
        assert out['baseline_difference']<1e-5
    for h in (1.,.5,.25):
        y,z=residual(ref+h*d),residual(ref-h*d)
        slope=(y-z)/(2*h)
        if h==1:
            first=slope
        step=dict(h=h,even=float(np.linalg.norm((y+z)/2-r)),
                  slope_change=float(np.linalg.norm(slope-first)/np.linalg.norm(first)),
                  plus=float(y@y),minus=float(z@z))
        out['steps'].append(step)
        print(step,flush=True)
        (HERE/f'precision_{version}.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':
    run(sys.argv[1])

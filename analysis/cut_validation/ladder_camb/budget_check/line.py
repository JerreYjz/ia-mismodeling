"""Test the first-order data model along the Fisher solution of a failed refit."""
from pathlib import Path
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from tol_nocut_refit import setup


def main():
    S, ref, w, _ = setup('3x2','NLA')
    f = np.load(HERE/'cache/3x2_NLA.npz')
    v, s = S.vector(ref)
    np.testing.assert_allclose(v,f['data'],atol=1e-15)
    e = np.load(HERE/'mocks.npz')['3x2|NLA'][0]
    S.d = v+e
    def residual(x):
        return np.r_[S.resid(x), w*(x-ref)]
    r = residual(ref)
    T = np.vstack([f['J'], np.diag(w)])
    U = np.linalg.pinv(T)
    delta = -U@r
    results = []
    for scale in [1.,-1.,.5,-.5,.25,-.25]:
        t = ref+scale*delta
        actual = residual(t)
        linear = r+T@(t-ref)
        diff = actual-linear
        row = dict(scale=scale,actual_chi2=float(actual@actual),linear_chi2=float(linear@linear),
                   difference_norm=float(np.linalg.norm(diff)),
                   predicted_change=float(np.linalg.norm(linear-r)),
                   relative=float(np.linalg.norm(diff)/np.linalg.norm(linear-r)))
        print(row,flush=True)
        results.append(row)
    (HERE/'line.json').write_text(json.dumps(results,indent=2)+'\n')

if __name__=='__main__':
    main()

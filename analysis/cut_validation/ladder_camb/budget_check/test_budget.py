"""Regression tests. No CAMB or private input tables required."""
import unittest
import sys
from pathlib import Path
import numpy as np
import json

sys.path.insert(0,str(Path(__file__).resolve().parent))
import score as s
from evaluate import evaluate
sys.path.insert(0,str(s.HERE.parent))
import tol_band as tb
import tol_nocut_band as band


class Budget(unittest.TestCase):
    def test_field_against_dense(self):
        # Cross-check the separable calculation with the explicit block matrix.
        C = s.kernel(s.F['field'])
        field = tb.Field(s.K,s.Z,*s.F['field'])
        rng = np.random.default_rng(1234)
        for p in s.PROBES:
            for m in s.MODELS:
                A = s.operator(f'{p}_{m}_none')
                b = rng.normal(size=(2,len(s.K)))
                np.testing.assert_allclose(field.var(A*b[:,:,None,None]),s.cov(A,C,b),atol=1e-10)

    def test_final_calibration(self):
        b = json.loads((s.HERE.parent/'tolerance/checked_nocut_band.json').read_text())
        for p in s.PROBES:
            a = {m:s.operator(f'{p}_{m}_none')*np.array([1,2])[:,None,None,None]
                 for m in s.MODELS}
            old = s.readbands('nocut_band.json')[p]
            fixed, _ = band.calibrate(s.K,s.K,old,a,tb.Field(s.K,s.Z,*s.F['field']))
            self.assertLess(fixed[0,0],old[0,0])
            np.testing.assert_allclose(fixed,s.readbands('checked_nocut_band.json')[p],rtol=1e-10)
            for row in b['calibration'][p].values():
                self.assertAlmostEqual(max(np.max(v) for v in row['rms'].values()),.3)

    def test_all_masks_and_extrema(self):
        for p in s.PROBES:
            for m in s.MODELS:
                for cut in s.CUTS:
                    key=f'{p}_{m}_{cut}'
                    M=s.F[key+'_M']
                    self.assertEqual(M.shape[1],sum(s.F[key+'_mask']))
                    self.assertAlmostEqual(max(abs(M@s.F[key+'_worst'])),s.BAR)
                    self.assertLessEqual(s.rms(s.F[key+'_gram']).max(),1.000001)

    def test_deterministic_interval(self):
        key='cs_NLA_none'
        mask=s.F[key+'_mask']
        zeros=np.zeros(len(mask))
        self.assertIsNone(evaluate(key,zeros,True)['interval'])
        self.assertEqual(evaluate(key,zeros)['interval'],[0.,'unbounded'])
        v=2*s.F[key+'_worst']
        self.assertAlmostEqual(evaluate(key,v)['interval'][1],.5)
        correction=-np.linalg.pinv(s.F[key+'_M'])@s.F[key+'_mu']
        lo,hi=evaluate(key,correction,True)['interval']
        self.assertTrue(0 < lo < 1 < hi)

    def test_shift_with_drift(self):
        r=s.assess(np.eye(2),np.array([.18,.1]))
        self.assertAlmostEqual(r['left'],.24)
        self.assertAlmostEqual(s.box(np.eye(2),r['scale95']),.95)
        self.assertIsNone(s.assess(np.eye(2),np.array([-.31,0]))['left'])

    def test_heldout_responses(self):
        rows=json.loads((s.HERE/'injections.json').read_text())
        self.assertEqual(len(rows),8)
        self.assertLess(max(q['closure'] for q in rows),1e-8)
        for p in s.PROBES:
            for m in s.MODELS:
                key=f'{p}_{m}'
                for i in [0,1]:
                    expected=.01*s.operator(key+'_none')[i].sum((0,1))
                    np.testing.assert_allclose(rows[i]['shifts'][key][0],expected,atol=1e-8)

    def test_mock_shift(self):
        X=np.load(s.HERE/'mocks.npz')
        for m in s.MODELS:
            key=f'3x2_{m}_none'
            old=json.loads((s.HERE.parent/f'tolerance/nocut_refit_3x2_{m}.json').read_text())
            y=X[f'3x2|{m}'][0,s.F[key+'_mask']]
            np.testing.assert_allclose(s.F[key+'_M']@y,old['refits'][0]['lin'],atol=1.e-7)


if __name__=='__main__':
    unittest.main()

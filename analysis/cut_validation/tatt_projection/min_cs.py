#!/usr/bin/env python3
"""The emulator minimizer of the B_cs chain: fisher_minimize's own minimizer (3 starts, extra starts of the
reference fit) on the step-2 FLAMINGO data, cosmic shear at K0 0.2, with the chain's Gaussian covariance.

fisher_minimize.py alone would use example1_cov for cosmic shear; only the whitening is replaced here.
Writes runs/v1/min/B_cs.json in the format of B_3x2.json.

    OMP_NUM_THREADS=4 bash ../gbias_ia_test/cocoa_python.sh $PWD/min_cs.py
"""
import os
import sys

import make_runs as R

FM = R.FM


class GaussianSetup(FM.Setup):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        assert self.probe == "cs"
        R.gaussian_xi(self)


if __name__ == "__main__":
    FM.Setup = GaussianSetup
    out = os.path.join(R.HERE, "runs", "v1", "min", "B_cs.json")
    sys.argv = ["fisher_minimize.py", "--data", R.STEP2, "--fix-m", "--flamb1", "--cmb", "--out", out, "--probe", "cs",
                "--w", "0.2", "--w8", "0.15", "--extra-starts", "TATT", "0.2", "FLAMlinbEB"]
    FM.main()

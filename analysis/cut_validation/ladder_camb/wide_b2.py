#!/usr/bin/env python3
"""Does the b2 prior bound of lens bin 8 set the step-3 shifts?

Every step-3 reference fit puts b2 of lens bin 8 at its bound, +5. This runs the same Fisher fit
(fisher_minimize.py, same arguments) with the b2 bounds of all lens bins widened to [-W, W].

    bash ../gbias_ia_test/cocoa_python.sh $PWD/wide_b2.py W <a line of jobs_step3.txt, with its own --out>
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import fisher_minimize as FM                       # noqa: E402

W = float(sys.argv.pop(1))
assert "--oneloop" in sys.argv and "--out" in sys.argv
FM.BOUNDS.update({p: (-W, W) for p in FM.B2})
FM.main()

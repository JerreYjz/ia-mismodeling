#!/usr/bin/env python3
"""List the files a non-Limber ladder fit opens from Python, for copying the inputs to a cluster.
Files read by cosmolike's C code (the dataset's n(z), covariance, mask) are not seen: copy the whole
projects/roman_real/data folder. hpc/inputs_repo.txt was written from this trace, plus the other two
data vectors and the jobs and hpc folders.

    python trace_inputs.py      (cocoa environment, from Cocoa's root folder)

Builds the 3x2pt Setup of every model family (NLA, TATT, NLAzp, TATTzp; NLA with --oneloop) and evaluates
one vector, with an audit hook recording every file opened. Writes hpc/inputs_repo_trace.txt (files of the
ia_mismodeling repository, relative to its root) and hpc/inputs_cocoa.txt (files under Cocoa's root that
are not code: data, yaml, datasets), and prints the Python packages and shared libraries used.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CV = os.path.dirname(os.path.dirname(HERE))
REPO = os.path.dirname(os.path.dirname(CV))
COCOA = os.getcwd()
seen = set()


def hook(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        try:
            seen.add(os.path.realpath(os.fsdecode(args[0])))
        except (TypeError, ValueError):
            pass


sys.addaudithook(hook)
sys.path.insert(0, CV)
import fisher_minimize as FM                       # noqa: E402

FM.CAMB, FM.NONLIMBER = True, True
FM.MM, FM.PRIOR = [], {p: FM.PRIOR[p] for p in FM.DZ}
FM.B1_TRUE = list(FM.B1_FLAM)
FM.DATA = os.path.join(CV, "ladder_camb_nonlimber", "data", "fid_dv_step3.npz")
for mdl, ol in (("NLA", False), ("TATT", False), ("NLAzp", False), ("TATTzp", False), ("NLA", True)):
    S = FM.Setup(mdl, 0.2, "S1D", "3x2", cmb=True, gt=0.2, wc=0.2, w8=0.15, oneloop=ol)
    S.vector(S.theta(FM.FID, {}, list(FM.IA_START[mdl])))
FM.common_masks_3x2()
real_repo, real_cocoa = os.path.realpath(REPO), os.path.realpath(COCOA)
repo = sorted(os.path.relpath(f, real_repo) for f in seen if f.startswith(real_repo + os.sep) and os.path.isfile(f))
code = (".py", ".pyc", ".so", ".dylib")
cocoa = sorted(os.path.relpath(f, real_cocoa) for f in seen
               if f.startswith(real_cocoa + os.sep) and os.path.isfile(f) and not f.endswith(code)
               and "/.local/" not in f and "site-packages" not in f)
open(os.path.join(HERE, "inputs_repo_trace.txt"), "w").write("\n".join(repo) + "\n")
open(os.path.join(HERE, "inputs_cocoa.txt"), "w").write("\n".join(cocoa) + "\n")
libs = sorted({f for f in seen if f.endswith((".so", ".dylib")) and real_cocoa in f})
print(f"{len(repo)} repository files -> hpc/inputs_repo_trace.txt")
print(f"{len(cocoa)} Cocoa data files -> hpc/inputs_cocoa.txt")
print("compiled libraries opened under Cocoa:")
for f in libs:
    print("  ", os.path.relpath(f, real_cocoa))

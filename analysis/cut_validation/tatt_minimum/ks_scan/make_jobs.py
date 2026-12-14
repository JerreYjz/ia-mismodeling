"""Job file of the stitch-scale scan: cosmic-shear NLA and TATT Fisher FoB on the data stitch with k_s moved
from 0.05 to 0.03, 0.04, 0.06, 0.07, 0.085, 0.1, 0.12 h/Mpc (data from ../data_stitch.py --ks X), at the 11 cuts of
results_ds.json and with its options. k_s = 0.05 is results_ds.json itself. Writes jobs.txt; run with run.sh.
Also the z-dependent stitch scale k_s(z) = X/D(z) for X = 0.02, 0.03, 0.04, 0.05 (data_stitch.py --ks-growth X):
jobs_growth.txt, run after jobs.txt by run_growth.sh."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
KS = (0.03, 0.04, 0.06, 0.07, 0.085, 0.1, 0.12)
K0 = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.8)
OPTS = "--fix-m --flamb1 --cmb --probe cs --w 0.2 --w8 0.15 --fisher-only"

lines = []
for model, extra in (("TATT", " --extra-starts"), ("NLA", "")):       # slow TATT first, for load balance
    for ks in KS:
        for k0 in K0:
            data = os.path.abspath(os.path.join(DATA, f"fid_dv_data_stitch_ks{ks:g}.npz"))
            out = os.path.join(HERE, "results.json")
            lines.append(f"--data {data} {OPTS}{extra} --out {out} {model} {k0:g} FLAMlinbDSks{ks:g}")
open(os.path.join(HERE, "jobs.txt"), "w").write("\n".join(lines) + "\n")
print(len(lines), "jobs")

KSD = (0.02, 0.03, 0.04, 0.05)
lines = []
for model, extra in (("TATT", " --extra-starts"), ("NLA", "")):
    for ks in KSD:
        for k0 in K0:
            data = os.path.abspath(os.path.join(DATA, f"fid_dv_data_stitch_ksD{ks:g}.npz"))
            out = os.path.join(HERE, "results.json")
            lines.append(f"--data {data} {OPTS}{extra} --out {out} {model} {k0:g} FLAMlinbDSksD{ks:g}")
open(os.path.join(HERE, "jobs_growth.txt"), "w").write("\n".join(lines) + "\n")
print(len(lines), "growth jobs")

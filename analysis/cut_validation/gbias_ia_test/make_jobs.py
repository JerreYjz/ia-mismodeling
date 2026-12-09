#!/usr/bin/env python3
"""Write jobs.txt from design.yaml: one fisher_minimize.py command line per fit
not yet in results.json (--all: every fit). jobs() and keys are shared with
check_fits.py. GBIAS_DESIGN=<file> reads another design (for example
design_bpca.yaml), whose `out` names its results file and `bpca` the number of
baryon PCs in the model. `injection: none` leaves the galaxy bias of the data
linear (fisher_minimize.py without --gbias). `b1: flam` puts FLAMINGO's linear
bias in the data instead of B1_FID (fisher_minimize.py --flamb1, key |fb1).

    python make_jobs.py [--all]          (cocoa Python)"""
import json
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
DESIGN = os.path.join(HERE, os.environ.get("GBIAS_DESIGN", "design.yaml"))
OUT = os.path.join(HERE, yaml.safe_load(open(DESIGN)).get("out", "results.json"))
JOBS = os.path.join(HERE, "jobs.txt" if OUT.endswith("/results.json") else "jobs_" + os.path.basename(OUT)[8:-5] + ".txt")


def jobs():
    """(key in results.json, model name, probe, K0, command line) of every fit."""
    d = yaml.safe_load(open(DESIGN))
    nq = d.get("bpca", 0)
    gb = d["injection"] != "none"     # injection: none keeps the data's galaxy bias linear (no --gbias)
    fb1 = d.get("b1", "fid") == "flam"  # b1: flam, FLAMINGO's linear bias in the data (--flamb1)
    rows = []
    for name, m in d["models"].items():
        for probe, q in d["probes"].items():
            for K in q["K0"]:
                ol, xs = m["bias"] == "oneloop", m.get("extra_starts", False)
                gt = q.get("gt_cut")
                key = (f"{probe}{'+cmb' if d['cmb'] else ''}|{m['ia']}|{K:g}|{d['truth']}"
                       + (f"|gt{gt:g}" if probe == "3x2" and gt != 0.3 else "")
                       + (f"|w{d['w_cut']:g}" if d["w_cut"] != 0.2 else "") + f"|w8:{d['w8_cut']:g}" + (f"|gb{d['injection']}" if gb else "")
                       + ("|fb1" if fb1 else "") + ("|ol" if ol else "") + ("|xs" if xs else "") + (f"|bpca{nq}" if nq else "") + "|fisher")
                cmd = (f"--yaml {HERE}/models/{name}.yaml --out {OUT} --probe {probe}" + (" --cmb" if d["cmb"] else "")
                       + (f" --gt {gt:g}" if probe == "3x2" else "")
                       + f" --w {d['w_cut']:g} --w8 {d['w8_cut']:g}" + (f" --gbias {d['injection']}" if gb else "") + (" --flamb1" if fb1 else "") + " --fisher-only"
                       + (" --oneloop" if ol else "") + (" --extra-starts" if xs else "") + (f" --bpca {nq}" if nq else "")
                       + f" {m['ia']} {K:g} {d['truth']}")
                rows.append((key, name, probe, K, cmd))
    assert len({r[0] for r in rows}) == len(rows)
    return rows


def main():
    done = json.load(open(OUT))["runs"] if os.path.exists(OUT) else {}
    rows = jobs()
    todo = rows if "--all" in sys.argv else [r for r in rows if r[0] not in done]
    open(JOBS, "w").write("".join(r[4] + "\n" for r in todo))
    print(f"{len(rows)} fits in the design, {len(todo)} in {os.path.basename(JOBS)}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Job lists of the non-Limber CAMB ladder: every fit of the CAMB ladder (ladder_camb/make_jobs.py and
its minimizer checks) with gamma_t and w computed without the Limber approximation (--nonlimber).
Nothing else changes: same models, probes, cuts, priors, starts and flags.

    fisher   steps 1 to 3, every model, 2x2pt and 3x2pt, the 11 K0 of the ladder (Fisher only)
    min      the bounded minimizer at every point the Limber ladder checked (ladder_camb/jobs_*min*.txt),
             2x2pt and 3x2pt

Cosmic shear is left out: cosmolike has no non-Limber xi_+-, so its fits equal the Limber ones bit for
bit (ladder_camb/results_step{1,2,3}.json, keys "cs+cmb|...").

Each line of jobs/<list>.tsv is   <id> TAB <estimated seconds> TAB <fisher_minimize arguments>
with two tokens the queue runner (hpc/run_queue.sh) replaces on the machine it runs on:
    {CV}   the folder analysis/cut_validation of the repository
    {OUT}  the run's result folder; every fit writes its own {OUT}/<list>/<id>.json
Lines are sorted by the time the Limber fit took (longest first), so the slowest fits start first.

    python make_jobs_nonlimber.py      -> jobs/fisher.tsv, jobs/min.tsv, jobs/test.tsv
"""
import glob
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
LIMBER = os.path.join(os.path.dirname(HERE), "ladder_camb")
K0 = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.8]
ORDER = ["TATTzp", "TATTz", "NLAzp", "NLAz", "TATT", "NLA"]
START = {"NLA": "2,0.8", "TATT": "2,0.8,1,0.8,1"}               # step 1: the injected values
LABEL = {1: "TATTfid", 2: "FLAMlinbEB", 3: "FLAMnlbEB"}
PLAN = {1: ["TATT", "NLA"], 2: ORDER, 3: ORDER}
PROBES = ("3x2", "2x2")


def args(step, probe, model, K, fisher, ia_start=None, extra=None, lst="fisher"):
    """The fisher_minimize arguments of ladder_camb/make_jobs.line, plus --nonlimber and the paths."""
    jid = job_id(step, probe, model, K)
    if extra is None:
        extra = model == "TATT" and step > 1
    if ia_start is None and step == 1:
        ia_start = START[model]
    return (f"--camb --nonlimber --data {{CV}}/ladder_camb_nonlimber/data/fid_dv_step{step}.npz"
            + (" --oneloop" if step == 3 else "") + f" --fix-m --flamb1 --cmb --out {{OUT}}/{lst}/{jid}.json"
            + f" --probe {probe}" + (" --gt 0.2" if probe == "3x2" else "") + " --w 0.2 --w8 0.15"
            + (f" --ia-start {ia_start}" if ia_start else "")
            + (" --extra-starts" if extra else "")
            + (" --fisher-only" if fisher else "") + f" {model} {K:g} {LABEL[step]}")


def job_id(step, probe, model, K):
    return f"s{step}_{probe}_{model}_K{K:g}"


def limber_seconds():
    """Wall time of every Limber fit, by (step, probe, model, K0, fisher?)."""
    t = {}
    for f in glob.glob(os.path.join(LIMBER, "results_step[123].json")) + \
            glob.glob(os.path.join(LIMBER, "results_step[123]_min.json")):
        step = int(re.search(r"step(\d)", f).group(1))
        for k, v in json.load(open(f))["runs"].items():
            t[(step, v["probe"], v["model"], float(v["K0"]), "|fisher" in k)] = float(v.get("seconds", 0))
    return t


def minimizer_points():
    """(step, probe, model, K0, ia_start, extra) of every minimizer line of the Limber ladder, 2x2/3x2."""
    pts = {}
    for f in sorted(glob.glob(os.path.join(LIMBER, "jobs_*min*.txt"))):
        for ln in open(f):
            if not ln.strip() or "--fisher-only" in ln:
                continue
            tok = ln.split()
            probe = tok[tok.index("--probe") + 1]
            if probe == "cs":
                continue
            step = int(re.search(r"fid_dv_step(\d)", ln).group(1))
            model, K = tok[-3], float(tok[-2])
            ia = tok[tok.index("--ia-start") + 1] if "--ia-start" in tok else None
            pts[(step, probe, model, K)] = (ia, "--extra-starts" in tok)
    return pts


def write(name, rows):
    rows = sorted(rows, key=lambda r: -r[1])
    os.makedirs(os.path.join(HERE, "jobs"), exist_ok=True)
    path = os.path.join(HERE, "jobs", f"{name}.tsv")
    with open(path, "w") as fh:
        for jid, sec, a in rows:
            fh.write(f"{jid}\t{sec:.0f}\t{a}\n")
    print(f"{len(rows):4d} jobs, {sum(r[1] for r in rows)/3600:6.1f} h of Limber fit time (2 threads) -> {path}")


def main():
    T = limber_seconds()
    fisher = [(job_id(s, p, m, K), T.get((s, p, m, K, True), 600.0), args(s, p, m, K, True))
              for s, models in PLAN.items() for m in models for p in PROBES for K in K0]
    write("fisher", fisher)
    mins = [(job_id(s, p, m, K), T.get((s, p, m, K, False), 7200.0),
             args(s, p, m, K, False, ia_start=ia, extra=xs, lst="min"))
            for (s, p, m, K), (ia, xs) in minimizer_points().items()]
    write("min", mins)
    # a short test list: the fastest fit of each step and each kind of model
    pick = [(1, "2x2", "NLA", 0.2), (2, "3x2", "NLA", 0.2), (2, "3x2", "NLAzp", 0.2), (3, "3x2", "NLA", 0.2)]
    write("test", [(job_id(s, p, m, K), T.get((s, p, m, K, True), 600.0), args(s, p, m, K, True, lst="test"))
                   for s, p, m, K in pick])


if __name__ == "__main__":
    main()

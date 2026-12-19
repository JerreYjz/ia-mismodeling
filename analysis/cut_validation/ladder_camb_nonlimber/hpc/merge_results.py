#!/usr/bin/env python3
"""Collect the per-fit results of a run into the files the notes read, plus a status table.

    python merge_results.py LIST[,LIST...]        (RUN_ROOT and CV from the environment or config.sh)

Writes, under $RUN_ROOT/merged/ (each file replaced atomically, so it is safe while fits still run):
    results_step{1,2,3}.json       Fisher fits      {"about", "runs": {key: row}}, as ladder_camb/
    results_step{1,2,3}_min.json   minimizer fits   results_step{S}[_min].json, keys ending in |nl
    status.json                    every job of the lists: state (done, failed, running, todo), seconds,
                                   host, the result keys, the max shift max(|mu_Om|, |mu_S8|) and the
                                   2D distance (fob), and the job's command
    status.txt                     the same as a table, plus counts and the total core-hours
The rows are copied unchanged from fisher_minimize's output.
"""
import glob
import json
import os
import re
import socket
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def env(name, default):
    return os.environ.get(name) or default


CV = env("CV", os.path.dirname(os.path.dirname(HERE)))
RUN_ROOT = env("RUN_ROOT", os.path.join(CV, "ladder_camb_nonlimber", "runs", env("RUN_TAG", "nonlimber_v1")))
JOBS = os.path.join(CV, "ladder_camb_nonlimber", "jobs")
THREADS = int(env("THREADS_PER_FIT", "2"))


def dump(obj, path):
    tmp = f"{path}.tmp.{socket.gethostname()}.{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1)
    os.replace(tmp, path)


def state_of(lst, jid):
    s = os.path.join(RUN_ROOT, "state", lst)
    for st in ("done", "failed"):
        f = os.path.join(s, st, jid)
        if os.path.exists(f):
            return st, open(f).read().split()
    if os.path.isdir(os.path.join(s, "claim", jid)):
        return "running", open(os.path.join(s, "claim", jid, "owner")).read().split() \
            if os.path.exists(os.path.join(s, "claim", jid, "owner")) else []
    return "todo", []


def main():
    lists = sys.argv[1].split(",") if len(sys.argv) > 1 else ["fisher", "min"]
    os.makedirs(os.path.join(RUN_ROOT, "merged"), exist_ok=True)
    merged, status = {}, {}
    about = None
    for lst in lists:
        for ln in open(os.path.join(JOBS, f"{lst}.tsv")):
            jid, est, args = ln.rstrip("\n").split("\t")
            step = int(re.match(r"s(\d)_", jid).group(1))
            st, info = state_of(lst, jid)
            row = dict(list=lst, step=step, state=st, limber_seconds=float(est), args=args, info=" ".join(info))
            if st == "done":
                row["seconds"] = float(info[0])
                row["host"] = info[1]
            f = os.path.join(RUN_ROOT, lst, f"{jid}.json")
            if os.path.exists(f) and st == "done":
                d = json.load(open(f))
                about = about or d.get("about")
                out = merged.setdefault(f"results_step{step}{'_min' if lst == 'min' else ''}.json", {})
                row["keys"] = sorted(d["runs"])
                for k, r in d["runs"].items():
                    out[k] = r
                    mu = r.get("mu") if "|fisher" not in k else r["flatprior"]["mu_mean_linear"]
                    if mu is not None:
                        tag = "fisher" if "|fisher" in k else "min"
                        row[f"maxshift_{tag}"] = max(abs(mu[0]), abs(mu[1]))
                        row[f"fob2d_{tag}"] = r.get("fob")
            status[f"{lst}/{jid}"] = row
    for name, runs in merged.items():
        dump(dict(about=about, merged_from=RUN_ROOT, runs=runs), os.path.join(RUN_ROOT, "merged", name))
    dump(dict(run_root=RUN_ROOT, written=time.strftime("%F %T"), jobs=status), os.path.join(RUN_ROOT, "merged", "status.json"))
    count = {}
    for r in status.values():
        count[(r["list"], r["state"])] = count.get((r["list"], r["state"]), 0) + 1
    ch = sum(r.get("seconds", 0) for r in status.values())*THREADS/3600
    lines = [f"{time.strftime('%F %T')}  {RUN_ROOT}",
             "  ".join(f"{l} {s}: {n}" for (l, s), n in sorted(count.items())) + f"   core-hours so far {ch:.1f}",
             f"{'job':34s} {'state':8s} {'h':>6s} {'h Limber':>8s} {'max shift':>9s} {'2D':>6s}"]
    for jid, r in status.items():
        ms = r.get("maxshift_min", r.get("maxshift_fisher"))
        fb = r.get("fob2d_min", r.get("fob2d_fisher"))
        lines.append(f"{jid:34s} {r['state']:8s} {r.get('seconds', 0)/3600:6.2f} {r['limber_seconds']/3600:8.2f} "
                     + (f"{ms:9.3f} {fb:6.3f}" if ms is not None else f"{'':9s} {'':6s}"))
    open(os.path.join(RUN_ROOT, "merged", "status.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines[:2]))
    print("merged:", ", ".join(f"{n} ({len(r)} runs)" for n, r in sorted(merged.items())) or "nothing yet")


if __name__ == "__main__":
    main()

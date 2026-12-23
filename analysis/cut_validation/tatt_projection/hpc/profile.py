#!/usr/bin/env python3
"""Where does the time of one projection-chain evaluation go on this machine?

    python profile.py YAML LABEL

Prints, in order: the CPUs this process may use, a fixed numpy/python benchmark (before and
after tensorflow and the model are loaded: if loading makes the benchmark slow, threads left by
tensorflow or torch are competing for the cores), the import and load times, the thread count,
and three evaluations (first point, an IA-only step, a cosmology step) with their CPU time
against wall time (CPU much below wall: the process waits or is starved; much above: it runs
threads), then cobaya's time per component. Run from Cocoa's root.
"""
import importlib.util
import os
import sys
import time

import numpy as np
import yaml

LABEL = sys.argv[2] if len(sys.argv) > 2 else ""


def say(msg):
    print(f"[{LABEL}] {msg}", flush=True)


def threads():
    try:
        for line in open("/proc/self/status"):
            if line.startswith("Threads:"):
                return int(line.split()[1])
    except OSError:
        return -1


def bench(tag):
    a = np.random.default_rng(0).standard_normal((300, 300))
    w, c = time.time(), time.process_time()
    for _ in range(20):
        a = np.tanh(a @ a.T/300)
    s = sum(i*i for i in range(2_000_000))
    say(f"benchmark {tag}: wall {time.time() - w:.2f} s, cpu {time.process_time() - c:.2f} s, threads {threads()}")
    return s


def timed(tag, f):
    w, c = time.time(), time.process_time()
    out = f()
    say(f"{tag}: wall {time.time() - w:.2f} s, cpu {time.process_time() - c:.2f} s, threads {threads()}")
    return out


def main():
    say(f"host {os.uname().nodename}; os.cpu_count {os.cpu_count()}; usable CPUs "
        f"{len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else 'n/a'}")
    say("env " + " ".join(f"{k}={os.environ.get(k)}" for k in
                         ("OMP_NUM_THREADS", "OMP_PROC_BIND", "OMP_WAIT_POLICY", "TF_NUM_INTRAOP_THREADS",
                          "TF_NUM_INTEROP_THREADS", "OPENBLAS_NUM_THREADS", "SLURM_CPUS_ON_NODE")))
    spec = importlib.util.find_spec("tensorflow")
    say(f"python {sys.executable}; tensorflow at {spec.origin if spec else None}")
    bench("at start")
    tf = timed("import tensorflow", lambda: __import__("tensorflow"))
    say(f"tensorflow {tf.__version__}: intra-op {tf.config.threading.get_intra_op_parallelism_threads()}, "
        f"inter-op {tf.config.threading.get_inter_op_parallelism_threads()}")
    bench("after tensorflow import")
    import torch
    say(f"torch {torch.__version__}: {torch.get_num_threads()} threads")
    from cobaya.model import get_model
    info = yaml.safe_load(open(sys.argv[1]))
    for k in ("sampler", "output", "resume"):
        info.pop(k, None)
    info["timing"] = True
    M = timed("model load", lambda: get_model(info))
    bench("after model load")
    import json
    meta = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs.json")))
    m = meta["runs"][os.path.basename(sys.argv[1])[:-5]]
    pt = dict(zip(m["names"], m["check_point"]))
    timed("evaluation 1 (check point)", lambda: M.loglikes(pt))
    timed("evaluation 2 (IA-only step)", lambda: M.loglikes(dict(pt, roman_A1_1=pt["roman_A1_1"] + 0.05)))
    timed("evaluation 3 (cosmology step)", lambda: M.loglikes(dict(pt, omegam=pt["omegam"] + 0.002)))
    timed("evaluation 4 (cosmology step)", lambda: M.loglikes(dict(pt, omegam=pt["omegam"] - 0.002)))
    bench("after evaluations")
    say("cobaya timing per component:")
    M.dump_timing()


if __name__ == "__main__":
    main()

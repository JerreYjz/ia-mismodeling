"""data.json of the figure, from ../../results_flamb1.json and design_flamb1.yaml (FLAMINGO linear b1 in the data)."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
os.environ["GBIAS_DESIGN"] = "design_flamb1.yaml"   # read before make_jobs is imported
import make_jobs as MJ

r = json.load(open(MJ.OUT))["runs"]
lines = {}
for key, name, probe, K, _ in MJ.jobs():
    q = lines.setdefault(f"{probe}|{name}", dict(K0=[], fob=[], chi2=[], at_bound=[], keys=[]))
    v = r.get(key)
    q["K0"].append(K)
    q["fob"].append(v and v["fob"])
    q["chi2"].append(v and v["chi2_ref"])
    q["at_bound"].append(v and v["at_bound_ref"])
    q["keys"].append(key)
about = "FoB of analysis/cut_validation/gbias_ia_test/results_flamb1.json (fisher_minimize.py, design_flamb1.yaml: FLAMINGO linear b1 in the data, S1D IA), keys per point."
json.dump(dict(about=about, threshold=0.3, lines=lines), open(os.path.join(HERE, "data.json"), "w"), indent=1)

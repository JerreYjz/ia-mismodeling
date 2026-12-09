"""data.json of the figure, from ../../nlaz_probe_split.json and ../../nlaz_zeff.json."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
TOP = os.path.join(HERE, "..", "..")
s = json.load(open(os.path.join(TOP, "nlaz_probe_split.json")))["models"]
z = json.load(open(os.path.join(TOP, "nlaz_zeff.json")))
nla = s["NLA"]["joint"]["value"]
amp, shift = {}, {}
for p in ("xi", "gt"):
    bins = [i for i in range(8) if f"{p}|{i + 1}" in z["bins"] and s["NLAz"][p]["sigma"][i] == s["NLAz"][p]["sigma"][i]]
    amp[p] = dict(bin=[i + 1 for i in bins], zeff=[z["bins"][f"{p}|{i + 1}"]["zeff"] for i in bins],
                  A1=[s["NLAz"][p]["value"][i] for i in bins], sigma=[s["NLAz"][p]["sigma"][i] for i in bins])
    shift[p] = [v["mu"] for v in s["NLAz"][f"split_{p}_src"]]
about = ("NLAz with FLAMINGO b1 (design_flamb1.yaml, S1D, 3x2pt K0 0.2, gamma_t 0.2): A1 per source bin "
         "fitted to xi_+- alone and to gamma_t alone at the fiducial cosmology (nlaz_probe_split.py), "
         "placed at the effective z of that probe (nlaz_zeff.py); the NLA power law of the joint fit; "
         "the linear (Omega_m, S8) shift of the 3x2pt NLAz fit by source bin and probe, in sigma.")
json.dump(dict(about=about, nla_joint=dict(A1=nla[0], eta1=nla[1], z0=0.62), amp=amp, shift=shift,
               total_mu=s["NLAz"]["split"]["total"]["mu"], fob=s["NLAz"]["fob"]),
          open(os.path.join(HERE, "data.json"), "w"), indent=1)

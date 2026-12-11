#!/usr/bin/env python3
"""Fetch the SWIFT on-the-fly cdm and matter spectra of FLAMINGO L1_m8_DMO at the
13 outputs of the beta tables, plus both runs' output lists and parameter files,
from the COSMA hdfstream server into flamingo/data/flamingo_pmm_dmo/ (text only).

    python fetch_dmo.py      (needs hdfstream: PYTHONPATH=~/cocoa/Cocoa/.local/lib/python3.11/site-packages)
"""
import os

import hdfstream

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "..", "..", "flamingo", "data", "flamingo_pmm_dmo")
IDX = ("0122", "0120", "0118", "0116", "0114", "0112", "0110", "0107", "0102", "0092", "0082", "0062", "0058")
BASE = "FLAMINGO/L1_m8/"


def main():
    os.makedirs(OUT, exist_ok=True)
    con = hdfstream.open("cosma", "/").connection
    want = [("L1_m8_DMO/power_spectra/" + f"power_{k}_{i}.txt", f"power_{k}_{i}.txt") for k in ("cdm", "matter") for i in IDX]
    want += [("L1_m8_DMO/output_list_ps.txt", "output_list_ps_dmo.txt"),
             ("L1_m8/output_list_ps.txt", "output_list_ps_hydro.txt"),
             ("L1_m8_DMO/flamingo_L1000N3600_dmo_fiducial.yml", "dmo.yml"),
             ("L1_m8/flamingo_L1000N3600_hydro_fiducial.yml", "hydro.yml")]
    for src, dst in want:
        text = con.open_file(BASE + src, "rb").read().decode("utf-8")
        with open(os.path.join(OUT, dst), "w") as g:
            g.write(text)
        print(dst, len(text))


if __name__ == "__main__":
    main()

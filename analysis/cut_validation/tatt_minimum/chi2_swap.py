#!/usr/bin/env python3
"""Indicative attribution of TATT's chi2 gain over NLA at the reference.

For each cut, the residual e of TATT's lowest-chi2 minimum (basins.py) has one piece of the TATT model
(snapshot group x GI, II E mode, B mode, as in pieces.py) replaced by NLA's at a time; the change of
chi2 = e^T C^-1 e (example1 covariance inside the cut) is that piece's share of the gain. The swaps do
not add up (the pieces are correlated through the covariance): an indication, not a split.

    python chi2_swap.py [label]          (default ds; dd for the NLA stitch)
writes data/chi2_swap_<label>.json.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pieces as P                                       # noqa: E402

CV = os.path.join(HERE, "..")
RD = os.path.join(CV, "..", "roman_dchi2")


def main():
    label = sys.argv[1] if len(sys.argv) > 1 else "ds"
    B = np.load(os.path.join(HERE, "data", f"basins_{label}.npz"), allow_pickle=True)
    meta = json.loads(str(B["meta"]))
    t = np.load(os.path.join(CV, "tatt_templates_cs_S1.npz"))
    s1 = np.load(os.path.join(RD, "v9", "ia_base_S1.npz"))
    st = np.load(os.path.join(RD, "v3", "stitched_truths.npz"))
    zs, fine = s1["zs"], s1["fine"]
    R1f = np.array([[np.interp(np.log(fine), np.log(st["k"]), st["R_S1"][s, i]) for i in (0, 1)]
                    for s in range(len(zs))])
    TB = np.einsum("sjn,msj->msn", P.flip_b(s1["R_II"]), t["term_BB"]/R1f[None, :, 1])
    TE = t["T_II"] - TB
    cov = np.load(os.path.join(RD, "cocoa", "analysis", "cov_example1_xi.npy"))
    cuts = sorted({k.split("|")[0] for k in meta}, key=float)
    out = dict(about=__doc__, label=label, cuts={})

    def parts(tag):
        cg, ci = P.coeffs(meta[tag]["ia"], zs)
        return (np.einsum("ms,msn->sn", cg, t["T_GI"]), np.einsum("ms,msn->sn", ci, TE),
                np.einsum("ms,msn->sn", ci, TB))
    for K in cuts:
        tt = [k for k in meta if k.startswith(K + "|TATT")]
        if not tt or f"{K}|NLA" not in meta:
            continue
        tag = min(tt, key=lambda k: meta[k]["chi2"])
        m = B[f"{tag}|mask"]
        L = np.linalg.inv(np.linalg.cholesky(cov[np.ix_(m, m)]))
        mt, mn = parts(tag), parts(f"{K}|NLA")
        e = B[f"{tag}|e"]
        c0 = float((L @ e) @ (L @ e))
        sw = {}
        for g, (lo, hi) in P.GROUPS.items():
            ss = [i for i, z in enumerate(zs) if lo <= z < hi]
            for q, a, b in zip(("GI", "II", "B"), mt, mn):
                e2 = e + (a[ss] - b[ss]).sum(0)[m]          # model piece TATT -> NLA: the residual gains this
                sw[f"{q}|{g}"] = float((L @ e2) @ (L @ e2)) - c0
        out["cuts"][K] = dict(tatt=tag, chi2_tatt=c0, chi2_nla=meta[f"{K}|NLA"]["chi2"], swap=sw)
        print(f"K0 {K}: {tag} chi2 {c0:.3f}, NLA {meta[K + '|NLA']['chi2']:.3f}; "
              + ", ".join(f"{a} {b:+.2f}" for a, b in sw.items() if abs(b) > 0.03))
    json.dump(out, open(os.path.join(HERE, "data", f"chi2_swap_{label}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

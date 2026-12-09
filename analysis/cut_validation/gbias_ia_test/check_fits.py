#!/usr/bin/env python3
"""Every fit of the test: missing fits, parameters at a bound, b2 against its natural
size (Lazeyras et al. 2016), TATT starts, chi2, and the NLA fits against the same
fits run before with the same injection, if any (fisher_minimize.json).

    python check_fits.py          (cocoa Python)"""
import json
import os

import make_jobs as MJ

B1 = [1.24, 1.36, 1.55, 1.71, 1.90, 2.15, 2.52, 2.44]
NAT = [0.412 - 2.143*b + 0.929*b**2 + 0.008*b**3 for b in B1]


def main():
    r = json.load(open(MJ.OUT))["runs"]
    before = json.load(open(os.path.join(MJ.HERE, "..", "fisher_minimize.json")))["runs"]
    missing, bound, b2big, jumps, worst = [], [], [], [], (-1.0, 'none to compare')
    for key, name, probe, K, _ in MJ.jobs():
        if key not in r:
            missing.append(key)
            continue
        v = r[key]
        ref = v["ref"]
        assert v["yaml"] == name + ".yaml"
        tag = f"{name} {probe} {K:g}"
        line = f"{tag:28s} FoB {v['fob']:.2f} mu {v['mu'][0]:+.2f} {v['mu'][1]:+.2f} chi2 {v['chi2_ref']:.2f}"
        ia = [f"{q.replace('roman_', '')} {x:+.2f}" for q, x in ref.items() if q.startswith(("roman_A1", "roman_A2", "roman_BTA"))]
        line += " | " + " ".join(ia)
        if v["oneloop"]:
            b2 = [ref[f"roman_B2_{i}"] for i in range(1, 9)]
            line += " | b2 " + " ".join(f"{x:+.2f}" for x in b2)
            off = [i + 1 for i in range(8) if abs(b2[i] - NAT[i]) > 2]
            if off:
                b2big.append(f"{tag}: lens bins {off}")
        if v["at_bound_ref"]:
            bound.append(f"{tag}: {v['at_bound_ref']}")
        if v["no_info"]:
            line += f" | no info {v['no_info']}"
        rs = v["ref_restart"]
        if rs and "starts" in rs:
            c = [q["chi2"] for q in rs["starts"]]
            line += " | starts " + " ".join(f"{x:.3f}" for x in c)
            if c[0] - min(c) > 0.01:
                jumps.append(f"{tag}: chi2 {c[0]:.3f} from the usual start, {min(c):.3f} from another")
        print(line)
        if key in before:
            worst = max(worst, (abs(v["fob"] - before[key]["fob"]), tag), key=lambda t: t[0])
    print("\nmissing", len(missing), missing)
    for head, rows in (("at a bound", bound), ("b2 more than 2 from natural", b2big), ("another start is better", jumps)):
        print(f"\n{head}: {len(rows)}")
        print("\n".join("  " + x for x in rows))
    print(f"\nlargest FoB difference from the NLA fits run before: {worst[0]:.4f} ({worst[1]})")


if __name__ == "__main__":
    main()

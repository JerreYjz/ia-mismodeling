"""gamma_t rows kept at K0 = 0.05 h/Mpc, the recipe of roman_dchi2/v9/ia_base_3x2.py.

The stored 3x2pt masks (v9/ia_base_3x2_common.npz) have gamma_t cuts from K0 = 0.1 up. This reruns only their
IR/UV step (ia_base_3x2.ir_masks: P_lin and P_NL truncated above k_UV(z) = K0/D(z), a row kept when the UV part of
the GG + NLA baseline is below 5% of |UV| + |IR|) at K0 = 0.05, with 0.1 and 0.15 rebuilt as a check against the
stored masks. The xi_+- rows at K0 0.05 and 0.1 are cs_s1d/data/masks_lowk.npz (the same recipe as masks_n1, which
the stored 3x2pt xi masks equal).
Output: data/masks_3x2_lowk.npz, gt|0.05 (915 gamma_t rows).

    bash cocoa_python.sh $PWD/make_gt_mask_lowk.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
V9 = os.path.join(HERE, "..", "..", "roman_dchi2", "v9")
sys.path.insert(0, V9)
import ia_base_3x2 as IB  # noqa: E402

ROMAN = os.path.expanduser("~/cocoa/Cocoa/projects/roman_real")
K_NEW, K_CHECK = [0.05], [0.1, 0.15]


def main():
    stored = np.load(os.path.join(V9, "ia_base_3x2_common.npz"))
    os.chdir(IB.T.TB.COCOA)
    # the fiducial galaxy biases of ia_base_3x2.main
    for i, n in enumerate(IB.BN):
        IB.B.FID[n], IB.B.STEP[n] = IB.B1_FID[i], IB.BIAS_STEP
    cl = IB.CL3(os.path.join(ROMAN, "interface"), os.path.join(ROMAN, "data"), threads=8)
    ir = IB.ir_masks(cl, K_NEW + K_CHECK)
    gt = slice(IB.NXI, IB.NXI + IB.NGT)
    for K in K_CHECK:
        nd = int(np.sum(ir[K][gt] != stored[f"gt|{K:g}"]))
        print(f"check K0 {K}: gamma_t rows kept {int(ir[K][gt].sum())}, differ from the stored mask in {nd}")
        assert nd == 0, "the rebuilt mask does not reproduce the stored one"
    m = ir[0.05][gt]
    print(f"K0 0.05: gamma_t rows kept {int(m.sum())}; not in the 0.1 mask: {int(np.sum(m & ~stored['gt|0.1']))}")
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    np.savez(os.path.join(HERE, "data", "masks_3x2_lowk.npz"), **{"gt|0.05": m}, about=np.array(__doc__))
    print("wrote data/masks_3x2_lowk.npz")


if __name__ == "__main__":
    main()

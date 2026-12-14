#!/usr/bin/env python3
"""Where the misfit and the Omega_m shift of each reference point come from.

Inputs: data/basins_<label>.npz (basins.py: the exact residual e of each
reference at its cut and the map A with mu = A e), the S1 and S1D response
bases of roman_dchi2/v9, the TATT monomial templates (tatt_templates_cs_S1.npz,
spectra term_GI, term_II, term_BB over P_NL), and the truth tables of
data/fid_dv_tatt_stitch.npz (labels dd: the NLA stitch S1D; ts: the TATT stitch) or
data/fid_dv_data_stitch.npz (label ds: the data stitch).

1. Spectra. Per snapshot on the 61 tents (0.01 to 10 h/Mpc), P_X/P_NL of the
   truth the data carry (S1D, GI times beta_gm; and the TATT stitch) and of
   each model at its reference amplitudes a1(z) = A1 x^eta1, a2(z) = A2 x^eta2
   (x = (1+z)/1.62): P_GI = sum cg_m term_GI_m, P_EE = sum ci_m term_II_m,
   P_BB = sum ci_m term_BB_m, cg = (a1, a1 b_TA, a2), ci = (a1^2, a1^2 b_TA,
   a1^2 b_TA^2, a1 a2, a1 a2 b_TA, a2^2).
2. Data-space split. e = (truth IA - model IA)[mask] at the D3A cosmology,
   split by snapshot group and by GI, II (E mode) and B mode:
     truth  GI_s = sum_j R_GI[s,j] beta[s,j],  II_s = sum_j R_II[s,j]   (S1D)
     model  GI_s = sum_m cg_m(s) T_GI[m,s],    E_s, B_s the same with the E and
            B parts of T_II; B part T_B[m,s] = sum_j flip_B(R_II^S1[s,j])
            term_BB[m,s,j]/R_EE^S1(k_j, z_s), E part = T_II - T_B.
   The template sum differs from cosmolike's IA vector by the "remainder"
   (at most about 0.01 sigma per point, basins.py), kept as its own piece so
   the pieces add up to e exactly. The shift splits as mu = sum A e_piece.
Checks printed: T_GI rebuilt from the S1 responses against the stored
templates; the data closure (gg + sum of the truth pieces = data).

    python pieces.py [label]       (default dd)
writes data/pieces_<label>.json and data/spectra_<label>.npz.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CV = os.path.join(HERE, "..")
V9 = os.path.join(CV, "..", "roman_dchi2", "v9")
X0 = 1.62
NXI = 1080
# k split of the residual: the data stitch's scale k_s (0.1 h/Mpc since 2026-12-14), keys "k < k_s", "k >= k_s"
KSPLIT = float(np.load(os.path.join(HERE, "data", "data_stitch_meas.npz"))["ks"])
GROUPS = {"z <= 0.4": (0.0, 0.45), "0.5 <= z <= 0.75": (0.45, 0.8), "z = 1": (0.8, 1.2), "z >= 1.5": (1.2, 9.0)}


def flip_b(R):
    out = R.copy()
    out[..., NXI//2:] *= -1
    return out


def coeffs(p, zs):
    x = (1 + zs)/X0
    a1 = p["roman_A1_1"]*x**p["roman_A1_2"]
    a2 = p.get("roman_A2_1", 0.0)*x**p.get("roman_A2_2", 0.0)
    b = p.get("roman_BTA_1", 0.0)
    cg = np.array([a1, a1*b, a2])
    ci = np.array([a1**2, a1**2*b, a1**2*b**2, a1*a2, a1*a2*b, a2**2])
    return cg, ci


def main():
    label = sys.argv[1] if len(sys.argv) > 1 else "dd"
    B = np.load(os.path.join(HERE, "data", f"basins_{label}.npz"), allow_pickle=True)
    meta = json.loads(str(B["meta"]))
    t = np.load(os.path.join(CV, "tatt_templates_cs_S1.npz"))
    s1 = np.load(os.path.join(V9, "ia_base_S1.npz"))
    s1d = np.load(os.path.join(V9, "ia_base_S1D.npz"))
    ts = np.load(os.path.join(HERE, "data", "fid_dv_tatt_stitch.npz"))
    st = np.load(os.path.join(CV, "..", "roman_dchi2", "v3", "stitched_truths.npz"))
    zs, fine = s1["zs"], s1["fine"]
    assert np.allclose(t["zs"], zs) and np.allclose(t["fine"], fine) and np.allclose(ts["fine"], fine)
    R1f = np.array([[np.interp(np.log(fine), np.log(st["k"]), st["R_S1"][s, i]) for i in (0, 1)]
                    for s in range(len(zs))])
    # check: T_GI from the S1 responses and the GI term spectra
    TGI = np.einsum("sjn,msj->msn", s1["R_GI"], t["term_GI"]/R1f[None, :, 0])
    chk_tgi = float(np.max(np.abs(TGI - t["T_GI"]))/np.max(np.abs(t["T_GI"])))
    TB = np.einsum("sjn,msj->msn", flip_b(s1["R_II"]), t["term_BB"]/R1f[None, :, 1])
    TE = t["T_II"] - TB
    # truth pieces of the data vector the residuals refer to
    if label == "dd":
        dfile = os.path.join(CV, "flam_linb_test", "data", "fid_dv_flam_linb_dd.npz")
        truth_gi = np.einsum("sj,sjn->sn", ts["beta_gm"], s1d["R_GI"])
        truth_ii = np.einsum("sjn->sn", s1d["R_II"])
        truth_b = np.zeros_like(truth_ii)
        d = np.load(dfile)["cs"]
        RT = dict(GI=ts["R_GI_S1D"], EE=ts["R_EE_S1D"], BB=np.zeros_like(ts["R_EE_S1D"]))
    elif label == "ds":   # the data stitch: factors relative to S1D, as data_stitch.py; no B mode
        ds = np.load(os.path.join(HERE, "data", "fid_dv_data_stitch.npz"))
        assert np.allclose(ds["fine"], fine) and np.allclose(ds["gg"], ts["gg"])
        gi_f = ds["R_GI_DS"]/ds["R_GI_S1D"]
        ee_f = ds["R_EE_DS"]/ds["R_EE_S1D"]
        truth_gi = np.einsum("sj,sjn->sn", ds["beta_gm"]*gi_f, s1d["R_GI"])
        truth_ii = np.einsum("sj,sjn->sn", ee_f, s1d["R_II"])
        truth_b = np.zeros_like(truth_ii)
        d = ds["cs"]
        RT = dict(GI=ds["R_GI_DS"], EE=ds["R_EE_DS"], BB=np.zeros_like(ds["R_EE_DS"]))
    else:   # the TATT stitch: factors relative to S1D, as tatt_stitch.py
        gi_f = ts["R_GI_TS"]/ts["R_GI_S1D"]
        ee_f = ts["R_EE_TS"]/ts["R_EE_S1D"]
        bb_f = ts["R_BB_TS"]/ts["R_EE_S1D"]
        truth_gi = np.einsum("sj,sjn->sn", ts["beta_gm"]*gi_f, s1d["R_GI"])
        truth_ii = np.einsum("sj,sjn->sn", ee_f, s1d["R_II"])
        truth_b = np.einsum("sj,sjn->sn", bb_f, flip_b(s1d["R_II"]))
        d = ts["cs"]
        RT = dict(GI=ts["R_GI_TS"], EE=ts["R_EE_TS"], BB=ts["R_BB_TS"])
    clos = float(np.max(np.abs(ts["gg"] + truth_gi.sum(0) + truth_ii.sum(0) + truth_b.sum(0) - d))
                 / np.max(np.abs(d - ts["gg"])))
    print(f"checks: T_GI rebuilt / stored - 1: {chk_tgi:.1e}; data closure {clos:.1e}")
    grp = {g: [s for s, z in enumerate(zs) if lo <= z < hi] for g, (lo, hi) in GROUPS.items()}
    # per-tent pieces for the k split: truth (S1D responses times the truth's factors) and model templates
    # (S1 responses times the term spectra, as T_GI and T_E are built), shape (s, j, n) and (m, s, j, n)
    fgi_t = RT["GI"]/ts["R_GI_S1D"]*ts["beta_gm"]
    fee_t = RT["EE"]/ts["R_EE_S1D"]
    tgi_t = s1d["R_GI"]*fgi_t[:, :, None]
    tii_t = s1d["R_II"]*fee_t[:, :, None]
    tgi_m = s1["R_GI"][None]*(t["term_GI"]/R1f[None, :, 0])[..., None]
    tee_m = s1["R_II"][None]*(t["term_II"]/R1f[None, :, 1])[..., None]   # E part (T_II = E part + T_B)
    out = dict(about=__doc__, label=label, k_s=KSPLIT, groups={g: [float(zs[s]) for s in v] for g, v in grp.items()},
               checks=dict(T_GI_rebuilt=chk_tgi, data_closure=clos), refs={})
    spectra = dict(zs=zs, fine=fine, truth_GI=RT["GI"], truth_EE=RT["EE"], truth_BB=RT["BB"])
    tags = sorted({k.rsplit("|", 1)[0] for k in B.files if k.count("|") == 2})
    for tag in tags:
        K0, name = tag.split("|")
        p = meta[tag]["ia"]
        cg, ci = coeffs(p, zs)
        mask = B[f"{tag}|mask"]
        A, e = B[f"{tag}|A"], B[f"{tag}|e"]
        m_gi = np.einsum("ms,msn->sn", cg, t["T_GI"])
        m_e = np.einsum("ms,msn->sn", ci, TE)
        m_b = np.einsum("ms,msn->sn", ci, TB)
        pieces = {}
        for g, ss in grp.items():
            pieces[f"GI|{g}"] = (truth_gi[ss] - m_gi[ss]).sum(0)
            pieces[f"II|{g}"] = (truth_ii[ss] - m_e[ss]).sum(0)
            pieces[f"B|{g}"] = (truth_b[ss] - m_b[ss]).sum(0)
        tot = sum(pieces.values())
        pieces["remainder"] = np.zeros(NXI)
        pieces["remainder"][mask] = e - tot[mask]
        mu = {k: (A @ v[mask]).tolist() for k, v in pieces.items()}
        mu_sum = np.sum([v for v in mu.values()], axis=0)
        assert np.allclose(mu_sum, A @ e), "pieces add up to mu"
        # xi_+ / xi_- split of the shift
        half = np.arange(NXI) < NXI//2
        mu_pm = {"xi_+": (A @ (np.where(half, 1.0, 0.0)[mask]*e)).tolist(),
                 "xi_-": (A @ (np.where(half, 0.0, 1.0)[mask]*e)).tolist()}
        # the same residual split further by k (tents below and above KSPLIT), GI and E-mode II only
        kp = {}
        for g, ss in grp.items():
            for kname, ksel in (("k < k_s", fine < KSPLIT), ("k >= k_s", fine >= KSPLIT)):
                kp[f"GI|{g}|{kname}"] = (tgi_t[ss][:, ksel] - np.einsum("ms,msjn->sjn", cg[:, ss],
                                                                       tgi_m[:, ss][:, :, ksel])).sum((0, 1))
                kp[f"II|{g}|{kname}"] = (tii_t[ss][:, ksel] - np.einsum("ms,msjn->sjn", ci[:, ss],
                                                                       tee_m[:, ss][:, :, ksel])).sum((0, 1))
        for g in grp:
            for q in ("GI", "II"):
                assert np.allclose(kp[f"{q}|{g}|k < k_s"] + kp[f"{q}|{g}|k >= k_s"], pieces[f"{q}|{g}"])
        mu_k = {k: (A @ v[mask]).tolist() for k, v in kp.items()}
        fob_pieces = None
        if "corr" in meta[tag]:
            c = meta[tag]["corr"]
            C2i = np.linalg.inv(np.array([[1.0, c], [c, 1.0]]))
            m0 = np.array(meta[tag]["mu"])
            fob = float(np.sqrt(m0 @ C2i @ m0))
            fob_pieces = {k: float(np.array(v) @ C2i @ m0/fob) for k, v in mu.items()}
            fob_kpieces = {k: float(np.array(v) @ C2i @ m0/fob) for k, v in mu_k.items()}
            assert abs(sum(fob_pieces.values()) - fob) < 1e-8, "pieces add up to the FoB"
        out["refs"][tag] = dict(K0=float(K0), model=name, ia=p, chi2=meta[tag]["chi2"], mu=meta[tag]["mu"],
                                corr=meta[tag].get("corr"), fob=None if fob_pieces is None else fob,
                                mu_pieces=mu, mu_pm=mu_pm, fob_pieces=fob_pieces, mu_kpieces=mu_k,
                                fob_kpieces=None if fob_pieces is None else fob_kpieces,
                                remainder_max_sigma=meta[tag].get("template_vs_cosmolike_in_cut_max_sigma"))
        spectra[f"{tag}|GI"] = np.einsum("ms,msj->sj", cg, t["term_GI"])
        spectra[f"{tag}|EE"] = np.einsum("ms,msj->sj", ci, t["term_II"])
        spectra[f"{tag}|BB"] = np.einsum("ms,msj->sj", ci, t["term_BB"])
        big = sorted(mu.items(), key=lambda kv: -abs(kv[1][0]))[:4]
        print(f"{tag:22s} chi2 {meta[tag]['chi2']:.3f} mu_Om {meta[tag]['mu'][0]:+.3f}: "
              + ", ".join(f"{k} {v[0]:+.3f}" for k, v in big)
              + f"; xi+ {mu_pm['xi_+'][0]:+.3f} xi- {mu_pm['xi_-'][0]:+.3f}")
    json.dump(out, open(os.path.join(HERE, "data", f"pieces_{label}.json"), "w"), indent=1)
    np.savez(os.path.join(HERE, "data", f"spectra_{label}.npz"), **spectra)
    print(f"wrote data/pieces_{label}.json, data/spectra_{label}.npz")


if __name__ == "__main__":
    main()

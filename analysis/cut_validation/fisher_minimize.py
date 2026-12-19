#!/usr/bin/env python3
"""Cut validation by minimizer plus full Fisher, Roman cosmic shear or 3x2pt.

For one IA model, one cut K0 (k_UV = K0/D(z), masks_n1) and one FLAMINGO
truth, with every parameter of the chains free (5 cosmological, 8 Delta z
with N(0, 0.002), 8 m with N(0, 0.005), the IA parameters):
    data     d = GG(D3A) + xi_IA^FLAMINGO(truth), noise free, the GG of the
             chain's own theory (emulmps + cosmolike, use_emulator 2)
    ref      theta_ref: D3A, Delta z = m = 0, the IA parameters fitted to d
             at fixed cosmology (the reference the bias is measured from)
    Fisher   F = J^T J + P at theta_ref, J the derivatives of the whitened
             data vector (central differences, absolute steps), P the
             Gaussian priors; flat priors left out. sigma(Omega_m, S8) is
             marginalized over all the other parameters.
    min      the maximum a posteriori from theta_ref and 2 starts drawn from
             F^-1 (scipy least_squares, trust region with the flat prior
             bounds, the same J); its shift of (Omega_m, S8) from D3A has no
             projection effect. mu = shift/sigma_F, FoB = sqrt(dp C^-1 dp).
    linear   the Fisher prediction of the same shift, F^-1 J^T r(theta_ref).
--fisher-only stops there (Kable, Addison & Bennett 2019, arXiv:1908.01626,
Eq. 6): FoB = the linear shift with the flat priors as Gaussians, no
minimizer; key suffix |fisher. --hscale s multiplies every derivative step
(key suffix |h<s>), the step-size check. TATTz: TATT with one A1 and one A2
per source bin and one shared b_TA. The reference fit of NLAz and TATTz gets
a second start when one A1_i falls off its neighbours' trend (trend_restart:
the A1 ~ 0 basin of II); the lower chi2 is kept and recorded as ref_restart.
A singular F (parameters the data do not see, no_info) leaves only the
flat-prior Fisher.
Models: NLA (A1, eta1 power law), NLAz (NLA with one A1 per source bin,
IA_redshift_evolution 2), NLAzp and TATTzp (one amplitude per source bin
times a power law in z shared by every bin, IA_redshift_evolution 4; see
IA["NLAzp"]), TATT (A1, eta1, A2, eta2, bTA), and the halo-model
variants NLAa and TATTa: NLA or TATT with the A1 terms on
I_1 P_lin + alpha (P_NL - I_1 P_lin) (GI) and P_lin + alpha (P_NL - P_lin)
(II), alpha free in [-1, 2] (physical range 0 to 1). Their data vector is
cosmolike's native NLA or TATT (emulator pipeline, every parameter) plus
(1 - alpha) sum_s [A_s U_GI[s] + A_s^2 U_II[s]], A_s = A1 ((1+z_s)/1.62)^eta1,
the templates of hm_templates.py, held at the D3A cosmology; their gamma_t
rows scale with the lens bias b_i/B1_FID_i.
NLAf and TATTf hold alpha at FLAMINGO's own value per snapshot instead,
from the halo-model refit of notes/flamingo_vs_tng300 (fits/
hmc_alpha_fits.json, a_c <= 1, no satellites, k_max = 0.70) in the same
form as the Roman model: TATTf the TATT form (variant alpha_cap_nosat,
ALPHA_FLAMINGO_TATT), NLAf the NLA form (A2 = b_TA = 0, variant
nla_alpha_nosat, ALPHA_FLAMINGO_NLA); alpha is anticorrelated with b_TA,
so the two differ. NLAfT is NLA with the TATT-form values, a test of the
sensitivity to alpha. The snapshots outside the core z = 0.2 to 2,
unreliable there, take the nearest core value. The correction is
sum_s (1 - alpha_s) [A_s U_GI[s] + A_s^2 U_II[s]].
    --check-hm  compares the same template sum for native NLA (N_GI, N_II)
                with the emulator pipeline's NLA, cs and 3x2, and exits.
Probes:
    cs     xi_+- at K0, the example1 covariance (cov_example1_xi.npy)
    3x2    xi_+- at K0, gamma_t of sources behind lenses at K0 = 0.3, w at
           K0 = 0.2 (masks of v9/ia_base_3x2_common.npz), its Gaussian 3x2pt
           covariance, the 8 linear biases free in [0.4, 4] (truth B1_FID of
           cocoa/driver3x2.py), lens Delta z = source Delta z, Limber for
           gamma_t and w (as the base the IA vector comes from), the IA part
           of the data xi_ia of v9/ia_base_3x2_<truth>.npz (xi_+- and gamma_t)
    2x2    as 3x2 without xi_+-: gamma_t of sources behind lenses at K0 (K0
           is the gamma_t cut here) and w at 0.2, the same covariance and
           parameters; the cut of the lens probes on their own
    +cmb   Gaussian priors at D3A of the width of Planck 2018 on n_s (0.0042),
           Omega_b h^2 (0.00015) and H0 (0.54); none on A_s or Omega_m.
Run from ~/cocoa/Cocoa after start_cocoa.sh:
    python <this> [--probe cs|3x2|2x2] [--cmb] [--gt K] [--w K] [--gbias NAME] <model> <K0> <truth> [...]
--gt sets the gamma_t cut (default 0.3; K0 sets the xi_+- cut), --w the w cut
(default 0.2; key suffix |w<K>), --w8 K cuts w of the eighth lens bin at K
instead (key suffix |w8:<K>), --gbias NAME adds the nonlinear-bias vector
galaxy_bias/gbias_dv_NAME.npz to the 3x2pt data (key suffix |gbNAME).
--flamb1 puts FLAMINGO's linear bias B1_FLAM (instead of B1_FID) in the data's
galaxy part and its gamma_t IA (b_i P_GI) and in the reference point (key suffix |fb1).
--oneloop fits gamma_t and w with cosmolike's one-loop galaxy bias (3x2 and
2x2 only, key suffix |ol): b2 free per lens bin in [-5, 5], b_s2 = -4/7 (b1 - 1)
and b3 = b1 - 1 (bias_model [0, 0, 1, 1, 0, 0], the coevolution relations of
1405.1447). The reference fit frees b2 together with the IA parameters, from
b2(b1) of Lazeyras et al. (1511.01096) at B1_FID. The data keep linear bias
(b2 = 0, where cosmolike's one-loop terms are off) times the --gbias ratio.
--xi plus|minus keeps only the xi_+ or the xi_- points of the cosmic-shear cut (key suffix |xip or |xim).
--data FILE takes the whole data vector from FILE (npz, key "cs" or "3x2", full length)
instead of gg + xi_IA(truth); the truth argument is then only a label. --fix-m holds the
shear calibration at m = 0 instead of freeing it with N(0, 0.005) (key suffix |fixm).
--ia-start v1,v2,... starts the reference IA fit there (order of IA[model]["free"]).
Each run appends to fisher_minimize.json, key <probe>[+cmb]|<model>|<K0>|<truth>[|gt<K>]
(the first cosmic-shear runs, without prior, are under <model>|<K0>|<truth>).
--yaml FILE takes the whole cobaya model (likelihood options, parameters,
priors) from FILE instead of patching NLA_on_flam_k0p2.yaml; its IA model,
galaxy bias and priors are checked against <model> and --oneloop. --out FILE
writes the results there. --bpca N (3x2 and 2x2) adds baryonic feedback to the
model only: theory + sum_j Q_j PC_j with the first N principal components of
baryon_pca/pcs.npz (build_pcs.py: 394 Antilles scenarios, whitened by the 3x2pt
covariance, held at D3A), Q_j free in the symmetric flat box of
baryon_pca/prior.json; the data have no feedback (Q = 0), the reference keeps
Q = 0 (key suffix |bpca<N>). --extra-starts (TATT only, key suffix |xs) fits the
reference from four more starts (TATT_STARTS, the basins seen in the earlier
runs), keeps the lowest chi2 and records every start as ref_restart.
--camb replaces the emulators by CAMB (key suffix |camb; Yijie, 2026-12-14): theory camb
(Takahashi Halofit, AccuracyBoost 2, k_per_logint 15, kmax 7.5, ppf), cosmolike
accuracyboost 2.5 and integration_accuracy 4 (use_emulator 0); sigma8 from CAMB and
S8 = sigma8 (Omega_m/0.3)^0.5 derived in the yaml (CAMB_SETTINGS).
--nonlimber (3x2 and 2x2) computes gamma_t and w without the Limber approximation below
l = 150 (cosmolike adopt_limber_gs = adopt_limber_gg = 0, FFTLog with the Limber high-l part);
xi_+- has no non-Limber option in cosmolike and is unchanged. Key suffix |nl (Yijie, 2026-12-19).
"""
import fcntl
import json
import os
import sys
import time

import numpy as np
from cobaya.model import get_model
from cobaya.yaml import yaml_load_file
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
RD = os.path.join(HERE, "..", "roman_dchi2")
LIKS = {"cs": "roman_real.cosmic_shear", "3x2": "roman_real.combo_3x2pt"}
NXI, NDV = 1080, 2115
B1_FID = [1.24, 1.36, 1.55, 1.71, 1.90, 2.15, 2.52, 2.44]
# FLAMINGO's linear bias per lens bin (--flamb1): the large-scale ratio
# P_gI/P_GI of the S1D truth, i.e. b = sqrt(P_hh/P_NL) of v2/flamingo_truth.py
# mode-weighted over k <= 0.07 h/Mpc (1.16 at z = 0 to 3.28 at z = 3), divided
# by the S1D correction Cbar (1.0073, 1.0049, 1.0123 at z = 1.5, 2, 3), then
# averaged over the lens n(z) of example1.nz. 2026-12-09.
B1_FLAM = [1.259, 1.345, 1.430, 1.532, 1.665, 1.844, 2.128, 2.959]
B1_TRUE = list(B1_FID)      # the data's linear biases (and the reference's); --flamb1 sets B1_FLAM
BB = [f"roman_B1_{i}" for i in range(1, 9)]
B2 = [f"roman_B2_{i}" for i in range(1, 9)]
QQ = [f"baryon_Q{j}" for j in range(1, 9)]          # baryon PC amplitudes (--bpca)
BPCA_DIR = os.path.join(HERE, "baryon_pca")


def lazeyras(b1):
    """b2(b1) of Lazeyras et al. 2016 (1511.01096), the natural size of b2."""
    return 0.412 - 2.143*b1 + 0.929*b1**2 + 0.008*b1**3
OBH2_FID = 0.0486*0.681**2
# CMB prior rows: (name, function of the parameter dict, centre, sigma)
CMB = [("ns", lambda p: p["ns"], 0.967, 0.0042),
       ("H0", lambda p: p["H0"], 68.1, 0.54),
       ("ombh2", lambda p: p["omegab"]*(p["H0"]/100)**2, OBH2_FID, 0.00015)]
OUT = os.path.join(HERE, "fisher_minimize.json")
# --camb: the theory and accuracy of every run since 2026-12-14 (ladder_camb)
CAMB = False
NONLIMBER = False   # --nonlimber: gamma_t and w without Limber (key suffix |nl)
CAMB_SETTINGS = dict(AccuracyBoost=2.0, k_per_logint=15, kmax=7.5, accuracyboost=2.5, integration_accuracy=4)

FID = dict(As_1e9=2.099, ns=0.967, H0=68.1, omegab=0.0486, omegam=0.306)
COSMO = list(FID)
BOUNDS = dict(As_1e9=(0.5, 5), ns=(0.87, 1.07), H0=(55, 91), omegab=(0.03, 0.07), omegam=(0.1, 0.9))
DZ = [f"roman_DZ_S{i}" for i in range(1, 9)]
MM_ALL = [f"roman_M{i}" for i in range(1, 9)]
MM = list(MM_ALL)           # the free m; --fix-m empties it (m = 0, key suffix |fixm)
PRIOR = {**{p: 0.002 for p in DZ}, **{p: 0.005 for p in MM}}
DATA = None                 # --data FILE: the data vector from FILE instead of gg + xi_IA(truth)
# absolute derivative steps, about a tenth of each parameter's error
STEP = dict(As_1e9=0.02, ns=0.004, H0=0.4, omegab=0.001, omegam=0.002,
            **{p: 0.0004 for p in DZ}, **{p: 0.001 for p in MM}, **{p: 0.02 for p in BB})
BOUNDS.update({p: (0.4, 4.0) for p in BB})
BOUNDS.update({p: (-5.0, 5.0) for p in B2})
STEP.update({p: 0.02 for p in B2})
# flat priors (lo, hi, derivative step). b_TA is in [-2, 2] since 2026-12-11, in [0, 2] before
IA = {
    "NLA":  dict(model=0, evo=3, free={"roman_A1_1": (-5, 5, 0.03), "roman_A1_2": (-5, 5, 0.02)}),
    "NLAz": dict(model=0, evo=2, free={f"roman_A1_{i}": (-5, 10, 0.03) for i in range(1, 9)}),
    "TATT": dict(model=1, evo=3, free={"roman_A1_1": (-5, 5, 0.03), "roman_A1_2": (-5, 5, 0.02),
                                       "roman_A2_1": (-5, 5, 0.05), "roman_A2_2": (-5, 5, 0.1),
                                       "roman_BTA_1": (-2, 2, 0.03)}),
    # TATT with one A1 and one A2 per source bin (IA_REDSHIFT_BINNING) and one
    # b_TA shared by every bin: "roman_BTA" is written into roman_BTA_1..8 (TIES)
    "TATTz": dict(model=1, evo=2, free={**{f"roman_A1_{i}": (-5, 10, 0.03) for i in range(1, 9)},
                                        **{f"roman_A2_{i}": (-5, 5, 0.05) for i in range(1, 9)},
                                        "roman_BTA": (-2, 2, 0.03)}),
}
# NLAzp and TATTzp: one amplitude per source bin times a power law in
# (1+z)/1.62 shared by every bin (IA_REDSHIFT_BINNING_EVOLUTION, evo 4):
#   a1(z, i) = A1_i ((1+z)/1.62)^eta1,  a2(z, i) = A2_i ((1+z)/1.62)^eta2,
# eta1 = roman_A1_ETA, eta2 = roman_A2_ETA, b_TA shared as in TATTz. The
# amplitude evolves inside each bin, so xi_+- and gamma_t read one A(z).
# Equal A1_i give NLA (TATT), eta = 0 gives NLAz (TATTz).
IA["NLAzp"] = dict(model=0, evo=4, free={**IA["NLAz"]["free"], "roman_A1_ETA": (-5, 5, 0.02)})
IA["TATTzp"] = dict(model=1, evo=4, free={**IA["TATTz"]["free"], "roman_A1_ETA": (-5, 5, 0.02),
                                          "roman_A2_ETA": (-5, 5, 0.1)})
TIES = {"roman_BTA": [f"roman_BTA_{i}" for i in range(1, 9)]}
ALPHA = {"hm_alpha": (-1, 2, 0.03)}
IA["NLAa"] = dict(model=0, evo=3, free={**IA["NLA"]["free"], **ALPHA}, hm=True)
IA["TATTa"] = dict(model=1, evo=3, free={**IA["TATT"]["free"], **ALPHA}, hm=True)
IA["NLAf"] = dict(model=0, evo=3, free=dict(IA["NLA"]["free"]), hm="fixed", alpha="NLA")
IA["NLAfT"] = dict(model=0, evo=3, free=dict(IA["NLA"]["free"]), hm="fixed", alpha="TATT")
IA["TATTf"] = dict(model=1, evo=3, free=dict(IA["TATT"]["free"]), hm="fixed", alpha="TATT")
# alpha per snapshot z = 0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 1, 1.5, 2, 3, 4 from
# notes/flamingo_vs_tng300/fits/hmc_alpha_fits.json, variant alpha_cap_nosat at
# k_max = 0.701 (errors 0.04 to 0.12 in the core); z = 0, 0.1 take z = 0.2, z = 3, 4 take z = 2
ALPHA_FLAMINGO_TATT = [0.44, 0.44, 0.44, 0.46, 0.44, 0.45, 0.37, 0.44, 0.58, 0.79, 0.78, 0.78, 0.78]
# the NLA form (variant nla_alpha_nosat, errors 0.01 to 0.03 in the core); alpha
# exceeds its physical range 0 to 1 at z >= 1.5
ALPHA_FLAMINGO_NLA = [0.61, 0.61, 0.61, 0.61, 0.62, 0.66, 0.71, 0.77, 0.90, 1.20, 1.62, 1.62, 1.62]
ALPHA_FLAMINGO = {"TATT": ALPHA_FLAMINGO_TATT, "NLA": ALPHA_FLAMINGO_NLA}
X0 = 1.62
IA_START = {"NLA": [3.5, 0.7], "NLAz": [3.0]*8, "TATT": [3.4, 0.7, -1.0, -2.0, 0.5],
            "TATTz": [3.0]*8 + [-0.5]*8 + [0.5],
            "NLAzp": [3.5]*8 + [0.7],
            # TATTzp in the order of its free dict: A1_i, A2_i, b_TA, eta1, eta2
            "TATTzp": [3.4]*8 + [-1.0]*8 + [0.5, 0.7, -2.0],
            "NLAf": [3.5, 0.7], "NLAfT": [3.5, 0.7], "TATTf": [3.4, 0.7, -1.0, -2.0, 0.5],
            "NLAa": [3.5, 0.7, 0.5], "TATTa": [3.4, 0.7, -1.0, -2.0, 0.5, 0.5]}
# more starts of the TATT reference (A1, eta1, A2, eta2, b_TA): eta2 at its lower
# bound, A2 near 0 with eta2 > 0, b_TA at its upper bound, and b_TA < 0
TATT_STARTS = [[3.4, 0.8, 0.4, -4.5, 0.1], [3.4, 0.8, -0.1, 3.5, 0.1], [3.4, 0.8, -2.4, 0.2, 1.8],
               [3.4, 0.8, 0.3, 0.5, -1.0]]
# Freer redshift evolution, nested in the power law: both amplitudes take the same g(z),
#   a1(z) = A1 ((1+z)/1.62)^eta1 g(z),   a2(z) = A2 ((1+z)/1.62)^eta2 g(z),   b_TA unchanged,
# added to the native model through the per-term snapshot templates of tatt_templates.py
# (exact in the IA amplitudes, held at the fiducial cosmology). Every GI term is linear in
# (a1, a2) and every II term quadratic, so
#   v += sum_s (g_s - 1) GI_s + (g_s^2 - 1) II_s,
# GI_s, II_s the native TATT GI and II parts at snapshot s (sum of the monomial templates
# times their power-law coefficients; for NLA a2 = b_TA = 0 and only the a1, a1^2 rows act).
#   break  g = ((1+z)/(1+Z_BREAK))^zevo_deta above Z_BREAK, 1 below (slope eta + deta at z > 1.5)
#   hz     g = 1 + zevo_d2 T_2(z) + zevo_d3 T_3(z): tents on z = 1.5, 2, 3 (g = 1 at z <= 1.5),
#          held at its z = 3 value beyond (free amplitudes at z = 2 and 3)
Z_BREAK = 1.5
ZEVO = {"zevo_deta": (-5, 5, 0.05), "zevo_d2": (-0.9, 3, 0.02), "zevo_d3": (-0.9, 3, 0.03)}
IA["NLAbk"] = dict(model=0, evo=3, free={**IA["NLA"]["free"], "zevo_deta": ZEVO["zevo_deta"]}, zevo="break")
IA["TATTbk"] = dict(model=1, evo=3, free={**IA["TATT"]["free"], "zevo_deta": ZEVO["zevo_deta"]}, zevo="break")
IA["NLAhz"] = dict(model=0, evo=3, free={**IA["NLA"]["free"], "zevo_d2": ZEVO["zevo_d2"],
                                         "zevo_d3": ZEVO["zevo_d3"]}, zevo="hz")
IA["TATThz"] = dict(model=1, evo=3, free={**IA["TATT"]["free"], "zevo_d2": ZEVO["zevo_d2"],
                                          "zevo_d3": ZEVO["zevo_d3"]}, zevo="hz")
IA_START.update(NLAbk=[3.5, 0.7, 0.0], TATTbk=[3.4, 0.7, -1.0, -2.0, 0.5, 0.0],
                NLAhz=[3.5, 0.7, 0.0, 0.0], TATThz=[3.4, 0.7, -1.0, -2.0, 0.5, 0.0, 0.0])


def zevo_g(kind, zs, p):
    """g(z) of the freer redshift evolution at the snapshots zs."""
    zs = np.asarray(zs, float)
    if kind == "break":
        return np.where(zs > Z_BREAK, ((1 + zs)/(1 + Z_BREAK))**p["zevo_deta"], 1.0)
    if kind == "hz":
        t2 = np.interp(zs, [Z_BREAK, 2.0, 3.0], [0.0, 1.0, 0.0])
        t3 = np.interp(zs, [2.0, 3.0], [0.0, 1.0])
        return 1 + p["zevo_d2"]*t2 + p["zevo_d3"]*t3
    raise ValueError(kind)


ALL_IA = ([f"roman_A1_{i}" for i in range(1, 9)] + [f"roman_A2_{i}" for i in range(1, 9)]
          + [f"roman_BTA_{i}" for i in range(1, 9)])


class Setup:
    """The cobaya model of one IA model, the data, mask and whitening."""

    def __init__(self, mdl, K0, truth, probe="cs", cmb=False, gt=0.3, wc=0.2, gb=None, oneloop=False, w8=None,
                 yaml=None, bpca=0, xi=None):
        self.two = probe == "2x2"           # the 3x2 setup with xi_+- masked out
        if self.two:
            probe, gt = "3x2", K0
        assert not oneloop or probe == "3x2"
        self.oneloop = oneloop
        LIK = LIKS[probe]
        self.probe, self.LIK = probe, LIK
        info = yaml_load_file(yaml) if yaml else self.patched_info(mdl, probe, oneloop)
        for k in ("sampler", "output"):
            info.pop(k, None)
        if yaml:
            self.check_yaml(info, mdl, probe, oneloop)
        self.model = get_model(info)
        self.sampled = set(self.model.parameterization.sampled_params())
        self.lik = self.model.likelihood[LIK]
        orig = self.lik.get_datavector
        self.last = None
        self.neval = 0

        def keep(**params):                      # the logp call keeps its vector
            self.last = np.array(orig(**params))
            self.called = True
            return self.last
        # cobaya caches its last few states and then skips the likelihood (and
        # keep); the vector of a repeated point comes from this cache instead
        self.vcache = {}
        self.lik.get_datavector = keep
        # baryon PCs (model only): amplitudes between the bias and the IA parameters
        self.qq = QQ[:bpca]
        if bpca:
            assert probe == "3x2", "--bpca needs the 3x2pt vector"
            self.pc = np.load(os.path.join(BPCA_DIR, "pcs.npz"))["PC"][:, :bpca]
            assert self.pc.shape[0] == NDV
            box = json.load(open(os.path.join(BPCA_DIR, "prior.json")))["half_width"]
            BOUNDS.update({q: (-box[j], box[j]) for j, q in enumerate(self.qq)})
            STEP.update({q: 0.05 for q in self.qq})
        self.names = (COSMO + DZ + MM + (BB if probe == "3x2" else []) + (B2 if oneloop else []) + self.qq
                      + list(IA[mdl]["free"]))
        self.lo = np.array([BOUNDS[p][0] if p in BOUNDS else IA[mdl]["free"][p][0] if p in IA[mdl]["free"]
                            else -np.inf for p in self.names])
        self.hi = np.array([BOUNDS[p][1] if p in BOUNDS else IA[mdl]["free"][p][1] if p in IA[mdl]["free"]
                            else np.inf for p in self.names])
        self.h = np.array([STEP.get(p, IA[mdl]["free"].get(p, (0, 0, 0))[2]) for p in self.names])
        if probe == "cs":
            m = np.load(os.path.join(RD, "cocoa", "run", "cosmolike_xi_ia.npz"))
            if K0 < m["K_n1"].min() - 1e-9:
                # below the stored cuts: the same IR/UV recipe at K0 0.05 and 0.1 (cs_s1d/make_masks_lowk.py)
                m = np.load(os.path.join(HERE, "cs_s1d", "data", "masks_lowk.npz"))
                m = dict(K_n1=m["K"], masks_n1=m["masks"])
            iK = int(np.argmin(np.abs(m["K_n1"] - K0)))
            assert abs(m["K_n1"][iK] - K0) < 1e-6
            self.mask = m["masks_n1"][iK].astype(bool)
            # xi_+ or xi_- alone: drop the other block (points 0-539 are xi_+, 540-1079 xi_-)
            if xi == "plus":
                self.mask[NXI//2:] = False
            elif xi == "minus":
                self.mask[:NXI//2] = False
            cov = np.load(os.path.join(RD, "cocoa", "analysis", "cov_example1_xi.npy"))
            self.n = NXI
        else:
            c = common_masks_3x2()
            xi = np.zeros(NXI, bool) if self.two else c[f"xi|{K0:g}"]
            self.mask = np.concatenate([xi, gt_mask(c, gt) & c["behind"], w_mask(c, wc, w8)]).astype(bool)
            assert self.mask.size == NDV
            cov = c["cov"]
            self.n = NDV
        self.Lw = np.linalg.inv(np.linalg.cholesky(cov[np.ix_(self.mask, self.mask)]))
        self.ip = np.array([self.names.index(p) for p in PRIOR])
        self.sp = np.array([PRIOR[p] for p in PRIOR])
        self.cmb = CMB if cmb else []
        self.hm = None
        self.zs_hm = np.load(os.path.join(HERE, "hm_templates_cs_prod.npz"))["zs"]
        if IA[mdl].get("hm"):
            t = np.load(os.path.join(HERE, f"hm_templates_{probe}_{truth}.npz"))
            self.hm = dict(zs=t["zs"], U_GI=t["U_GI"], U_II=t["U_II"])
            if IA[mdl]["hm"] == "fixed":       # (1 - alpha_s) folded into the templates
                w = 1 - np.array(ALPHA_FLAMINGO[IA[mdl]["alpha"]])[:, None]
                self.hm = dict(zs=t["zs"], U_GI=w*t["U_GI"], U_II=w*t["U_II"], fixed=True)
        self.zevo = None
        if IA[mdl].get("zevo"):
            t = np.load(os.path.join(HERE, f"tatt_templates_{probe}_{truth}.npz"))
            assert np.allclose(t["zs"], self.zs_hm)
            self.zevo = dict(kind=IA[mdl]["zevo"], T_GI=t["T_GI"], T_II=t["T_II"])
        if probe == "3x2":       # lens bin of every gamma_t row (15 angles per pair)
            pairs = np.load(os.path.join(RD, "v9", "ia_base_3x2_common.npz"))["pairs"]
            self.gt_lens = np.repeat(pairs[:, 0], 15)
            assert self.gt_lens.size == 915
        if DATA is not None:
            # --data: the whole data vector from a file (key "cs" or "3x2"); truth is only a label
            self.d = np.array(np.load(DATA)[probe], float)
            assert self.d.size == self.n
        else:
            # the data's galaxy part is linear bias (b2 = 0 turns the one-loop terms off)
            gg, _ = self.vector(self.theta(FID, {p: 0.0 for p in B2}, IA_START[mdl], zero_ia=True))
            base = "ia_base" if probe == "cs" else "ia_base_3x2"
            xi_ia = np.load(os.path.join(RD, "v9", f"{base}_{truth}.npz"))["xi_ia"]
            assert xi_ia.size == self.n
            if probe != "cs" and B1_TRUE != B1_FID:
                # gamma_t IA is b_i P_GI: rescale the stored rows (made at B1_FID) to the data's b_i
                xi_ia = xi_ia.copy()
                xi_ia[NXI:NXI + 915] *= (np.array(B1_TRUE)/np.array(B1_FID))[self.gt_lens]
            self.d = gg + xi_ia
        if gb is not None:       # nonlinear galaxy bias in the data (gbias_contamination.py)
            dD = np.load(os.path.join(HERE, "galaxy_bias", f"gbias_dv_{gb}.npz"))["dD"]
            assert dD.size == NDV and probe == "3x2"
            self.d = self.d + dD

    @staticmethod
    def patched_info(mdl, probe, oneloop):
        """The cobaya info of NLA_on_flam_k0p2.yaml changed to one IA model and probe."""
        info = yaml_load_file(os.path.join(HERE, "NLA_on_flam_k0p2.yaml"))
        LIK = LIKS[probe]
        L = info["likelihood"].pop(LIKS["cs"])
        info["likelihood"][LIK] = L
        # cutval_3x2_ones: all points, the Gaussian 3x2pt covariance (the shipped
        # example1_cov is not positive definite and cosmolike refuses it)
        L["data_file"] = "ones.dataset" if probe == "cs" else "cutval_3x2_ones.dataset"
        if probe == "3x2":
            limber = 0 if NONLIMBER else 1      # 1: Limber at every l; 0: non-Limber below l = 150
            L.update(lmax=100000, ggl_exclude=[[6, 0], [7, 0], [7, 1]], adopt_limber_gs=limber, adopt_limber_gg=limber)
        L["IA_model"], L["IA_redshift_evolution"] = IA[mdl]["model"], IA[mdl]["evo"]
        pr = info["params"]
        for p in ALL_IA:
            pr[p] = {"value": 0.0}
        if not MM:               # --fix-m: shear calibration held at m = 0
            for p in MM_ALL:
                pr[p] = {"value": 0.0}
        for p, (lo, hi, _) in IA[mdl]["free"].items():
            if p in ALPHA or p in ZEVO:
                continue
            for q in TIES.get(p, [p]):
                pr[q] = {"prior": {"min": lo, "max": hi}, "ref": 1.0, "proposal": 0.1}
        if probe == "3x2":
            for p in BB:
                pr[p] = {"prior": {"min": 0.4, "max": 4.0}, "ref": 1.5, "proposal": 0.03}
        if oneloop:              # b_s2 and b3 from b1 (coevolution); b2 free
            L["bias_model"] = [0, 0, 1, 1, 0, 0]
            for p in B2:
                pr[p] = {"prior": {"min": BOUNDS[p][0], "max": BOUNDS[p][1]}, "ref": 0.0, "proposal": 0.03}
        if CAMB:
            Setup.use_camb(info, L)
        return info

    @staticmethod
    def use_camb(info, L):
        """Replace the emulators (emulmps, emulbaosn, emulrdrag, sigma8_from_pk) by CAMB."""
        c = CAMB_SETTINGS
        L.update(use_emulator=0, accuracyboost=c["accuracyboost"], integration_accuracy=c["integration_accuracy"],
                 kmax_boltzmann=c["kmax"])
        L.pop("non_linear_emul", None)
        info["theory"] = {"camb": {
            "path": "./external_modules/code/CAMB", "stop_at_error": False, "use_renames": True,
            "extra_args": {"halofit_version": "takahashi", "AccuracyBoost": c["AccuracyBoost"],
                           "lens_potential_accuracy": 1.0, "dark_energy_model": "ppf",
                           "accurate_massive_neutrino_transfers": False,
                           "k_per_logint": c["k_per_logint"], "kmax": c["kmax"]}}}
        pr = info["params"]
        for q in ("As_1e9", "omegab", "omegam"):  # CAMB takes As, ombh2, omch2 (the yaml's lambdas)
            pr[q]["drop"] = True
        pr["tau"] = {"value": 0.0697186, "latex": "\\tau_\\mathrm{reio}"}   # as Cocoa's CAMB examples
        pr["S8"] = {"derived": "lambda sigma8, omegam: sigma8*(omegam/0.3)**0.5", "latex": "S_8"}
        pr["sigma8"] = {"latex": "\\sigma_8"}

    @staticmethod
    def check_yaml(info, mdl, probe, oneloop):
        """The likelihood options and priors of a --yaml file against the command line."""
        L = info["likelihood"][LIKS[probe]]
        assert (L["IA_model"], L["IA_redshift_evolution"]) == (IA[mdl]["model"], IA[mdl]["evo"]), "IA model"
        if probe == "3x2":
            assert L["bias_model"] == ([0, 0, 1, 1, 0, 0] if oneloop else [0, 0, 0, 1, 0, 0]), "bias model"
        want = {p: BOUNDS[p] for p in COSMO + (BB if probe == "3x2" else []) + (B2 if oneloop else [])}
        want.update({TIES.get(p, [p])[0]: v[:2] for p, v in IA[mdl]["free"].items() if p not in ALPHA and p not in ZEVO})
        have = {p: v["prior"] for p, v in info["params"].items() if isinstance(v, dict) and "prior" in v}
        flat = {p: (v["min"], v["max"]) for p, v in have.items() if "min" in v}
        gauss = {p: v["scale"] for p, v in have.items() if v.get("dist") == "norm"}
        assert {p: tuple(map(float, v)) for p, v in flat.items()} == {p: tuple(map(float, v)) for p, v in want.items()}, \
            f"flat priors differ: {sorted(set(flat.items()) ^ set(want.items()))}"
        assert gauss == PRIOR, "Gaussian priors differ"

    def theta(self, cosmo, nuis, ia, zero_ia=False):
        t = [cosmo[p] for p in COSMO] + [nuis.get(p, 0.0) for p in DZ + MM]
        if self.probe == "3x2":
            t += [nuis.get(p, b) for p, b in zip(BB, B1_TRUE)]
        if self.oneloop:
            t += [nuis.get(p, lazeyras(b)) for p, b in zip(B2, B1_TRUE)]
        t += [nuis.get(q, 0.0) for q in self.qq]
        return np.array(t + [0.0 if zero_ia else v for v in ia])

    def vector(self, th):
        p = dict(zip(self.names, th))
        alpha = p.pop("hm_alpha", None)
        zp = {q: p.pop(q) for q in list(p) if q in ZEVO}
        qv = np.array([p.pop(q) for q in self.qq])
        for q, targets in TIES.items():
            if q in p:
                v = p.pop(q)
                p.update({t: v for t in targets if t in self.sampled})
        self.called = False
        r = self.model.logposterior(p, as_dict=True)
        self.neval += 1
        key = tuple(np.round(list(p.values()), 12))
        if self.called:
            self.vcache[key] = self.last
            if len(self.vcache) > 200:
                self.vcache.pop(next(iter(self.vcache)))
        else:
            self.last = self.vcache[key]
        if "S8" not in r["derived"]:
            raise RuntimeError(f"no S8 (logpost {r.get('logpost')}, logpriors {r.get('logpriors')}) at "
                               + ", ".join(f"{k} {v:.4g}" for k, v in p.items()))
        v = self.last[:self.n].copy()
        if self.hm is not None:
            v += (1 if self.hm.get("fixed") else 1 - alpha)*self.template(p, self.hm["U_GI"], self.hm["U_II"])
        if self.zevo is not None:
            v += self.zevo_correction(p, zp)
        if self.qq:
            v += self.pc @ qv
        return v, r["derived"]["S8"]

    def tatt_parts(self, p, T_GI, T_II):
        """(GI_s, II_s): the native TATT GI and II parts per snapshot, (13, n) each, from the
        monomial templates of tatt_templates.py at the power-law amplitudes of p."""
        x = (1 + self.zs_hm)/X0
        a1 = p["roman_A1_1"]*x**p["roman_A1_2"]
        a2 = p.get("roman_A2_1", 0.0)*x**p.get("roman_A2_2", 0.0)
        b = p.get("roman_BTA_1", 0.0)
        cg = np.array([a1, a1*b, a2])
        ci = np.array([a1**2, a1**2*b, a1**2*b**2, a1*a2, a1*a2*b, a2**2])
        return np.einsum("ms,msn->sn", cg, T_GI), np.einsum("ms,msn->sn", ci, T_II)

    def zevo_correction(self, p, zp):
        """sum_s (g_s - 1) GI_s + (g_s^2 - 1) II_s, gamma_t rows times b_i/B1_FID_i."""
        gi, ii = self.tatt_parts(p, self.zevo["T_GI"], self.zevo["T_II"])
        g = zevo_g(self.zevo["kind"], self.zs_hm, zp)
        t = (g - 1) @ gi + (g**2 - 1) @ ii
        if self.probe == "3x2":
            b = np.array([p[q] for q in BB])/np.array(B1_FID)
            t[NXI:NXI + 915] *= b[self.gt_lens]
        return t

    def template(self, p, TG, TI):
        """sum_s A_s TG[s] + A_s^2 TI[s], gamma_t rows scaled by b_i/B1_FID_i."""
        a = p["roman_A1_1"]*((1 + self.zs_hm)/X0)**p["roman_A1_2"]
        t = a @ TG + (a**2) @ TI
        if self.probe == "3x2":
            b = np.array([p[q] for q in BB])/np.array(B1_FID)
            t[NXI:NXI + 915] *= b[self.gt_lens]
        return t

    def resid(self, th):
        v, _ = self.vector(th)
        return np.concatenate([self.Lw @ (self.d - v)[self.mask], -th[self.ip]/self.sp, self.cmb_rows(th)])

    def cmb_rows(self, th):
        p = dict(zip(self.names, th))
        return np.array([-(f(p) - c)/sg for _, f, c, sg in self.cmb])

    def jac(self, th, idx=None):
        """d resid/d theta by central differences (columns idx only), and dS8/d theta."""
        idx = range(len(th)) if idx is None else idx
        nd, npr = self.mask.sum(), len(self.ip)
        J = np.zeros((nd + npr + len(self.cmb), len(th)))
        g = np.zeros(len(th))
        for i in idx:
            tp, tm = th.copy(), th.copy()
            # the stencil stays inside the flat prior (one-sided at a bound)
            tp[i] = min(th[i] + self.h[i], self.hi[i])
            tm[i] = max(tp[i] - 2*self.h[i], self.lo[i])
            tp[i] = tm[i] + 2*self.h[i]
            vp, sp_ = self.vector(tp)
            vm, sm_ = self.vector(tm)
            J[:nd, i] = -self.Lw @ ((vp - vm)[self.mask])/(tp[i] - tm[i])
            g[i] = (sp_ - sm_)/(tp[i] - tm[i])
            if self.cmb:
                J[nd + npr:, i] = (self.cmb_rows(tp) - self.cmb_rows(tm))/(tp[i] - tm[i])
        J[nd + np.arange(npr), self.ip] = -1.0/self.sp
        return J, g


def common_masks_3x2():
    """ia_base_3x2_common.npz as a dict, with the cuts below its smallest ones
    added: xi_+- at K0 0.05 and 0.1 (cs_s1d/make_masks_lowk.py, the recipe of
    the stored xi masks) and gamma_t at K0 0.05 (gbias_ia_test/
    make_gt_mask_lowk.py, the recipe of the stored gamma_t masks; its rows are
    a subset of those at 0.1, so no stored cut changes)."""
    c = dict(np.load(os.path.join(RD, "v9", "ia_base_3x2_common.npz")))
    lo = np.load(os.path.join(HERE, "cs_s1d", "data", "masks_lowk.npz"))
    c.update({f"xi|{K:g}": m.astype(bool) for K, m in zip(lo["K"], lo["masks"])})
    c["gt|0.05"] = np.load(os.path.join(HERE, "gbias_ia_test", "data", "masks_3x2_lowk.npz"))["gt|0.05"]
    return c


def gt_mask(c, k):
    """gamma_t rows kept at the cut k: the IR/UV rows of ia_base_3x2_common.npz,
    joined with those of every smaller cut (as w_mask, and gt_mask of
    galaxy_bias/gbias_scan.py). The IR/UV fraction of gamma_t is not monotonic
    in K0: the rows of one cut alone lose 1 to 8 of the rows of the cut below.
    Runs stored before 2026-12-02 used the rows of one cut alone."""
    ks = sorted(float(q[3:]) for q in c if q.startswith("gt|") and q != "gt|none")
    assert any(abs(q - k) < 1e-9 for q in ks), f"no gamma_t mask at {k}"
    m = np.zeros(c["gt|none"].size, bool)
    for q in ks:
        if q <= k + 1e-9:
            m |= c[f"gt|{q:g}"]
    return m


def w_mask(c, wc, w8=None):
    """w rows kept at the cut wc: the IR/UV rows of ia_base_3x2_common.npz, joined
    with those of every smaller cut. The IR/UV fraction of w is not monotonic in
    K0 at a few angles (bins 3, 4 and 7 lose a row from 0.3 to 0.35), so a row
    kept at a smaller K0 stays kept; at K0 <= 0.3 nothing changes. w8 is the cut
    of the eighth lens bin (rows 105 to 119), wc the cut of the other seven."""
    ks = sorted(float(k[2:]) for k in c if k.startswith("w|") and k != "w|none")
    m = np.zeros(c["w|none"].size, bool)
    for k in ks:
        if k <= wc + 1e-9:
            m |= c[f"w|{k:g}"]
    if w8 is not None:
        m[105:] = w_mask(c, w8)[105:]
    return m


def solve(S, th0, free):
    """least_squares over the parameters free (indices), the others held."""
    def f(x):
        th = th0.copy()
        th[free] = x
        return S.resid(th)

    def jf(x):
        th = th0.copy()
        th[free] = x
        return S.jac(th, free)[0][:, free]
    r = least_squares(f, th0[free], jac=jf, bounds=(S.lo[free], S.hi[free]),
                      x_scale=S.h[free]*10, xtol=1e-10, ftol=1e-10, gtol=1e-10, max_nfev=60)
    th = th0.copy()
    th[free] = r.x
    return th, float(r.fun @ r.fun), r


def trend_restart(S, ref, chi2_ref, ifit, tol=2.0):
    """A second start for the per-bin fits. II goes as A1^2, so the chi2 of
    one A1_i has a second basin near A1_i = 0 where the data barely constrain
    it (cs NLAz at K0 0.35 on CP: A1_8 = 0.01, chi2 0.92, against A1_8 = 7.4,
    chi2 0.41). The A1_i farthest from the straight line through its (up to
    four) neighbours, if more than tol away, is reset onto that line, moved
    one more tol along the way it was pulled, and the IA fit redone; the
    caller keeps the lower chi2."""
    a1 = np.array([S.names.index(f"roman_A1_{i}") for i in range(1, 9)])
    v = ref[a1]
    trend = np.array([np.polyval(np.polyfit(nb, v[nb], 1), j)
                      for j, nb in ((j, [q for q in (j - 2, j - 1, j + 1, j + 2) if 0 <= q < 8])
                                    for j in range(8))])
    j = int(np.argmax(np.abs(v - trend)))
    if abs(v[j] - trend[j]) <= tol:
        return None
    st = ref.copy()
    st[a1[j]] = np.clip(trend[j] + tol*np.sign(trend[j] - v[j]), S.lo[a1[j]] + 0.05, S.hi[a1[j]] - 0.05)
    alt, c2, _ = solve(S, st, ifit)
    return dict(param=S.names[a1[j]], first=float(v[j]), start=float(st[a1[j]]), value=float(alt[a1[j]]),
                chi2_first=chi2_ref, chi2=c2, used=False, theta=alt.tolist())


def run(mdl, K0, truth, probe="cs", cmb=False, gt=0.3, wc=0.2, gb=None, fisher_only=False, hscale=1.0,
        oneloop=False, w8=None, yaml=None, extra=False, bpca=0, xi=None):
    assert xi in (None, "plus", "minus") and (xi is None or probe == "cs"), "--xi needs --probe cs"
    t0 = time.time()
    if probe == "2x2":
        gt = K0
    S = Setup(mdl, K0, truth, probe, cmb, gt, wc, gb, oneloop, w8, yaml, bpca, xi)
    S.h = S.h*hscale
    n = len(S.names)
    iia = np.arange(n - len(IA[mdl]["free"]), n)
    # the reference frees the IA parameters, and with one-loop bias the b2
    ifit = np.concatenate([[S.names.index(p) for p in B2], iia]).astype(int) if oneloop else iia
    ic = [S.names.index("omegam")]
    # reference: IA (and b2) fitted at the fiducial cosmology
    ref, chi2_ref, _ = solve(S, S.theta(FID, {}, IA_START[mdl]), ifit)
    restart = trend_restart(S, ref, chi2_ref, ifit) if mdl in ("NLAz", "TATTz", "NLAzp", "TATTzp") else None
    if restart is not None and restart["chi2"] < chi2_ref - 1e-6:
        ref, chi2_ref = np.array(restart.pop("theta")), restart["chi2"]
        restart["used"] = True
    elif restart is not None:
        restart.pop("theta")
    if extra:
        assert mdl == "TATT", "--extra-starts is for TATT"
        tried = [dict(start=IA_START[mdl], chi2=chi2_ref, ia=ref[iia].tolist())]
        for st in TATT_STARTS:
            alt, c2, _ = solve(S, S.theta(FID, {}, st), ifit)
            tried.append(dict(start=st, chi2=c2, ia=alt[iia].tolist()))
            if c2 < chi2_ref - 1e-6:
                ref, chi2_ref = alt, c2
        restart = dict(starts=tried, chi2=chi2_ref)
    # the flat priors as Gaussians only where no Gaussian prior already acts
    J, g = S.jac(ref)
    F = J.T @ J
    # parameters the data do not see (e.g. A1 of a source bin with no gamma_t
    # in 2x2): F is singular, only the flat-prior Fisher below is defined
    dF = np.diag(F)
    no_info = [S.names[i] for i in np.where(dF <= 1e-12*dF.max())[0]]
    try:
        Finv = np.linalg.inv(F)
    except np.linalg.LinAlgError:
        Finv = None
    singular = Finv is None
    if singular and not fisher_only:
        # the minimizer: leave the parameters the data do not see out of F (they stay at their start)
        see = np.array([p not in no_info for p in S.names])
        Finv = np.zeros_like(F)
        Finv[np.ix_(see, see)] = np.linalg.inv(F[np.ix_(see, see)])
    # the flat priors as Gaussians of the same variance (width^2/12): for the
    # starts of the minimizer, and quoted as a second sigma
    wflat = np.where(np.isfinite(S.lo), (S.hi - S.lo)**2/12, np.inf)
    if cmb:   # n_s and H0 carry the CMB prior; Omega_b is tied through Omega_b h^2
        for q in ("ns", "H0", "omegab"):
            wflat[S.names.index(q)] = np.inf
    Fflat_inv = np.linalg.inv(F + np.diag(np.where(np.isfinite(wflat), 1/wflat, 0.0)))
    G = np.zeros((2, n))
    G[0, ic[0]] = 1.0
    G[1] = g
    r_ref = S.resid(ref)
    if Finv is not None:
        C2 = G @ Finv @ G.T
        sig = np.sqrt(np.diag(C2))
        lin = -Finv @ J.T @ r_ref              # Gauss-Newton step from ref
        dlin = G @ lin
    # the same with the flat priors as Gaussians: the linear (Gaussian)
    # estimate of the shift of the posterior mean, the chains' measure
    dlinP = G @ (-Fflat_inv @ J.T @ r_ref)
    C2P = G @ Fflat_inv @ G.T
    sigP = np.sqrt(np.diag(C2P))
    key = f"{probe}{'+cmb' if cmb else ''}|{mdl}|{K0:g}|{truth}" + (f"|gt{gt:g}" if gt != 0.3 and probe != "2x2" else "")
    key += (f"|w{wc:g}" if abs(wc - 0.2) > 1e-9 else "") + (f"|w8:{w8:g}" if w8 is not None else "") + (f"|gb{gb}" if gb else "") + ("|fb1" if B1_TRUE != B1_FID else "") + ("|ol" if oneloop else "") + ("|xs" if extra else "")
    key += f"|bpca{bpca}" if bpca else ""
    key += ("" if MM else "|fixm") + ("|camb" if CAMB else "") + ("|nl" if NONLIMBER else "")
    key += {"plus": "|xip", "minus": "|xim"}.get(xi, "")
    if fisher_only:
        # Fisher only (Kable, Addison & Bennett 2019, arXiv:1908.01626, Eq. 6):
        # the linearized maximum-likelihood shift from theta_ref, no minimizer
        key += "|fisher" + (f"|h{hscale:g}" if hscale != 1.0 else "")
        names = S.names
        at_ref = [p for p, v, lo, hi in zip(names, ref, S.lo, S.hi)
                  if np.isfinite(lo) and ((v - lo) < 0.02*(hi - lo) or (hi - v) < 0.02*(hi - lo))]
        _, s8_ref = S.vector(S.theta(FID, {}, [0.0]*len(iia)))
        fobP = float(np.sqrt(dlinP @ np.linalg.solve(C2P, dlinP)))
        row = dict(method="fisher", hscale=hscale, model=mdl, K0=K0, gt=gt, wc=wc, w8=w8, gb=gb, oneloop=oneloop, bpca=bpca, truth=truth,
                   probe=probe, cmb=cmb, yaml=yaml and os.path.basename(yaml), npts=int(S.mask.sum()), names=names,
                   ref=dict(zip(names, ref.tolist())), chi2_ref=chi2_ref, S8_truth=s8_ref,
                   sigma=None if Finv is None else sig.tolist(),
                   corr=None if Finv is None else float(C2[0, 1]/np.prod(sig)),
                   mu_linear=None if Finv is None else (dlin/sig).tolist(),
                   fob_linear_gaussF=None if Finv is None else float(np.sqrt(dlin @ np.linalg.solve(C2, dlin))),
                   no_info=no_info, F_singular=Finv is None,
                   flatprior=dict(sigma=sigP.tolist(), mu_map=None, fob_map=None,
                                  shift_mean_linear=dlinP.tolist(), mu_mean_linear=(dlinP/sigP).tolist(),
                                  fob_mean_linear=fobP),
                   fob=fobP, mu=(dlinP/sigP).tolist(),
                   sigma_all=dict(zip(names, np.sqrt(np.diag(Fflat_inv if Finv is None else Finv)).tolist())),
                   sigma_flatprior=sigP.tolist(), at_bound_ref=at_ref, ref_restart=restart, neval=S.neval, seconds=time.time() - t0)
        with open(OUT + ".lock", "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            out = json.load(open(OUT)) if os.path.exists(OUT) else dict(about=__doc__, runs={})
            out["about"] = __doc__
            out["runs"][key] = row
            json.dump(out, open(OUT, "w"), indent=1)
        iav = ", ".join(f"{p.replace('roman_', '')} {ref[names.index(p)]:+.2f}" for p in IA[mdl]["free"])
        if oneloop:
            iav += "; b2 " + " ".join(f"{ref[names.index(p)]:+.2f}" for p in B2)
        print(f"{key}: {S.mask.sum()} pts, chi2 ref {chi2_ref:.3f}; flat-prior sigma ({sigP[0]:.4f}, {sigP[1]:.4f}); "
              f"Fisher mu ({dlinP[0]/sigP[0]:+.3f}, {dlinP[1]/sigP[1]:+.3f}) FoB {fobP:.3f}; ref {iav}"
              + (f"  REF AT BOUND {at_ref}" if at_ref else "") + (f"  NO INFO {no_info}" if no_info else "")
              + (" (F singular)" if Finv is None else "")
              + (f"  RESTART {restart['param']} {restart['first']:+.2f} -> {restart['value']:+.2f}, chi2 "
                 f"{restart['chi2_first']:.3f} -> {restart['chi2']:.3f}{' used' if restart['used'] else ''}"
                 if restart and "param" in restart else "")
              + ("  STARTS " + " ".join(f"{q['chi2']:.3f}" for q in restart["starts"]) if restart and "starts" in restart else "")
              + f"  [{time.time() - t0:.0f}s, {S.neval} evals]",
              flush=True)
        return
    # minimizer: ref and 2 starts drawn from F^-1, inside the bounds
    rng = np.random.default_rng(1)
    fin = np.isfinite(S.lo)
    pad = np.where(fin, 1e-3*(S.hi - S.lo), 0.0)
    starts = [ref]
    for _ in range(2):
        x = ref + rng.multivariate_normal(np.zeros(n), 0.25*Fflat_inv)
        starts.append(np.where(fin, np.clip(x, S.lo + pad, S.hi - pad), x))
    best, runs = None, []
    for s in starts:
        th, c2, r = solve(S, s, np.arange(n))
        runs.append(dict(chi2=c2, nfev=int(r.nfev), status=int(r.status)))
        if best is None or c2 < best[1]:
            best = (th, c2)
    th, c2 = best
    _, s8 = S.vector(th)
    _, s8_ref = S.vector(S.theta(FID, {}, [0.0]*len(iia)))
    dp = np.array([th[ic[0]] - FID["omegam"], s8 - s8_ref])
    mu, fob = dp/sig, float(np.sqrt(dp @ np.linalg.solve(C2, dp)))
    mu_lin = dlin/sig
    names = S.names
    at_bound = [p for p, v, lo, hi in zip(names, th, S.lo, S.hi)
                if np.isfinite(lo) and ((v - lo) < 0.02*(hi - lo) or (hi - v) < 0.02*(hi - lo))]
    row = dict(model=mdl, K0=K0, gt=gt, wc=wc, w8=w8, gb=gb, truth=truth, probe=probe, cmb=cmb, npts=int(S.mask.sum()), names=names,
               ref=dict(zip(names, ref.tolist())), chi2_ref=chi2_ref,
               best=dict(zip(names, th.tolist())), chi2_min=c2, starts=runs,
               S8_truth=s8_ref, S8_min=s8, shift=dp.tolist(), sigma=sig.tolist(),
               corr=float(C2[0, 1]/np.prod(sig)), mu=mu.tolist(), fob=fob,
               mu_linear=mu_lin.tolist(),
               flatprior=dict(sigma=sigP.tolist(), mu_map=(dp/sigP).tolist(),
                              fob_map=float(np.sqrt(dp @ np.linalg.solve(C2P, dp))),
                              mu_mean_linear=(dlinP/sigP).tolist(),
                              fob_mean_linear=float(np.sqrt(dlinP @ np.linalg.solve(C2P, dlinP)))),
               sigma_all=dict(zip(names, np.sqrt(np.diag(Finv)).tolist())),
               sigma_flatprior=np.sqrt(np.diag(G @ Fflat_inv @ G.T)).tolist(),
               at_bound=at_bound, no_info=no_info, F_singular=singular, neval=S.neval, seconds=time.time() - t0)
    with open(OUT + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        out = json.load(open(OUT)) if os.path.exists(OUT) else dict(about=__doc__, runs={})
        out["about"] = __doc__
        out["runs"][key] = row
        json.dump(out, open(OUT, "w"), indent=1)
    iav = ", ".join(f"{p.replace('roman_', '')} {th[names.index(p)]:+.2f}" for p in IA[mdl]["free"])
    print(f"{key}: {S.mask.sum()} pts, chi2 ref {chi2_ref:.3f} -> min {c2:.3f} "
          f"(starts {[round(r['chi2'], 3) for r in runs]}); sigma ({sig[0]:.4f}, {sig[1]:.4f}); "
          f"mu ({mu[0]:+.3f}, {mu[1]:+.3f}) [linear ({mu_lin[0]:+.3f}, {mu_lin[1]:+.3f})], FoB {fob:.3f}; "
          f"flat-prior sigma ({sigP[0]:.4f}, {sigP[1]:.4f}): MAP mu ({dp[0]/sigP[0]:+.3f}, {dp[1]/sigP[1]:+.3f}) "
          f"FoB {float(np.sqrt(dp @ np.linalg.solve(C2P, dp))):.3f}, mean(lin) mu ({dlinP[0]/sigP[0]:+.3f}, "
          f"{dlinP[1]/sigP[1]:+.3f}); "
          f"H0 {th[names.index('H0')]:.1f} ns {th[names.index('ns')]:.3f}; {iav}"
          + (f"  AT BOUND {at_bound}" if at_bound else "") + f"  [{time.time() - t0:.0f}s, {S.neval} evals]",
          flush=True)


def check_hm():
    """Native NLA of the emulator pipeline against the template sum N_GI, N_II."""
    for probe in ("cs", "3x2"):
        S = Setup("NLA", 0.4, "prod", probe)
        t = np.load(os.path.join(HERE, f"hm_templates_{probe}_prod.npz"))
        for A1, eta in ((3.5, 0.7), (1.0, 0.0), (4.0, 2.0)):
            th = S.theta(FID, {}, [A1, eta])
            v, _ = S.vector(th)
            v0, _ = S.vector(S.theta(FID, {}, [A1, eta], zero_ia=True))
            p = dict(zip(S.names, th))
            tpl = S.template(p, t["N_GI"], t["N_II"])
            w = S.Lw @ ((v - v0)[S.mask])
            d = S.Lw @ ((v - v0 - tpl)[S.mask])
            print(f"{probe} A1 {A1} eta {eta}: chi2 of native NLA IA {w @ w:.1f}; chi2(native - template) "
                  f"{d @ d:.4f}; max |diff|/max|IA| {np.abs(v - v0 - tpl).max()/np.abs(v - v0).max():.3f}", flush=True)


def check_tatt():
    """Native TATT of the emulator pipeline against the template sum of tatt_templates.py,
    and the zevo correction at a constant g = c against native TATT at (c A1, c A2)."""
    for probe in ("cs", "3x2"):
        S = Setup("TATT", 0.4, "S1", probe)
        t = np.load(os.path.join(HERE, f"tatt_templates_{probe}_S1.npz"))
        for ia in ((3.4, 0.7, -1.0, -2.0, 0.5), (1.0, 0.0, 2.0, 1.0, 1.0), (4.0, 2.0, -3.0, 0.5, 0.0)):
            th = S.theta(FID, {}, list(ia))
            v, _ = S.vector(th)
            v0, _ = S.vector(S.theta(FID, {}, list(ia), zero_ia=True))
            p = dict(zip(S.names, th))
            gi, ii = S.tatt_parts(p, t["T_GI"], t["T_II"])
            tpl = gi.sum(0) + ii.sum(0)
            w = S.Lw @ ((v - v0)[S.mask])
            d = S.Lw @ ((v - v0 - tpl)[S.mask])
            c = 1.2
            vc, _ = S.vector(S.theta(FID, {}, [c*ia[0], ia[1], c*ia[2], ia[3], ia[4]]))
            corr = (c - 1)*gi.sum(0) + (c**2 - 1)*ii.sum(0)
            dc = S.Lw @ ((vc - v - corr)[S.mask])
            wc = S.Lw @ ((vc - v)[S.mask])
            print(f"{probe} TATT {ia}: chi2 of native IA {w @ w:.1f}, chi2(native - template) {d @ d:.4f}; "
                  f"g = {c}: chi2 of the change {wc @ wc:.1f}, chi2(native - correction) {dc @ dc:.4f}",
                  flush=True)


def main():
    a = sys.argv[1:]
    if "--check-hm" in a:
        return check_hm()
    if "--check-tatt" in a:
        return check_tatt()
    probe = "cs"
    if "--probe" in a:
        probe = a.pop(a.index("--probe") + 1)
        a.remove("--probe")
    cmb = "--cmb" in a
    if cmb:
        a.remove("--cmb")
    gt = 0.3
    if "--gt" in a:
        gt = float(a.pop(a.index("--gt") + 1))
        a.remove("--gt")
    wc = 0.2
    if "--w" in a:
        wc = float(a.pop(a.index("--w") + 1))
        a.remove("--w")
    w8 = None
    if "--w8" in a:
        w8 = float(a.pop(a.index("--w8") + 1))
        a.remove("--w8")
    if "--flamb1" in a:     # linear bias at FLAMINGO's b1 in the data and the reference (key suffix |fb1)
        a.remove("--flamb1")
        global B1_TRUE
        B1_TRUE = list(B1_FLAM)
    gb = None
    if "--gbias" in a:
        gb = a.pop(a.index("--gbias") + 1)
        a.remove("--gbias")
    fisher_only = "--fisher-only" in a
    if fisher_only:
        a.remove("--fisher-only")
    oneloop = "--oneloop" in a
    if oneloop:
        a.remove("--oneloop")
    yaml = None
    if "--yaml" in a:
        yaml = a.pop(a.index("--yaml") + 1)
        a.remove("--yaml")
    if "--out" in a:
        global OUT
        OUT = a.pop(a.index("--out") + 1)
        a.remove("--out")
    extra = "--extra-starts" in a
    if extra:
        a.remove("--extra-starts")
    hscale = 1.0
    if "--hscale" in a:
        hscale = float(a.pop(a.index("--hscale") + 1))
        a.remove("--hscale")
    bpca = 0
    if "--bpca" in a:
        bpca = int(a.pop(a.index("--bpca") + 1))
        a.remove("--bpca")
    xi = None
    if "--xi" in a:
        xi = a.pop(a.index("--xi") + 1)
        a.remove("--xi")
    global MM, PRIOR, DATA, CAMB, NONLIMBER
    if "--nonlimber" in a:  # gamma_t and w without the Limber approximation; key suffix |nl
        a.remove("--nonlimber")
        NONLIMBER = True
    if "--camb" in a:       # CAMB instead of the emulators (CAMB_SETTINGS); key suffix |camb
        a.remove("--camb")
        CAMB = True
    if "--fix-m" in a:      # shear calibration not varied: m = 0, not a parameter
        a.remove("--fix-m")
        MM = []
        PRIOR = {p: PRIOR[p] for p in DZ}
    if "--data" in a:       # data vector from a file (keys "cs", "3x2"); the truth argument is a label
        DATA = a.pop(a.index("--data") + 1)
        a.remove("--data")
    ia_start = None
    if "--ia-start" in a:   # start of the reference IA fit, comma separated, in the order of IA[model]["free"]
        ia_start = [float(v) for v in a.pop(a.index("--ia-start") + 1).split(",")]
        a.remove("--ia-start")
    for i in range(0, len(a), 3):
        if ia_start is not None:
            assert len(ia_start) == len(IA[a[i]]["free"]), "--ia-start length"
            IA_START[a[i]] = ia_start
        run(a[i], float(a[i + 1]), a[i + 2], probe, cmb, gt, wc, gb, fisher_only, hscale, oneloop, w8, yaml, extra,
            bpca, xi)


if __name__ == "__main__":
    main()

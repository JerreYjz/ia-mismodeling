# P_GI of the FLAMINGO truth corrected to a direct dark-matter measurement (2026-12-03)

Uncommitted. Truth name: `S1D` (it replaces `S1` in `cut_validation/gbias_ia_test/design.yaml`).

## The problem

The FLAMINGO pipeline has no matter field. It measures the cross spectrum of the galaxy density with the galaxy shapes,
P_gI (files `PhE`), and the truth takes P_GI = P_gI / b(k) with b(k) = sqrt[(P_gg - shot) / P_NL], P_NL the CAMB
Halofit (Takahashi, total matter, no feedback). This equals P_GI only if galaxies and matter are equally correlated with the
shapes. It had not been checked.

## The measurement (`measure_pgi.py`)

P_mE of the dark matter with the same galaxies, shapes, grids and bins as the pipeline: NGP, 1024^3, folds 1 (k < 1.2 h/Mpc)
and 4 (1.2 to 9), snapshots 48 (z = 1.5), 38 (z = 2) and 18 (z = 3), the only ones with a dark-matter grid
(`~/ia_power_flamingo/run_L1_m8_particles/results/DM_Field`). The run also gives P_hE, P_mm, P_gm and P_gg.

Check: for folds 1 and 4 and all three snapshots, P_hE, P_gg, P_gm and P_mm agree with the stored spectra to 5e-6.

## The comparison (`compare_pgi.py` -> `data/compare.json`, figure `plots/pgi_test`)

Ratio to the direct P_GI, minus 1, at z = 1.5 / 2 / 3:

| quantity | k = 0.05 to 0.3 | 0.3 to 0.6 | 0.6 to 1.2 |
|---|---|---|---|
| method: P_gI/b, b from the same dark matter | -0.2 / +0.1 / -0.4 % | +0.9 / +0.7 / +1.6 % | +3.2 / +2.8 / +5.6 % |
| pipeline: b from Halofit, total matter | -0.7 / -0.5 / -1.3 % | +0.2 / -0.4 / -0.1 % | +2.5 / +1.6 / +2.8 % |

The errors are the mode scatter of the ratio (0.1 to 0.3% in the first column). In the pipeline row the direct P_GI is the
dark-matter one, scaled to total matter by 1/sqrt(P_dm/P_tot) (SWIFT spectra, dark and total matter taken as fully
correlated) and corrected for the NGP window, which the GI side of the pipeline does not correct.

## The correction (`build_truth.py` -> `roman_dchi2/v9/ia_base_3x2_S1D.npz`)

C(k, z) = direct P_GI / pipeline P_gI/b, the inverse of the second row. Per snapshot it is a smoothing spline in ln k (errors
plus 0.3% in quadrature) over 0.045 < k < 8 h/Mpc, linear in z between the snapshots and constant outside (z < 1.5 uses
z = 1.5, z = 4 uses z = 3).

The S1 truth is (1 - w) NLA + w spline of the measured ratio, with w the logistic in ln k at k_t(z) and the NLA amplitude
fitted to P_gI/b at 0.05 < k < 0.3. The two parts take different corrections:

    P_GI,new = (1 - w) R_NLA Cbar + [R_S1 - (1 - w) R_NLA] C(k)

with Cbar the inverse-variance mean of C over 0.05 < k < 0.3: 1.0073, 1.0049, 1.0123 at z = 1.5, 2, 3.

The data vector is linear in P_GI, so the new one is the old one plus the stored responses times (ratio - 1):

    xi_ia,new = xi_ia + sum_{s, j} R_GI[s, j] (ratio[s, j] - 1),      R_GI,new = R_GI ratio

Checks: the responses add up to xi_ia,new to 7e-8 sigma, and w (galaxy clustering) is unchanged. Inside the cuts the data
vector (xi, gamma_t) changes by at most 0.04 sigma per point at K0 0.2 and 0.13 sigma at K0 0.6. Outside every cut it reaches
7.5 sigma at a small-angle gamma_t point.

## The result (84 fits of `cut_validation/gbias_ia_test`, `results.json`; S1 in `results_S1.json`)

- The FoB changed by 0.004 (median of the absolute change) and by at most 0.03, except for one fit. For 3x2pt at K0 0.6, NLA
  one-loop went from 0.40 to 0.43 and TATT from 0.33 to 0.35.
- The FoB predicted before the run by the linear maps was reproduced to 0.001 (NLA one-loop, 3x2pt, four K0).
- The exception is NLAz with linear bias, 3x2pt, K0 0.3: 0.78 to 1.25. Two minima, A1_8 of about 0.6 and 5.8, have almost
  the same chi2 and the fit changed to the other one. This is not a physical effect.
- 26 of the 84 fits have a parameter at a prior bound (27 with S1): TATT A2_2 and b_TA, TATTz b_TA, A2_1 or A1_1, NLAz
  b2_7 (3x2pt) and A1_1. b2 in bins 7 and 8 is unnatural in all 56 one-loop fits (S1: 3.3 to 5.0, natural about 1.0 and 0.8).

## Choices and limits

- C includes the ratio of the hydro total matter to Halofit without feedback, as decided on 2026-12-03. It puts feedback and
  Halofit error into GI only, while the rest of the data has none. Without this ratio, C = 1/(method x window), the linear
  estimate of the change of the NLA and TATT 3x2pt FoB is at most 0.012 in size.
- The direct P_GI uses dark matter only. No gas, star or neutrino particles were read.
- Nothing below z = 1.5 was measured; the z = 1.5 correction is used there.
- II and the galaxy-bias injection are unchanged. II in S1 at low k is the NLA amplitude squared, from the same fit of P_gI/b,
  so GI moves by 0.5 to 1.2% and II keeps its old amplitude.
- gamma_t IA is the lens b_1 times this P_GI (no nonlinear galaxy bias in that term), as before.

## How to run (cocoa environment, `bash run.sh <script> [args]`)

1. `measure_pgi.py <sn> 1,4` for 48, 38 and 18 (about 3 minutes per fold, 17 GB of scratch in `/tmp/pgi_grids`; it reads the
   dark-matter grids and galaxy catalogues of `~/ia_power_flamingo`). Output: `data/pgi_sn<sn>_f<fold>.json`.
2. `compare_pgi.py` writes `data/compare.json`.
3. `build_truth.py` writes `data/correction.npz` and `roman_dchi2/v9/ia_base_3x2_S1D.npz`.
4. `cut_validation/gbias_ia_test/run_test.sh` (design.yaml has `truth: S1D`).

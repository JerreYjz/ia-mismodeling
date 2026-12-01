# halo_ia_split: running log

Folder for (1) A_1(M, z) of FLAMINGO L1_m8 centrals against host halo mass,
compared with Herle et al. 2026 (arXiv:2601.15851), and (2) the central /
satellite split of the IA spectra and the halo-model fits to each part.
Python: `~/cocoa/Cocoa/.local/bin/python`. Everything runs on the local Mac,
no download from the FLAMINGO server.

## 2026-11-30, Part 1, step 0: inputs and conventions

What exists locally (no remote access needed):
- `~/ia_power_flamingo/run_L1_m8_particles/results/Galaxies/galaxies_<sn>.hdf5`:
  every galaxy with 10^10 <= M* <= 10^11 Msun (attrs M_min 0.681, M_max 6.655 in
  1e10 Msun/h) and >= 100 bound star particles; `IsCentral` (SOAP
  InputHalos/IsCentral, HBT-HERONS), `SOAPIndex`, shapes e1z/e2z (unreduced tensor
  of all bound stars, the fiducial of the IA spectra), e1z_2re (within 2 R_half),
  e1z_red (reduced).
- `.../SOAP_halos/halos_<sn>.hdf5` (made 2026-11-25 by
  `flamingo/extraction/soap_halos.py` in the halo-kernel session clone):
  `galaxies/host_row` links each catalogue galaxy to its host central (itself for a
  central, SOAP/HostHaloIndex for a satellite); `halos/M200m` [Msun/h] =
  SO/200_mean/TotalMass, R200m, c200m, DM tensors. `cache_<sn>/` holds full-length
  SOAP columns (IsCentral, HostHaloIndex, SO/200_mean/TotalMass for all 8e7 rows).
  Check: for every central, soap_index[host_row] == SOAPIndex (passes, all snapshots).
- `~/ia_power_flamingo/restest_soap_m9_vs_m8/L1_m8/Galaxies/galaxies_78.hdf5`: z = 0,
  M* > 4.05e11 Msun, SOAP BoundSubhalo/StellarInertiaTensorNoniterative (1 R_half,
  non-iterative), 99,877 galaxies (82,714 centrals, M200m 10^12.75 to 10^15.5 Msun).
- SWIFT matter P(k) of the same run: `flamingo/data/flamingo_pmm/power_matter_<ps>.txt`.

Herle et al. 2026 (read from the arXiv HTML): A1(M) = alpha_M (M/M0)^beta_M,
M0 = 10^13.5 Msun (no h), M = M200m, central galaxies of L2p8_m9 at z = 0 only,
M_DM > 10^12 Msun and > 300 star particles (M* > 2.2e11 Msun), simple inertia tensor
of bound particles within the half-mass radius (iterative fiducial), w_g+ and w_gg
at 5 to 100 Mpc/h, b1 from w_gg, nonlinear P_dd; alpha_M = 6.54 (+0.11/-0.12),
beta_M = 0.77 +- 0.015. Their halo-sample fits (Table 2): SIT 12.86 / 0.461,
SIT non-iterative 6.11 / 0.424. C1 = -A1 Cbar1 rho_crit Omega_m / D(z), D(0) = 1,
same as cosmolike. The ellipticity normalisation entering w_g+ is not stated
(no chi vs eps, no responsivity given): an unknown factor up to about 2.

Key selection fact: our catalogues stop at M* = 10^11 Msun, so they share no
stellar mass with Herle's sample; our centrals sit in M200m = 10^11.3 to 10^13.3 Msun
and lose the typical central of halos above about 10^12.6 (completeness below).

## 2026-11-30, Part 1, step 1: A1 per halo-mass bin (`a1_mass/measure_a1_mass.py`)

Run: `measure_a1_mass.py` (95 s, log `a1_mass/measure_log.txt`, output
`a1_mass/a1_mass.json`). Snapshots 74, 68, 58, 48, 38 (z = 0.2, 0.5, 1, 1.5, 2).
Estimator: NGP grid 256^3 (window deconvolved), tracer = all catalogue galaxies,
shape sample = centrals in bins of log10 M200m [Msun] (0.25 dex, 11.25 to 13.0, top
bin 13.0 to 13.5), gamma = e/(2R), R = 1 - e_rms^2 per bin, LOS = z. Per mode
P_tE = -b_t A1 F (1 - mu^2) P_mm with F = c1rhocrit Om/D (0.01389, 0.306); A1 from
the ratio sum P_tE / sum (1 - mu^2) P_tt times b_t = sqrt(sum P_tt / sum P_mm) (SWIFT
P_mm), so the cosmic variance of the modes cancels. 0.03 <= k <= 0.2 (also 0.1, 0.3).
Completeness = catalogue centrals / SOAP centrals in the bin.

Numbers (k <= 0.2; A1 at log M200m = 11.65, 11.87, 12.10, 12.34, 12.58):
- z = 0.2: 2.18, 2.79, 4.06, 5.63, 7.42 (compl 0.56, 0.94, 0.95, 0.65, 0.31)
- z = 0.5: 2.48, 3.17, 4.79, 6.56, 8.80
- z = 1.0: 2.79, 3.49, 5.50, 8.05, 11.74
- z = 1.5: 3.25, 4.13, 6.58, 9.73, 13.17
- z = 2.0: 3.85, 5.09, 7.53, 10.88, 14.62
Errors 0.10 to 0.47 (Gaussian per mode, conservative).

Physical checks:
- Cross-check with earlier results, PASS: all-galaxy A1 = 2.97, 3.51, 3.99, 4.71, 5.60
  against the NLA fits in `analysis/tatt_fit/tatt_fit.csv` (a1_nla 2.88, 3.45, 4.03,
  4.84, 5.99), within 3 percent (6.5 percent at z = 2, where the old NLA fit is poor,
  chi2 106/30); A1/b_g = 2.41, 2.62, 2.52, 2.46, 2.42 (earlier: 2.4 to 2.7).
- Random-rotation null at z = 1 (10 rotations per bin): mean 0 within 0.05 to 0.2;
  its scatter is 0.6 to 0.9 times the Gaussian error, so the errors are conservative.
- Sign: A1 > 0 in every bin (radial alignment), as expected.
- k-range drift: A1 at k <= 0.1 and k <= 0.3 agree with k <= 0.2 within 1 to 2 sigma
  (k <= 0.3 is 3 to 9 percent lower at z <= 0.5, nonlinear bias).
- FAILURE of the 2 R_half shapes: e1z_2re gives A1 = -0.2 to 0.3 below
  10^12 Msun and 1 to 5 above. Its e_rms is 0.15 (all stars 0.26) and its per-galaxy
  correlation with e1z is 0.30. Not a bug as far as checked (tensor values are smaller
  second moments, NStars2re = 0.7 NStarsUsed): for 10^10 to 10^11 Msun galaxies at m8,
  the large-scale alignment is carried by the stars outside 2 R_half (inner regions
  near the softening scale are round and randomly oriented). This matters for the
  comparison with Herle (shapes within R_half).
- Selection: bins with completeness < 0.5 (lowest bin, and every bin above about
  10^12.6 at z <= 1) are biased; the lowest bin has a high bias (b = 1.5 at z = 0.2,
  versus 0.75 to 0.9 for its neighbours), i.e. low-mass centrals in dense regions.

## 2026-11-30, Part 1, step 2: Herle-like z = 0 sample (`a1_mass/measure_a1_herle_z0.py`)

Run: 6 s, log `a1_mass/measure_herle_z0_log.txt`, output `a1_mass/a1_herle_z0.json`.
Shapes: the M* > 4.05e11 Msun restest catalogue (SOAP 1 R_half non-iterative tensor);
host M200m from the full SOAP cache (satellites take their host's mass); tracer = all
galaxies of galaxies_78 (b_t = 1.16), SWIFT P_mm at z = 0.
- Cross-check, PASS: centrals A1 = 6.79 +- 0.21, all 6.27 +- 0.19; the earlier
  resolution study found a_nla = 6.80 in the 0.0134 normalisation (6.56 in 0.01389).
- A1 per bin (log M200m 13.19 to 14.66): 3.46, 4.70, 5.42, 7.03, 9.11, 13.96, 20.87
  (errors 0.36 to 1.47); Herle's fit at the same masses: 3.67, 5.36, 8.09, 12.43, 19.35,
  29.97, 55.21.

## 2026-11-30, Part 1, step 3: fits (`a1_mass/fit_a1_mass.py`)

Run: seconds, log `a1_mass/fit_log.txt`, output `a1_mass/a1_mass_fits.json`.
A1 = alpha_M (M/10^13.5 Msun)^beta_M, least squares on bins with completeness >= 0.5.

Per snapshot (k <= 0.2): alpha_M, beta_M, chi2/ndof, A1(10^12 Msun)
- z = 0.2: 27.2 +- 3.2, 0.597 +- 0.033, 1.6/2, 3.46 +- 0.06
- z = 0.5: 33.1 +- 3.2, 0.612 +- 0.028, 3.4/2, 4.00 +- 0.07
- z = 1.0: 44.9 +- 2.9, 0.656 +- 0.020, 18.9/4, 4.65 +- 0.07
- z = 1.5: 54.1 +- 3.4, 0.665 +- 0.019, 9.9/3, 5.44 +- 0.08
- z = 2.0: 46.7 +- 2.3, 0.577 +- 0.015, 17.2/4, 6.35 +- 0.10

Joint over the five snapshots (22 bins):
- J1, alpha_M = a0 ((1+z)/1.62)^eta_a, beta const: a0 = 35.5 +- 1.1, eta_a = 0.641 +- 0.022,
  beta_M = 0.620 +- 0.009, chi2 69.6/22.
- J2, beta_M = b0 + b1 ln((1+z)/1.62): b1 = -0.029 +- 0.032 (no slope evolution),
  eta_a = 0.55 +- 0.11, chi2 68.7/21.
- Redshift dependence beyond the 1/D in C1: at fixed M200m, A1 grows as (1+z)^0.64
  (A1(10^12) 3.46 to 6.35 from z = 0.2 to 2). Extrapolated to z = 0: alpha_M = 26.0,
  beta_M = 0.62.
- Herle-like z = 0 sample: alpha_M = 4.76 +- 0.21, beta_M = 0.517 +- 0.030, chi2 4.9/5
  (k <= 0.1: 4.95, 0.487; k <= 0.3: 4.44, 0.564).

Physical checks:
- FAILURE (interpretation): alpha_M of our low-M* centrals is an extrapolation by
  0.75 to 2 dex from the fitted range (10^11.5 to 10^12.75); alpha and beta are 0.96 to
  0.99 correlated, and alpha_M drifts 43 to 52 with k_max at z = 2. Use A1(10^12) as the
  amplitude. alpha_M = 27 to 55 must not be compared with Herle's 6.54 directly.
- FAILURE (goodness of fit): one power law fits at z <= 0.5 (chi2 1.6/2, 3.4/2) but
  not at z >= 1 (p < 0.01 at z = 1 and 2) even with conservative errors. A curvature
  term does not help consistently (gamma = +0.16 +- 0.06 at z = 1, -0.14 +- 0.04 at
  z = 2, chi2 still 9.9/2 at z = 1.5): bin-to-bin scatter of 3 to 10 percent, plausibly
  the varying completeness (M* selection at fixed M200m). The joint chi2 69.6/22 has
  the same origin.
- The incomplete high-mass bins sit 2 to 4 sigma below the per-snapshot power law: the
  low-M* centrals of massive halos are less aligned than the extrapolation.
- beta_M = 0.58 to 0.67, natural size (Herle galaxies 0.77, halos 0.42 to 0.55, Piras
  et al. 1/3 to 1/2); stable with k_max (0.59 to 0.61 at z = 0.2) and with the stricter
  completeness >= 0.8 cut within 1 to 2 sigma (0.65 to 0.76, 2 to 4 bins).
- Comparison with Herle: in the overlapping sample (centrals with M* > 4e11 Msun at
  z = 0) our A1 matches theirs at 10^13.2 Msun (3.46 +- 0.84 vs 3.67) but the slope is
  shallower (0.52 vs 0.77), so at 10^14.7 we are 2.6 times lower. alpha_M = 4.76 is
  73 percent of theirs. Known differences: non-iterative vs iterative tensor (factor
  0.47 in Herle's own halo-sample Table 2), M* > 4.05e11 vs 2.2e11, m8 vs m9 (m9 is
  12 percent lower, memory flamingo-m9-resolution), L1 vs L2p8 box, and the unknown
  ellipticity normalisation. Our slope 0.52 equals Herle's halo-sample slopes
  (0.42 to 0.55) and is in the Piras range.
- Sample-averaged A1 of our centrals: 3.17, 3.74, 4.25, 5.02, 6.00 (all galaxies 2.97 to
  5.60, the "3.5 to 4" of the IA paper at z = 0.5 to 1).

Plot: `plots/a1_mass/` (data.json from `plots/make_figure_data.py`, `plot_a1_mass.py`,
PDF, PNG), redraw test passed in an empty folder (`python -I -W error::RuntimeWarning`).

Part 1 finished.

## 2026-11-30, Part 2, step 0: halo and central/satellite information

FLAMINGO identifies structures with HBT-HERONS (subhalo finder, tracks
subhalos through time) and computes properties with SOAP. From the remote
SOAP-HBT file (metadata listing only, `halo_properties_0058.hdf5`, no data read):
- `InputHalos/IsCentral` (1 for the central subhalo of a host, HBT Depth 0),
  `InputHalos/HBTplus/{TrackId, Depth, HostFOFId, NestedParentTrackId, ...}`,
  `InputHalos/FOF`, `InputHalos/HaloCentre` (most-bound particle).
- `SOAP/HostHaloIndex` (SOAP row of a satellite's central; -1 for centrals),
  `SOAP/SubhaloRankByBoundMass`, `SOAP/IncludedInReducedSnapshot`.
- `SO/{200_mean, 200_crit, 500_crit, 50_crit, 100_crit, 1000_crit, 2500_crit,
  5xR_500_crit, BN98}/*`: spherical-overdensity masses (TotalMass), radii,
  concentrations, inertia tensors, filled for centrals only (zero for
  satellites, checked on the cached 200_mean column).
- `BoundSubhalo/*` (bound masses, half-mass radii, stellar tensors for
  N* >= 100), `ExclusiveSphere`, `InclusiveSphere`, `ProjectedAperture`.

What is already local:
- Galaxy catalogues carry `IsCentral` and `SOAPIndex` for every galaxy (stage 1).
- `SOAP_halos/halos_<sn>.hdf5` (all 13 snapshots): `galaxies/host_row` (host
  central of every galaxy), host M200m [Msun/h], R200m, c200m, DM tensors;
  `cache_<sn>/` holds IsCentral, HostHaloIndex and SO/200_mean/TotalMass for
  every SOAP row. M200c is not cached (would need one column per snapshot,
  about 1 min each, not needed here).
- `~/ia_power_flamingo` and `flamingo/data/PS` hold only full-sample spectra;
  no central/satellite split existed. The HMk model (session clone,
  `analysis/halo_kernel/model/hk_model.json`) stores per-mass central and
  satellite alignment kernels (kappa_c, kappa_s), not split spectra.
- Satellite fraction of the catalogue: 0.32 at z = 1 (HOD of the halo-model tables 0.31).

How it is used: the split uses `IsCentral` from the catalogue (HBT-HERONS
centrals); Part 1 used host_row and SO/200_mean/TotalMass.
No download from the remote server was needed.

## 2026-11-30, Part 2, step 1: central / satellite / cross spectra (`spectra/`)

Run: `measure_split_spectra.py <sn> <nfold>` for sn 74, 68, 58, 48, 38 and folds 1, 4
(34 s per fold-1 run, 93 s per fold-4 run, 5.1 GB peak; about 11 min in all; logs
`spectra/run_58_1.log`, `spectra/run_all.log`). Same grid, NGP deposit, FFT, E/B
projection, Legendre multipoles and binning as `~/ia_power_flamingo` (ng = 1024; helpers
copied verbatim into `grid_common.py`, `binned.py`). Fields: delta of ALL galaxies, and
central and satellite shape fields each normalised by its own count, so the full
sample is exactly f_c E_c + f_s E_s. Outputs `spectra/PS/P{hh,hEc,hBc,hEs,hBs,EcEc,BcBc,
EcBc,EsEs,BsBs,EsBs,EcEs,BcBs,EcBs,BcEs}{0,2,4}_sn<sn>_nfold<nf>.dat`, `info_*.json`.
f_s = 0.383, 0.361, 0.322, 0.280, 0.237 at z = 0.2, 0.5, 1, 1.5, 2 (HOD of the
halo-model tables 0.370, 0.348, 0.306, 0.271, 0.214).

Checks:
- Sum rule, PASS: the full-sample PhE, PEE, PBB, PEB (l = 0, 2, 4) rebuilt from the
  split equal `flamingo/data/PS` with the same k and mode counts, worst difference
  0.008 sigma (`spectra/validate_log.txt`, `validate_split.py`).
- `make_split_data.py` (seconds, `spectra/make_split_data_log.txt`): shear units with the
  full-sample R, v2 k grid (fold 1 below 1.2, fold 4 to 9); the rebuilt full-sample
  probes equal `analysis/roman_dchi2/v2/fits.npz` y to 0.003 sigma.
- White plateaus (median of BB-type at 5 to 9 h/Mpc): centrals Ns_c = -0.002 to -0.016
  (none, as the B-mode study found), satellites 0.105 to 0.738, cross 0.067 to 0.442;
  f_c^2 Ns_c + 2 f_c f_s Ns_x + f_s^2 Ns_s = 0.046 to 0.191 against the v2 plateau 0.043
  to 0.186 (v2 uses 5 to 10 h/Mpc). The full-sample white term is sat-sat and
  cen-sat pairs.
- Large scales: hEs/hEc = 0.77 to 0.9 at k < 0.2. Cross-check with HMk kernels
  (shape-weighted kappa_ls_s/kappa_ls_c per galaxy): 0.81, 0.76, 0.71 at z = 0.2, 1, 2.
- Small scales: hEs rises above hEc from k ~ 0.4 (ratio 1.3 at 0.5, 2 to 4 at 1.7);
  BsBs is not white: 0.4 to 0.6 at k < 1, falling to 0.09 at k = 7 (z = 0.2), the
  sat-sat 1-halo term; BcBs is flat from k = 0.15 to 7 (close cen-sat pairs, E = B);
  EcEc falls to zero at high k and BcBc is consistent with zero (one central per halo).
Plot: `plots/split_spectra/`.

## 2026-11-30, Part 2, step 2: halo-model fits to centrals and satellites (`fits/`)

Run: `fit_split.py` (80 s, `fits/fit_run.log`, output `fits/split_fits.json`),
summary `fits/summarize_split.py > fits/summary_log.txt`. Model family HMc + alpha
(notes/flamingo_vs_tng300/fits/hmc_alpha_fit.py), tables of v6 (halo_central_tables,
halo_tables, halo_satcoh_tables), k_max grid 0.09 to 3.04, k >= 0.05, diagonal
FLAMINGO errors, b(k) and P_NL of v2.
- C (centrals): TATT(A1, A2, bTA) on alpha-mixed power, times f2h, + central 1-halo
  a_c Pc/f_c^HOD (a_c <= 1), + Ns_c + W.
- S (satellites, F21): satellite NLA 2-halo (A1s, alpha) + F21 radial 1-halo a1h
  (tables / f_s^HOD), + Ns_s + W (Ns_s + W >= 0).
- Sc: S + satellites coherently aligned with the host shape (HMcs terms Psm, Pss, a_s).
- REF: the full-sample alpha_cap model; reproduces the stored chi2 of
  hmc_alpha_fits.json exactly at every snapshot and k_max (code check, PASS).

Results (summed chi2/nu over the five snapshots; k_max 0.52 / 0.94 / 1.69 / 3.04):
C 0.85 / 0.91 / 0.93 / 1.17; S 1.34 / 3.83 / 6.26 / 47.9; Sc 1.29 / 2.45 / 2.44 / 11.5;
REF 0.97 / 1.27 / 1.59 / 6.62. GOF cuts (last k_max before two failures): C 3.04 at
z <= 1.5 and 1.69 at z = 2; S 0.39 to 0.52; Sc 0.52 to 0.70; REF 0.70 to 2.27.

Central parameters (k_max = 0.94): A1 = 3.27, 3.84, 4.30, 5.03, 5.85 (+-0.07 to 0.09);
A2 = -0.20, -0.36, -0.57, -0.82, -1.02; bTA = 0.06, 0.15, 0.30, 0.42, 0.79;
alpha = 0.35, 0.30, 0.41, 0.62, 0.69; W = 0.002 to 0.008.
Satellite parameters (Sc, k_max = 0.52): A1s = 2.71, 3.12, 3.42, 3.79, 4.58;
A1s/A1c = 0.83, 0.80, 0.79, 0.75, 0.81; a_s = 0.037, 0.045, 0.058, 0.007, 0.090.

Physical checks:
- FAILURE, satellites: no satellite model fits beyond k ~ 0.5 to 0.7. alpha_s = 0.9 to
  1.5 at z <= 1 and at its upper bound 2 at z >= 1.5: the satellite GI at k ~ 0.3 to 1
  needs more power than P_NL. The F21 radial amplitude a1h is unconstrained (at 0, or
  errors of 10^2 to 10^4, jumping between 0.03 and 2.5 with k_max); the F21 window
  f1h = 1 - exp(-(k/4)^2) switches the radial term off where the excess is. The
  coherent term helps (chi2 170 to 45 at z = 0.2, k_max 0.94; a_s stable to 3 percent with
  k_max at z = 0.2 and 0.5) but its white term then sits at the lower bound (Ns_s + W = 0)
  and its extrapolation above k_max diverges (data/model 0.3 to 1.7 at k = 3).
- FAILURE, central 1-halo: a_c sits at 0 or 1 at almost every snapshot and k_max;
  the central 1-halo term is not detected (as in the earlier full-sample fits).
- Centrals PASS: A1 stable with k_max (3.25 to 3.33 at z = 0.2 for k_max 0.29 to 3.04;
  4.29 to 4.36 at z = 1), alpha within [0, 1] for k_max >= 0.39 (z = 2: drifts from
  -0.88 to 0.88 at k_max <= 0.29, unconstrained there); the model extrapolates to
  k = 3 within 10 percent. Cross-check with Part 1: central-sample A1 3.17, 3.74, 4.25,
  5.02, 6.00 (ratio estimator at k <= 0.2) against 3.27 to 5.85 here, within 3 percent.
- Windows: removing the F21 windows (C_nw, S_nw) changes no cut; the stitched
  chi2 without windows is lower at k_max >= 1.7 (1.91 vs 2.37 at 1.69).
Plot: `plots/split_fits/` (k_max = 0.94).

## 2026-11-30, Part 2, step 3: stitching (`fits/fit_split.py`, same run)

Stitch, no parameter fitted to the full sample: P_hE = f_c C + f_s S,
P_EE = f_c^2 C + f_s^2 S + 2 f_c f_s X, P_BB likewise, X = 2-halo product
(A1s F x central TATT dE on alpha_x = mean alpha) + Ns_x + W_x (E = B), with W_x fitted
to the measured cross (one parameter); q Pcs (coherent cen-sat 1-halo) fits to q ~ 0.
Summed chi2/N_data over the five snapshots (k_max 0.52 / 0.94 / 1.69 / 2.27 / 3.04):
- STc1 (coherent satellites, W_x fitted): 0.87 / 1.55 / 1.58 / 2.25 / 5.07
- ST1 (F21 satellites, W_x fitted): 0.90 / 1.79 / 2.37 / 4.93 / 13.2
- STc0 (W_x = 0): 2.29 / 6.02 / 5.46 / 5.89 / 8.63
- REF (direct full-sample fit, 7 parameters): 0.69 / 0.97 / 1.28 / 2.28 / 5.52
Findings: the cross needs its own white term, (Ns_x + W_x)/Ns_x = 1.16 to 1.48 (the
close-pair cross falls slowly with k, and the 5 to 9 h/Mpc plateau underestimates it at
k ~ 1); the stitch with coherent satellites matches the direct fit at k_max >= 1.7 and
is slightly better at 2.3 to 3, but is worse at 0.5 to 1.3 (z >= 1.5 dominates: full
chi2 55 vs 27 at z = 1.5, k_max 0.94), where the satellite model fails. The direct
full-sample fit hides that failure: satellites enter P_EE with weight f_s^2 = 0.06 to
0.15, and their 1-halo shape is absorbed by W and a_1h.
Plot: `plots/split_stitch/` (ratios at k_max = 1.69).

Part 2 finished.

## 2026-11-30, follow-up: why satellites align on large scales (`sat_origin/`)

Question (Yijie): why is the satellite term large at large scales (A1s ~ 0.8 A1c)?
Run: `sat_origin/sat_large_scale.py` (28 s, log `sat_origin/sat_large_scale_log.txt`,
output `sat_large_scale.json`). Per galaxy, the projected DM shape of its host halo
e_h (SOAP SO/200_mean noniterative DM tensor, same e definition; checked against the
catalogue e1z); kappa = per-object regression of e on e_h; Part 1 estimator
(k <= 0.2) for e, kappa e_h and e - kappa e_h (linear split, same R).

Satellites (z = 0.2 / 1 / 2): A1 = 2.65 / 3.44 / 4.32, of which inherited from the host
shape 2.22 / 2.66 / 3.13 (84 / 77 / 72 percent), with a small kappa = 0.19 / 0.27 / 0.34.
The host shapes seen by satellites are strongly aligned (A1 of e_h at satellite
positions = 2.22/0.187 = 11.9 at z = 0.2): satellites live in massive halos, whose
shapes trace the tidal field much more strongly than the 10^12 Msun hosts of our
centrals (centrals: kappa 0.78 / 0.94 / 1.06, A1 of e_h 2.4 / 3.1 / 4.6, inherited 59 / 69 / 80 percent).
By r/R200m: inner satellites (r < 0.6 R200m) inherit all of it (residual -0.4 to -0.1,
slightly negative); satellites beyond R200m (recently accreted, splashback) keep their
own alignment (residual 2.0 / 2.4 / 2.9, inherited 34 / 34 / 35 percent).
By host mass: A1 rises with host M200m (2.15, 2.31, 3.14 at z = 0.2).
Checks: decomposition adds up exactly; satellite A1 matches the Sc fit A1s (2.71, 3.42,
4.58 at k_max 0.52) and centrals Part 1 (3.17, 4.25, 6.00); kappa of centrals near 1 is
natural (galaxy e_rms 0.26 to 0.33 > halo 0.13 to 0.15).
Model consequence: F21 radial and the HMcs coherent terms both vanish as k -> 0
(S_dI, Psm ~ k^2), so the halo model has no satellite 2-halo term; it needs one
(satellites x host shape bias, weight N_s kappa_s), which A1s absorbs in the fits.
Plot: `plots/sat_origin/`.

## 2026-12-01, F21 fitted term by term to measured 1-halo and 2-halo spectra

Request (Yijie): separate the FLAMINGO spectra into 2-halo and 1-halo terms, fit
the F21 2-halo term (on the 2-halo matter power P_mm^2h only, not P_NL) to the
2-halo part and the F21 satellite 1-halo term to the 1-halo part.

Step 1, halo shuffling (`spectra/measure_split_spectra.py` with SHUFFLE_SEED = 1 to 4;
every host halo with its galaxies moved by its own random offset; logs
`spectra/run_shuf_{A,B}.log`; 4 shuffles x 5 snapshots x 2 folds, two processes in
parallel, about 35 min). `spectra/make_halo_split_data.py` (log
`make_halo_split_data_log.txt`, output `halo_split_data.npz`): P^1h = mean of the
shuffles, P^2h = measured - P^1h, for centrals, satellites, cross, full and P_hh.
Checks: shuffle-to-shuffle scatter / quoted 1h error = 0.83 to 1.06 (errors right);
1h share of the full P_hE at k = 0.5 / 1 / 3: 5 / 30 / 86 percent (z = 0.2) down to
0.3 / 3 / 34 percent (z = 2); of P_EE at k = 0.5: 42 to 53 percent (the white close-pair term).
The 1-halo GI comes from satellites: central-shape share of the 1h P_hE at k = 1 is
0 to 4 percent at z <= 1.5, 30 percent at z = 2.

Step 2, model tables (`model/f21_galaxy_tables.py`, 31 s, `f21_galaxy_tables.npz`): v6
halo_ia.py unchanged; P_mm^2h = I1m^2 P_lin; F21 1-halo GI against the galaxy density
S_gI = S_gI^cs (central x satellite) + S_gI^ss (satellite pairs, u(k)); S_II as F21.
Checks: S_dI reproduces the stored v6 table to 6e-4; HOD f_sat equals the table;
HOD b_g 1.228 to 2.248 against measured b1 = sqrt(P_hh^2h/P_mm^2h) 1.203 to 2.234 (2 percent).

Step 3, fits (`fits/fit_f21_halo.py`, under a minute, `fits/f21_halo_log.txt`,
`fits/f21_halo_fits.json`); diagonal errors, k >= 0.05, no windows.
2-halo, P_hE^2h = -b1 A1 F P_mm^2h, P_EE^2h = (A1 F)^2 P_mm^2h, P_BB^2h = 0, b1 measured:
- FAILURE: valid only to k_max = 0.12 to 0.16 (GOF cut at every snapshot); summed
  chi2/nu 1.7 at 0.16, 3.8 at 0.22, 11 at 0.29, 79 at 0.52. A1 rises with k_max
  (z = 0.2: 3.05, 3.15, 3.22, 3.85 at k_max 0.12, 0.16, 0.22, 0.52).
- Why: the measured 2-halo spectra are nonlinear. P_hh^2h / (b1^2 I1^2 P_lin) = 1.00
  at k < 0.15, 1.2 to 1.6 at k = 0.5, 1.2 to 2.0 at k ~ 1 (then halo exclusion). Even
  against the measured P_hh^2h the IA amplitude rises beyond k ~ 0.3. Variants: on
  P_NL valid to 0.16 to 0.29 (A1 then drifts down: P_NL holds 1-halo matter power);
  on P_hh^2h / b1^2 valid to 0.22 at every z. The truth lies between I1^2 P_lin and
  P_NL, as the alpha of HMc+alpha (0.3 to 0.8) said.
- A1 (k_max 0.16): full 3.15, 3.69, 4.15, 4.89, 5.85; centrals 3.38, 3.96, 4.42, 5.22,
  6.24; satellites 2.78, 3.24, 3.56, 4.01, 4.56 (sat/cen 0.82, 0.82, 0.80, 0.77, 0.73):
  the full 2h is the f-weighted average of two similar spectra, as Yijie expected.
  Cross-checks: Part 1 all-galaxy A1 2.97 to 5.60 (k <= 0.2, P_mm SWIFT), within 6 percent.
1-halo, P_hE^1h = -a1h S_gI(a1h), P_EE^1h = a1h^2 S_II + W, P_BB^1h = W:
- PASS to k_max = 0.70 at z <= 0.5, 1.26 at z = 1.5, 1.69 at z = 2 (z = 1: chi2/nu 1.1 to
  1.4 to k_max 0.94; two noisy low-k bins trip the cut rule). Summed chi2/nu 0.97 at 0.52,
  1.06 at 0.70, 1.92 at 0.94, 6.8 at 1.69.
- a1h (k_max 0.70) = 0.016, 0.019, 0.028, 0.045, 0.10, growing with z; drifts down with
  k_max (z = 0.2: 0.0163 at 0.52 to 0.0125 at 1.69); never at a bound beyond k_max 0.39.
- W (white E = B close pairs, not in F21) = 0.10, 0.12, 0.15, 0.20, 0.29: the measured
  1h P_EE is flat; F21's a1h^2 S_II overshoots it above k ~ 1.
- Satellites-only 1h fit: same a1h within 10 to 30 percent, slightly earlier failure.
- Centrals' 1h spectra are consistent with zero to k ~ 1 (chi2 4 to 21 for 10 bins);
  at k_max 3 their hE departs (chi2 21 to 255 for 14 bins, largest at z = 2).
Sum 2h + 1h against the full sample: fails with the 2h term (summed chi2/N 3.7 at
k_max 0.22, 81 at 0.52); HMc+alpha direct fit 0.50 and 0.69.
Plot: `plots/f21_halo/` (2h fitted to k_max 0.16, 1h to 0.70).

## 2026-12-01, earlier halo models against the measured 2h and 1h parts (`fits/fit_alt.py`)

Request (Yijie): test the alternative halo models made before. Run: `fit_alt.py`
(26 s, `fits/fit_alt_log.txt`, `fits/fit_alt.json`), on `spectra/halo_split_data.npz`
(4 shuffles). Tables reused unchanged: v6 (halo_central_tables: I1m, Plin, Pc_g;
halo_satcoh_tables: Pcs, Pss), analysis/halo_nlbias/nlbias_tables.npz (beta_NL from
Dark Emulator, Mead & Verde 2021: b_g(k), I^beta_gc, I^beta_cc, I^beta_gg).

No-free-parameter check: the beta_NL halo model predicts the measured 2-halo galaxy
clustering, P_hh^2h / P_lin[b_g^2 + I^beta_gg] = 0.93 to 1.01 (z = 0.2), 0.82 to 1.03
(z = 1), 0.96 to 1.06 (z = 2) at k = 0.05 to 1, against 0.95 to 2.0 for linear theory
b1^2 I1^2 P_lin. Nonlinear halo bias is what the 2-halo clustering needs.

2-halo fits (full / cen / sat), GOF cuts and summed chi2/nu (full) at k_max 0.29 / 0.52 / 0.94:
- F21 on P_mm^2h and HMc (identical, I1 ~ 1): cuts 0.12 to 0.22; 11 / 79 / 402.
- HMc + alpha (NLA form): cuts 0.16 to 0.52 (centrals at z = 0.2 to 3.04); 1.6 / 2.3 / 4.9.
  FAILURE (physical): alpha = 0.37 to 1.1 at z <= 1 but 1.2 to 1.9 at z = 1.5 and at the
  upper bound 2 at z = 2 (more than P_NL); alpha drifts down with k_max.
- beta_NL (no extra parameter): cuts 0.29 to 0.39 (z <= 1.5), 0.16 at z = 2;
  1.6 / 6.1 / 55. A1 rises with k_max (z = 0.2: 3.15, 3.40, 3.76 at 0.16, 0.52, 0.94;
  z = 2: 5.79, 6.36, 7.10). Centrals and satellites agree at k_max >= 0.52 (A1s/A1c 1.0)
  but not at 0.16 (0.73 to 0.82).
- TATT on P_NL: cuts 0.39 to 0.70 (z <= 1), 0.7 to 3.04 (z >= 1.5); 0.61 / 1.9 / 11.
  FAILURE (physical): A2 changes sign with k_max (z = 0.2: -0.25 at 0.16 to +1.04 at 0.94),
  b_TA < 0 at z <= 0.5 (-0.3 to -0.5), A1 drifts down (3.06 to 2.72).
- Measured P_hh^2h in place of P_mm^2h: cut 0.22 at every z; 2.6 / 19 / 150.
Conclusion: the 2-halo IA carries more small-scale power than any 2-halo density
term, even the measured one; only P_NL-based forms (alpha, TATT) follow it, with
unphysical parameters. Open: what this extra 2-halo power is (candidate: neighbouring
halos within a few Mpc/h, e.g. infalling or splashback pairs split by the halo finder).

1-halo fits (full sample), cuts and summed chi2/nu at k_max 0.52 / 0.94 / 1.69:
- F21 radial + white W: cuts 0.70, 0.70, -, 1.26, 1.69; 0.97 / 1.92 / 6.8.
- F21 radial + coherent HMcs/HMc terms (a_c Pc_g, a_c a_s Pcs, a_s^2 Pss; no W): cuts 0.70,
  1.26, -, 1.69, 0.09 (z = 2 fails at low k); 1.00 / 1.34 / 5.0. a_s = 0.030 to 0.048
  (stable with k_max at z <= 0.5; the satellite Sc fits gave 0.037 to 0.058); a_c at its
  bound 1 at z >= 1 (k_max 0.94).
- coherent + W: W returns (0.03 to 0.06 at z <= 1, 0.18 to 0.28 at z >= 1.5) and a_c -> 0:
  the coherent E = B terms replace the white term at low z but are not compact enough at high z.
Sums (2h + 1h fitted separately, against the full sample, summed chi2/N at 0.29 / 0.52 / 0.94):
alpha + coh 1.59 / 2.28 / 5.6; betaNL + coh 1.72 / 6.3 / 59; F21 (mm2h) + F21W 11 / 81 / 432;
REF (HMc+alpha fitted directly, 7 parameters) 0.56 / 0.69 / 0.97.
Plot: `plots/alt_models/`.
Plot (Yijie asked for the f21_halo layout): `plots/alt_halo/`, every 2-halo model fitted to
k_max 0.52, 1-halo models to 0.70; ratio rows = full data / (2h model + coherent 1h).
Seen there: at k_max 0.52 alpha and TATT stay within 10 percent of the full P_hE to
k ~ 0.7 (z <= 1) and ~ 2 (z = 2), beta_NL and F21-on-P_mm^2h run 20 to 100 percent low at
k = 0.5 to 2 (beta_NL turns over: halo exclusion in the Dark Emulator table, which also
zigzags above k ~ 1.5); F21 on P_mm^2h fitted to 0.52 is 20 to 30 percent high at low k.
P_EE: all within 10 to 20 percent to k ~ 2; the 1-halo II models rise above the flat
measured 1h P_EE above k ~ 1.

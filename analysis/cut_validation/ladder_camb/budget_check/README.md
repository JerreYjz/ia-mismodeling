# IA error budget reproducibility package

The [nine-page report](../../../../notes/ia_budget_checked/ia_budget_checked.pdf) audits commit 2a229c5. All fractional quantities in the machine-readable outputs are fractions, not percentages. Shift rows are Ωm and S8, each in its own marginalized standard deviation. A pass means both absolute shifts are at most 0.3. RMS, simultaneous probability and a deterministic signed residual are different tests.

## Start with a residual

Run from this folder using Python with NumPy and SciPy.

```bash
python evaluate.py cs none residual.npy
python evaluate.py 3x2 0.35 extra.npy --add-to-drift
```

Supply a one-dimensional vector in original data units in the Roman ordering used in the ladder. Full lengths are 1080 for shear and 2115 for 3x2pt. Masked lengths are accepted too. A cut is either none or one of 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6. Probe and cut choose the response maps. Use the full data-minus-model difference by default. Only add the saved drift when supplying an extra perturbation. For fit-specific model residuals, evaluate each vector separately and read the corresponding model row. The output interval gives allowed nonnegative multiples of the input. A null interval means infeasible. The maps are local and large multiplier solutions may be outside the linear regime.

## Reproduce the numerical results without a theory installation

```bash
python score.py
python windows.py
python compare.py
python test_budget.py -v
python verify_release.py
bash render.sh
```

Rendering uses Matplotlib, ReportLab and pdftoppm. REPORT_PYTHON can select a separate interpreter for ReportLab. The PDF prose records this specific run. Update it if changing the experiment.

- response.npz contains k, z, field parameters and 32 sets of mask, M, drift (mu), A, gram, sd and worst. M consumes masked data. A is the fractional response after M, ordered GI, EE excluding compact pairs, BB excluding compact pairs, compact E+B. The final two axes are redshift and parameter. Gram is M C Mᵀ. The worst vector is one saturating residual in data units. The masks, covariance, baseline projections and stored fits are shared with the ladder.
- windows.csv lists the signed changes from a single 1% Gaussian at 151 window centers, plus the maximum peak fraction for that window alone. The width is 0.2 dex. GI_plus_twice_II injects a 1% GI and 2% II error together. Limits assume zero drift, with peak defined before linear interpolation. Do not sum individual allowances.
- scores.json gives both full and compact-held-fixed alternatives, case by case. The zero-drift amplitude limit multiplies GI by s and II by 2s in RMS, with scale-dependent cross-correlation. A null remaining budget is already infeasible. The checked envelope is a separate scenario. In that case zero and scale95 are dimensionless multipliers of the profile. Joint rows use shared draws across fits.
- comparison.json and tight_*.npz reproduce the paired no-cut comparison. mocks.npz contains only draw 0 from each original 3x2pt ensemble, different between models. Each finite result includes trial points, including rejected ones, with the returned point last. precision_*.json holds same-direction tests, line.json the original linearization errors. The checked band has its own output files and never overwrites the historical draws.
- Fixed masks, prior conventions and the same truth perturbations are essential. The tighter CAMB comparison changes model derivatives only. No production installation is changed.

## Rebuild the local theory products

The full route uses the original Cocoa environment, the local ladder inputs and the untracked arrays that back the original memo. The portable commands above do not require these. Run on the local Mac from this directory. The paired build script assumes a Cocoa CAMB source checkout with compiled forutils and CosmoRec, the existing conda environment and the unmodified default Halofit comparisons. Use a fresh cache directory when changing any inputs.

```bash
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
wrapper="$PWD/../../gbias_ia_test/cocoa_python.sh"
bash "$wrapper" "$PWD/../tol_nocut_band.py"
python export.py
bash "$wrapper" "$PWD/inject.py"
bash build_control.sh
for model in NLA TATT; do
  bash "$wrapper" "$PWD/finite.py" 3x2 "$model" 0
  bash "$wrapper" "$PWD/finite.py" 3x2 "$model" 0 tight
  for probe in cs 3x2; do
    bash "$wrapper" "$PWD/tight_map.py" "$probe" "$model"
  done
done
bash "$wrapper" "$PWD/line.py"
for version in stock tight; do
  bash "$wrapper" "$PWD/precision.py" "$version"
done
bash "$wrapper" "$PWD/refresh.py"
```

The original tol_nocut_refit.py now reads checked_nocut_draws.npz and records the returned objective and step flag in checked_nocut_refit_* files. The controlled comparisons here use finite.py and the two original draws so the injected vector stays fixed across builds. Do not infer full ensemble convergence from these examples.

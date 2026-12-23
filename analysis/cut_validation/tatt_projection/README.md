# TATT projection-effect chains (tests A, B, C)

The question: how far does the posterior mean of TATT move off the truth because the IA parameters
are marginalized (projection or prior-volume effect), apart from any mismodeling shift? Fisher fits
and minimizers cannot see this; chains can.

Every chain fits TATT (A1, eta1, A2, eta2, b_TA; linear bias, b1 free per lens bin) with the emulator
pipeline (emulmps + cosmolike, `use_emulator 2`), gamma_t and w without Limber (as
`fisher_minimize.py --nonlimber`), m fixed at 0, Delta z ~ N(0, 0.002), Planck-width priors on n_s,
H0, Omega_b h^2, w at 0.2 (lens bin 8 at 0.15). Cuts: 3x2pt xi_+- K0 0.2 with gamma_t 0.2, 2x2pt
gamma_t 0.25 (the cuts of the step-1 chains in `../tatt_fid_test/chains`).

| run | data | priors | what it measures |
|---|---|---|---|
| A1_3x2, A1_2x2 | TATT at the step-1 truth (A1 2, eta1 0.8, A2 1, eta2 0.8, b_TA 1), made by the emulator pipeline itself | default | pure projection, truth well inside the priors |
| A2_3x2, A2_2x2 | TATT at its own best fit to the FLAMINGO truth: the non-Limber ladder's step-2 3x2pt TATT reference at K0 0.2 (A1 3.66, eta1 0.60, A2 0.040, eta2 5.00 at its bound, b_TA -0.19), one point for both probes | default | pure projection where the real analysis lives |
| B_3x2, B_2x2 | the step-2 FLAMINGO data (`../ladder_camb_nonlimber/data/fid_dv_step2.npz`, CAMB) | default | projection on top of mismodeling: chain mean minus the emulator minimizer (`min.tsv`) |
| C1_3x2 | as A2 | eta1, eta2 in (-10, 10) | prior volume of eta |
| C2_3x2 | as A1 | b_TA in (0, 2) (the step-1 chains' prior) | prior volume of b_TA |
| A2_cs, B_cs | the xi_+- part of the A2 and B 3x2pt data (192 points, K0 0.2) | default, no b1 | the same without galaxy bias; B_cs against `min_cs.py` |

A2_cs and B_cs use the 3x2pt runs' Gaussian covariance (`cov3x2_gauss_d3a.txt`), so the three probes can be
compared. The ladder's cosmic shear fits use `example1_cov`: at the ladder's reference point it gives
sigma(Omega_m, S8) = (0.0114, 0.0095), the Gaussian one (0.0130, 0.0074).

Default IA priors: A1, eta1, A2, eta2 in (-5, 5), b_TA in (-2, 2). Sampler: 8 MPI chains per run,
stop at R-1 < 0.01 or 40000 accepted samples per chain, start at the truth (B: the ladder's
reference point) with 0.3 Fisher sigma scatter, proposal from the Fisher covariance there.

## Files

- `make_runs.py`: writes `data/` (data vectors, masks, datasets), `covmat/`, `yaml/` (paths as
  `@REPO@`, `@COCOA@`, `@OUT@`), `runs.json` (truths, check points, chi2 there on the Mac) and
  `min.tsv`; checks every yaml against fisher_minimize's Setup. With run names it writes only those runs.
- `min_cs.py`: the B_cs minimizer, run on the Mac (`runs/v1/min/B_cs.json`).
- `hpc/`: `config.sh` (paths; the only file to edit), `run_task.sh` (one run: fill the yaml, copy
  its data into Cocoa's `roman_real/data`, preflight, `mpirun cobaya-run`; or the two minimizers),
  `preflight.py`, `projection.slurm` (array 0-8: eight runs plus the minimizers, 16 cores each),
  `test.slurm`, `submit.sh`.

## Running on Puma

```bash
bash hpc/submit.sh --test     # all preflights + a 100-sample A1_3x2 chain, 16 cores, 1 h
bash hpc/submit.sh            # the array: 9 tasks x 16 cores, 72 h limit
bash hpc/submit.sh --cs       # only A2_cs and B_cs (tasks 9 and 10)
bash hpc/submit.sh --status   # accepted samples per chain, acceptance, last R-1; finished minimizers
```

Each array task is one Slurm task of 16 cores, and mpirun starts the 8 chains inside it (2 threads
each). Normal speed is 0.5 to 0.65 s per cosmology step. Two jobs ran about 20 times slower with nearly
identical timings (10.2 s per cosmology step): the first test job (8 tasks x 2 cores) and A1_2x2 on
node r2u31n2. The node is the likely cause, not confirmed for the first job. The preflight stops a run
whose cosmology step takes more than 3 s; resubmit it with `--exclude=<node>`.

Results in `/xdisk/timeifler/yijiezhu/ladder_runs/tatt_projection_v1/`: `chains/<run>/` (cobaya
output), `min/B_{3x2,2x2}.json`, `logs/`. Resubmitting resumes every chain from its checkpoint.
`run_task.sh` links `<Cocoa>/../ia_mismodeling` to the repository if missing (fisher_minimize's yaml
finds `sigma8_from_pk` there).

## Checks done on the Mac (2026-12-21)

- chi2 at the truth 0 for A1, A2, C1, C2 (yaml and fisher_minimize Setup agree); at B's check point
  1.589 (3x2pt) and 0.264 (2x2pt) against the CAMB ladder's 1.487 and 0.125.
- Emulator against CAMB: the step-1 emulator vector differs from the CAMB one by chi2 0.117 (3x2pt
  cuts) and 0.110 (2x2pt); as a Fisher shift this is mu_Om +0.06, mu_S8 +0.00 to +0.02. A and C are
  free of it (their data come from the emulator); B's chain and minimizer share it.
- `test.slurm` run locally (4 chains, 1 thread): every preflight passed, 100 samples per chain in
  3 min, acceptance about 0.26, resume works. One evaluation 0.24 to 0.30 s (1 thread).

## Results

All ten chains and the three minimizers are finished (2026-12-23): note `notes/tatt_projection`, checks in
`check_chains.py` -> `checks.json`. The chains (`runs/v1`, 2.2 GB) are not in the repository.

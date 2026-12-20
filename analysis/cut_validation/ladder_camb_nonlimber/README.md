# The CAMB ladder with non-Limber galaxy-galaxy lensing and clustering

Every fit of the CAMB ladder (`../ladder_camb`, note `notes/ladder_camb`) rerun with gamma_t and w
computed without the Limber approximation. Nothing else changes: same models, probes, cuts, priors,
starts and flags (checked line by line against `../ladder_camb/jobs_*.txt`).

## The switch

`fisher_minimize.py --nonlimber` (key suffix `|nl`) sets cosmolike's two Limber flags to 0 for the
3x2pt likelihood (2x2pt uses the same likelihood):

```python
if probe == "3x2":
    limber = 0 if NONLIMBER else 1      # 1: Limber at every l; 0: non-Limber below l = 150
    L.update(lmax=100000, ggl_exclude=[[6, 0], [7, 0], [7, 1]], adopt_limber_gs=limber, adopt_limber_gg=limber)
```

Below l = 150 cosmolike then computes C_FFTLog(P_lin) + C_Limber(P_NL) - C_Limber(P_lin), with the
Limber values above. xi_+- has no non-Limber option in cosmolike, so **cosmic-shear fits are not rerun**:
they equal the Limber ones bit for bit (88 Fisher and 9 minimizer fits in `../ladder_camb/results_step*.json`).

## The data (`make_data_nonlimber.py`)

| piece | non-Limber how |
|---|---|
| step 1 (cosmolike's TATT) | recomputed non-Limber: exact |
| base of steps 2 and 3 (IA off) | recomputed non-Limber: exact |
| galaxy terms D(P_NL beta) - D(P_NL) | recomputed non-Limber (`test_nonlimber.py galaxy`); equal to the Limber ones to 2e-7, since the non-Limber part uses only P_lin |
| FLAMINGO IA truth, xi_+- | Limber in both: unchanged |
| FLAMINGO IA truth, gamma_t | used exactly as projected, with Limber gamma_t: cosmolike projects the sim_IA tables only with Limber gamma_t (C_gs_tomo refuses IA_code = sim), and Yijie chose (2026-12-19) not to add a correction. The models' IA does get a non-Limber part; for NLA at the truth's large-scale amplitude (A1 3.64, eta1 0.63) it is at most 0.1% of the largest gamma_t IA row, chi2 0.018 inside the 3x2pt cuts at K0 = 0.2. `make_data_nonlimber.py --ia-correction` would add it (key `ia_corr`, zeros now) |

Changes against the Limber data, inside the 3x2pt cuts at K0 = 0.2: xi_+- 0; gamma_t at most 1.5%
(chi2 of the difference 0.003); w by 1% to 140% at the largest angles of each lens bin, where w passes
through zero (chi2 5.8). One model evaluation costs 1.2 times the Limber one.

## The jobs (`make_jobs_nonlimber.py`)

| list | fits | Limber fit time (2 threads) |
|---|---|---|
| `jobs/fisher.tsv` | 308 (steps 1 to 3, 2x2pt and 3x2pt, 11 K0) | 110 h |
| `jobs/min.tsv` | 32 (every non-cosmic-shear point the Limber ladder checked with the minimizer) | 70 h |
| `jobs/test.tsv` | 4 short fits (setup check) | 0.3 h |

Line format: `id <TAB> Limber seconds <TAB> fisher_minimize arguments`, longest first; `{CV}` and
`{OUT}` are filled in on the machine that runs it.

## Running

Everything goes through `hpc/` (edit only `hpc/config.sh`):

```bash
bash hpc/submit.sh --test        # 4 fits, 8 cores, 1 h: checks the cluster set-up
bash hpc/submit.sh               # every fit (fisher + min) on one Puma node (94 usable cores), 24 h
bash hpc/submit.sh --status      # progress: merged results and status table
```

On one node: 47 fits at a time (2 threads each, about 1.3 GB each). On Puma a non-Limber fit takes 1.2 to
1.6 times its Limber time from the job list (the clean test), so the longest fit (a step-3 minimizer, 6 h
Limber on the Mac) sets about 10 to 14 h; the whole list is about 270 fit-hours, 6 h for 47 workers.
`submit.sh` refuses a second job of the same run tag while one is queued or running (`FORCE=1` overrides). A stopped run is resumed by submitting again (finished
fits are skipped, claims of dead jobs released); `RETRY_FAILED=1` reruns failed fits. A fit is not
started when it cannot finish before the time limit (`SLOWDOWN` in config.sh). Each node first runs
`hpc/preflight.py`, which recomputes two of the shipped data vectors and stops if they differ.

The first full run (job 25096387, 2026-12-19) ran only the 308 Fisher fits: `sbatch --export` splits on commas,
so `LISTS=fisher,min` arrived as `fisher` (fixed since: submit.sh sends `fisher+min`). The 32 minimizers have their
own job, `sbatch hpc/ladder_nonlimber_min.slurm`: list `min` only (it stops if `jobs/min.tsv` holds a Fisher line),
64 cores (32 fits at once), 72 h (the Fisher fits took 1.55 times their Limber time on Puma, up to 3.8 times for
step-3 2x2pt TATT/TATTzp, so the longest minimizer may take about 23 h), the same run tag `nonlimber_v1`.

Locally the same runner works without Slurm: `bash hpc/run_queue.sh --workers 4 test`.

## Results layout (`$RUN_ROOT`, per run tag)

```
fisher/<id>.json, min/<id>.json        one fisher_minimize output per fit
logs/<list>/<id>.log                   full output, with command, host, start, end, exit code
logs/slurm/, logs/preflight_*.log      the Slurm and preflight logs
state/<list>/{claim,done,failed}/<id>  the queue
merged/results_step{1,2,3}[_min].json  all fits by step, the format of ../ladder_camb/results_step*.json
merged/status.json, status.txt         every job: state, time, max shift, 2D distance, command
```

`merged/` is what the notes read; copy it back to `ladder_camb_nonlimber/results/` on the Mac.

## Cluster set-up (UA HPC Puma, done 2026-12-19)

- **Cocoa**: `/xdisk/timeifler/yijiezhu/cocoa_ia/Cocoa`, a copy of `cocoa_demo/Cocoa` (chains left out; cocoa_demo
  untouched) with this machine's cosmolike_core (d4e28d2 plus the uncommitted IA-mode-4 changes) and
  projects/roman_real (d5305f9 plus local changes and all of `data/`) swapped in. The HPC originals are in
  `cocoa_ia/hpc_orig`, the archives sent in `cocoa_ia/src` (roman_real has `MAC_SOURCE_VERSION.txt` and
  `MAC_SOURCE_LOCAL.diff`). Compiled on a compute node (the makefile uses `-march=native`).
- A copied Cocoa keeps absolute paths to the original: 32 links (`external_modules/code/cosmolike`, `cfastpt`,
  `log.c`, the project and cobaya links) and cobaya's editable finder
  (`.local/lib/python3.11/site-packages/__editable___cobaya_3_6_2_finder.py`). All re-pointed to cocoa_ia; before
  that, cobaya and the roman_real likelihood came from cocoa_demo (NLAzp failed on `roman_A1_ETA`).
- **Repository inputs** (`hpc/inputs_repo.txt`, 45 MB) in `/xdisk/timeifler/yijiezhu/ia_mismodeling`; runs in
  `/xdisk/timeifler/yijiezhu/ladder_runs/<tag>`.
- **Thread binding**: Cocoa exports `OMP_PROC_BIND=close`, which on Linux puts the threads of every fit on the
  same first cores (4 test fits ran 3.7 times slow); `activate_cocoa` in config.sh turns it off.
- The site's `sbatch` wrapper breaks `--wrap` commands with `;` (the rest runs on the login node): submit
  batch-script files only.

## Checks done on Puma (2026-12-19)

- Preflight: both vectors reproduced (chi2 of the difference 5e-14); one evaluation 3.6 to 3.9 s with 2 threads
  (1.8 s on the Mac).
- `submit.sh --test` (job 25096111): 4 of 4 done. Against the same fits on the Mac on the current data: mu equal
  to 3e-8, chi2_ref and the IA fits identical (NLAzp, IA mode 4, included); b2 of lens bin 8 at its bound on both.
  Times 252 to 694 s, 1.8 to 2.1 times the Mac with one fit alone.

## Checks done on the Mac (2026-12-19)

- `test_nonlimber.py vectors` and `compare`: every model family (NLA, TATT, NLAz, NLAzp, TATTzp, NLA one-loop)
  runs non-Limber; xi_+- unchanged; one evaluation 1.2 times slower.
- `test_nonlimber.py galaxy`: galaxy terms equal to the Limber ones to 2e-7.
- Every job line equals the Limber ladder's apart from `--nonlimber` and the paths (340 of 340).
- `hpc/run_queue.sh` on `jobs/test.tsv`, 4 workers: 4 of 4 fits done (1.3 to 2 times the Limber time with 4
  fits sharing the Mac; 1.0 GB to 1.3 GB each). On the first data (c28c113, with the IA correction), against the Limber fits: shifts move by at most 0.011 sigma,
  sigma(Omega_m) falls 2 to 3%, chi2_ref and the IA fits unchanged, b2 of lens bin 8 at its bound as before.
- Resume: a rerun skips finished fits; a claim of a dead owner is released and its fit rerun; a failed fit
  is skipped, and rerun with RETRY_FAILED=1. The Slurm time-left parser handles D-HH:MM:SS, HH:MM:SS, MM:SS.
- `hpc/preflight.py` passes on the Mac (both vectors reproduced exactly, flock works).

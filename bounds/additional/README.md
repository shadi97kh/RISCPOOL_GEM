# Conservative calibration, Gaussian ball and relaxation analysis

Code and saved results for three analyses of the paper. All three use the
matched panel of `bounds/region/`: six cells, five systems per cell, 200
observation vectors per system (6,000 vectors), and the same two requested
targets and three thresholds for every method.

1. **Conservative calibration of the jointly calibrated region.** The region's
   scaling is taken as an order statistic of 200,000 gauge values (k = 190,381)
   instead of their empirical 0.95 quantile (the plug-in calibration), and the
   two calibrations are compared on the panel.
2. **The Gaussian ball at the matched level.** The projection of the 0.95 ball
   is bracketed by branch and bound at n = 3 and bounded from both sides at
   n = 12 and 30; the exact independent rectangle is evaluated on all cells.
3. **Relaxation analysis.** On twelve observation vectors at n = 3, the width
   added by each of the three relaxations that lead from the exact extrema over
   the region to the interval the library reports.

## Contents

| File | Purpose |
|---|---|
| `evalcore.py` | Shared core: panel systems and observations, the four panel arms, calibration rules, bounds for the 0.95 ball, a batched response solver, JSON helpers, and `run_records`, which runs a work function over items in worker processes and stores one record per item. |
| `analysis_common.py` | Output locations, per-cell and pooled statistics, the stratified bootstrap, the digest used to compare records. |
| `baseline_panel.py` | Conservative propagation, sharp bounds, region (plug-in constants) and local profile on the panel and on cell 4 at the fixed scale a/S = 0.1; comparison with the values printed in the paper. |
| `conservative_calibration.py` | The conservative calibration, the region on the panel with it, and the comparison with the plug-in calibration. |
| `gaussian_ball.py` | The 0.95 ball at n = 3 (bracket), at n = 12 and 30 (two-sided bounds) and at the fixed scale; the exact independent rectangle. |
| `gaussian_ball_tables.py` | Summary of the four runs of `gaussian_ball.py`. |
| `relaxation_analysis.py` | Exact extrema over the region and over its product superset, the unpadded dual and the reported interval, on twelve vectors. |
| `make_tables.py` | Writes the paper's text and tables for these analyses from the result files. |
| `verify_records.py` | Recomputes records and compares them with the stored ones. |
| `tests/` | Tests of `evalcore.py`. |
| `results/` | Saved results (below). |
| `tables/` | Output of `make_tables.py`. |

## Running

Run everything from the repository root. The scripts need numpy and scipy; if
`threadpoolctl` is installed, `evalcore` also verifies the thread pools with it.
The run machinery uses fork, `flock` and `prctl` and is written for Linux.

Each script sets `sys.dont_write_bytecode = True` and imports `evalcore` before
numpy. `evalcore` sets the BLAS / OpenMP thread variables to 1 and refuses to be
imported if the bytecode flag is not set, if numpy was loaded first without the
thread variables exported as 1, or if a loaded thread pool has more than one
thread. Do the same when importing `evalcore` from your own code.

Runs use `--workers` single-threaded worker processes (default 10). An
interrupted run resumes when the same command is started again. A finished run
is never overwritten: the record files in `results/` are finished runs, so to
recompute one under its own name, first move it away with
`evalcore.supersede("<run>")`, which puts the run's files in
`results/superseded/<UTC time>/`. `verify_records.py` recomputes a run under
another name and leaves the stored one in place.

The steps in order. "Worker time" is the sum of the per-record times stored in
the shipped records, measured with 10 concurrent single-threaded workers; wall
time is roughly that divided by the number of workers.

| # | Command | Writes in `results/` | Time |
|---|---|---|---|
| 1 | `python bounds/additional/baseline_panel.py run` | `baseline_panel.jsonl.gz`, `baseline_fixed_scale.jsonl.gz` | 1,410 s + 196 s worker time |
| 2 | `python bounds/additional/baseline_panel.py timing` | `baseline_timing.json` | 600 vectors in one process, about 0.16 s each in the stored pass |
| 3 | `python bounds/additional/baseline_panel.py check` | `baseline.json`, `baseline_table.md` | seconds |
| 4 | `python bounds/additional/conservative_calibration.py calibrate` | `conservative_constants.json` | seconds |
| 5 | `python bounds/additional/conservative_calibration.py run` | `conservative_region.jsonl.gz` | 845 s worker time |
| 6 | `python bounds/additional/conservative_calibration.py table` | `conservative_calibration.json`, `conservative_calibration_table.md` | seconds |
| 7 | `python bounds/additional/gaussian_ball.py n3` | `gaussian_ball_n3.jsonl.gz` | 20,332 s (5.6 h) worker time |
| 8 | `python bounds/additional/gaussian_ball.py rectangle` | `independent_rectangle.jsonl.gz` | 34 s worker time |
| 9 | `python bounds/additional/gaussian_ball.py large_n` | `gaussian_ball_large_n.jsonl.gz` | not stored in the records |
| 10 | `python bounds/additional/gaussian_ball.py fixed_scale` | `gaussian_ball_fixed_scale.jsonl.gz` | not stored in the records |
| 11 | `python bounds/additional/gaussian_ball.py table` | `gaussian_ball.json`, `gaussian_ball_table.md` | under a minute |
| 12 | `python bounds/additional/relaxation_analysis.py run` | `relaxation_analysis.jsonl.gz` | 1,597 s worker time; one record takes up to 133 s |
| 13 | `python bounds/additional/relaxation_analysis.py table` | `relaxation_analysis.json`, `relaxation_analysis_table.md` | seconds |
| 14 | `python bounds/additional/make_tables.py` | `tables/additional_main.tex`, `tables/additional_appendix.tex` | seconds |

Dependencies: steps 5, 6 and 12 read `conservative_constants.json` (step 4);
steps 6 and 11 read the records of step 1; step 11 also reads the records of
step 5; step 3 copies `baseline_timing.json` (step 2) into its output.
`python bounds/additional/gaussian_ball.py pilot` runs the n = 3 computation
on a few vectors that are not panel vectors (`--vectors` per cell, default 4),
prints the time per vector and a projection for step 7, and writes nothing.

With the shipped files, steps 3, 6, 11, 13 and 14 run as they are.

The BLAS thread count matters for exact reproduction of the arm that uses the
local optimizer (`profile`): single-threaded runs, which `evalcore` enforces,
match the stored records exactly.

## Results

Summary files (JSON):

- `baseline.json`: `rows` compares each recomputed panel statistic with the
  value printed in the paper (`paper`, `reproduced`, `reproduced_full`,
  `equal`); `verdict` and `failed` give the outcome. `summaries` holds, per arm,
  the per-cell and pooled statistics on the panel (mean width, joint coverage
  with its Wilson interval, determinate and false threshold decisions, mean
  seconds); `fixed_summaries` the same for cell 4 at a/S = 0.1.
  `decision_transfer` counts the threshold decisions that change from
  conservative propagation to sharp bounds. `runtime` gives mean seconds per
  arm in the parallel run and, under `single_process_pass`, the output of the
  `timing` step.
- `conservative_calibration.json`: `calibration` is the output of the
  `calibrate` step (level, failure probability, k, the constants of both
  calibrations per n, estimated source coverage on 4,000,000 fresh draws per n,
  the guarantee in words). `widths` gives mean widths per cell and pooled for
  conservative propagation, sharp bounds and the region with both calibrations,
  with percent gains; `decisions` the coverage and threshold decisions of the
  region with both calibrations; `transfer_*` the threshold decisions that
  change between two arms; `paired_width_*` bootstrap intervals for paired
  width differences; `arms` the full statistics per arm.
- `gaussian_ball.json`: `ball` (cutoff and radius per n) and four blocks, `n3`,
  `rectangle`, `large_n` and `fixed_scale`. Each block has `rows` (per cell and
  arm: mean width, coverage, decisions, gain against sharp),
  `paired_vs_reference`, `decision_transfer_vs_reference` and `summaries`.
  `n3.gap` describes the gaps left by the branch and bound and
  `n3.ball_runtime` its cost; `rectangle.z_per_n` gives the half-widths;
  `large_n.verdicts` and `fixed_scale.verdicts` count the vector-target pairs
  on which the ball is provably wider or narrower than the sharp rectangle.
- `relaxation_analysis.json`: `rows` has one entry per vector, target and
  calibration with the widths at the four levels and the width added by each
  step; `by_rule` summarises them per calibration; `nesting_violations` and
  `optimization` report the checks on the searches.

Record files (`.jsonl.gz`, one JSON record per line). A record has `id`
(`cell:system:replicate`), `status`, the cell, system (`fixture`) and replicate,
`n`, `sigma`, the requested `targets`, their true responses `truth`, and `arms`:
per arm the interval endpoints, width, coverage flag, threshold decisions and
seconds. Read them with `evalcore.load_records("<run>")`, which also decodes
infinities.

| File | Records | Arms and further fields |
|---|---|---|
| `baseline_panel.jsonl.gz` | 6,000 | `conservative`, `sharp`, `region` (plug-in constants), `profile`; the observation vector `z`; `source`: whether the true error lies in each confidence set |
| `baseline_fixed_scale.jsonl.gz` | 1,000 | the same on cell 4 at a/S = 0.1 |
| `conservative_region.jsonl.gz` | 6,000 | `region_conservative`: the region with the conservative calibration |
| `gaussian_ball_n3.jsonl.gz` | 3,000 (cells 0-2) | `ball_outer_bb` (outer bracket), `ball_inner` (inner bracket from feasible points; not a valid interval), `rect_indep`; `endpoints`: the search for each target and side |
| `independent_rectangle.jsonl.gz` | 6,000 | `rect_indep` |
| `gaussian_ball_large_n.jsonl.gz` | 3,000 (cells 3-5) | `ball_inner`, `ball_outer_region`, `sharp`, `rect_indep`; `verdicts` per target |
| `gaussian_ball_fixed_scale.jsonl.gz` | 1,000 (cell 4) | as above, plus `region` and `profile`, at a/S = 0.1 |
| `relaxation_analysis.jsonl.gz` | 24 | ids `cell:system:0:plugin` and `cell:system:0:conservative`; per target the four levels `i_Q`, `ii_Qi`, `iii_dual`, `iv_padded`, the sharp interval and the seconds of each search |

In `relaxation_analysis.jsonl.gz` the plug-in record of each vector precedes
the conservative one.

Two further files are inputs of later steps:

- `conservative_constants.json`: the output of the `calibrate` step, read by
  steps 5, 6 and 12. `conservative_calibration.json` holds a copy under
  `calibration`, taken from an earlier invocation of `calibrate`; the two
  differ only in the three `calibration_wall_s` timings.
- `baseline_timing.json`: the output of the `timing` step, which `check`
  copies to `runtime.single_process_pass` in `baseline.json`.

Not shipped, and written again by the commands above: the markdown tables
`*_table.md`, and the files each run writes next to its records:
`manifest_<run>.json` (code digests, software versions and settings, used for
the resume check), `runtime_<run>.json`, `<run>.lock` and `logs/<run>.log`.

## Checks

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest bounds/additional/tests -q
```

The tests compare the four panel arms with stored records of
`baseline_panel.jsonl.gz` and exercise the remaining functions of `evalcore.py`
on other draws and on toy runs in a temporary directory. They take about half a
minute. Without the thread variables they are skipped if numpy is already
loaded when they start.

```
python bounds/additional/verify_records.py rerun <run> [--subset id,id,...] [--workers 10]
```

recomputes a run, or the listed records of it, as `<run>_rerun` and reports
whether the records equal the stored ones once timings are removed. The
comparison is exact. For example,
`python bounds/additional/verify_records.py rerun baseline_panel --subset 0:0:0,5:2:100 --workers 1`
takes a few seconds. `conservative_region` and `relaxation_analysis` read
`conservative_constants.json`. A rerun is itself a finished run: move it away
with `evalcore.supersede("<run>_rerun")` before repeating it.

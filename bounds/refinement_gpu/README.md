# Refinement by sub-boxes on a GPU

The refinement of `bounds/refinement/` with the two box calculations (response
bounds on a box, and the scale interval compatible with the calibration
readout) done in batches by CUDA kernels in float64. The splitting rule, the
witnesses and the report come from `bounds/refinement/code/refinement.py`; the
settings and the observations are `bounds/refinement/config.json` and
`bounds/refinement/inputs/`. The GPU run covers all 600 observations of the
`final` set at 1, 8, 32 and 128 sub-boxes.

Two things differ from the CPU run. Every observation that can still be split
is split once per round, so that the children of all observations go to the GPU
together. And the CPU and wall-clock time of a batch are divided equally among
its observations, so per-observation costs are averages, not individual
timings.

## Contents

| Path | What it holds |
|---|---|
| `code/kernels.cu` | The two CUDA kernels, `responses` and `calibrate` |
| `code/backend.py` | Compiles `kernels.cu` with NVRTC and launches the kernels (`Backend.responses`, `Backend.calibrate`) |
| `code/worker.py` | The run: `validate`, `pilot`, `final` |
| `code/summarize.py` | Turns the CPU and GPU records into the summary tables and a figure; needs no GPU |
| `results/validation.json` | Output of `validate` |
| `results/pilot/`, `results/final/` | Raw output of the `pilot` and `final` runs |
| `results/summary/` | Summary tables and timing measurements |

The kernels find every root by bisection, where the CPU code uses Brent's
method: the root is bracketed by doubling and bisected for at most 160 steps,
and the result is accepted only if its scaled residual is at most 1e-10;
otherwise the box is reported as `fallback`. The compatible scale interval is
found by bisection on the logarithm of the scale, to a width of 1e-6. Reported
response endpoints are moved outward by 1e-10. In `responses` one thread
computes one bound of one target on one box; in `calibrate` one thread handles
one box. A system can have at most 64 targets.

## Commands

Run from the repository root.

```
python3 bounds/refinement_gpu/code/summarize.py
```

reads `bounds/refinement/results/final/records/`,
`bounds/refinement_gpu/results/final/records/`,
`bounds/refinement/inputs/evaluation_only.json` and
`bounds/panel/results/A_full/replicates.jsonl`, and rewrites the five CSV files
in `results/summary/` with identical content. It also draws
`figures/dependence.{pdf,svg,png}`, which is generated, not stored. It needs
`numpy`, `scipy` and `matplotlib`.

```
export CUDA_VISIBLE_DEVICES=<one device>
export ONEPOOL_NVRTC_LIBRARY=<path to libnvrtc.so.*>
export ONEPOOL_WORKER_SECONDS=<wall-clock limit in seconds>
python3 bounds/refinement_gpu/code/worker.py validate
python3 bounds/refinement_gpu/code/worker.py pilot
python3 bounds/refinement_gpu/code/worker.py final
```

The worker needs `torch` with CUDA, the CUDA driver library `libcuda.so.1`,
NVRTC, and exactly one visible device.

- `validate` compares the kernels with the CPU functions on the source boxes of
  the 60 pilot observations, on sub-boxes taken from the CPU pilot records
  (`bounds/refinement/results/pilot/records/`) and on a few hand-made boxes,
  and rewrites `results/validation.json`.
- `pilot` and `final` refuse to start without a passing
  `results/validation.json`. They write records and states as the CPU run does,
  skip budgets whose records all exist, and stop shortly before
  `ONEPOOL_WORKER_SECONDS` have elapsed. The output of both runs is included,
  so as shipped they compute nothing; they still rewrite `completion.json` with
  the counts and times of the new invocation. Move `results/pilot/` or
  `results/final/` aside to compute a run again.
- Every invocation writes its timing to `logs/`.

## Raw output

`results/validation.json` holds the status of the validation (`PASS`), the
number of boxes compared, and the largest differences found: between GPU and
CPU response endpoints, between GPU and CPU scale endpoints on the logarithmic
scale, the residual of the equilibrium equation at the witnesses, their
constraint violation, and the distance between each endpoint and the response
of its witness.

`results/pilot/` (60 observations) and `results/final/` (600 observations) are
both complete at all four budgets and have the same layout.

| File | What it holds |
|---|---|
| `records/<id>_b<budget>.json` | The report of one observation at one budget (240 and 2,400 files) |
| `states/<id>.json` | The state of each observation after the last budget (60 and 600 files) |
| `manifest.json` | Number of observations, phase, batching rule and budget order |
| `completion.json` | Planned and completed record counts; wall-clock and CPU time of the run |

The record fields are those described in `bounds/refinement/README.md`, with
two differences: `cumulative_amortized_wall_s` replaces `incremental_wall_s`,
and `cost_scope` states that costs are batch averages.

## Summary: `results/summary/`

Rows are labelled `backend` = `CPU` (the records of `bounds/refinement/`) or
`GPU`. The two backends evaluate the same observations and are never pooled.
"rect" is the calibrated rectangle, "out" the refined interval, "full_source"
the source-only interval at error level 0.05 and "split_source" the source-only
interval at 0.025, both taken from the panel output.

| File | What it holds |
|---|---|
| `per_observation.csv` | One row per backend, observation and budget: mean widths over the three targets, gain on the calibration target and on the other targets, endpoint gaps, coverage, threshold decisions, cost |
| `per_target.csv` | One row per backend, observation, budget and target: widths, gain, endpoint gaps, and whether the target is the calibration target |
| `conditions.csv` | One row per backend, noise level, factor and budget: mean widths, width reduction in percent, width relative to the full source-only interval, share of the gain on the calibration target, reduction on the other targets, bracket of the width lost by the rectangle, remaining gap, coverage with Wilson interval, decisions, cost |
| `fixtures.csv` | The same per fixture |
| `planned_completed.csv` | Records planned, present and absent per backend, condition and budget |
| `performance.json` | Timing of the GPU runs: wall-clock time of the pilot set on CPU and GPU, total GPU time, kernel time, transfer time, CPU time spent on witnesses, peak GPU memory, and a separate timing breakdown of the pilot set at eight sub-boxes |
| `timing_components.csv` | Per invocation of the worker and of auxiliary checks: wall-clock time, kernel time, transfer time, witness CPU time, kernel launches, queries, peak GPU memory |

`performance.json` and `timing_components.csv` are measurements saved from the
GPU runs. `summarize.py` does not produce them, and the per-invocation logs
they were computed from are not included.

The CPU rows at 128 sub-boxes cover 500 of 600 observations (see
`planned_completed.csv`); the GPU rows are complete.

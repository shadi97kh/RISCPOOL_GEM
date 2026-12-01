# Refinement of the calibrated rectangle by sub-boxes

A second binding measurement taken after a known change of abundances (the
calibration readout) restricts the resource scales that are compatible with a
noisy source profile. The simple report is a rectangle: the confidence box of
the source fractions times the interval of compatible scales (the calibrated, or
anchored, rectangle). The refinement in this folder splits the source box into
sub-boxes, recomputes the compatible scale interval in each sub-box, bounds the
future responses on each, and reports the union. The result is contained in the
rectangle bounds.

The study applies the refinement to observations taken from the calibration
panel of `bounds/panel/`: five ten-target fixtures, noise SD 0.05 and 0.2 on the
logit scale, calibration abundances equal to 1, 1.25 and 3 times the source
abundances, three response targets, and at most 1, 8, 32 and 128 sub-boxes.
Replicates 0 and 1 form a small `pilot` set (60 observations); replicates 2 to
21 form the `final` set (600 observations: 100 pairs of noise draws, each used
in all six conditions).

All arithmetic is float64. Endpoints are not outward rounded.

## Contents

| Path | What it holds |
|---|---|
| `config.json` | Settings: sub-box budgets, fixtures, noise levels, factors, replicates, error levels (0.025 for the source box and 0.025 for the calibration interval), tolerances, decision thresholds |
| `code/refinement.py` | The algorithm (`initialize`, `advance`, `snapshot`); also imported by `bounds/refinement_gpu/` and `bounds/benchmark/` |
| `code/prepare.py` | Selects the observations from the panel output |
| `code/run.py` | Runs the refinement and writes one record per observation and budget |
| `code/analyze.py` | Turns the records into the summary tables and the figure |
| `code/render_figure.py` | Redraws the figure from a summary table |
| `code/verify.py` | Deterministic checks on small hand-made observations |
| `inputs/observed.jsonl` | The 660 observations, one JSON object per line |
| `inputs/evaluation_only.json` | Per observation, the simulated true responses and the rectangle saved by the panel; read only by the analysis |
| `results/pilot/`, `results/final/` | Raw output of the `pilot` and `final` runs |
| `results/summary/` | Summary tables |

## Commands

Run from the repository root. Needs `numpy`, `scipy` and, for the analysis,
`matplotlib`.

```
python3 bounds/refinement/code/verify.py          # checks; writes results/verification.json
python3 bounds/refinement/code/prepare.py         # inputs/ from bounds/panel/results/A_full/
python3 bounds/refinement/code/run.py pilot       # 60 observations  -> results/pilot/
python3 bounds/refinement/code/run.py final       # 600 observations -> results/final/
python3 bounds/refinement/code/analyze.py         # results/final/records -> results/summary/, figures/
python3 bounds/refinement/code/render_figure.py   # results/summary/budget_matched.csv -> figures/
```

`prepare.py` leaves an existing `inputs/observed.jsonl` in place and checks
that it equals what it would write.

`run.py` skips records that exist and continues from the saved states, so a
run can be interrupted and resumed. `--cpu-seconds S` stops it once the process
has used `S` seconds of CPU time. The output of both runs is included, so
`run.py pilot` finds every record and computes nothing, and `run.py final`
resumes the saved run and computes only the records it lacks. In both cases
`completion.json` is rewritten with the counts and times of the new
invocation. Move the directory aside to compute everything again or to keep
the included files as they are.

`analyze.py` reads only saved files. Run on the included records it rewrites
the files in `results/summary/` with identical content.

The figure `figures/refinement.{pdf,svg,png}` is generated, not stored.

## Raw output: `results/pilot/` and `results/final/`

The `pilot` run is complete: 240 records for 60 observations, 721 s of CPU
time. The `final` run was stopped by a CPU-time limit after 6,412 s of CPU time
(`completion.json`). It holds 2,300 of the 2,400 planned records: all 600
observations at 1, 8 and 32 sub-boxes, and 500 of 600 at 128 sub-boxes (83 or
84 of 100 per condition; see `results/summary/planned_completed.csv`). The
summary tables use the `final` run only; the `pilot` records serve the
validation of the GPU kernels in `bounds/refinement_gpu/`.

Both directories have the same layout.

| File | What it holds |
|---|---|
| `records/<id>_b<budget>.json` | The report of one observation at one budget (240 and 2,300 files) |
| `states/<id>.json` | The state of each observation after its last completed budget: sub-boxes, witnesses, counters (60 and 600 files) |
| `manifest.json` | Start time and phase of the run |
| `completion.json` | Planned and completed record counts; CPU time, wall time and peak memory of the invocation |

Fields of a record:

- `id`, `fixture`, `replicate`, `sigma`, `factor`, `cal_target`, `targets`,
  `phase`, `budget`: the observation and the sub-box budget.
- `status`, `lower`, `upper`: the refined report, one endpoint per target.
  `status` is `interval`, `empty` (the source box is incompatible with the
  calibration interval) or `fallback` (a numerical failure; the report is the
  full range from 0 to 1).
- `baseline_status`, `baseline_lower`, `baseline_upper`: the calibrated
  rectangle.
- `witness_lower`, `witness_upper`: per target, the feasible point with the
  smallest and largest response found, with its source fractions `q`, scale
  `a`, calibration response, future responses and equation residuals.
- `inner_width`, `lower_endpoint_gap`, `upper_endpoint_gap`: width between the
  two witness responses, and distance from each outer endpoint to the nearest
  witness response. The gaps bound what further splitting could gain.
- `leaf_enclosures`: every sub-box with its source bounds `l`, `u`, compatible
  scale interval `a` and response bounds.
- `leaf_count`, `splits`, `node_calculations`, `discarded_children`,
  `blocked_leaves`, `unresolved_transactions`, `witnesses_attempted`,
  `witnesses_accepted`, `witness_failures`, `raw_nesting_discrepancy_max`:
  counters and diagnostics.
- `stop_reason`: `leaf_budget`, `endpoint_tolerance` (all gaps at most 1e-4),
  `no_resolved_splittable_leaf`, `all_children_incompatible`,
  `no_op_incompatible` or `baseline_<status>`.
- `no_op`, `no_op_contraction`: for factor 1 the calibration abundances equal
  the source abundances, the readout measures a source fraction directly, and
  that coordinate of the box is intersected with the calibration interval.
- `incremental_cpu_s`, `incremental_wall_s`, `cumulative_cpu_s`: cost of this
  budget, and of all budgets up to this one.
- `formal_outward_certificate`: always `false`.

## Summary tables: `results/summary/`

"baseline" is the calibrated rectangle, "refined" the refinement. Widths are
means over the three response targets. An empty report counts as width zero and
as not covering. Decisions use the thresholds 0.25, 0.5 and 0.75.

| File | What it holds |
|---|---|
| `per_observation.csv` | One row per observation and budget: status, widths, joint coverage of the true responses, threshold decisions, endpoint gaps, counters, CPU time |
| `per_target.csv` | One row per observation, budget and target: truth, rectangle and refined endpoints, endpoint gaps |
| `conditions.csv` | One row per noise level, factor and budget, over the records present: mean widths and their difference, endpoint gaps, coverage and decision counts, empty and fallback counts, CPU time, and the spread of the gain across the five fixtures |
| `fixtures.csv` | The same per fixture, with a Wilson interval for the coverage |
| `planned_completed.csv` | Records planned, present and absent per condition and budget |
| `budget_matched.csv` | As `conditions.csv`, restricted to the observations present at all four budgets, so that budgets are compared on the same observations |
| `checks.json` | Record counts; the largest difference between the recomputed rectangle and the one saved by the panel; violations of nesting across budgets (none) |

In `conditions.csv`, `exact_loss_lower` and `exact_loss_upper` bracket the
width lost by using the rectangle instead of the exact calibrated set: at least
the achieved tightening, at most the rectangle width minus the width between
witnesses.

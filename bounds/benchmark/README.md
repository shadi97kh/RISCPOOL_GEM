# Benchmark on identical feasible sets, and threshold decisions

Two analyses.

**Benchmark.** Three methods bound the future responses over the same
calibrated feasible set: a source box times a prior scale interval, restricted
to the points whose calibration response lies in the calibration interval.

| Method | What it is | Arithmetic |
|---|---|---|
| A | The calibrated rectangle (source box times compatible scale interval) | float64 |
| B | Refinement of the rectangle by sub-boxes (`bounds/refinement/code/refinement.py`), one split at a time, at most 128 sub-boxes | float64 |
| C | Natural interval branch-and-bound over source fractions and scale, using none of the closed-form extrema of the library, at most 256 boxes | exact rationals |

Each method gets 3 s of wall-clock time per case. Progress is measured by the
endpoint gap: the distance from an outer endpoint to the nearest feasible point
found. For A and B the gap is a float64 diagnostic; for C it is a rigorous
bound for the input read as exact binary rationals. There are sixteen cases:
twelve small synthetic systems (2, 3 and 5 targets; an informative and a weak,
noisy regime; two seeds each) and four ten-target observations from
`bounds/refinement/inputs/observed.jsonl`. Two further two-target systems, the
"pilot" cases, are used for checks only.

**Threshold decisions.** For every saved interval report of the simulation
studies, which of the thresholds 0.25, 0.5 and 0.75 it places a response above
or below, how that changes from one method to a tighter one, and whether the
decisions agree with the simulated truth. Nothing is recomputed; only saved
endpoints are read.

## Contents

| Path | What it holds |
|---|---|
| `experiments/benchmark_config.json` | Job order, time and box limits, tolerances, refinement settings, and the processor the saved run used |
| `experiments/cases.json` | The 18 cases: observation, source box `l`, `u`, calibration interval `ci`, scale bounds, targets |
| `experiments/prepare_cases.py` | Generates `cases.json` |
| `experiments/benchmark.py` | Runs the three methods |
| `experiments/generic_interval.py` | Method C |
| `experiments/bound.py` | Derivative bounds of the responses over a box (diagnostics) |
| `experiments/common.py` | Paths, imports of the library (`src/riscpool`) and of `refinement.py`, JSON helpers |
| `experiments/verify_math.py` | Deterministic checks of the formulas and of methods B and C |
| `experiments/analyze_benchmark.py` | Summarizes the benchmark records and draws the benchmark figure |
| `experiments/pilot.py` | Runs the three calculations on the two pilot cases |
| `experiments/decision_value.py` | The threshold-decision analysis |
| `experiments/redraw_results.py` | Draws the method-comparison figure and the refinement figure from `results_plot_data.json` |
| `experiments/redraw_benchmark.py` | Draws the benchmark figure from the saved records and `results/benchmark_summary.json` |
| `experiments/redraw_witnesses.py` | Draws the numerical-checks figure from `adversarial_verification.json` and `B_paired_by_fixture.csv` |
| `experiments/results_plot_data.json`, `adversarial_verification.json`, `B_paired_by_fixture.csv` | Data behind figures of the paper (see below) |
| `figures/` | Where the scripts write figures; nothing is stored there |
| `results/` | Saved outputs |

## Commands

Run from the repository root. Needs `numpy`, `scipy` and `matplotlib`.

```
python3 bounds/benchmark/experiments/verify_math.py        # checks; writes results/verification.json
python3 bounds/benchmark/experiments/analyze_benchmark.py  # results/benchmark/*.json -> summary files, figure
python3 bounds/benchmark/experiments/decision_value.py summarize
python3 bounds/benchmark/experiments/decision_value.py extract
python3 bounds/benchmark/experiments/benchmark.py
python3 bounds/benchmark/experiments/prepare_cases.py
python3 bounds/benchmark/experiments/pilot.py              # rewrites results/pilot.json
python3 bounds/benchmark/experiments/redraw_results.py     # figures/comparison.*, figures/dependence.*
python3 bounds/benchmark/experiments/redraw_benchmark.py   # figures/matched_benchmark.*
python3 bounds/benchmark/experiments/redraw_witnesses.py   # figures/numerical_checks_extended.*
```

- `analyze_benchmark.py` reads the 48 saved records and rewrites
  `results/benchmark_summary.json` and `results/benchmark_all_cases.csv` with
  identical content. It also writes `results/benchmark_summary.csv` and
  `figures/matched_benchmark.{pdf,svg,png}`, which are generated, not stored.
- `decision_value.py summarize` reads `results/decision_inputs.jsonl.gz` and
  rewrites the three `decision_value_*.csv` files and `decision_value.json`
  with identical content.
- `decision_value.py extract` rebuilds `results/decision_inputs.jsonl.gz` from
  the raw outputs of the other studies (`bounds/results/core/`,
  `bounds/panel/results/A_full/` and `B_full/`,
  `bounds/refinement/results/final/records/`,
  `bounds/refinement_gpu/results/final/records/`). It does nothing while the
  file exists.
- `benchmark.py` skips records that exist, so with the saved records in place
  it does nothing. To run the benchmark again, move `results/benchmark/` aside;
  the 48 jobs take up to 3 s each. Results of B and C depend on the speed of
  the machine through the time limit.
- `prepare_cases.py` refuses to run while `cases.json` exists. With the file
  removed it writes the same cases again (fixed seeds).
- `pilot.py` takes under a second and overwrites `results/pilot.json`. The
  values are reproduced exactly; the timing fields change, and
  `generic.trajectory` then lists every intermediate report, where the stored
  file lists two of them.
- The three `redraw_*.py` scripts only read saved data. Each figure is written
  as PDF, SVG and PNG to `figures/`. `redraw_benchmark.py` and
  `analyze_benchmark.py` both write `figures/matched_benchmark.*`; the two
  versions differ only in the placement of the legend.

## Results

| File | What it holds |
|---|---|
| `results/benchmark/<case>__<method>.json` | One record per case and method (48 files) |
| `results/benchmark_summary.json` | Per method: number of cases reaching an endpoint gap of 1e-3 (`primary_solved`) and 1e-4 (`strict_solved`), stops at the time limit and at the box limit, empty and refused cases, mean wall-clock and CPU time, median gap, mean width; and the two cross-method checks |
| `results/benchmark_all_cases.csv` | One row per case and method: status, stop reason, time, gap, number of boxes |
| `results/pilot.json` | Output of `pilot.py` for the two pilot cases: derivative bounds (`bound.py`), method C with at most 16 boxes and 0.5 s, and the calibrated rectangle |
| `results/decision_inputs.jsonl.gz` | Input of the decision analysis: per observation, identifiers, true responses, and the endpoints of each method |
| `results/decision_value_sharp.csv` | Conservative against sharp bounds in the 36-scenario study (`original36`) and the matched six-condition panel (`matched6`) |
| `results/decision_value_calibration_source.csv` | Calibration panel: source-only at error level 0.05 (`no_calibration`), source-only at 0.025 (`source_split_budget`) and the calibrated rectangle (`noisy_calibration`), pairwise |
| `results/decision_value_refinement.csv` | Rectangle and both source-only reports against the refined interval, for the CPU run (`calibration_CPU`) and the GPU run (`calibration_GPU`) at every sub-box budget |
| `results/decision_value.json` | Settings, record counts, and the rows not split by fixture or target group |

A benchmark record holds the final report (`status`, `lower`, `upper`,
endpoint gaps, `maximum_gap`, `leaf_count`, `stop_reason`, times), the
`trajectory` of intermediate reports with their elapsed times, `time_to_0.001`
and `time_to_0.0001` (when the largest gap first met the tolerance, if it did),
and `fixed_runtime` (the report available after 0.1, 0.5 and 2 s). Records of A
and B also list witnesses and sub-boxes in float64; records of C list its
feasible points as exact fractions.

The two cross-method checks in `benchmark_summary.json` are that the interval
of B lies inside that of A, and that no interval of A or B excludes the
response enclosure of a feasible point certified by C. Both lists of violations
are empty.

In the decision files a row compares a `before` and an `after` method on the
same observations. Every target and threshold is one decision opportunity. The
columns count the transitions between "below", "abstain" and "above", new
decisions that are correct or incorrect against the simulated truth, lost
decisions, opposite decisions, and give mean widths and coverage for both
methods. `scope` is `condition`, `fixture` (one fixture within a condition) or
`overall`; in the calibration files `target_group` is `all`, `measured` (the
calibration target) or `unmeasured`. Rows that reuse the same observations (CPU
and GPU runs, successive budgets, conditions that share noise draws) are
separate and are not meant to be added up.

## Figures and their data

| Figure | Script | Data |
|---|---|---|
| `comparison`: conservative, sharp and local-profile bounds on the matched six-condition panel, and the width reduction in each of the 36 scenarios | `redraw_results.py` | `results_plot_data.json` |
| `dependence`: width reduction against the number of sub-boxes, share of the gain on the measured target, remaining endpoint gaps | `redraw_results.py` | `results_plot_data.json` |
| `matched_benchmark`: endpoint gap after 2 s per case and method, and cases meeting each tolerance | `redraw_benchmark.py`, `analyze_benchmark.py` | `results/benchmark/*.json`, `results/benchmark_summary.json` |
| `numerical_checks_extended`: bound endpoints against directly solved witness responses, their errors, and the endpoint gaps of a generic optimizer on the same boxes | `redraw_witnesses.py` | `adversarial_verification.json`, `B_paired_by_fixture.csv` |

| File | What it holds |
|---|---|
| `experiments/results_plot_data.json` | The rows, as strings, of four summary tables, each with the path of the table: `bounds/panel/results/summary/B_by_cell.csv`, `B_paired_by_cell.csv` and `core_gains.csv`, and `bounds/refinement_gpu/results/summary/conditions.csv` |
| `experiments/adversarial_verification.json` | 60 bound endpoints (six scenarios, five targets, both sides), each with the response of the extremizing model solved directly from the equilibrium equation, and the difference |
| `experiments/B_paired_by_fixture.csv` | A copy of `bounds/panel/results/summary/B_paired_by_fixture.csv` |

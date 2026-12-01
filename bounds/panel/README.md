# Matched panel, calibration panel, sensitivity, failure cases, runtime

Synthetic studies of the rectangular bounds and of the reporting rule. All
systems come from one generator (`fixture` in `run.py`) and all settings from
`configs/panel.json`. Commands are run from the repository root.

| File | Content |
| --- | --- |
| `run.py` | the six studies (stages) below |
| `analyze.py` | summary tables from the saved records |
| `tables.py` | LaTeX tables and result sentences from the summary tables |
| `plot.py` | figures from the summary tables |
| `infer.py` | JSON interface to the reporting rule |
| `configs/panel.json` | seed, the six cells of the matched panel, replicate counts, thresholds |
| `configs/inference_example.json` | example input for `infer.py` |
| `tests/test_reporting.py` | unit tests of `riscpool.identification_reporting` |

## Stages

```
python3 bounds/panel/run.py {A,B,C,refusal,runtime,global} [--pilot]
```

| Stage | Study | Records |
| --- | --- | --- |
| `A` | noisy-source calibration panel: five systems with ten competitors, two noise SDs, broad or sparse additions at six abundance factors; no calibration, split source budget, noisy calibration and an exact-source oracle | 12,000 |
| `B` | matched panel: six cells, five systems each, 200 observations per system, two targets; conservative and sharp bounds, a local profile-likelihood projection, a generic same-box optimizer on the three-competitor cells, uncertainty budgets and point predictions at fixed scales | 6,000 |
| `C` | sensitivity: changed affinities, changed background, an omitted competitor and loading drift, on five systems with twelve competitors | 1,000 |
| `refusal` | failure cases of the reporting rule: six cases, 200 observations each | 1,200 |
| `runtime` | timing for 10, 100 and 1,000 competitors and 0 (shift only), 1, 5 or all targets | 120 |
| `global` | differential-evolution reference for the profile endpoints of the three-competitor cells | 12 |

A stage writes `results/<stage>_full/` and skips the records that are already
in its `replicates.jsonl`; the saved stages are complete, so remove a folder
to recompute it. On one core stage `B` takes about eleven minutes, `A` about
five, `runtime` one, the others seconds. `--pilot` runs a reduced version of a
stage (for `A`, `B` and `C`: one system, two replicates) into
`results/<stage>_pilot/` in seconds.

The profile and generic arms of stage `B` use SciPy's SLSQP. To reproduce
their saved records exactly, limit the numerical libraries to one thread:

```
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 bounds/panel/run.py B
```

With threaded linear algebra their endpoints can differ around 1e-12. The
other arms and stages do not depend on this setting.

## Summaries, tables, figures

```
python3 bounds/panel/analyze.py
python3 bounds/panel/tables.py
python3 bounds/panel/plot.py
python3 bounds/panel/infer.py response bounds/panel/configs/inference_example.json
```

`analyze.py` turns `results/<stage>_full/replicates.jsonl` into the tables of
`results/summary/` and overwrites them. It also reads
`bounds/results/summary/core.csv`. `tables.py` writes `.tex` files into
`results/summary/` and `main_findings.json` into this folder. `plot.py` writes
PDF, SVG and PNG files into `bounds/panel/figures/`: `workflow`, `geometry`,
`comparison`, `calibration`, `sensitivity`, `drift`, `runtime`, `refusals`
(the failure cases), `calibration_details`, `uncertainty_budget` and
`numerical_checks`. `geometry` also needs `bounds/figures/figure1_data.csv`,
which `python3 bounds/run.py figures --results bounds/results` writes, and
`bounds/benchmark/experiments/adversarial_verification.json`; it and
`numerical_checks` are skipped when these are absent.

## Results

The raw records of all six stages are included.

`results/<stage>_full/`:

- `manifest.json`: the stage and the configuration it was run with.
- `replicates.jsonl`: one JSON record per observation (stage `runtime`: per
  timed call; stage `global`: per endpoint), with the observation, the true
  response, and each method's interval, coverage, decisions and time. Stage
  `B` also stores every optimizer start.
- `completion.json`: record counts and total time and memory.
- `fixture_*.json` (stages `A`, `B`, `C`): the physical systems.

`results/summary/`, written by `analyze.py`:

- `B_by_fixture.csv`, `B_by_cell.csv`: coverage, width, abstention, false
  decisions and time per system and per cell, for each method of stage `B`.
- `B_paired_by_fixture.csv`, `B_paired_by_cell.csv`: paired width gains over
  the conservative bounds.
- `B_budget_by_fixture.csv`: the uncertainty budgets (exact or noisy source,
  known or bounded scale).
- `B_point_diagnostics.csv`: mean squared error of the fixed-scale point
  predictions.
- `optimizer_attempts.csv`: every optimizer start of stage `B`.
- `A_by_fixture.csv`, `A_by_condition.csv`: the calibration panel per system
  and per condition; `A_scale.csv`: the compatible scale intervals.
- `C_by_fixture.csv`, `C_sensitivity.csv`: the sensitivity study.
- `refusal.csv`, `runtime.csv`, `global_reference.csv`: the three small stages.
- `core_gains.csv`: conservative and sharp widths of the 36-scenario study,
  from `bounds/results/summary/core.csv`.
- `resources.csv`, `overview.json`: the `completion.json` of every results
  folder present when `analyze.py` ran, and their totals. The saved copies
  also list six pilot folders that are not included, so a new run of
  `analyze.py` changes these two files and no other.

`success_only_diagnostic.json` is not written by a script in this folder: of
the 1,200 failure-case observations, it counts those that received an interval
instead of the full range, and how many of these intervals cover the truth.

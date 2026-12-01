# Experiments

The files directly in this folder are the 36-scenario simulation study and a
script that draws the figures of the panel studies. The subfolders (`panel/`,
`region/`, `region_analysis/`, `refinement/`, `refinement_gpu/`, `benchmark/`,
`additional/`) hold the other groups of experiments and are documented in
their own README files. All commands are run from the repository root.

## The 36-scenario study

The study crosses the number of competitors (10, 100), the logit noise SD
(0.05, 0.2), the true scale ratio a/S (0.01, 0.1, 1) and the intervention
(increase, decrease, mixed): 36 scenarios, 200 noisy observations each, five
targets. For every observation it computes the conservative and the sharp
rectangular bounds and compares them with the true response, which is solved
from the original mass-conservation equation. Four smaller runs accompany it:
exact-source calibration, two optimizer baselines, sensitivity to loading
drift and to violations of the model, and timing.

| File | Content |
| --- | --- |
| `experiments.py` | the five runs; also `physical`, `fixture`, `constrained_extrema` and `wilson`, which other folders import |
| `run.py` | command-line entry |
| `reporting.py` | summary tables and three figures from the saved records |
| `make_paper_tables.py` | LaTeX macros and tables from the summary tables |
| `plot_current_figures.py` | figures of the panel studies (last section) |
| `configs/` | one configuration per run; `smoke.json` is a one-scenario, ten-replicate version of `core.json` |
| `tests/test_identification.py` | unit tests of `riscpool.identification` (needs `mpmath`) |
| `results/` | saved records and summaries |

### Commands

```
python3 bounds/run.py check --config bounds/configs/smoke.json
python3 bounds/run.py simulate    --config bounds/configs/core.json
python3 bounds/run.py calibration --config bounds/configs/calibration.json
python3 bounds/run.py baselines   --config bounds/configs/baselines.json
python3 bounds/run.py sensitivity --config bounds/configs/sensitivity.json
python3 bounds/run.py runtime     --config bounds/configs/runtime.json
python3 bounds/run.py summarize
python3 bounds/run.py figures --results bounds/results
python3 bounds/make_paper_tables.py
```

`check` runs the unit tests, writes `bounds/verification_report.json` and
`bounds/counterexamples.json`, and with `--config` also runs that
configuration. The five run commands write `results/<run_id>/`; the core run
takes about two minutes on one core, the others under a minute each. A run
skips the records that are already in its `replicates.jsonl`, so the saved
runs are complete as shipped: to recompute one, remove its folder or give the
configuration another `run_id`.

`summarize` turns the records of the five runs into the tables of
`results/summary/` and overwrites them. `figures` draws `figure1`-`figure3`
(PDF, SVG, PNG) with `figure1_data.csv` and `captions.md` into
`bounds/figures/`. `make_paper_tables.py` writes `results_macros.tex`,
`results_macros.json` and `table_*.tex` into `results/summary/`.

`python3 bounds/run.py infer --input <file.json>` applies the bounds to one
problem given as JSON. The file needs the fields `identity`, `target_ids`,
`observation_type`, `units`, `x`, `xp`, `background_assumptions` and
`provenance`, and the fields of its observation type
(`exact_calibrated_fraction`, `simultaneous_calibrated_fraction_box` or
`exact_source_interval_calibration`), as read in `run.py`.

### Results

The raw records of all five runs are included.

`results/<run_id>/` (`core`, `calibration`, `baselines`, `sensitivity`, `runtime`):

- `manifest.json`: the configuration the folder was written with.
- `replicates.jsonl`: one JSON record per replicate, with its seed, the
  observation, the true response, the intervals of each method and the time
  taken.
- `completion.json`: record counts and total time and memory.
- `core/fixture_<s>.json`: the physical system of scenario `s`.

`results/summary/`, written by `summarize`:

- `core.csv`: per scenario and method, joint coverage of the five targets with
  its Wilson interval, marginal coverage, mean width and time.
- `main_comparison.csv`: the same pooled over the 36 scenarios.
- `decisions.csv`: per scenario, method and threshold, the fractions of
  correct, false and undetermined decisions.
- `plugins.csv`: mean squared error of point predictions at three assumed scales.
- `calibration.csv`: coverage, width, empty and unbounded sets of the
  exact-source calibration.
- `baselines.csv`, `all_optimizer_attempts.csv`: the optimizer baselines and
  every optimizer start.
- `sensitivity.csv`: coverage and width under declared drift and under each
  violation of the model.
- `runtime.csv`: median times by number of competitors.
- `summary.json`: the pooled tables, the `completion.json` of every run that
  is present, and optimizer counts.

Two tables in `results/summary/` are not written by a script in this folder.
`calibration_scale_summary.csv` gives, per calibration design and noise SD,
the numbers of empty and unbounded scale sets and the mean and median width of
the finite ones (`calibration_set` in the calibration records).
`matched_baseline_comparison.csv` gives, per baseline, coverage and mean width
of the sharp bounds (`sharp_bonferroni` in the baseline records) next to those
of the optimizer.

`run.py` limits the numerical libraries to one thread. Regenerated records
equal the saved ones except for their time and memory fields.

## Figures of the panel studies

```
python3 bounds/plot_current_figures.py [--check] [--output DIR]
```

draws `geometry`, `comparison`, `sensitivity`, `drift`, `runtime`, `refusals`,
`calibration_details`, `uncertainty_budget` and `numerical_checks` with the
functions of `panel/plot.py`, and `calibration` and `dependence` itself, as
PDF, SVG and PNG in `bounds/figures/` (or `DIR`). It reads
`panel/results/summary/`, `refinement_gpu/results/summary/conditions.csv`,
`benchmark/experiments/adversarial_verification.json` and
`bounds/figures/figure1_data.csv`; the last one is written by
`python3 bounds/run.py figures --results bounds/results`, so run that first.
Without these two files the `geometry` and `numerical_checks` figures are
skipped. `--check` only tests that the summary tables exist.

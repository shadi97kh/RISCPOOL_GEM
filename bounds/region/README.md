# The jointly calibrated region on the matched panel

Bounds over the jointly calibrated region (`riscpool.region`), on the systems
and noise draws of the matched panel (`bounds/panel`, stage `B`), so that all
methods are paired. The region has the fixed shape tau = 0.6, rho = 0.7 and is
calibrated by Monte Carlo with `riscpool.region.calibrate`; the conservative
calibration is in `bounds/additional`. Commands are run from the repository
root.

| Script | Content | Output in `results/` |
| --- | --- | --- |
| `run_region.py` | conservative, sharp, region and profile arms on the 6,000 panel observations | `region_full/`, `summary/by_cell.csv`, `summary/comparison.json` |
| `run_scale.py` | cell 4 with only the external scale interval varied (four intervals, 1,000 observations each); sharp, region and profile | `scale_full/`, `summary/scale_by_range.csv`, `summary/scale_comparison.json` |
| `run_generic_tau.py` | the generic same-box optimizer on the three-competitor cells, with the log-shift bounded by [-40, 40] and by the conservation law | `generic_tau_full/`, `summary/generic_tau.json` |
| `concavity.py` | how often the inner problem is concave at the reported roots, and the two largest coordinate nonconcavities | `summary/concavity.json` |
| `gap_width.py` | interval width with a local-search reference in place of the dual envelope | `summary/gap_width/cell<c>.json` |
| `gap_bound.py` | numerical check of a conjectured bound on the duality gap, which the paper does not claim | `summary/gap_bound.json` |
| `shape_sweep.py` | width reduction for 30 region shapes | `summary/shape_sweep.json` |

`run_region.py` also defines `fixture`, `C`, `rng`, `metric` and
`region_report`, which other folders import. `configs/panel.json` has the
same content as `bounds/panel/configs/panel.json`.

## Commands

```
python3 bounds/region/run_region.py      {run,summarize} [--pilot]
python3 bounds/region/run_scale.py       {run,summarize} [--pilot]
python3 bounds/region/run_generic_tau.py {run,summarize} [--pilot]
python3 bounds/region/concavity.py   [cell ...]
python3 bounds/region/gap_bound.py   [cell ...]
python3 bounds/region/gap_width.py   [cell ...]
python3 bounds/region/shape_sweep.py [cell ...]
RISCPOOL_SLOW=1 python3 -m pytest tests/test_region_validity.py -q
```

`run` appends to `results/<name>_full/replicates.jsonl`, skipping the records
already there, and then summarizes; the saved runs are complete, so remove a
folder to recompute it. On one core the saved runs took about 17 minutes
(`run_region.py`), 10 minutes (`run_scale.py`) and 6 minutes
(`run_generic_tau.py`). `--pilot` runs one system and two replicates per cell
into `results/<name>_pilot/` and summarizes into `results/summary/pilot/`, in
seconds.

`summarize` turns the saved records into the summary files named in the table
and overwrites them. `run_generic_tau.py summarize` also compares its
[-40, 40] control with the generic optimizer starts saved in
`bounds/panel/results/B_full/replicates.jsonl`.

The profile arm and the generic optimizer use SciPy's SLSQP. To reproduce
their saved records exactly, limit the numerical libraries to one thread
(`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`); with threaded
linear algebra their endpoints can differ around 1e-12. The conservative,
sharp and region arms do not depend on this setting.

The four analysis scripts take cell numbers (0-5). `concavity.py`,
`gap_bound.py` and `shape_sweep.py` write each cell under its own key and keep
the other cells of the file; `gap_width.py` writes one file per cell.
`concavity.py` and `gap_bound.py` take seconds for all cells. At three and
twelve competitors `shape_sweep.py` takes one to two minutes per cell and
`gap_width.py` under a minute; both are slowest at thirty.

The slow test searches the region for a model whose exact response lies
outside the reported interval (about a minute) and rewrites
`results/summary/region_validity.csv`.

## Results

The raw records of the three runs are included.

`results/region_full/`, `scale_full/`, `generic_tau_full/`:

- `manifest.json`: the configuration of the run.
- `replicates.jsonl`: one JSON record per observation with the observation,
  the true response and each arm's interval, coverage, decisions and time
  (`generic_tau_full`: every optimizer start under both bounds on the
  log-shift).
- `completion.json`: record counts and time.
- `region_full/fixture_<cell>_<system>.json`: the physical systems.

`results/summary/`:

- `by_cell.csv`: per cell and pooled, for each arm: mean width, joint and
  marginal coverage, abstention, false decisions and mean time.
- `comparison.json`: width gains of the region over the sharp and conservative
  bounds and the profile, gains in determinate decisions, and a comparison
  with reference values.
- `scale_by_range.csv`, `scale_comparison.json`: coverage with its Wilson
  interval, width and false decisions for each scale interval, and the source
  coverage of the profile ball.
- `generic_tau.json`: failed starts, largest endpoint error against the sharp
  bounds and the range of the log-shift bound, for both bounds, and the
  comparison with the panel's saved starts.
- `concavity.json`: share of concave coordinates and of fully concave cases,
  and the mean and maximum of the two largest nonconcavities (keys `sf_mean`,
  `sf_max`), per cell.
- `gap_bound.json`: per case, the measured duality gap and the conjectured bound.
- `shape_sweep.json`: per cell, the width reduction against the sharp
  rectangle and the joint coverage for every shape, the best shape and the
  default.
- `region_validity.csv`: per target, the reported interval, the extreme
  responses found by the search, and the slack between them.

The per-cell files of `gap_width.py` are included; `python3
bounds/region/gap_width.py 0 1 2 3 4 5` regenerates them.

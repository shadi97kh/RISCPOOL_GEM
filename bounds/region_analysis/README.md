# Further analyses of the jointly calibrated region

Six scripts that examine the region of `riscpool.region` beyond the matched
panel: its realized coverage, where its narrowing comes from, larger systems,
the price of the unknown scale, and non-Gaussian errors. They use the panel's
system generator and seeding (`bounds/region/run_region.py`), the region shape
tau = 0.6, rho = 0.7 and the Monte Carlo calibration
`riscpool.region.calibrate`. Each script takes no arguments, prints a table
and writes one JSON file next to itself, overwriting the saved one. Commands
are run from the repository root.

| Command | Question | Output |
| --- | --- | --- |
| `python3 bounds/region_analysis/exp_calib.py` | realized coverage of the calibrated region and of the Bonferroni rectangle on 1.2e7 fresh draws, for 3 to 60 competitors | `exp_calib.json` |
| `python3 bounds/region_analysis/exp_shape.py` | geometry of the narrowing on the six panel cells: participation ratio of the pooled term's gradient, support of the region relative to the Bonferroni rectangle, how often the ball binds | `exp_shape.json` |
| `python3 bounds/region_analysis/exp_nscale.py` | width gain over the sharp rectangle for 3 to 96 competitors, two noise SDs, with and without a dominant abundance | `exp_nscale.json` |
| `python3 bounds/region_analysis/exp_kn.py` | the same gain when the number of requested targets k varies at 48 competitors, and at fixed k/n = 1/6 | `exp_kn.json` |
| `python3 bounds/region_analysis/exp_scaleprice.py` | widths when the scale interval is [0.1/f, 0.1 f] around the true a/S = 0.1, relative to a known scale | `exp_scaleprice.json` |
| `python3 bounds/region_analysis/exp_robust.py` | level of the region and coverage of the intervals when the errors are t, contaminated normal, Laplace or skewed lognormal | `exp_robust.json` |

`exp_calib.py`, `exp_nscale.py`, `exp_kn.py` and `exp_scaleprice.py` take
about a minute each and `exp_robust.py` about seven minutes. `exp_shape.py`
takes half a minute; it first refits the calibration constant at up to 8e6
draws of 60 coordinates, which needs about 8 GB of memory, and only prints
that part. `exp_shape.py` and `exp_nscale.py` import `h_grid` from
`bounds/region/gap_bound.py`.

## Result files

All six JSON files are included; every script regenerates its file from fixed
seeds.

- `exp_calib.json`: per number of competitors and shape (the default, and the
  jointly calibrated rectangle with tau = 1 and no ball): the calibrated
  constants `zT`, `zO`, `R`, the Bonferroni constant `zB`, realized coverage
  of the region and of the Bonferroni rectangle, the number of draws, the
  Monte Carlo standard error and the deviation from 0.95 in standard errors.
- `exp_shape.json`: per cell: participation ratio `PR`, the ratio of the l1 to
  the l2 norm of the gradient, support of the calibrated box and of the region
  relative to the Bonferroni rectangle, the share of roots at which the ball
  binds, and the constants.
- `exp_nscale.json`: per number of competitors, noise SD and dominance factor
  `dom`: `PR`, `n_eff` = n x PR, support ratio, mean widths of the sharp
  rectangle and of the region, the gain in percent, joint coverage of both and
  the number of observations.
- `exp_kn.json`: per (n, k): the requested targets, the constants, mean
  widths, gain and joint coverage.
- `exp_scaleprice.json`: per cell and factor f = 10^w: mean widths of the
  sharp rectangle and of the region, each relative to w = 0, the gain, and
  joint coverage.
- `exp_robust.json`: `geometric` holds P(e in Q) per number of competitors and
  error law (2e6 draws); `intervals` holds, per cell and law, the joint
  coverage of the sharp rectangle and of the region over 100 observations.

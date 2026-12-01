# Intervention bounds from one binding profile

Code and saved results for the paper *What One Binding Profile Can and Cannot
Tell Us*.

Several targets compete to bind one limiting resource. A binding profile gives,
for each target, the fraction of its copies that are bound. The paper shows that
one profile fixes the relative affinities but leaves the resource scale free, so
the response to a change in target abundances is an interval, not a point. This
repository computes those intervals and reproduces the paper's simulations.

## Contents

| Path | What it holds |
|---|---|
| `src/riscpool/identification.py` | Conservation model, transport map, sharp bounds over a rectangle of source fractions, scale and loading change |
| `src/riscpool/identification_reporting.py` | Confidence rectangles from noisy logit observations, the reporting rule, bounds with a second (anchor) measurement |
| `src/riscpool/region.py` | The jointly calibrated region and its response bounds |
| `tests/`, `bounds/tests/`, `bounds/panel/tests/` | Unit tests |
| `bounds/` | The 36-scenario study |
| `bounds/panel/` | The matched six-condition panel, the noisy-source calibration panel, sensitivity and failure cases, runtime |
| `bounds/region/` | The jointly calibrated region on the matched panel |
| `bounds/region_analysis/` | Shape, size, scale and misspecified-error analyses of the region |
| `bounds/refinement/`, `bounds/refinement_gpu/` | Refinement of the anchored rectangle by sub-boxes |
| `bounds/benchmark/` | Comparison of three methods on identical feasible sets, threshold decisions, figure scripts |
| `bounds/additional/` | Conservative calibration, the Gaussian ball at matched level, and the width added by each relaxation of the region |

Each experiment folder has its own `README.md` with the commands that run its
scripts and a description of its result files. The saved records and summaries
of every experiment are included, so the tables and figures can be rebuilt
without repeating the simulations, and each summary can be regenerated from
its records.

## Setup

Python 3.10 or later with `numpy` and `scipy`. The experiments also use
`matplotlib` and `mpmath`; the GPU refinement uses `torch`.

```
pip install -e .            # installs the riscpool package from src/
pip install matplotlib mpmath pytest
```

The scripts add `src/` to the import path themselves, so they also run from a
plain checkout without installation.

## Quick example

```python
import numpy as np
from riscpool import identification as I

x = np.array([2.0, 3.0])        # source abundances
x_new = np.array([5.0, 1.0])    # abundances after the intervention
q = np.array([0.25, 0.7])       # observed bound fractions

# One model per resource scale a reproduces q exactly; the responses differ.
for a in (0.01, 1.0, 100.0):
    print(a, I.solve_shift(q, x, x_new, a)["response"])

# Sharp bounds when q is known to within 0.02 and the scale to within [0.01, 100].
bounds = I.response_bounds_box(q - 0.02, q + 0.02, x, x_new, a_bounds=(0.01, 100.0))
for t in bounds["targets"]:
    print(t["target_index"], t["lower"], t["upper"])
```

## Tests

```
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest
```

The saved records were computed with single-threaded linear algebra. With
several threads the local-optimizer methods (profile likelihood, the generic
optimizer) can differ from the saved values in the last digits, so the same
three variables should be set when reproducing a run.

## Numerical guarantees

The theorems in the paper hold in real arithmetic. The implementation uses
float64 with checked root brackets and an outward guard of 1e-10 on reported
endpoints; it does not use outward-rounded interval arithmetic. The exact
rational method in `bounds/benchmark/` is the only computation here that is free
of rounding error.

"""
Sweep of the region shape across the panel.

    python3 bounds/region/shape_sweep.py [cell ...]      (default cells: 0 3 5)

For every shape (tau = zT/zO, rho = R/sqrt(chi2_n(.95))) on a 6 x 5 grid, each
recalibrated to the joint level, this measures the width reduction against the
sharp Bonferroni rectangle on the same draws (five systems, six observations
per cell), and joint coverage. It answers three questions:

  1. How flat is the width surface near the default (0.6, 0.7)?
  2. Which shape is best in each cell?
  3. What does the fixed default cost against the best shape of each cell?

Each cell's result is written under its key in results/summary/shape_sweep.json.
"""
import json, sys, time
from pathlib import Path
import numpy as np

# Repository layout: src/ for riscpool, bounds/ for experiments, this folder for run_region.
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "src"), str(HERE.parent), str(HERE)]

from riscpool import identification_reporting as R
from riscpool import region as RS
from run_region import fixture, C, rng     # panel fixtures and seeding
from scipy.special import logit


def cell_widths(cell, shapes, n_fix=5, n_rep=8, alpha=0.05):
    """Mean width for the box and for each shape, on identical draws."""
    d = C["cells"][cell]; n = d["n"]; ids = [0, n - 1]
    cal = {s: RS.calibrate(n, len(ids), alpha, tau=s[0], rho=s[1]) for s in shapes}
    wb, wr = [], {s: [] for s in shapes}
    cov = {s: [] for s in shapes}

    for fi in range(n_fix):
        f = fixture(n, d["family"], fi, d["dominant"], d["center"], d["perturb"])
        x, xp = f["x"], f["xp"]
        ab = np.array(d["ab"]) * x.sum()
        sig = np.full(n, d["sigma"])
        truth = f["truth"][ids]
        for rep in range(n_rep):
            z = logit(f["q"]) + rng(30, d["family"], fi, rep).normal(size=n) * d["sigma"]
            rb = R.report_response(z, d["sigma"], x, xp, ab, targets=ids, method="sharp")
            wb.append(float(np.mean([t["upper"] - t["lower"] for t in rb["targets"]])))
            for s in shapes:
                zT, zO, Rr = cal[s]
                rr = RS.response_bounds_region(z, sig, x, xp, ab, zT, zO, Rr, ids)
                lo = np.array([t["lower"] for t in rr["targets"]])
                hi = np.array([t["upper"] for t in rr["targets"]])
                wr[s].append(float(np.mean(hi - lo)))
                cov[s].append(bool(np.all((lo - 1e-8 <= truth) & (truth <= hi + 1e-8))))
    return (float(np.mean(wb)),
            {s: float(np.mean(v)) for s, v in wr.items()},
            {s: float(np.mean(v)) for s, v in cov.items()})


def main(cells, taus, rhos, n_fix=5, n_rep=6):
    shapes = [(t, r) for t in taus for r in rhos]
    out = {}
    for cell in cells:
        t0 = time.time()
        wb, wr, cov = cell_widths(cell, shapes, n_fix, n_rep)
        d = C["cells"][cell]
        gains = {s: 100 * (wb - wr[s]) / wb for s in shapes}
        best = max(gains, key=gains.get)
        out[cell] = dict(n=d["n"], sigma=d["sigma"], box=wb,
                         gains={f"{s[0]}_{s[1]}": gains[s] for s in shapes},
                         cov={f"{s[0]}_{s[1]}": cov[s] for s in shapes},
                         best=list(best), best_gain=gains[best],
                         default_gain=gains[(0.6, 0.7)])
        print(f"\n=== cell {cell}  n={d['n']} sigma={d['sigma']} "
              f"({time.time()-t0:.0f}s) ===")
        hdr = "  tau\\rho " + "".join(f"{r:>8.2f}" for r in rhos)
        print(hdr)
        for t in taus:
            row = f"  {t:7.2f} " + "".join(f"{gains[(t, r)]:8.2f}" for r in rhos)
            print(row)
        print(f"  oracle {best} -> {gains[best]:.2f}%   "
              f"default (0.6,0.7) -> {gains[(0.6,0.7)]:.2f}%   "
              f"cost {gains[best]-gains[(0.6,0.7)]:.2f} pts")
        mincov = min(cov.values())
        print(f"  min joint coverage over all shapes: {mincov:.4f}")
    f = HERE / "results" / "summary" / "shape_sweep.json"
    prev = json.load(open(f)) if f.exists() else {}
    prev.update({str(k): v for k, v in out.items()})
    json.dump(prev, open(f, "w"), indent=1)
    return out


if __name__ == "__main__":
    taus = [0.45, 0.55, 0.6, 0.7, 0.85, 1.0]
    rhos = [0.6, 0.7, 0.85, 1.0, 1e9]
    cells = [int(a) for a in sys.argv[1:]] or [0, 3, 5]
    main(cells, taus, rhos)

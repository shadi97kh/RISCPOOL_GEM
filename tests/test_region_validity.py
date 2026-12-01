"""Search the calibrated region for a model whose exact response escapes the report.

Slow; run with RISCPOOL_SLOW=1. For each panel cell, fixture, replicate and
target i, the search set is

    {|e_i| <= zT} cap {|e_j| <= min(zO, R), j != i} cap {||e||_2 <= R},

a subset of the product region the validity argument optimises over, at scale
a in [ab0, ab1]. Every candidate is evaluated by identification.solve_shift,
independently of riscpool.region. Any response more than 1e-9 outside the
reported interval fails. Per-target worst violation and slack to the best model
found are written to bounds/region/results/summary/region_validity.csv.
"""

import csv
import math
import os
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(Path(__file__).resolve().parent)]
from test_region_box import C, fixture, rng  # noqa: E402

from riscpool import identification as I  # noqa: E402
from riscpool import region  # noqa: E402

OUT = REPO / "bounds/region/results/summary/region_validity.csv"
TAU, RHO = 0.6, 0.7
FIXTURES = 2
REPLICATES = 2
PROBES = 400
SWEEPS = 3
VALUES = 7
TOL = 1e-9


def project(e, cap, R):
    """Clip to the coordinate caps, rescale into the ball, then reclip."""
    e = np.clip(e, -cap, cap)
    norm = np.linalg.norm(e)
    if norm > R:
        e = e * (R / norm)
    return np.clip(e, -cap, cap)


def response(z, sig, x, xp, a, e, i):
    return I.solve_shift(expit(z + sig * e), x, xp, a)["response"][i]


def search_target(z, sig, x, xp, ab, i, zT, zO, R, seed):
    """Return (lowest, highest) exact response found for target i."""
    n = len(z)
    cap = np.full(n, min(zO, R))
    cap[i] = zT
    g = np.random.default_rng(seed)
    lo, hi = math.inf, -math.inf

    # Boundary-biased probes: uniform direction, radius R * U^(1/2n).
    probes = []
    for _ in range(PROBES):
        d = g.standard_normal(n)
        e = project(d / np.linalg.norm(d) * R * g.uniform() ** (1 / (2 * n)), cap, R)
        for a in ab:
            v = response(z, sig, x, xp, a, e, i)
            lo, hi = min(lo, v), max(hi, v)
            probes.append((v, e))

    # Greedy coordinate ascent and descent from three starts at three scales.
    for sign in (1, -1):
        pin = np.zeros(n)
        pin[i] = sign * zT
        best_probe = max(probes, key=lambda p: sign * p[0])[1]
        random_probe = probes[g.integers(len(probes))][1]
        for a in (ab[0], math.sqrt(ab[0] * ab[1]), ab[1]):
            for start in (pin, best_probe, random_probe):
                e = project(start.copy(), cap, R)
                best = response(z, sig, x, xp, a, e, i)
                for _ in range(SWEEPS):
                    for j in range(n):
                        for val in np.linspace(-cap[j], cap[j], VALUES):
                            cand = e.copy()
                            cand[j] = val
                            cand = project(cand, cap, R)
                            v = response(z, sig, x, xp, a, cand, i)
                            lo, hi = min(lo, v), max(hi, v)
                            if sign * v > sign * best:
                                best, e = v, cand
    return lo, hi


def validity_rows():
    rows = []
    for c, d in enumerate(C["cells"]):
        n, sig = d["n"], d["sigma"]
        zT, zO, R = region.calibrate(n, 2, 0.05, tau=TAU, rho=RHO)
        for fi in range(FIXTURES):
            f = fixture(n, d["family"], fi, d["dominant"], d["center"], d["perturb"])
            q, x, xp = f["q"], f["x"], f["xp"]
            ids = [0, n - 1]
            ab = np.array(d["ab"]) * x.sum()
            for rep in range(REPLICATES):
                z = logit(q) + rng(30, d["family"], fi, rep).normal(size=n) * sig
                report = region.response_bounds_region(z, sig, x, xp, ab, zT, zO, R, ids)
                for t in report["targets"]:
                    i = t["target_index"]
                    lo, hi = search_target(z, sig, x, xp, ab, i, zT, zO, R, [c, fi, rep, i])
                    rows.append(dict(
                        cell=c, n=n, sigma=sig, fixture=fi, replicate=rep, target=i,
                        reported_lower=t["lower"], reported_upper=t["upper"],
                        found_min=lo, found_max=hi,
                        lower_slack=lo - t["lower"], upper_slack=t["upper"] - hi,
                        worst_violation=max(t["lower"] - lo, hi - t["upper"]),
                    ))
    return rows


@unittest.skipUnless(os.environ.get("RISCPOOL_SLOW") == "1", "slow; set RISCPOOL_SLOW=1")
class RegionValidityTests(unittest.TestCase):
    def test_no_exact_response_escapes_reported_interval(self):
        rows = validity_rows()
        OUT.parent.mkdir(parents=True, exist_ok=True)
        with OUT.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\n{'cell':>4} {'n':>3} {'sigma':>5} {'worst violation':>16} {'max lower slack':>16} {'max upper slack':>16}")
        for c in range(len(C["cells"])):
            rr = [r for r in rows if r["cell"] == c]
            print(f"{c:>4} {rr[0]['n']:>3} {rr[0]['sigma']:>5} {max(r['worst_violation'] for r in rr):16.3e}"
                  f" {max(r['lower_slack'] for r in rr):16.3e} {max(r['upper_slack'] for r in rr):16.3e}")
        for c in range(len(C["cells"])):
            with self.subTest(cell=c):
                worst = max(r["worst_violation"] for r in rows if r["cell"] == c)
                self.assertLessEqual(worst, TOL)


if __name__ == "__main__":
    unittest.main()

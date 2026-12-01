"""
Realized coverage of the calibrated region on fresh draws.

    python3 bounds/region_analysis/exp_calib.py

riscpool.region.calibrate fits kappa so that P(e in Q) = 1-alpha on m = 200,000
draws at seed 7, an in-sample fit. This script measures the realized coverage
on 1.2e7 fresh draws from other seeds (n = 3, 6, 12, 30, 60; the default shape
and the jointly calibrated rectangle), which shows the Monte Carlo calibration
error.

It also measures the Bonferroni rectangle's realized coverage on the same
draws: if both are near 0.95, the rectangle is not wasting coverage and the
region's advantage is its shape. Writes exp_calib.json next to this script.
"""
import sys, math, json
from pathlib import Path as _P
_R = _P(__file__).resolve().parents[2]
sys.path[:0] = [str(_R / 'src'), str(_R / 'bounds'), str(_R / 'bounds' / 'region')]
import numpy as np
from scipy.stats import norm
from riscpool import region as RS

ALPHA = 0.05
M = 4_000_000          # fresh, 20x the calibration sample
CHUNK = 500_000

def realized(n, k, zT, zO, R, zB, seeds=(101, 202, 303)):
    """Fraction of fresh draws inside Q, and inside the Bonferroni box."""
    cq = cb = tot = 0
    for s in seeds:
        rg = np.random.default_rng(s + 7919 * n + 104729 * k)
        left = M
        while left > 0:
            b = min(CHUNK, left); left -= b
            e = np.abs(rg.standard_normal((b, n)))
            mT = e[:, :k].max(1)
            mO = e[:, k:].max(1) if n > k else np.zeros(b)
            nr = np.sqrt((e * e).sum(1))
            cq += int(((mT <= zT) & (mO <= zO) & (nr <= R)).sum())
            cb += int((e.max(1) <= zB).sum())
            tot += b
    return cq / tot, cb / tot, tot

rows = []
for n in (3, 6, 12, 30, 60):
    k = 2 if n > 2 else 1
    zB = RS.bonferroni_z(n, ALPHA)
    for tau, rho in ((0.6, 0.7), (1.0, float('inf'))):
        zT, zO, R = RS.calibrate(n, k, ALPHA, tau=tau, rho=rho)
        q, b, tot = realized(n, k, zT, zO, R, zB)
        se = math.sqrt(0.95 * 0.05 / tot)
        rows.append(dict(n=n, k=k, tau=tau, rho=rho, zT=zT, zO=zO, R=R, zB=zB,
                         cov_region=q, cov_bonf=b, draws=tot, mc_se=se,
                         dev_sigmas=(q - (1 - ALPHA)) / se))
        print(f"n={n:3d} shape=({tau},{rho})  zT={zT:5.3f} zO={zO:5.3f} "
              f"R={R:7.3f} | region {q:.5f}  bonf {b:.5f}  "
              f"(nominal .95000, MC SE {se:.5f}, dev {rows[-1]['dev_sigmas']:+.1f} sd)")

# analytic Bonferroni coverage for independent coords, as a cross-check
print("\nanalytic Bonferroni coverage (1-alpha/n)^n:")
for n in (3, 6, 12, 30, 60):
    print(f"  n={n:3d}  {(1 - ALPHA / n) ** n:.5f}")
json.dump(rows, open(str(_P(__file__).resolve().parent / 'exp_calib.json'), 'w'), indent=1)

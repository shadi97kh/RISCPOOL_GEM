"""
Coverage when the measurement errors are not Gaussian.

    python3 bounds/region_analysis/exp_robust.py

riscpool.region.calibrate sets the region so that P(e in Q) = 1-alpha under
e ~ N(0, I). This script keeps the Gaussian calibration and draws the true
errors from heavier-tailed, contaminated and skewed laws, each standardized to
unit variance so that the nominal sigma stays correct. Two levels are reported:

A. the geometric level P(e in Q) under each law (2e6 draws; n = 3, 12, 30),
   where misspecification acts directly;
B. the realized joint coverage of the reported intervals on the six panel
   cells (four systems, 25 observations each, per law), for the sharp
   rectangle and the region. It can hold up because the bounds are not tight.

Writes exp_robust.json next to this script.
"""
import sys, json, math, time
from pathlib import Path as _P
_R = _P(__file__).resolve().parents[2]
sys.path[:0] = [str(_R / 'src'), str(_R / 'bounds'), str(_R / 'bounds' / 'region')]
import numpy as np
from scipy.special import logit
from riscpool import region as RS
from riscpool import identification_reporting as RP
from run_region import fixture, C, rng

ALPHA, TAU, RHO = 0.05, 0.6, 0.7


def draw(kind, rg, shape):
    """Unit-variance errors."""
    if kind == "normal":
        return rg.standard_normal(shape)
    if kind.startswith("t"):
        df = int(kind[1:])
        return rg.standard_t(df, shape) / math.sqrt(df / (df - 2.0))
    if kind == "contam":                       # 10% at 3x the sd
        z = rg.standard_normal(shape)
        big = rg.random(shape) < 0.10
        z = np.where(big, 3.0 * z, z)
        return z / math.sqrt(0.9 + 0.1 * 9.0)
    if kind == "laplace":
        return rg.laplace(0, 1 / math.sqrt(2.0), shape)
    if kind == "skewlognorm":
        s = 0.75
        y = rg.lognormal(0.0, s, shape)
        m = math.exp(s * s / 2); v = (math.exp(s * s) - 1) * math.exp(s * s)
        return (y - m) / math.sqrt(v)
    raise ValueError(kind)


KINDS = ("normal", "t5", "t3", "contam", "laplace", "skewlognorm")

print("A. geometric level: P(e in Q) under the Gaussian-calibrated region "
      "(2e6 draws)")
print(f"{'n':>4} " + " ".join(f"{k:>12}" for k in KINDS))
geo = {}
for n in (3, 12, 30):
    zT, zO, R = RS.calibrate(n, 2, ALPHA, tau=TAU, rho=RHO)
    line = []
    for k in KINDS:
        rg = np.random.default_rng(991 + n)
        c = t = 0
        for _ in range(4):
            e = np.abs(draw(k, rg, (500_000, n)))
            ok = ((e[:, :2].max(1) <= zT) & (e[:, 2:].max(1) <= zO
                  if n > 2 else True) & (np.sqrt((e * e).sum(1)) <= R))
            c += int(ok.sum()); t += 500_000
        geo[(n, k)] = c / t
        line.append(f"{c/t:12.5f}")
    print(f"{n:>4} " + " ".join(line))

print("\nB. what matters: realized coverage of the reported intervals")
print(f"{'cell':>4} {'n':>3} {'sig':>5} " + " ".join(f"{k:>10}" for k in KINDS))
rows = []
t0 = time.time()
for cell in range(6):
    d = C["cells"][cell]
    n, sg = d["n"], d["sigma"]
    ids = [0, n - 1]
    zT, zO, R = RS.calibrate(n, 2, ALPHA, tau=TAU, rho=RHO)
    line, rec = [], {}
    for k in KINDS:
        cs, cr = [], []
        for fi in range(4):
            f = fixture(n, d["family"], fi, d["dominant"], d["center"],
                        d["perturb"])
            x, xp = f["x"], f["xp"]
            ab = np.array(d["ab"]) * x.sum()
            sig = np.full(n, sg)
            truth = f["truth"][ids]
            rg = np.random.default_rng(4242 + 31 * fi + 7 * cell)
            for rep in range(25):
                z = logit(f["q"]) + draw(k, rg, n) * sg
                try:
                    sh = RP.report_response(z, sg, x, xp, ab, targets=ids,
                                            method="sharp")
                    rr = RS.response_bounds_region(z, sig, x, xp, ab, zT, zO,
                                                   R, ids)
                except Exception:
                    continue
                a = [np.array([t_[c_] for t_ in sh["targets"]])
                     for c_ in ("lower", "upper")]
                b = [np.array([t_[c_] for t_ in rr["targets"]])
                     for c_ in ("lower", "upper")]
                if not (np.all(np.isfinite(a[1])) and np.all(np.isfinite(b[1]))):
                    continue
                cs.append(bool(np.all((a[0] - 1e-8 <= truth) & (truth <= a[1] + 1e-8))))
                cr.append(bool(np.all((b[0] - 1e-8 <= truth) & (truth <= b[1] + 1e-8))))
        rec[k] = dict(cov_sharp=float(np.mean(cs)), cov_region=float(np.mean(cr)),
                      draws=len(cr))
        line.append(f"{np.mean(cr):10.4f}")
    print(f"{cell:>4} {n:>3} {sg:>5} " + " ".join(line))
    rows.append(dict(cell=cell, n=n, sigma=sg, by_kind=rec))
print(f"\n({time.time()-t0:.0f}s)   draws per entry: {rows[0]['by_kind']['normal']['draws']}")
json.dump(dict(geometric={f"{n}|{k}": v for (n, k), v in geo.items()},
               intervals=rows),
          open(str(_P(__file__).resolve().parent / 'exp_robust.json'), 'w'), indent=1)

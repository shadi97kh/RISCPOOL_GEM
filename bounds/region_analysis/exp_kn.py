"""
Is the growing gain of the n sweep an effect of n, or of the requested-target
fraction k/n?

    python3 bounds/region_analysis/exp_kn.py

The n sweep (exp_nscale.py) requests k = 2 targets at every n, so k/n falls
from 2/3 to 2/96. This sweep varies k at fixed n = 48, and holds k/n = 1/6
fixed while n grows (n = 24, 48, 96 with k = 4, 8, 16).

Design and measurement are those of exp_nscale.py: the same broad-increase
fixtures (fixture_dom, dom = 1, center = -2), a/S in [1e-4, 100], sigma = 0.2,
three fixtures by three observations, the region shape (0.6, 0.7) recalibrated
by riscpool.region.calibrate for each (n, k).

The k requested targets are the evenly spaced indices
round(linspace(0, n-1, k)). At k = 2 this is [0, n-1], the targets of
exp_nscale.py, so the k = 2 rows repeat that sweep. Writes exp_kn.json next to
this script.
"""
import sys, json, time
from pathlib import Path as _P
_R = _P(__file__).resolve().parents[2]
sys.path[:0] = [str(_R / 'src'), str(_R / 'bounds'), str(_R / 'bounds' / 'region')]
import numpy as np
from scipy.special import expit, logit
from riscpool import region as RS
from riscpool import identification_reporting as RP
from run_region import rng
from experiments import physical

ALPHA, TAU, RHO = 0.05, 0.6, 0.7
AB = [1e-4, 100.0]


def fixture_dom(n, family, fi, dom, center, perturb):
    """The fixture generator of exp_nscale.py."""
    rg = rng(10, family, fi)
    x = np.exp(rg.normal(0, .5, n))
    x[0] *= dom
    x *= 12 / x.sum()
    q = expit(center + rg.uniform(-.7, .7, n))
    a, beta = 1.2, .2
    K = (1 - q) / q
    M = a + x @ q
    fac = np.ones(n)
    if perturb == "increase":
        fac[:] = 2
    elif perturb == "sparse_increase":
        fac[[0, n - 1]] = 2
    else:
        fac = np.where(np.arange(n) % 2 == 0, 2., .5)
    xp = x * fac
    fp, truth = physical(K, xp, M, beta)
    return dict(n=n, x=x, xp=xp, q=q, truth=truth)


def targets(n, k):
    return sorted({int(round(v)) for v in np.linspace(0, n - 1, k)})


def run(n, k, sigma=0.2, dom=1, perturb="increase", center=-2, n_fix=3, n_rep=3):
    ids = targets(n, k)
    assert len(ids) == k, (n, k, ids)
    zT, zO, R = RS.calibrate(n, k, ALPHA, tau=TAU, rho=RHO)
    ws, wr, cov_s, cov_r = [], [], [], []
    for fi in range(n_fix):
        f = fixture_dom(n, 0, fi, dom, center, perturb)
        x, xp = f["x"], f["xp"]
        ab = np.array(AB) * x.sum()
        sig = np.full(n, sigma)
        truth = f["truth"][ids]
        for rep in range(n_rep):
            z = logit(f["q"]) + rng(30, 0, fi, rep).normal(size=n) * sigma
            sh = RP.report_response(z, sigma, x, xp, ab, targets=ids, method="sharp")
            rr = RS.response_bounds_region(z, sig, x, xp, ab, zT, zO, R, ids)
            lo_s = np.array([t["lower"] for t in sh["targets"]]); hi_s = np.array([t["upper"] for t in sh["targets"]])
            lo_r = np.array([t["lower"] for t in rr["targets"]]); hi_r = np.array([t["upper"] for t in rr["targets"]])
            ws.append(np.mean(hi_s - lo_s)); wr.append(np.mean(hi_r - lo_r))
            cov_s.append(bool(np.all((lo_s - 1e-8 <= truth) & (truth <= hi_s + 1e-8))))
            cov_r.append(bool(np.all((lo_r - 1e-8 <= truth) & (truth <= hi_r + 1e-8))))
    return dict(n=n, k=k, sigma=sigma, targets=ids, zT=zT, zO=zO, R=R,
                w_sharp=float(np.mean(ws)), w_region=float(np.mean(wr)),
                gain=100 * (1 - np.mean(wr) / np.mean(ws)),
                cov_sharp=float(np.mean(cov_s)), cov_region=float(np.mean(cov_r)), draws=len(ws))


if __name__ == "__main__":
    t0 = time.time()
    rows = []
    for k in (2, 3, 4, 6, 8, 12, 16, 24):
        rows.append(run(48, k))
    for n, k in ((24, 4), (96, 16), (24, 2), (96, 2)):
        rows.append(run(n, k))
    for r in rows:
        print(f"n={r['n']:3d} k={r['k']:2d} k/n={r['k']/r['n']:.3f} zT={r['zT']:.3f} gain={r['gain']:6.2f}% "
              f"cov_s={r['cov_sharp']:.3f} cov_r={r['cov_region']:.3f} draws={r['draws']}")
    print(f"({time.time()-t0:.0f}s)")
    json.dump(rows, open(str(_P(__file__).resolve().parent / 'exp_kn.json'), 'w'), indent=1)

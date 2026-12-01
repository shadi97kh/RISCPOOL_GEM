"""
The gain of the region in larger systems.

    python3 bounds/region_analysis/exp_nscale.py

exp_shape.py finds two regimes on the panel. At n = 3 the ball never binds and
the narrowing comes from the tighter target slab (zT < zB). From n = 12 the
ball binds and the narrowing comes from the competitor block. Cell 5 (n = 30)
and cell 4 (n = 12) give nearly the same gain, because cell 5's gradient is
concentrated: n x PR is 7.1 against 8.3.

This script sweeps n from 3 to 96 in a broad-increase design, at two noise
levels and two abundance concentrations, and records the width gain over the
sharp rectangle together with the participation ratio PR, n_eff = n x PR and
the support ratio at the reported roots. Two targets (0 and n-1), three systems
and three observations per point.

`dom` is the one extension to the panel's fixture generator: it multiplies
x[0], as the `dominant` flag does, but by a tunable factor (dominant=True is
dom=20). Writes exp_nscale.json next to this script.
"""
import sys, json, time
from pathlib import Path as _P
_R = _P(__file__).resolve().parents[2]
sys.path[:0] = [str(_R / 'src'), str(_R / 'bounds'), str(_R / 'bounds' / 'region')]
import numpy as np
from scipy.special import expit, logit
from riscpool import region as RS
from riscpool import identification_reporting as RP
from gap_bound import h_grid
from run_region import rng, C
from experiments import physical

ALPHA, TAU, RHO = 0.05, 0.6, 0.7
AB = [1e-4, 100.0]


def fixture_dom(n, family, fi, dom, center, perturb):
    """run_region.fixture with a tunable dominance factor on x[0]."""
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


def run(n, sigma, dom, perturb="increase", center=-2, n_fix=3, n_rep=3):
    ids = [0, n - 1]
    zT, zO, R = RS.calibrate(n, 2, ALPHA, tau=TAU, rho=RHO)
    zB = RS.bonferroni_z(n, ALPHA)
    ws, wr, prs, srs, cov_s, cov_r = [], [], [], [], [], []
    for fi in range(n_fix):
        f = fixture_dom(n, 0, fi, dom, center, perturb)
        x, xp = f["x"], f["xp"]
        ab = np.array(AB) * x.sum()
        sig = np.full(n, sigma)
        truth = f["truth"][ids]
        for rep in range(n_rep):
            z = logit(f["q"]) + rng(30, 0, fi, rep).normal(size=n) * sigma
            try:
                sh = RP.report_response(z, sigma, x, xp, ab, targets=ids,
                                        method="sharp")
                rr = RS.response_bounds_region(z, sig, x, xp, ab, zT, zO, R, ids)
            except Exception:
                continue
            lo_s = np.array([t["lower"] for t in sh["targets"]])
            hi_s = np.array([t["upper"] for t in sh["targets"]])
            lo_r = np.array([t["lower"] for t in rr["targets"]])
            hi_r = np.array([t["upper"] for t in rr["targets"]])
            if not (np.all(np.isfinite(hi_s)) and np.all(np.isfinite(hi_r))):
                continue
            ws.append(np.mean(hi_s - lo_s)); wr.append(np.mean(hi_r - lo_r))
            cov_s.append(bool(np.all((lo_s - 1e-8 <= truth) & (truth <= hi_s + 1e-8))))
            cov_r.append(bool(np.all((lo_r - 1e-8 <= truth) & (truth <= hi_r + 1e-8))))
            for row in rr["targets"]:                      # gradient geometry
                i = row["target_index"]
                keep = np.ones(n, bool); keep[i] = False
                for r in (row["r_lower"], row["r_upper"]):
                    if not np.isfinite(r) or r <= 0:
                        continue
                    e, H = h_grid(z[keep], sig[keep], x[keep], xp[keep], r,
                                  min(zO, R), 1201)
                    mid = H.shape[1] // 2
                    g = (H[:, mid + 1] - H[:, mid - 1]) / (e[mid + 1] - e[mid - 1])
                    if np.abs(g).sum() <= 0:
                        continue
                    prs.append((np.abs(g).sum() ** 2) / (len(g) * (g @ g)))
                    a_ = np.abs(g)
                    ee = np.minimum(np.full_like(a_, zO), zO)
                    if np.linalg.norm(ee) > R:
                        lo_, hi_ = 0.0, R / max(np.linalg.norm(a_), 1e-300) + 1
                        for _ in range(120):
                            lam = .5 * (lo_ + hi_)
                            if np.linalg.norm(np.minimum(lam * a_, zO)) > R:
                                hi_ = lam
                            else:
                                lo_ = lam
                        ee = np.minimum(.5 * (lo_ + hi_) * a_, zO)
                    srs.append(float(a_ @ ee) / float(zB * a_.sum()))
    if not ws:
        return None
    pr = float(np.mean(prs))
    return dict(n=n, sigma=sigma, dom=dom, PR=pr, n_eff=n * pr,
                support_ratio=float(np.mean(srs)),
                w_sharp=float(np.mean(ws)), w_region=float(np.mean(wr)),
                gain=100 * (1 - np.mean(wr) / np.mean(ws)),
                cov_sharp=float(np.mean(cov_s)), cov_region=float(np.mean(cov_r)),
                draws=len(ws))

rows = []
print("n sweep at the panel's two dominance settings")
print(f"{'n':>4} {'sig':>5} {'dom':>5} {'PR':>7} {'n_eff':>7} {'sup':>6} "
      f"{'w_sharp':>8} {'w_reg':>8} {'gain%':>7} {'cov_s':>6} {'cov_r':>6}")
t0 = time.time()
for sigma in (0.05, 0.2):
    for dom in (1, 20):
        for n in (3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96):
            o = run(n, sigma, dom)
            if o is None:
                continue
            rows.append(o)
            print(f"{n:>4} {sigma:>5} {dom:>5} {o['PR']:7.4f} {o['n_eff']:7.2f} "
                  f"{o['support_ratio']:6.3f} {o['w_sharp']:8.4f} "
                  f"{o['w_region']:8.4f} {o['gain']:7.2f} "
                  f"{o['cov_sharp']:6.3f} {o['cov_region']:6.3f}")
print(f"({time.time()-t0:.0f}s)")
json.dump(rows, open(str(_P(__file__).resolve().parent / 'exp_nscale.json'), 'w'), indent=1)

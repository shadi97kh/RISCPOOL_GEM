"""
Where the narrowing of the region comes from.

    python3 bounds/region_analysis/exp_shape.py

exp_calib.py shows that the Bonferroni rectangle's realized coverage is about
0.951, only 0.1 points above nominal, so the region does not recover wasted
coverage. At equal coverage the two sets differ in shape, and to first order
the bound depends on the set only through its support function in the
direction of the pooled term's gradient.

Per panel cell this measures, at the roots the method reports:
  g        the gradient of sum_j h_j at e = 0
  PR       participation ratio ||g||_1^2 / (m ||g||_2^2) over the m competitors:
           1 = fully spread, 1/m = concentrated on one coordinate
  support  max_{e in S} g . e for S = Bonferroni box, calibrated box, region
and writes the per-cell means to exp_shape.json next to this script.

Before that, it refits the calibration constant of the jointly calibrated box
at larger Monte Carlo sizes m and prints the realized coverage on 4e6 fresh
draws (printed only; the largest fit holds 8e6 x 60 draws in memory).
"""
import sys, json, math
from pathlib import Path as _P
_R = _P(__file__).resolve().parents[2]
sys.path[:0] = [str(_R / 'src'), str(_R / 'bounds'), str(_R / 'bounds' / 'region')]
import numpy as np
from scipy.special import logit
from riscpool import region as RS
from gap_bound import h_grid
from run_region import fixture, C, rng

ALPHA, TAU, RHO = 0.05, 0.6, 0.7


def support_box(g, z):
    return float(z * np.abs(g).sum())


def support_region(g, zO, R):
    """max g.e over {|e_j|<=zO, ||e||_2<=R}, exactly."""
    a = np.abs(g)
    e = np.full_like(a, zO)
    if np.linalg.norm(e) <= R:
        return float(a @ e)
    lo, hi = 0.0, R / max(np.linalg.norm(a), 1e-300) + 1.0
    for _ in range(200):                      # bisect the multiplier
        lam = 0.5 * (lo + hi)
        e = np.minimum(lam * a, zO)
        if np.linalg.norm(e) > R:
            hi = lam
        else:
            lo = lam
    e = np.minimum(0.5 * (lo + hi) * a, zO)
    return float(a @ e)


print("Calibration constant vs Monte Carlo size (realized coverage on "
      "4e6 fresh draws)")
print(f"{'n':>4} {'m':>9} {'zO':>7} {'R':>8} {'realized':>9}")
for n in (12, 60):
    k = 2
    for m in (200_000, 2_000_000, 8_000_000):
        zT, zO, R = RS.calibrate(n, k, ALPHA, tau=1.0, rho=float('inf'), m=m,
                                 seed=7)
        rg = np.random.default_rng(555 + n)
        c = t = 0
        for _ in range(8):
            e = np.abs(rg.standard_normal((500_000, n)))
            c += int((e.max(1) <= zO).sum()); t += 500_000
        print(f"{n:>4} {m:>9} {zO:7.4f} {'inf':>8} {c/t:9.5f}")

print("\nGeometry of the narrowing, per panel condition")
print(f"{'cell':>4} {'n':>3} {'sig':>5} {'PR':>7} {'|g|1/|g|2':>10} "
      f"{'bonf':>9} {'calbox':>9} {'region':>9} {'reg/bonf':>9} {'ballbinds':>9}")
out = []
for cell in range(6):
    d = C["cells"][cell]
    n, sg = d["n"], d["sigma"]
    ids = [0, n - 1]
    zT, zO, R = RS.calibrate(n, len(ids), ALPHA, tau=TAU, rho=RHO)
    zTb, zOb, Rb = RS.calibrate(n, len(ids), ALPHA, tau=1.0, rho=float('inf'))
    zB = RS.bonferroni_z(n, ALPHA)
    prs, ratios, l1l2 = [], [], []
    for fi in range(4):
        f = fixture(n, d["family"], fi, d["dominant"], d["center"], d["perturb"])
        x, xp = f["x"], f["xp"]
        ab = np.array(d["ab"]) * x.sum()
        sig = np.full(n, sg)
        for rep in range(3):
            z = logit(f["q"]) + rng(30, d["family"], fi, rep).normal(size=n) * sg
            rr = RS.response_bounds_region(z, sig, x, xp, ab, zT, zO, R, ids)
            for row in rr["targets"]:
                i = row["target_index"]
                keep = np.ones(n, bool); keep[i] = False
                Zk, sk, xk, xpk = z[keep], sig[keep], x[keep], xp[keep]
                for r in (row["r_lower"], row["r_upper"]):
                    if not np.isfinite(r) or r <= 0:
                        continue
                    e, H = h_grid(Zk, sk, xk, xpk, r, min(zO, R), 2001)
                    mid = H.shape[1] // 2
                    g = (H[:, mid + 1] - H[:, mid - 1]) / (e[mid + 1] - e[mid - 1])
                    nz = np.abs(g).sum()
                    if nz <= 0:
                        continue
                    m_ = len(g)
                    pr = (np.abs(g).sum() ** 2) / (m_ * (g @ g))
                    sb = support_box(g, zB)
                    sc = support_box(g, zOb)
                    sr = support_region(g, zO, R)
                    prs.append(pr); ratios.append(sr / sb)
                    l1l2.append(np.abs(g).sum() / np.linalg.norm(g))
    pr = float(np.mean(prs)); rt = float(np.mean(ratios))
    binds = float(np.mean([r < 0.999 for r in ratios]))
    print(f"{cell:>4} {n:>3} {sg:>5} {pr:7.4f} {np.mean(l1l2):10.3f} "
          f"{1.0:9.3f} {zOb/zB:9.3f} {rt:9.3f} {rt:9.3f} {binds:9.2f}")
    out.append(dict(cell=cell, n=n, sigma=sg, PR=pr,
                    l1_over_l2=float(np.mean(l1l2)),
                    support_calbox_over_bonf=zOb / zB,
                    support_region_over_bonf=rt, ball_binds_frac=binds,
                    zT=zT, zO=zO, R=R, zB=zB))
json.dump(out, open(str(_P(__file__).resolve().parent / 'exp_shape.json'), 'w'), indent=1)

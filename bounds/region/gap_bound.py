"""
A conjectured bound on the duality gap, and a numerical check of it.

    python3 bounds/region/gap_bound.py [cell ...]      (default cells: 0 2 3 4 5)

The paper does not claim this bound. It reports rho_(1)+rho_(2) only as a
descriptive measure of departure from concavity; the summaries it uses come
from concavity.py and gap_width.py, not from this script. Each cell's rows are
written under its key in results/summary/gap_bound.json; other cells' keys are
kept.

The inner problem at fixed r is separable with ONE coupling constraint:

    V = max { sum_{j != i} h_j(e_j) : ||e||_2 <= R,  |e_j| <= zO }.

Its Lagrangian dual D = min_{mu>=0} [ mu R^2 + sum_j max_{|e|<=zO}(h_j(e)-mu e^2) ]
satisfies V <= D. Results of Shapley-Folkman / Aubin-Ekeland type for
separable problems with m coupling constraints suggest

    0 <= D - V <= sum of the (m+1) largest coordinate nonconcavities,

so here, with m = 1, the gap would be bounded by the TWO largest rho_j, where

    rho_j = max_{|e|<=zO} [ conc(h_j)(e) - h_j(e) ]

is the pointwise gap between h_j and its concave envelope on the slab. A
smooth h_j on an interval of length 2*zO with h_j'' <= C_j^+ has

    rho_j <= C_j^+ (2 zO)^2 / 8 = C_j^+ zO^2 / 2.

If C_j^+ scaled with x_j ~ S/n, that would decay like 1/n. The measured
departure does not: it tracks the noise level, changing by a factor of
1.3-1.4 while n grows tenfold (concavity.py).

This script computes, per cell:
  rho_(1)+rho_(2)         the conjectured bound
  curvature bound         sum of the two largest C_j^+ zO^2 / 2
  measured gap            D_true - V_exact, both computed on a fine grid
and checks whether the measured gap stays below it.
"""
import sys, math, time
from pathlib import Path
import numpy as np
from scipy.special import expit, logit

# Repository layout: src/ for riscpool, bounds/ for experiments, this folder for run_region.
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "src"), str(HERE.parent), str(HERE)]
from riscpool import identification as I
from riscpool import region as RS
from run_region import fixture, C, rng     # panel fixtures and seeding

TAU, RHO = 0.6, 0.7
NG = 1201          # grid over [-zO, zO] per coordinate
NB = 1400          # budget bins for the exact DP


def h_grid(Zk, sk, xk, xpk, r, zO, ng=NG):
    """h_j on a common grid. Returns (e grid, H of shape (n, ng))."""
    e = np.linspace(-zO, zO, ng)
    t = expit(Zk[:, None] + sk[:, None] * e[None, :])
    H = xpk[:, None] * (r * t / (1 - t + r * t)) - xk[:, None] * t
    th = expit(Zk)
    H -= (xpk * (r * th / (1 - th + r * th)) - xk * th)[:, None]
    return e, H


def concave_gap(e, h):
    """rho = max over the grid of (upper concave hull of h) - h. Exact on the grid."""
    pts = sorted(zip(e, h))
    hull = []                                   # upper hull by monotone chain
    for p in pts:
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = hull[-2], hull[-1]
            x3, y3 = p
            cross = (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1)
            if cross >= 0:        # left turn: the middle point is below the
                hull.pop()        # chord, so it is not on the upper hull
            else:
                break
        hull.append(p)
    hx = np.array([p[0] for p in hull]); hy = np.array([p[1] for p in hull])
    return float(np.max(np.interp(e, hx, hy) - h))


def dual_true(H, esq, R, iters=90):
    """min over mu>=0 of mu R^2 + sum_j max_g (H[j,g] - mu esq[g]). Exact in mu."""
    def phi(mu):
        v = H - mu * esq[None, :]
        k = v.argmax(axis=1)
        return float(v[np.arange(H.shape[0]), k].sum()), float(esq[k].sum())
    v0, s0 = phi(0.0)
    if s0 <= R * R:
        return v0
    lo, hi = 0.0, 1.0
    for _ in range(300):
        if phi(hi)[1] <= R * R:
            break
        hi *= 2.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if phi(mid)[1] > R * R else (lo, mid)
    return hi * R * R + phi(hi)[0]


def exact_dp(H, esq, R, nb=NB):
    """
    Exact V by DP over a discretized squared-norm budget.
    Budget bins are rounded UP for consumption, so the DP value is a valid
    lower bound on the true V (it can only under-spend).
    """
    B = R * R
    step = B / nb
    bins = np.ceil(esq / step).astype(np.int64)      # cost in bins, rounded up
    ok = bins <= nb
    NEG = -1e18
    best = np.full(nb + 1, NEG)
    best[0] = 0.0
    for j in range(H.shape[0]):
        cur = np.full(nb + 1, NEG)
        hj = H[j]
        for g in np.flatnonzero(ok):
            c = bins[g]
            cand = best[: nb + 1 - c] + hj[g]
            np.maximum(cur[c:], cand, out=cur[c:])
        best = cur
    return float(best.max())


def run(cell, n_fix=2, n_rep=1, alpha=0.05):
    d = C["cells"][cell]; n = d["n"]; ids = [0, n - 1]
    zT, zO, R = RS.calibrate(n, len(ids), alpha, tau=TAU, rho=RHO)
    rows = []
    for fi in range(n_fix):
        f = fixture(n, d["family"], fi, d["dominant"], d["center"], d["perturb"])
        x, xp = f["x"], f["xp"]
        ab = np.array(d["ab"]) * x.sum()
        sig = np.full(n, d["sigma"])
        S = float(x.sum())
        for rep in range(n_rep):
            z = logit(f["q"]) + rng(30, d["family"], fi, rep).normal(size=n) * d["sigma"]
            rr = RS.response_bounds_region(z, sig, x, xp, ab, zT, zO, R, ids)
            for row in rr["targets"]:
                i = row["target_index"]
                keep = np.ones(n, bool); keep[i] = False
                Zk, sk, xk, xpk = z[keep], sig[keep], x[keep], xp[keep]
                for side, r, want_max in (("lower", row["r_lower"], True),
                                          ("upper", row["r_upper"], False)):
                    e, H = h_grid(Zk, sk, xk, xpk, r, min(zO, R))
                    Hs = H if want_max else -H
                    esq = e * e
                    D = dual_true(Hs, esq, R)
                    V = exact_dp(Hs, esq, R)
                    rho = np.array([concave_gap(e, Hs[j]) for j in range(Hs.shape[0])])
                    rho.sort()
                    sf = float(rho[-1] + rho[-2]) if len(rho) >= 2 else float(rho[-1])
                    rows.append(dict(cell=cell, n=n, side=side, S=S,
                                     gap=D - V, sf=sf, rho_max=float(rho[-1])))
    return rows


if __name__ == "__main__":
    cells = [int(a) for a in sys.argv[1:]] or [0, 2, 3, 4, 5]
    print(f"{'cell':>4} {'n':>3} {'cases':>6} {'gap/S':>10} {'rho12/S':>11} "
          f"{'bound holds':>12} {'slack factor':>13} {'n*gap/S':>9}")
    import json
    out = HERE / "results" / "summary" / "gap_bound.json"
    saved = json.loads(out.read_text()) if out.exists() else {}
    for c in cells:
        t0 = time.time()
        rows = run(c)
        saved[str(c)] = rows
        out.write_text(json.dumps(saved, indent=1) + "\n")
        S = rows[0]["S"]
        g = np.array([r["gap"] for r in rows]) / S
        sf = np.array([r["sf"] for r in rows]) / S
        holds = bool(np.all(g <= sf + 1e-9))
        print(f"{c:>4} {rows[0]['n']:>3} {len(rows):>6} {g.max():10.3e} "
              f"{sf.max():11.3e} {str(holds):>12} {np.median(sf/np.maximum(g,1e-15)):13.1f} "
              f"{rows[0]['n']*g.mean():9.3e}   ({time.time()-t0:.0f}s)")
        if not holds:
            print("   *** measured gap exceeds rho_(1)+rho_(2) ***",
                  [(float(a), float(b)) for a, b in zip(g, sf) if a > b + 1e-9])

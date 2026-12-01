"""
The cost of the dual envelope in interval width.

    python3 bounds/region/gap_width.py [cell ...]      (default cells: 0 3 5)

Recomputes the region bounds with a reference inner solve in place of the dual
(the oracle_* functions: Powell local search from eight starts, every candidate
projected into the competitor block of the region) and compares the resulting
intervals with the reported ones and with the sharp rectangle. The difference
is the price of the dual and of its padding in interval width. The reference
evaluates feasible points only, so its inner maximum does not exceed the exact
one on the same product superset.

Slow: the reference inner solve sits inside every root bisection, so each cell
uses two systems and one observation (four intervals). One file per cell is
written to results/summary/gap_width/cell<c>.json.
"""
import sys, math, time
from pathlib import Path
import numpy as np
from scipy.special import expit, logit
from scipy.optimize import minimize

# Repository layout: src/ for riscpool, bounds/ for experiments, this folder for run_region.
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "src"), str(HERE.parent), str(HERE)]
from riscpool import identification as I
from riscpool import region as RS
from run_region import fixture, C, rng     # panel fixtures and seeding

TAU, RHO = 0.6, 0.7


def _oracle_inner(Zk, sk, xk, xpk, r, zO, R, want_max, tries, rg):
    n = len(Zk)
    base = float(I._g(expit(Zk), r, xk, xpk).sum())

    def val(e):
        return float(I._g(expit(Zk + sk * e), r, xk, xpk).sum())

    def proj(e):
        e = np.clip(e, -zO, zO)
        nr = np.linalg.norm(e)
        return np.clip(e * (R / nr), -zO, zO) if nr > R else e

    sgn = -1.0 if want_max else 1.0
    best = -np.inf if want_max else np.inf
    for t in range(tries):
        e0 = np.zeros(n) if t == 0 else proj(rg.standard_normal(n) * (R / math.sqrt(n)))
        res = minimize(lambda e: sgn * val(proj(e)), e0, method="Powell",
                       options={"maxiter": 2500, "xtol": 1e-6, "ftol": 1e-10})
        v = val(proj(res.x))
        best = max(best, v) if want_max else min(best, v)
    return best


def oracle_envelope(r, Z, sig, x, xp, ab, pin, e_pin, zO, R, want_max, tries, rg):
    n = len(Z)
    qp = float(expit(Z[pin] + sig[pin] * e_pin))
    gp = float(I._g(np.array([qp]), r, x[pin:pin + 1], xp[pin:pin + 1])[0])
    keep = np.ones(n, bool); keep[pin] = False
    rest = _oracle_inner(Z[keep], sig[keep], x[keep], xp[keep], r, zO, R,
                         want_max, tries, rg)
    a = (ab[1] if r >= 1 else ab[0]) if want_max else (ab[0] if r >= 1 else ab[1])
    return a * (r - 1.0) + gp + rest


def oracle_bounds(Z, sig, x, xp, ab, zT, zO, R, targets, tries=8, seed=0):
    rg = np.random.default_rng(seed)
    out = []
    for i in targets:
        rL = RS._root_increasing(lambda r: oracle_envelope(
            r, Z, sig, x, xp, ab, i, -zT, zO, R, True, tries, rg), iters=40)
        rU = RS._root_increasing(lambda r: oracle_envelope(
            r, Z, sig, x, xp, ab, i, +zT, zO, R, False, tries, rg), iters=40)
        out.append((float(I.transport(expit(Z[i] - zT * sig[i]), rL)),
                    float(I.transport(expit(Z[i] + zT * sig[i]), rU))))
    return out


def run(cell, n_fix=2, n_rep=1, alpha=0.05):
    d = C["cells"][cell]; n = d["n"]; ids = [0, n - 1]
    zT, zO, R = RS.calibrate(n, len(ids), alpha, tau=TAU, rho=RHO)
    dual_w, orac_w, box_w = [], [], []
    from riscpool import identification_reporting as RR
    for fi in range(n_fix):
        f = fixture(n, d["family"], fi, d["dominant"], d["center"], d["perturb"])
        x, xp = f["x"], f["xp"]
        ab = np.array(d["ab"]) * x.sum()
        sig = np.full(n, d["sigma"])
        for rep in range(n_rep):
            z = logit(f["q"]) + rng(30, d["family"], fi, rep).normal(size=n) * d["sigma"]
            rr = RS.response_bounds_region(z, sig, x, xp, ab, zT, zO, R, ids)
            dual_w += [t["upper"] - t["lower"] for t in rr["targets"]]
            orc = oracle_bounds(z, sig, x, xp, ab, zT, zO, R, ids)
            orac_w += [hi - lo for lo, hi in orc]
            rb = RR.report_response(z, d["sigma"], x, xp, ab, targets=ids,
                                    method="sharp")
            box_w += [t["upper"] - t["lower"] for t in rb["targets"]]
            for (lo, hi), t in zip(orc, rr["targets"]):
                assert t["lower"] <= lo + 1e-7 and t["upper"] >= hi - 1e-7, \
                    f"dual interval inside oracle: {t} vs {(lo,hi)}"
    return np.array(dual_w), np.array(orac_w), np.array(box_w)


if __name__ == "__main__":
    cells = [int(a) for a in sys.argv[1:]] or [0, 3, 5]
    print(f"{'cell':>4} {'n':>3} {'box w':>8} {'dual w':>8} {'oracle w':>9} "
          f"{'gain kept':>10} {'price of dual':>14}")
    import json
    outdir = HERE / "results" / "summary" / "gap_width"   # one file per cell, so cells can run in parallel
    outdir.mkdir(parents=True, exist_ok=True)
    for c in cells:
        t0 = time.time()
        dw, ow, bw = run(c)
        (outdir / f"cell{c}.json").write_text(json.dumps(dict(cell=c, n=C["cells"][c]["n"], sigma=C["cells"][c]["sigma"],
                                                              box=bw.tolist(), dual=dw.tolist(), oracle=ow.tolist()), indent=1) + "\n")
        b, dl, o = bw.mean(), dw.mean(), ow.mean()
        kept = 100 * (b - dl) / (b - o) if b > o else float("nan")
        price = 100 * (dl - o) / b
        print(f"{c:>4} {C['cells'][c]['n']:>3} {b:8.4f} {dl:8.4f} {o:9.4f} "
              f"{kept:9.1f}% {price:13.3f}%   ({time.time()-t0:.0f}s)")
    print("\n'gain kept' = how much of the achievable narrowing the dual delivers")
    print("'price of dual' = extra width from the relaxation, as % of the box width")

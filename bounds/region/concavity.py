"""
How often the inner problem is concave at the reported roots.

    python3 bounds/region/concavity.py [cell ...]      (default: all six cells)

If every h_j is concave on the slab |e| <= zO, the inner problem is a concave
maximization over a convex set, Slater holds (e = 0 is strictly feasible), and
the Lagrangian dual is EXACT: no duality gap at all. The separable dual used by
the method is then not a relaxation, it is the solution.

When some h_j is not concave, the dual can be loose. As a descriptive measure
we report the sum of the two largest coordinate nonconcavities,
rho_(1)+rho_(2), stored under the keys sf_max and sf_mean. The paper does not
claim that it bounds the gap.

This measures, across the panel and at the roots the method actually reports:
  - the fraction of coordinates that are concave on the slab
  - the fraction of cases in which ALL coordinates are concave (gap exactly 0)
  - when not, rho_(1)+rho_(2), in units of total abundance S

Each cell's summary is written under its key in results/summary/concavity.json.
"""
import sys, time
from pathlib import Path
import numpy as np
from scipy.special import expit, logit

# Repository layout: src/ for riscpool, bounds/ for experiments, this folder for run_region.
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "src"), str(HERE.parent), str(HERE)]
from riscpool import identification as I
from riscpool import region as RS
from gap_bound import concave_gap, h_grid
from run_region import fixture, C, rng     # panel fixtures and seeding

TAU, RHO = 0.6, 0.7


def run(cell, n_fix=5, n_rep=4, alpha=0.05, ng=1201):
    d = C["cells"][cell]; n = d["n"]; ids = [0, n - 1]
    zT, zO, R = RS.calibrate(n, len(ids), alpha, tau=TAU, rho=RHO)
    n_coord = n_conc = 0
    n_case = n_case_allconc = 0
    sf_list = []
    for fi in range(n_fix):
        f = fixture(n, d["family"], fi, d["dominant"], d["center"], d["perturb"])
        x, xp = f["x"], f["xp"]
        ab = np.array(d["ab"]) * x.sum()
        sig = np.full(n, d["sigma"]); S = float(x.sum())
        for rep in range(n_rep):
            z = logit(f["q"]) + rng(30, d["family"], fi, rep).normal(size=n) * d["sigma"]
            rr = RS.response_bounds_region(z, sig, x, xp, ab, zT, zO, R, ids)
            for row in rr["targets"]:
                i = row["target_index"]
                keep = np.ones(n, bool); keep[i] = False
                Zk, sk, xk, xpk = z[keep], sig[keep], x[keep], xp[keep]
                for r, want_max in ((row["r_lower"], True), (row["r_upper"], False)):
                    e, H = h_grid(Zk, sk, xk, xpk, r, min(zO, R), ng)
                    Hs = H if want_max else -H
                    rho = np.array([concave_gap(e, Hs[j]) for j in range(Hs.shape[0])])
                    tol = 1e-12 * max(1.0, np.abs(Hs).max())
                    conc = rho <= tol
                    n_coord += len(rho); n_conc += int(conc.sum())
                    n_case += 1
                    if conc.all():
                        n_case_allconc += 1
                    else:
                        rs = np.sort(rho)
                        sf_list.append(float(rs[-1] + (rs[-2] if len(rs) > 1 else 0)) / S)
    return dict(cell=cell, n=n, sigma=d["sigma"], coords=n_coord,
                conc_frac=n_conc / n_coord, cases=n_case,
                allconc_frac=n_case_allconc / n_case,
                sf_max=max(sf_list) if sf_list else 0.0,
                sf_mean=float(np.mean(sf_list)) if sf_list else 0.0)


if __name__ == "__main__":
    cells = [int(a) for a in sys.argv[1:]] or [0, 1, 2, 3, 4, 5]
    print(f"{'cell':>4} {'n':>3} {'sigma':>6} {'coords':>7} {'concave':>8} "
          f"{'cases 0-gap':>12} {'rho12/S max':>15} {'mean':>10}")
    import json
    out = HERE / "results" / "summary" / "concavity.json"
    saved = json.loads(out.read_text()) if out.exists() else {}
    for c in cells:
        t0 = time.time()
        o = run(c)
        saved[str(c)] = o
        out.write_text(json.dumps(saved, indent=1) + "\n")
        print(f"{o['cell']:>4} {o['n']:>3} {o['sigma']:>6} {o['coords']:>7} "
              f"{o['conc_frac']:8.4f} {o['allconc_frac']:12.4f} "
              f"{o['sf_max']:15.3e} {o['sf_mean']:10.3e}   ({time.time()-t0:.0f}s)")

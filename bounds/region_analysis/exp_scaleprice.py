"""
The price of the unknown scale.

    python3 bounds/region_analysis/exp_scaleprice.py

The panel fixes the external scale interval at a/S in [1e-4, 100] (cells 2 and
5: [0.01, 1]), with the truth at a/S = 0.1. This script replaces it by
[0.1/10^w, 0.1*10^w] for increasing w, so w = 0 is an oracle that knows the
scale and [1e-4, 100] is w = 3, and reports the widths of the sharp rectangle
and of the region relative to the oracle: how much knowledge of the scale is
worth. Three systems and three observations per cell and w. Writes
exp_scaleprice.json next to this script.
"""
import sys, json, time
from pathlib import Path as _P
_R = _P(__file__).resolve().parents[2]
sys.path[:0] = [str(_R / 'src'), str(_R / 'bounds'), str(_R / 'bounds' / 'region')]
import numpy as np
from scipy.special import logit
from riscpool import region as RS
from riscpool import identification_reporting as RP
from run_region import fixture, C, rng

ALPHA, TAU, RHO = 0.05, 0.6, 0.7
A_TRUE_OVER_S = 1.2 / 12.0          # the generator's a = 1.2, S = 12
WS = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]


def widths(cell, w, n_fix=3, n_rep=3):
    d = C["cells"][cell]
    n, sg = d["n"], d["sigma"]
    ids = [0, n - 1]
    zT, zO, R = RS.calibrate(n, 2, ALPHA, tau=TAU, rho=RHO)
    ws, wr, cs, cr = [], [], [], []
    for fi in range(n_fix):
        f = fixture(n, d["family"], fi, d["dominant"], d["center"], d["perturb"])
        x, xp = f["x"], f["xp"]
        S = x.sum()
        lo = A_TRUE_OVER_S / (10 ** w) * S
        hi = A_TRUE_OVER_S * (10 ** w) * S
        if w == 0.0:
            lo, hi = lo * (1 - 1e-9), hi * (1 + 1e-9)
        ab = np.array([lo, hi])
        sig = np.full(n, sg)
        truth = f["truth"][ids]
        for rep in range(n_rep):
            z = logit(f["q"]) + rng(30, d["family"], fi, rep).normal(size=n) * sg
            try:
                sh = RP.report_response(z, sg, x, xp, ab, targets=ids,
                                        method="sharp")
                rr = RS.response_bounds_region(z, sig, x, xp, ab, zT, zO, R, ids)
            except Exception:
                continue
            a = [np.array([t[k] for t in sh["targets"]]) for k in ("lower", "upper")]
            b = [np.array([t[k] for t in rr["targets"]]) for k in ("lower", "upper")]
            if not (np.all(np.isfinite(a[1])) and np.all(np.isfinite(b[1]))):
                continue
            ws.append(np.mean(a[1] - a[0])); wr.append(np.mean(b[1] - b[0]))
            cs.append(bool(np.all((a[0] - 1e-8 <= truth) & (truth <= a[1] + 1e-8))))
            cr.append(bool(np.all((b[0] - 1e-8 <= truth) & (truth <= b[1] + 1e-8))))
    if not ws:
        return None
    return (float(np.mean(ws)), float(np.mean(wr)),
            float(np.mean(cs)), float(np.mean(cr)), len(ws))


rows = []
t0 = time.time()
for cell in range(6):
    d = C["cells"][cell]
    base = widths(cell, 0.0)
    print(f"\ncell {cell}  n={d['n']} sigma={d['sigma']} {d['perturb']}"
          f"{'  dominant' if d['dominant'] else ''}")
    print(f"  {'factor':>8} {'w_sharp':>8} {'w_region':>9} {'x oracle':>9} "
          f"{'gain%':>7} {'cov_s':>6} {'cov_r':>6}")
    for w in WS:
        o = widths(cell, w)
        if o is None:
            continue
        ws_, wr_, cs_, cr_, nd = o
        fac = 10 ** w
        print(f"  {fac:8.3g} {ws_:8.4f} {wr_:9.4f} {wr_/base[1]:9.3f} "
              f"{100*(1-wr_/ws_):7.2f} {cs_:6.3f} {cr_:6.3f}")
        rows.append(dict(cell=cell, n=d["n"], sigma=d["sigma"], w=w, factor=fac,
                         w_sharp=ws_, w_region=wr_,
                         region_over_oracle=wr_ / base[1],
                         sharp_over_oracle=ws_ / base[0],
                         gain=100 * (1 - wr_ / ws_),
                         cov_sharp=cs_, cov_region=cr_, draws=nd))
print(f"\n({time.time()-t0:.0f}s)")
json.dump(rows, open(str(_P(__file__).resolve().parent / 'exp_scaleprice.json'), 'w'), indent=1)

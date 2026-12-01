"""The jointly calibrated region degenerates to the sharp box.

With tau=1 and rho=inf, riscpool.region.response_bounds_region is a jointly
calibrated box, so its mean widths on the matched panel must agree with
report_response(method="sharp") to within 0.5% relative on every cell.
"""

import json
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "bounds")]
from riscpool import identification_reporting as R  # noqa: E402
from riscpool import region  # noqa: E402
from experiments import physical  # noqa: E402

# Seed and cells of bounds/panel/configs/panel.json, embedded so that this test
# does not read the experiment folders; test_embedded_panel_matches_config
# compares them with the file when it is present.
PANEL = REPO / "bounds/panel/configs/panel.json"
C = {"seed": 2027092102, "cells": [
    {"n": 3, "family": 0, "dominant": False, "center": -2, "perturb": "increase", "sigma": 0.05, "ab": [0.0001, 100]},
    {"n": 3, "family": 0, "dominant": False, "center": -2, "perturb": "increase", "sigma": 0.2, "ab": [0.0001, 100]},
    {"n": 3, "family": 2, "dominant": True, "center": 2, "perturb": "sparse_decrease", "sigma": 0.2, "ab": [0.01, 1]},
    {"n": 12, "family": 3, "dominant": False, "center": 0, "perturb": "mixed", "sigma": 0.05, "ab": [0.0001, 100]},
    {"n": 12, "family": 3, "dominant": False, "center": 0, "perturb": "mixed", "sigma": 0.2, "ab": [0.0001, 100]},
    {"n": 30, "family": 5, "dominant": True, "center": 1, "perturb": "sparse_increase", "sigma": 0.2, "ab": [0.01, 1]},
]}
FIXTURES = 5
REPLICATES = 8
RTOL = 0.005


# rng() and fixture() are the same as in bounds/panel/run.py.
def rng(*keys):return np.random.default_rng(np.random.SeedSequence([C['seed'],*map(int,keys)]))

def fixture(n,family,fi,dominant=False,center=0,perturb='mixed'):
    rg=rng(10,family,fi);x=np.exp(rg.normal(0,.5,n))
    if dominant:x[0]*=20
    x*=12/x.sum();q=expit(center+rg.uniform(-.7,.7,n));a=1.2;beta=.2;f0=1.;K=(1-q)/q;M=a+x@q
    factors=np.ones(n)
    if perturb=='increase':factors[:]=2
    elif perturb=='sparse_increase':factors[[0,n-1]]=2
    elif perturb=='sparse_decrease':factors[[0,n-1]]=.5
    else:factors=np.where(np.arange(n)%2==0,2.,.5)
    xp=x*factors;fp,truth=physical(K,xp,M,beta)
    return dict(n=n,family=family,fixture=fi,x=x,xp=xp,q=q,a=a,beta=beta,f0=f0,K=K,M=M,truth=truth,r_true=fp)


def width(result):
    """Mean target width, as metric() in bounds/panel/run.py computes it."""
    if result["status"] == "empty":
        return 0.0
    lo = np.array([t["lower"] for t in result["targets"]])
    hi = np.array([t["upper"] for t in result["targets"]])
    return float(np.mean(hi - lo))


def panel_widths():
    """Per-cell lists of (box, region) widths over FIXTURES x REPLICATES."""
    out = []
    for d in C["cells"]:
        n, sig = d["n"], d["sigma"]
        zT, zO, R_ = region.calibrate(n, 2, 0.05, tau=1.0, rho=1e9)
        box, reg = [], []
        for fi in range(FIXTURES):
            f = fixture(n, d["family"], fi, d["dominant"], d["center"], d["perturb"])
            q, x, xp = f["q"], f["x"], f["xp"]
            ids = [0, n - 1]
            ab = np.array(d["ab"]) * x.sum()
            for rep in range(REPLICATES):
                z = logit(q) + rng(30, d["family"], fi, rep).normal(size=n) * sig
                box.append(width(R.report_response(z, sig, x, xp, ab, targets=ids, method="sharp")))
                reg.append(width(region.response_bounds_region(z, sig, x, xp, ab, zT, zO, R_, ids)))
        out.append((box, reg))
    return out


class RegionBoxAgreementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.widths = panel_widths()

    def test_embedded_panel_matches_config(self):
        if not PANEL.is_file():
            self.skipTest("bounds/panel/configs/panel.json not present")
        cfg = json.loads(PANEL.read_text())
        self.assertEqual(cfg["seed"], C["seed"])
        self.assertEqual(cfg["cells"], C["cells"])

    def test_degenerate_region_matches_sharp_box(self):
        print(f"\n{'cell':>4} {'n':>3} {'sigma':>5}  {'box':>8} {'region':>8} {'rel diff':>9}")
        for c, (d, (box, reg)) in enumerate(zip(C["cells"], self.widths)):
            mb, mr = np.mean(box), np.mean(reg)
            print(f"{c:>4} {d['n']:>3} {d['sigma']:>5}  {mb:8.4f} {mr:8.4f} {(mr - mb) / mb:+9.4%}")
        pooled_box = np.mean([w for box, _ in self.widths for w in box])
        pooled_reg = np.mean([w for _, reg in self.widths for w in reg])
        print(f"pooled          {pooled_box:8.4f} {pooled_reg:8.4f}")
        for c, (box, reg) in enumerate(self.widths):
            mb, mr = np.mean(box), np.mean(reg)
            with self.subTest(cell=c):
                self.assertLessEqual(abs(mr - mb) / mb, RTOL)


if __name__ == "__main__":
    unittest.main()

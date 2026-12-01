"""response_bounds_region refuses a region that violates whole-region positivity.

The validity of the region bound needs a_L + sum_j x_j q_lower_j + delta_L > 0
on the superset Q_i, the analogue of the rectangle's condition. The code must
refuse, like the rectangle, rather than solve an equation without a unique
positive root.
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from riscpool import identification as I  # noqa: E402
from riscpool import region  # noqa: E402


class RegionPositivity(unittest.TestCase):
    def setUp(self):
        self.Z = np.array([-1.0, 0.0, 0.5])
        self.x = np.array([1.0, 2.0, 1.5])
        self.xp = np.array([2.0, 1.0, 1.5])
        self.zT, self.zO, self.R = region.calibrate(3, 2, 0.05, tau=0.6, rho=0.7)

    def bounds(self, delta):
        return region.response_bounds_region(
            self.Z, 0.2, self.x, self.xp, (0.1, 1.0), self.zT, self.zO, self.R,
            [0, 2], delta_bounds=delta)

    def test_zero_drift_passes(self):
        out = self.bounds((0.0, 0.0))
        for t in out["targets"]:
            self.assertLessEqual(t["lower"], t["upper"])

    def test_large_negative_drift_is_refused(self):
        with self.assertRaises(I.InfeasibleRegion):
            self.bounds((-10.0, 0.0))

    def test_boundary_uses_region_floor(self):
        # Just below the region's own floor must be refused; just above, accepted.
        sig = 0.2
        q_floor = 1 / (1 + np.exp(-(self.Z - min(self.zO, self.R) * sig)))
        worst = 0.1 + min(
            self.x @ np.where(np.arange(3) == i,
                              1 / (1 + np.exp(-(self.Z[i] - self.zT * sig))), q_floor)
            for i in (0, 2))
        with self.assertRaises(I.InfeasibleRegion):
            self.bounds((-worst - 1e-9, 0.0))
        self.bounds((-worst + 1e-6, 0.0))


if __name__ == "__main__":
    unittest.main()

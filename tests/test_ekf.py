"""Unit tests for UAVStateEKF."""

import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from uav_ekf import UAVStateEKF


class TestUAVStateEKF(unittest.TestCase):
    def test_ekf_reduces_gps_noise(self) -> None:
        rng = np.random.default_rng(7)
        dt = 0.02
        ekf = UAVStateEKF(dt=dt)
        ekf.x[0:3] = [2.0, 0.0, 2.0]
        ekf.x[3:6] = [0.0, 0.8, 0.0]
        errs = []
        for k in range(400):
            tk = k * dt
            p = np.array([2.0 * np.cos(0.4 * tk), 2.0 * np.sin(0.4 * tk), 2.0])
            a = np.array([-0.32 * np.cos(0.4 * tk), -0.32 * np.sin(0.4 * tk), 0.0])
            ekf.predict(a + rng.normal(0.0, 0.05, size=3))
            if k % 5 == 0:
                ekf.update_gps(p + rng.normal(0.0, 0.6, size=3))
            ekf.update_baro(float(p[2] + rng.normal(0.0, 0.2)))
            if k > 100:
                errs.append(np.linalg.norm(p - ekf.x[0:3]))

        self.assertLess(float(np.mean(errs)), 0.45)


if __name__ == "__main__":
    unittest.main()

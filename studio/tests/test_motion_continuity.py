"""Run with models/unimate-env/bin/python tests/test_motion_continuity.py."""
import runpy
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

adapter = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/unimate.py"))
missing_takeoff = adapter["missing_takeoff"]
continuous_lead = adapter["continuous_lead"]


class MotionContinuity(unittest.TestCase):
    def setUp(self):
        # Identity 6D rotations, hip one leg length above the floor.
        self.motion = np.zeros((81, 17, 12))
        self.motion[:, :, [3, 7]] = 1
        self.motion[:, 0, 1] = 1
        self.offsets = np.zeros((17, 3))
        self.offsets[[12, 13, 15, 16], 1] = -0.5

    def test_requires_clearance_and_stable_support_at_any_scale(self):
        for scale in (0.1, 1, 4):
            with self.subTest(scale=scale):
                take = self.motion.copy()
                take[:, 0, 1] *= scale
                skeleton = self.offsets * scale
                self.assertFalse(missing_takeoff(take, skeleton))
                take[:6, 0, 1] += scale
                self.assertTrue(missing_takeoff(take, skeleton))
                take[-2, 0, 1] += 0.25 * scale
                self.assertFalse(missing_takeoff(take, skeleton))

    def test_checks_all_three_axes_and_closure(self):
        for axis in "xyz":
            with self.subTest(axis=axis):
                take = self.motion.copy()
                rotation = Rotation.from_euler(axis, np.arange(81) * 4.5, degrees=True)
                take[:, :, 3:9] = rotation.as_matrix()[:, :, :2].transpose(0, 2, 1).reshape(81, 1, 6)
                take[-1] = take[0]
                self.assertTrue(continuous_lead(take, 21))
                take[10] = take[30]
                self.assertFalse(continuous_lead(take, 21))
        self.motion[-1, 0, 1] += 0.2
        self.assertFalse(continuous_lead(self.motion, 21))


if __name__ == "__main__":
    unittest.main()

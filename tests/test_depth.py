"""Tests for metric depth maps and clearance decisions."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

import depth
from follow import Sticks


class ClearanceTest(unittest.TestCase):
    def test_uses_low_percentile_and_ignores_bottom_floor(self):
        map_ = np.ones((100, 300), dtype=np.float32) * 5
        map_[:80, :100] = 2
        map_[80:, :100] = 0.01

        left, ahead, right = depth.clearance(map_)
        self.assertAlmostEqual(left, 2.0, delta=0.001)
        self.assertAlmostEqual(ahead, 5.0, delta=0.001)
        self.assertAlmostEqual(right, 5.0, delta=0.001)

    def test_empty_zone_is_unknown(self):
        map_ = np.ones((100, 300), dtype=np.float32)
        map_[:80, :100] = 0
        left, ahead, right = depth.clearance(map_)
        self.assertIsNone(left)
        self.assertEqual(ahead, 1.0)
        self.assertEqual(right, 1.0)

    def test_thin_obstacle_is_noticed(self):
        map_ = np.full((720, 960), 4.0, dtype=np.float32)
        map_[100:400, 470:490] = 0.6
        self.assertLess(depth.clearance(map_)[1], 1.0)

    def test_a_few_noisy_pixels_are_not_an_obstacle(self):
        map_ = np.full((720, 960), 4.0, dtype=np.float32)
        map_[100:120, 470:490] = 0.2
        self.assertAlmostEqual(depth.clearance(map_)[1], 4.0)

    def test_mostly_unknown_zone_is_unknown(self):
        map_ = np.full((720, 960), np.nan, dtype=np.float32)
        map_[10:12, 400:500] = 5.0
        self.assertEqual(depth.clearance(map_), (None, None, None))


class AvoidTest(unittest.TestCase):
    def test_blocks_slow_and_unknown_forward_motion(self):
        sticks = Sticks(forward=20, sideways=5, climb=-2, turn=3)
        blocked, reason = depth.avoid(sticks, (2.0, 0.8, 3.0))
        self.assertEqual(blocked.forward, 0)
        self.assertEqual(blocked.sideways, 5)
        self.assertIn("blocked", reason.lower())

        blocked, reason = depth.avoid(sticks, (2.0, None, 3.0))
        self.assertEqual(blocked.forward, 0)
        self.assertIn("unknown", reason.lower())

    def test_preserves_safe_or_backward_movement(self):
        safe, reason = depth.avoid(Sticks(forward=20), (2.0, 1.5, 3.0))
        self.assertEqual(safe.forward, 20)
        self.assertIn("clear", reason.lower())

        backward, _ = depth.avoid(Sticks(forward=-10), (2.0, None, 3.0))
        self.assertEqual(backward.forward, -10)


if __name__ == "__main__":
    unittest.main()

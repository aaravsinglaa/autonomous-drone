import math
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
import locate
from locate import Locator, camera_turn, pretend_flight


def reading(forward=0.0, right=0.0, yaw=0.0, **more):
    """Speeds in metres per second, turned into what the drone would send."""
    values = {locate.FORWARD_KEY: forward / locate.SPEED_UNIT / locate.FORWARD_SIGN,
              locate.RIGHT_KEY: right / locate.SPEED_UNIT / locate.RIGHT_SIGN,
              "yaw": yaw * locate.YAW_SIGN, "h": 100, "tof": 100, "baro": 120.0}
    values.update(more)
    return values


def fly(locator, start, seconds, **values):
    for tick in range(int(seconds * 10) + 1):
        locator.update(reading(**values), start + tick / 10)
    return start + seconds


class LocateTest(unittest.TestCase):
    def assert_near(self, locator, x, y, within=0.2):
        self.assertLess(math.dist(locator.pose[:2], (x, y)), within, locator.pose)

    def test_forward_and_sideways_at_two_headings(self):
        for yaw, forward, right in ((0, (0, 2), (2, 0)), (90, (2, 0), (0, -2))):
            for speeds, where in ((dict(forward=0.5), forward), (dict(right=0.5), right)):
                locator = Locator()
                locator.update(reading(yaw=0), 0)
                now = 1.0
                for turned in range(0, yaw + 1, 5):
                    now += 0.1
                    locator.update(reading(yaw=turned), now)
                fly(locator, now + 0.1, 4, yaw=yaw, **speeds)
                self.assert_near(locator, *where)

    def test_a_square_ends_where_it_started(self):
        locator, now = Locator(), 0.0
        for yaw in (0, 90, 180, 270):
            now = fly(locator, now, 3, yaw=locate._wrap(yaw)) + 0.1
            now = fly(locator, now, 4, yaw=locate._wrap(yaw), forward=0.5) + 0.1
        self.assert_near(locator, 0, 0, 0.3)

    def test_heading_goes_past_180(self):
        locator = Locator()
        for tick in range(41):
            locator.update(reading(yaw=locate._wrap(tick * 5)), tick / 10)
        self.assertAlmostEqual(locator.pose[3], 200, delta=4)

    def test_flying_over_a_table(self):
        locator = Locator((0, 0, 1.0, 0))
        fly(locator, 0, 2)
        fly(locator, 2.1, 2, tof=30)
        self.assertAlmostEqual(locator.pose[2], 1.0, delta=0.05)
        fly(locator, 4.2, 2)
        self.assertAlmostEqual(locator.pose[2], 1.0, delta=0.05)

    def test_bad_readings_change_nothing_much(self):
        locator = Locator((0, 0, 1.0, 0))
        fly(locator, 0, 1)
        for bad in (float("nan"), float("inf"), None, "x", 1e9):
            locator.update(reading(forward=0, h=bad, tof=bad, baro=bad), 1.1)
            locator.update({locate.FORWARD_KEY: bad, "yaw": bad}, 1.2)
        locator.update(None, 1.3)
        self.assert_near(locator, 0, 0, 0.05)
        self.assertAlmostEqual(locator.pose[2], 1.0, delta=0.1)
        before = locator.pose
        locator.update(reading(forward=5), 0.5)  # late
        self.assertEqual(locator.pose, before)

    def test_lost_without_readings(self):
        locator = Locator()
        self.assertTrue(locator.is_lost(0))
        fly(locator, 0, 1)
        self.assertFalse(locator.is_lost(1.2))
        self.assertTrue(locator.is_lost(1.7))

    def test_landmark_moves_it_by_the_difference(self):
        locator = Locator()
        fly(locator, 0, 60)
        # A door it knows is at (3, 2) looks like it's at (2.8, 2.1): it is 0.2 m further right.
        doubt = locator.pose_error
        self.assertTrue(locator.correct((2.8, 2.1), (3.0, 2.0)))
        self.assertGreater(locator.pose[0], 0.1)
        self.assertLess(locator.pose[1], -0.05)
        self.assertLess(locator.pose_error, doubt)

    def test_impossible_landmark_is_ignored(self):
        locator = Locator()
        fly(locator, 0, 2)
        before = locator.pose
        self.assertFalse(locator.correct((10, 10), (0, 0)))
        self.assertEqual(locator.pose, before)

    def test_it_is_honest_about_its_own_error(self):
        ends = {}
        for corrections in (False, True):
            inside, last = [], []
            for seed in range(60):
                rows = pretend_flight(seed, corrections=corrections)
                error = np.hypot(rows[:, 0] - rows[:, 2], rows[:, 1] - rows[:, 3])
                inside.append((error[50:] <= rows[50:, 4]).mean())
                last.append(error[-1])
            self.assertGreater(np.mean(inside), 0.92)
            ends[corrections] = np.mean(last)
        self.assertLess(ends[True], ends[False] / 2)


class CameraTurnTest(unittest.TestCase):
    def view(self, degrees, blur=0):
        """A picture of a textured wall all around, from a camera turned this far right."""
        rng = np.random.default_rng(1)
        wall = cv2.resize(rng.integers(0, 255, (60, 360), dtype=np.uint8), (3600, 600),
                          interpolation=cv2.INTER_CUBIC)
        focal = 480 / math.tan(math.radians(35))
        x, y = np.meshgrid(np.arange(960) - 480, np.arange(720) - 360)
        around = np.degrees(np.arctan(x / focal)) + degrees + 180
        up = y / np.hypot(focal, x) * 57.3
        picture = cv2.remap(wall, np.float32(around * 10), np.float32(up * 10 + 300),
                            cv2.INTER_LINEAR)
        return cv2.GaussianBlur(picture, (0, 0), blur) if blur else picture

    def test_known_turns(self):
        for degrees in (-20, -5, 0, 3, 12, 25):
            self.assertAlmostEqual(camera_turn(self.view(0), self.view(degrees)), degrees,
                                   delta=0.5)

    def test_says_when_it_cannot_tell(self):
        blank = np.full((720, 960, 3), 127, np.uint8)
        self.assertIsNone(camera_turn(blank, blank))
        self.assertIsNone(camera_turn(self.view(0), self.view(90)))
        self.assertIsNone(camera_turn(self.view(0), None))


if __name__ == "__main__":
    unittest.main()

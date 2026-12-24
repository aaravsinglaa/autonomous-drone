"""Tests for map conversion and Kalman object tracking."""

import sys
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
import tracks


class MapTest(unittest.TestCase):
    def test_left_right_and_centre_at_heading_zero(self):
        pose = (10.0, 20.0, 1.0, 0.0)
        centre = tracks.to_map((470, 360, 20, 40), 10.0, pose)
        left = tracks.to_map((310, 360, 20, 40), 10.0, pose)
        right = tracks.to_map((630, 360, 20, 40), 10.0, pose)
        self.assertAlmostEqual(centre[0], 10.0, delta=1e-6)
        self.assertAlmostEqual(centre[1], 30.0, delta=1e-6)
        self.assertLess(left[0], 10.0)
        self.assertGreater(right[0], 10.0)

    def test_left_right_and_centre_at_heading_ninety(self):
        pose = (10.0, 20.0, 1.0, 90.0)
        centre = tracks.to_map((470, 360, 20, 40), 10.0, pose)
        left = tracks.to_map((310, 360, 20, 40), 10.0, pose)
        right = tracks.to_map((630, 360, 20, 40), 10.0, pose)
        self.assertAlmostEqual(centre[0], 20.0, delta=1e-6)
        self.assertAlmostEqual(centre[1], 20.0, delta=1e-6)
        self.assertGreater(left[1], 20.0)
        self.assertLess(right[1], 20.0)


class TrackerTest(unittest.TestCase):
    def test_steady_walkers_speed_with_noise(self):
        rng = np.random.default_rng(123)
        tracker = tracks.Tracker()
        for i in range(30):
            now = i * 0.2
            position = (1.0 + i * 0.2, 3.0)
            noisy = (position[0] + rng.normal(0, 0.03),
                     position[1] + rng.normal(0, 0.03))
            result = tracker.update([("person", noisy, 0.9)], now)
        track = result[0]
        self.assertAlmostEqual(track.velocity[0], 1.0, delta=0.15)

    def test_crossing_people_keep_their_numbers(self):
        tracker = tracks.Tracker()
        tracker.update([
            ("person", (-1.0, 5.0), 0.9),
            ("person", (1.0, 5.0), 0.9),
        ], 0.0)
        for i in range(1, 11):
            now = i * 0.2
            tracker.update([
                ("person", (-1.0 + i * 0.2, 5.0), 0.9),
                ("person", (1.0 - i * 0.2, 5.0), 0.9),
            ], now)
        ids = sorted(track.id for track in tracker.tracks)
        positions = sorted(track.position[0] for track in tracker.tracks)
        self.assertEqual(len(ids), 2)
        self.assertEqual(len(set(ids)), 2)
        self.assertLess(positions[0], 0.0)
        self.assertGreater(positions[1], 0.0)

    def test_short_gap_keeps_same_number(self):
        tracker = tracks.Tracker()
        for i in range(3):
            tracker.update([("person", (i * 0.2, 4.0), 0.9)], i * 0.1)
        original_id = tracker.tracks[0].id
        tracker.update([], 0.4)
        tracker.update([("person", (0.8, 4.0), 0.9)], 0.5)
        self.assertEqual(tracker.tracks[0].id, original_id)

    def test_false_sighting_is_not_confirmed(self):
        tracker = tracks.Tracker()
        tracker.update([("backpack", (8.0, 2.0), 0.95)], 1.0)
        self.assertFalse(tracker.tracks[0].confirmed)
        tracker.update([], 1.1)
        self.assertFalse(tracker.tracks[0].confirmed)

    def test_uneven_time_steps_use_real_time(self):
        tracker = tracks.Tracker()
        tracker.update([("person", (0.0, 5.0), 0.9)], 2.0)
        tracker.update([("person", (1.0, 5.0), 0.9)], 3.0)
        tracker.update([("person", (2.5, 5.0), 0.9)], 4.5)
        self.assertGreater(tracker.tracks[0].velocity[0], 0.9)

    def test_empty_nan_and_backwards_time_do_not_crash(self):
        tracker = tracks.Tracker()
        self.assertEqual(tracker.update([], 0.0), [])
        tracker.update([("person", (np.nan, 2.0), 0.9)], 1.0)
        self.assertEqual(tracker.tracks, [])
        tracker.update([("person", (1.0, 2.0), 0.9)], 2.0)
        count = len(tracker.tracks)
        result = tracker.update([("person", (1.0, 2.0), 0.9)], 1.0)
        self.assertEqual(len(result), count)

    def test_predict_and_closest_approach(self):
        tracker = tracks.Tracker()
        result = tracker.update([("person", (2.0, 10.0), 0.9)], 0.0)
        track = result[0]
        track.velocity = (0.0, -2.0)
        predicted, uncertainty = tracks.predict(track, 2.0)
        self.assertAlmostEqual(predicted[1], 6.0, delta=0.1)
        self.assertGreater(uncertainty, 0.0)
        seconds, distance = tracks.time_to_closest(
            track, (0.0, 0.0, 0.0, 0.0), (0.0, 0.0)
        )
        self.assertGreater(seconds, 0.0)
        self.assertLess(distance, 3.0)

    def test_far_false_sighting_does_not_move_a_track(self):
        tracker = tracks.Tracker()
        for frame in range(6):
            tracker.update([("person", (0, 0), 1)], frame * 0.1)
        tracker.update([("person", (2.5, 0), 1)], 0.6)
        self.assertLess(abs(tracker.tracks[0].position[0]), 0.05)

    def test_matching_is_the_best_possible(self):
        import itertools
        rng = np.random.default_rng(0)
        for _ in range(200):
            rows, columns = rng.integers(1, 6, 2)
            costs = rng.uniform(-3, 9, (rows, columns))
            pairs = tracks._best_assignment(rows, columns, costs)
            total = sum(costs[a][b] for a, b in pairs)
            small, table = min(rows, columns), costs if rows <= columns else costs.T
            best = min(sum(table[i][c] for i, c in enumerate(order))
                       for order in itertools.permutations(range(max(rows, columns)), int(small)))
            self.assertAlmostEqual(total, best)

    def test_a_crowd_is_fast(self):
        rng = np.random.default_rng(0)
        spots = rng.uniform(-20, 20, (60, 2))
        tracker = tracks.Tracker()
        started = time.perf_counter()
        for frame in range(5):
            tracker.update([("person", tuple(p), 1) for p in spots], frame * 0.1)
        self.assertLess(time.perf_counter() - started, 2.0)
        self.assertEqual(len(tracker.tracks), 60)


if __name__ == "__main__":
    unittest.main()

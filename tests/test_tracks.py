"""Tests for map conversion and Kalman object tracking."""

import sys
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
import tracks

HALF = 10 * 10.0 / tracks.FOCAL_LENGTH  # half of a 20 pixel wide box, 10 m away


class MapTest(unittest.TestCase):
    def test_left_right_and_centre_at_heading_zero(self):
        pose = (10.0, 20.0, 1.0, 0.0)
        centre = tracks.to_map((470, 360, 20, 40), 10.0, pose)
        left = tracks.to_map((310, 360, 20, 40), 10.0, pose)
        right = tracks.to_map((630, 360, 20, 40), 10.0, pose)
        self.assertAlmostEqual(centre[0], 10.0, delta=1e-6)
        self.assertAlmostEqual(centre[1], 30.0 + HALF, delta=1e-6)
        self.assertLess(left[0], 10.0)
        self.assertGreater(right[0], 10.0)

    def test_distance_to_something_half_hidden(self):
        depth = np.full((720, 960), 5.0, np.float32)  # the wall
        chair, bag = (300, 300, 200, 300), (420, 320, 120, 100)
        depth[320:420, 420:540] = 4.0
        depth[300:600, 300:500] = 2.0
        self.assertEqual(tracks.distance_to(bag, depth), 2.0)
        self.assertEqual(tracks.distance_to(bag, depth, [chair]), 4.0)
        self.assertEqual(tracks.distance_to(chair, depth, [bag]), 2.0)
        # On the chair, not behind it: there's nothing left over, so it uses it all.
        self.assertEqual(tracks.distance_to((320, 320, 100, 100), depth, [chair]), 2.0)

    def test_distance_with_nothing_to_measure(self):
        depth = np.full((720, 960), np.nan, np.float32)
        self.assertIsNone(tracks.distance_to((100, 100, 50, 50), depth))
        self.assertIsNone(tracks.distance_to((950, 710, 50, 50), depth))

    def test_left_right_and_centre_at_heading_ninety(self):
        pose = (10.0, 20.0, 1.0, 90.0)
        centre = tracks.to_map((470, 360, 20, 40), 10.0, pose)
        left = tracks.to_map((310, 360, 20, 40), 10.0, pose)
        right = tracks.to_map((630, 360, 20, 40), 10.0, pose)
        self.assertAlmostEqual(centre[0], 20.0 + HALF, delta=1e-6)
        self.assertAlmostEqual(centre[1], 20.0, delta=1e-6)
        self.assertGreater(left[1], 20.0)
        self.assertLess(right[1], 20.0)

    def test_a_person_is_placed_at_their_middle(self):
        from world import World
        errors = []
        for seed in range(6):
            world = World(seed)
            person = world.person
            for heading in range(0, 360, 15):
                away = np.radians(heading)
                x, y = person.x - 2 * np.sin(away), person.y - 2 * np.cos(away)
                if not world._point_free(x, y):
                    continue
                world.pose = (x, y, 1.2, float(heading))
                depth = world.depth_picture()
                for name, box, _ in world.sightings():
                    if name == "person":
                        left, top, width, height = box
                        patch = depth[top + height // 4:top + 3 * height // 4,
                                      left + width // 3:left + 2 * width // 3]
                        place = tracks.to_map(box, float(np.nanmedian(patch)), world.pose, name)
                        errors.append(np.hypot(place[0] - person.x, place[1] - person.y))
        self.assertGreater(len(errors), 20)
        self.assertLess(np.median(errors), 0.1)

    def test_flat_or_cut_off_things_stay_at_their_front(self):
        pose = (0.0, 0.0, 1.0, 0.0)
        self.assertAlmostEqual(tracks.to_map((380, 100, 200, 500), 3.0, pose, "white door")[1], 3.0)
        self.assertAlmostEqual(tracks.to_map((0, 100, 200, 500), 3.0, pose, "person")[1], 3.0)
        self.assertAlmostEqual(tracks.to_map((380, 100, 200, 500), 3.0, pose, "sofa")[1], 3.3)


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

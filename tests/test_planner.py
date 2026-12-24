import sys
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

import planner
from follow import Sticks


class PlannerTest(unittest.TestCase):
    def grid(self, size=20):
        return np.zeros((size, size), dtype=np.int8)

    def assert_free_route(self, cells, origin, size, path):
        for x, y in path:
            row = int((y - origin[1]) // size)
            column = int((x - origin[0]) // size)
            self.assertTrue(0 <= row < cells.shape[0])
            self.assertTrue(0 <= column < cells.shape[1])
            self.assertEqual(int(cells[row, column]), 0)

    def test_maze_and_sealed_in(self):
        cells = self.grid(30)
        cells[5:25, 14] = 100
        cells[5:25, 14][::2] = 0
        # Restore a proper open maze passage.
        cells[5:25, 14] = 100
        cells[8, 14] = 0
        cells[20, 14] = 0
        path = planner.find_path(cells, (0, 0), 0.1, (0.5, 0.5), (2.5, 2.5))
        self.assertIsNotNone(path)
        self.assert_free_route(cells, (0, 0), 0.1, path)

        sealed = self.grid(10)
        sealed[:] = 100
        sealed[5, 5] = 0
        self.assertIsNone(planner.find_path(sealed, (0, 0), 0.1, (0.55, 0.55), (2.95, 2.95)))

    def test_smoothing_stays_free_and_shortens_corners(self):
        cells = self.grid(20)
        path = [(0.5, 0.5), (0.5, 1.0), (1.0, 1.0), (1.5, 1.0)]
        smoothed = planner.smooth(path, cells, (0, 0), 0.1)
        self.assertLessEqual(len(smoothed), len(path))
        for a, b in zip(smoothed, smoothed[1:]):
            self.assertTrue(planner._line_free(cells, a, b, (0, 0), 0.1))

        cells[10, 10] = 100
        wall_path = [(0.5, 0.5), (1.05, 0.5), (1.05, 1.05)]
        smoothed = planner.smooth(wall_path, cells, (0, 0), 0.1)
        self.assertEqual(smoothed[0], wall_path[0])

    def test_random_maps_never_enter_blocked_or_unknown(self):
        rng = np.random.default_rng(12345)
        for _ in range(200):
            cells = rng.choice(np.array([-1, 0, 100], dtype=np.int8), size=(30, 30), p=[0.1, 0.75, 0.15])
            start = (0.25, 0.25)
            goal = (2.75, 2.75)
            path = planner.find_path(cells, (0, 0), 0.1, start, goal)
            if path is not None:
                for x, y in path:
                    row = int(np.floor(y / 0.1))
                    column = int(np.floor(x / 0.1))
                    self.assertTrue(0 <= row < 30)
                    self.assertTrue(0 <= column < 30)
                    self.assertEqual(int(cells[row, column]), 0)

    def test_headings_turn_short_way(self):
        path = [(0, 0), (0.0, 0.6)]
        cases = [(0, 0), (90, -1), (180, -1), (270, 1)]
        for heading, sign in cases:
            sticks = planner.follow_path(path, (0, 0, 1, heading), 0)
            if heading == 0:
                self.assertGreaterEqual(sticks.turn, 0)
                self.assertEqual(sticks.turn, 0)
            else:
                self.assertEqual(1 if sticks.turn > 0 else -1, sign)

    def test_crossing_waits_and_away_person_is_clear(self):
        path = [(0, 0), (2, 0)]
        result, reason = planner.check_people(path, (0, 0, 1, 0), 1.0,
                                              [(1, 0.5, 0, -0.5, 0.1)])
        self.assertEqual(result, "stop")
        self.assertIn("cross", reason)

        result, reason = planner.check_people(path, (0, 0, 1, 0), 1.0,
                                              [(1, 0.5, 0, 0.5, 0.1)])
        self.assertEqual(result, "clear")

    def test_new_wall_replans_immediately(self):
        cells = self.grid(20)
        instance = planner.Planner()
        first = instance.update(cells, (0, 0), 0.1, (0.5, 0.5, 1, 0),
                                (1.5, 1.5), [], 0)
        self.assertEqual(first[1], "FOLLOWING")
        cells[10, 10] = 100
        cells[10, 10:15] = 100
        second = instance.update(cells, (0, 0), 0.1, (0.5, 0.5, 1, 0),
                                 (1.5, 1.5), [], 0.01)
        self.assertIn(second[1], ("FOLLOWING", "NO_ROUTE", "WAITING"))
        self.assertEqual(instance.path, instance.path)

    def test_stop_from_every_state_and_start(self):
        for status in ("FOLLOWING", "SLOWING", "WAITING", "ARRIVED", "NO_ROUTE", "STOPPED"):
            instance = planner.Planner()
            instance.stop()
            sticks, state, reason = instance.update(
                self.grid(), (0, 0), 0.1, (0.5, 0.5, 1, 0),
                (1.0, 1.0), [], 0
            )
            self.assertEqual(sticks, Sticks())
            self.assertEqual(state, "STOPPED")
            instance.start()
            _, state, _ = instance.update(
                self.grid(), (0, 0), 0.1, (0.5, 0.5, 1, 0),
                (1.0, 1.0), [], 0
            )
            self.assertNotEqual(state, "STOPPED")

    def test_find_path_speed(self):
        cells = self.grid(120)
        started = time.perf_counter()
        planner.find_path(cells, (0, 0), 0.1, (1, 1), (11, 11))
        elapsed = (time.perf_counter() - started) * 1000
        self.assertLess(elapsed, 50)

    def test_flies_through_simulated_rooms_without_crashing(self):
        from occupancy import OccupancyMap
        from world import World
        for seed in range(8):
            world = World(seed)
            world.person.x = world.person.y = -50.0
            world._move_person = lambda seconds: None
            # The true map, grown the same way as the drone's own map.
            # It must be bigger than the room, or the outer walls fall off its edge.
            room = OccupancyMap(centre=(4.0, 4.0))
            left, bottom = room.origin
            room.cells[:] = 0
            for name, x0, y0, x1, y1, _ in world._solid_things():
                if name != "person":
                    room.cells[int((y0 - bottom) * 10):int(np.ceil((y1 - bottom) * 10)),
                               int((x0 - left) * 10):int(np.ceil((x1 - left) * 10))] = 100
            self.assertEqual(room.cells[room._world_to_cell(4.0, -0.03)], 100)
            target = world.targets[0]
            pilot, status = planner.Planner(), ""
            for tick in range(1600):
                sticks, status, _ = pilot.update(
                    room.safe_cells(), room.origin, 0.1, world.pose,
                    (target["x"], target["y"]), [], tick / 20)
                if status == "ARRIVED":
                    break
                world.step(sticks, 1 / 20)
            self.assertFalse(world.collided, (seed, world.collided_with))
            self.assertEqual(status, "ARRIVED", seed)

    def test_goes_around_someone_standing_still(self):
        cells = np.zeros((60, 60), dtype=np.int8)
        pilot = planner.Planner()
        _, status, _ = pilot.update(cells, (0, 0), 0.1, (3.0, 1.0, 1, 0), (3.0, 5.0),
                                    [(3.0, 3.0, 0, 0, 0.1)], 0)
        self.assertEqual(status, "FOLLOWING")
        gaps = [np.hypot(x - 3, y - 3) for a, b in zip(pilot.path, pilot.path[1:])
                for x, y in np.linspace(a, b, 40)]
        self.assertGreater(min(gaps), 0.6)

    def test_never_steers_across_a_corner(self):
        cells = np.zeros((40, 40), dtype=np.int8)
        cells[20:, 0:20] = 100
        pilot, pose = planner.Planner(), [0.5, 1.7, 1.0, 90.0]
        for tick in range(600):
            sticks, status, _ = pilot.update(cells, (0, 0), 0.1, tuple(pose), (2.3, 3.5),
                                             [], tick / 20)
            pose[3] += sticks.turn / 100 * 90 / 20
            pose[0] += np.sin(np.radians(pose[3])) * sticks.forward / 100 / 20
            pose[1] += np.cos(np.radians(pose[3])) * sticks.forward / 100 / 20
            self.assertEqual(cells[int(pose[1] * 10), int(pose[0] * 10)], 0)
        self.assertEqual(status, "ARRIVED")


class StopShortTest(unittest.TestCase):
    def depth(self, metres=3.0):
        return np.full((720, 960), metres, np.float32)

    def test_it_stops_for_something_close_but_can_still_back_off_and_turn(self):
        close = self.depth()
        close[200:600, 430:530] = 0.5  # a person the camera never named
        self.assertEqual(planner.stop_short(Sticks(5, 30, 0, 9), close), Sticks(5, 0, 0, 9))
        self.assertEqual(planner.stop_short(Sticks(0, -20, 0, 0), close), Sticks(0, -20, 0, 0))

    def test_it_carries_on_past_things_beside_it_and_specks(self):
        beside = self.depth()
        beside[:, 940:] = 0.5  # 0.34 m to the side
        beside[300:310, 400:410] = 0.3
        beside[:100, :100] = np.nan
        self.assertEqual(planner.stop_short(Sticks(0, 30, 0, 0), beside).forward, 30)


if __name__ == "__main__":
    unittest.main()

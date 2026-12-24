import sys
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from occupancy import OccupancyMap


class OccupancyTest(unittest.TestCase):
    def flat_wall(self, heading=0, distance=2.0):
        depth = np.full((720, 960), np.nan, dtype=np.float32)
        depth[:, 480] = distance
        depth[330:390, 480] = distance
        return depth

    def assert_wall_near(self, occupancy, pose, distance=2.0):
        x, y, _, heading = pose
        heading_rad = np.radians(heading)
        expected_x = x + np.sin(heading_rad) * distance
        expected_y = y + np.cos(heading_rad) * distance
        blocked = np.argwhere(occupancy.cells == 100)
        self.assertTrue(len(blocked))
        world = np.array([
            [
                occupancy.origin[0] + (column + 0.5) * occupancy.cell_size,
                occupancy.origin[1] + (row + 0.5) * occupancy.cell_size,
            ]
            for row, column in blocked
        ])
        nearest = np.min(np.linalg.norm(world - [expected_x, expected_y], axis=1))
        self.assertLess(nearest, 0.15)

    def test_flat_wall_at_four_headings(self):
        for heading in (0, 45, 90, 180):
            with self.subTest(heading=heading):
                occupancy = OccupancyMap()
                pose = (0.0, 0.0, 1.0, heading)
                for look in range(2):
                    occupancy.add_depth(self.flat_wall(heading), pose, look)
                self.assert_wall_near(occupancy, pose)

    def test_nothing_behind_wall_becomes_free(self):
        occupancy = OccupancyMap()
        occupancy.add_depth(self.flat_wall(), (0, 0, 1, 0), 0)
        occupancy.add_depth(self.flat_wall(), (0, 0, 1, 0), 1)
        behind_row = occupancy._world_to_cell(0, 3.0)[0]
        wall_row = occupancy._world_to_cell(0, 2.0)[0]
        wall_column = occupancy._world_to_cell(0, 2.0)[1]
        self.assertEqual(occupancy.cells[behind_row, wall_column], -1)
        self.assertNotEqual(occupancy.cells[behind_row, wall_column], 0)

    def test_all_nan_changes_nothing(self):
        occupancy = OccupancyMap()
        before = occupancy.cells.copy()
        occupancy.add_depth(
            np.full((720, 960), np.nan, dtype=np.float32),
            (0, 0, 1, 0),
            0,
        )
        np.testing.assert_array_equal(occupancy.cells, before)

    def test_one_noisy_frame_does_not_make_wall(self):
        occupancy = OccupancyMap()
        depth = np.full((720, 960), np.nan, dtype=np.float32)
        depth[350:370, 470:490] = 2.0
        occupancy.add_depth(depth, (0, 0, 1, 0), 0)
        self.assertNotIn(100, occupancy.cells)

    def test_moved_box_can_be_cleared(self):
        occupancy = OccupancyMap()
        for now in range(2):
            occupancy.add_depth(self.flat_wall(), (0, 0, 1, 0), now)
        wall = np.argwhere(occupancy.cells == 100)
        self.assertTrue(len(wall))

        empty = np.full((720, 960), np.nan, dtype=np.float32)
        empty[:] = 5.0
        for now in range(2, 14):
            occupancy.add_depth(empty, (0, 0, 1, 0), now)
        for row, column in wall:
            self.assertNotEqual(int(occupancy.cells[row, column]), 100)

    def test_outside_map_does_not_crash(self):
        occupancy = OccupancyMap()
        occupancy.add_depth(self.flat_wall(), (100, 100, 1, 0), 0)
        occupancy.forget(100)

    def test_safe_cells_never_exposes_extra_free(self):
        occupancy = OccupancyMap()
        wall = np.full((720, 960), 2.0, dtype=np.float32)
        for now in range(4):
            occupancy.add_depth(wall, (0, 0, 1, 0), now)
        safe = occupancy.safe_cells()
        self.assertTrue((occupancy.cells == 0).any())
        self.assertTrue(np.all(occupancy.cells[safe == 0] == 0))
        self.assertLess((safe == 0).sum(), (occupancy.cells == 0).sum())
        rows, columns = np.where(safe == 0)
        walls = np.argwhere(occupancy.cells == 100)
        for row, column in zip(rows, columns):
            gap = np.hypot(*(walls - (row, column)).T).min() * 0.1
            self.assertGreater(gap, 0.35)

    def test_forgetting_a_wall_keeps_free_space(self):
        occupancy = OccupancyMap()
        wall = np.full((720, 960), 2.0, dtype=np.float32)
        for now in range(4):
            occupancy.add_depth(wall, (0, 0, 1, 0), now)
        free, blocked = occupancy.cells == 0, occupancy.cells == 100
        for now in range(4, 100):
            occupancy.forget(now)
        np.testing.assert_array_equal(occupancy.cells == 0, free)
        self.assertTrue(np.all(occupancy.cells[blocked] == -1))

    def test_table_edge_just_below_the_drone_is_seen(self):
        occupancy = OccupancyMap()
        depth = np.full((720, 960), 4.0, dtype=np.float32)
        depth[450:] = 1.0  # starts 13 cm below the drone
        for now in range(3):
            occupancy.add_depth(depth, (0, 0, 1.2, 0), now)
        self.assertTrue((occupancy.cells[70, 55:65] == 100).all())

    def test_floor_is_not_a_wall(self):
        occupancy = OccupancyMap()
        rows = np.arange(720)[:, None] - 359.5
        depth = np.where(rows > 0, 1.0 * 686 / np.abs(rows), 8.0)
        depth = np.broadcast_to(np.minimum(depth, 8.0), (720, 960))
        for now in range(4):
            occupancy.add_depth(depth, (0, -5, 1.0, 0), now)
        self.assertNotIn(100, occupancy.cells)

    def test_far_wall_frees_the_whole_view(self):
        occupancy = OccupancyMap()
        for now in range(4):
            occupancy.add_depth(np.full((720, 960), 9.0, np.float32), (0, -5, 1.2, 0), now)
        columns = np.where(occupancy.cells[57] == 0)[0]
        self.assertAlmostEqual((columns.max() - columns.min()) / 10, 6.6, delta=0.4)

    def test_something_new_in_a_free_space_is_noticed_quickly(self):
        occupancy = OccupancyMap()
        for now in range(50):
            occupancy.add_depth(np.full((720, 960), 5.5, np.float32), (0, 0, 1.2, 0), now)
        for now in range(50, 54):
            occupancy.add_depth(np.full((720, 960), 1.5, np.float32), (0, 0, 1.2, 0), now)
        self.assertEqual(occupancy.cells[75, 60], 100)

    def test_someone_walking_past_leaves_no_walls(self):
        empty = np.full((720, 960), 4.0, dtype=np.float32)
        for hidden in (True, False):
            occupancy = OccupancyMap()
            for step in range(40):
                depth, box = empty.copy(), (100 + step * 18, 100, 120, 600)
                depth[100:700, box[0]:box[0] + 120] = 2.0
                occupancy.add_depth(depth, (0, 0, 1.2, 0), step, [box] if hidden else [])
            ghosts = (occupancy.cells[75:84] == 100).sum()
            self.assertEqual(ghosts == 0, hidden)

    def test_frontiers_are_free_cells(self):
        occupancy = OccupancyMap()
        for now in range(4):
            occupancy.add_depth(np.full((720, 960), 3.0, np.float32), (0, 0, 1.2, 0), now)
        self.assertTrue(occupancy.frontiers())
        for x, y, _ in occupancy.frontiers():
            self.assertEqual(occupancy.cells[occupancy._world_to_cell(x, y)], 0)

    def test_cells_are_int8_and_origin_is_centered(self):
        occupancy = OccupancyMap(size=12, cell_size=0.1)
        self.assertEqual(occupancy.cells.dtype, np.int8)
        self.assertEqual(occupancy.origin, (-6.0, -6.0))
        self.assertEqual(occupancy.cells.shape, (120, 120))

    def test_speed_at_camera_resolution(self):
        occupancy = OccupancyMap()
        depth = np.full((720, 960), 2.0, dtype=np.float32)
        started = time.perf_counter()
        occupancy.add_depth(depth, (0, 0, 1, 0), 0)
        elapsed = time.perf_counter() - started
        self.assertLess(elapsed, 0.030)


if __name__ == "__main__":
    unittest.main()

import math
import sys
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from follow import Sticks
from world import World


class WorldTest(unittest.TestCase):
    def test_heading_zero_moves_along_plus_y(self):
        world = World(1)
        world.pose = (1.0, 1.0, 1.2, 0)
        world.step(Sticks(forward=100), 0.5)
        x, y, _, _ = world.pose
        self.assertAlmostEqual(x, 1.0, delta=0.001)
        self.assertGreater(y, 1.0)

    def test_heading_ninety_moves_along_plus_x(self):
        world = World(1)
        world.pose = (1.0, 1.0, 1.2, 90)
        world.step(Sticks(forward=100), 0.5)
        x, y, _, _ = world.pose
        self.assertGreater(x, 1.0)
        self.assertAlmostEqual(y, 1.0, delta=0.001)

    def test_wall_two_metres_ahead_reads_two_metres(self):
        world = World(2)
        world.pose = (1.0, 1.0, 1.2, 0)
        world.walls = list(world.outer_walls) + [(0.0, 3.0, 8.0, 0.1)]
        depth = world.depth_picture(noise=False)
        self.assertAlmostEqual(float(depth[360, 480]), 2.0, delta=0.05)

    def test_one_second_step_does_not_pass_through_wall(self):
        world = World(3)
        world.pose = (1.0, 1.0, 1.2, 0)
        world.walls = list(world.outer_walls) + [(0.0, 2.0, 8.0, 0.1)]
        world.step(Sticks(forward=100), 1.0)
        self.assertLess(world.pose[1], 2.0)
        self.assertTrue(world.collided)

    def test_same_seed_has_same_room(self):
        first = World(123)
        second = World(123)
        self.assertEqual(first.pose, second.pose)
        self.assertEqual(first.walls, second.walls)
        self.assertEqual(first.targets, second.targets)

    def test_every_target_has_a_wide_route(self):
        for seed in range(50):
            world = World(seed)
            self.assertTrue(world._targets_reachable(), seed)
            self.assertTrue(world.boxes, seed)

    def test_a_sealed_off_target_is_noticed(self):
        world = World(1)
        world.walls = list(world.outer_walls) + [(4.0, 0.0, 0.1, 8.0)]
        world.boxes = []
        world.targets[0].update(x=6.0, y=6.0)
        self.assertFalse(world._targets_reachable())

    def empty_room(self, pose=(4.0, 1.0, 1.2, 0)):
        world = World(1)
        world.walls, world.boxes, world.targets = list(world.outer_walls), [], []
        world.person.x = world.person.y = 7.5
        world.pose = pose
        return world

    def test_flat_wall_reads_the_same_at_the_edges(self):
        world = self.empty_room()
        world.walls.append((0.0, 3.0, 8.0, 0.1))
        middle_row = world.depth_picture(noise=False)[360]
        np.testing.assert_allclose(middle_row, 2.0, atol=0.01)

    def test_low_box_shows_the_wall_above_it(self):
        world = self.empty_room()
        world.walls.append((0.0, 5.0, 8.0, 0.1))
        world.boxes = [dict(x=3.5, y=3.0, width=1.0, depth=1.0, height=0.6)]
        column = world.depth_picture(noise=False)[:, 480]
        self.assertAlmostEqual(float(column[360]), 4.0, delta=0.05)
        self.assertAlmostEqual(float(column[620]), 2.0, delta=0.05)

    def test_flies_over_low_boxes_but_not_tall_ones(self):
        for height, crashes in ((0.5, False), (1.3, True)):
            world = self.empty_room()
            world.boxes = [dict(x=3.5, y=2.0, width=1.0, depth=0.5, height=height)]
            world.step(Sticks(forward=100), 2.5)
            self.assertEqual(world.collided, crashes)

    def test_sighting_cut_off_by_the_picture_edge(self):
        world = self.empty_room()
        # 2 m ahead and 1.4 m left: its middle is right on the left edge.
        world.targets = [dict(name="x", x=4 - 1.4, y=3.0, width=0.4, height=0.4,
                              center_height=1.2)]
        left, _, width, _ = world.sightings()[0][1]
        self.assertEqual(left, 0)
        # Up to its far right corner, 1.2 m left and 2.2 m ahead.
        self.assertAlmostEqual(width, 480 - 1.2 / 2.2 * 686, delta=3)

    def test_a_box_fits_what_the_depth_picture_draws(self):
        world = self.empty_room()
        world.targets = [dict(name="x", x=4.6, y=3.5, width=0.45, height=0.55,
                              center_height=0.65)]
        empty = self.empty_room().depth_picture(noise=False)
        rows, columns = np.where(world.depth_picture(noise=False) < empty - 0.01)
        left, top, width, _ = world.sightings()[0][1]
        self.assertAlmostEqual(left, columns.min(), delta=2)
        self.assertAlmostEqual(left + width, columns.max() + 1, delta=2)
        self.assertAlmostEqual(top, rows.min(), delta=15)

    def test_only_sees_what_a_camera_could(self):
        def thing(name, x, y, top=0.8):
            return dict(name=name, x=x, y=y, width=0.4, height=top - 0.3,
                        center_height=(top + 0.3) / 2)

        for others, y, seen in (([], 3.0, True),
                                ([], 1.9, False),  # below the bottom of the picture
                                ([thing("chair", 4.0, 2.4)], 3.0, True),  # it can see over it
                                ([thing("chair", 4.0, 2.4, 1.1)], 3.0, False),  # but not this
                                ([thing("chair", 4.3, 2.4)], 3.0, True)):  # partly behind it
            world = self.empty_room()
            world.targets = [thing("bag", 4.0, y), *others]
            names = [name for name, _, _ in world.sightings()]
            self.assertEqual("bag" in names, seen, (y, others))

    def test_looking_does_not_change_the_world(self):
        first, second = World(5), World(5)
        for _ in range(50):
            first.step(Sticks(), 0.1)
            first.sightings(false_probability=0.5)
            second.step(Sticks(), 0.1)
        self.assertEqual(first.person.position, second.person.position)

    def test_person_does_not_walk_into_the_drone(self):
        for seed in range(10):
            world = World(seed)
            for _ in range(600):
                world.step(Sticks(), 0.1)
            self.assertFalse(world.collided, seed)

    def test_hidden_target_is_not_seen(self):
        world = World(7)
        world.pose = (1.0, 1.0, 1.2, 0)
        target = world.targets[0]
        target["x"], target["y"] = 1.0, 5.0
        world.walls = list(world.outer_walls) + [(0.0, 3.0, 8.0, 0.1)]
        names = [item[0] for item in world.sightings()]
        self.assertNotIn(target["name"], names)

    def test_depth_picture_shape_and_speed(self):
        world = World(11)
        start = time.perf_counter()
        depth = world.depth_picture(noise=True)
        elapsed = time.perf_counter() - start
        self.assertEqual(depth.shape, (720, 960))
        self.assertLess(elapsed, 0.030)

    def test_the_person_never_starts_inside_something_or_beside_the_drone(self):
        for seed in range(200):
            room = World(seed)
            self.assertTrue(room._point_free_person(room.person.x, room.person.y), seed)
            self.assertGreater(math.dist(room.person.position, room.pose[:2]), 1.0, seed)


if __name__ == "__main__":
    unittest.main()

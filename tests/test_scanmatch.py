import math
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from scanmatch import WallMatcher
from world import World


def empty_world(seed):
    world = World(seed)
    world.person.x = world.person.y = -50.0
    return world


class WallMatcherTest(unittest.TestCase):
    def test_a_wrong_position_is_pulled_back(self):
        before, after = [], []
        for seed in range(8):
            for heading in (0, 45, 90):
                world, matcher = empty_world(seed), WallMatcher()
                world.pose = (1.0, 1.0, 1.2, heading)
                matcher.correct(world.depth_picture(), world.pose)
                off = np.array((0.15, -0.1, 3.0))
                wrong = (1.0 + off[0], 1.0 + off[1], 1.2, heading + off[2])
                for _ in range(20):
                    fixed = matcher.correct(world.depth_picture(), wrong)
                before.append(math.hypot(*off[:2]))
                after.append(math.dist(fixed[:2], (1.0, 1.0)))
        self.assertLess(np.mean(after), np.mean(before) / 2)

    def test_standing_still_does_not_creep(self):
        # Matching the map grid failed this: it walked away by itself.
        world, matcher = empty_world(3), WallMatcher()
        world.pose = (1.0, 1.0, 1.2, 45)
        for _ in range(300):
            fixed = matcher.correct(world.depth_picture(), world.pose)
        self.assertLess(math.dist(fixed[:2], (1.0, 1.0)), 0.05)
        self.assertEqual(len(matcher.views), 1)

    def test_a_plain_wall_only_corrects_towards_it(self):
        world, matcher = empty_world(1), WallMatcher()
        world.walls, world.boxes, world.targets = [(-20.0, 3.0, 40.0, 0.1)], [], []
        world.pose = (4.0, 1.0, 1.2, 0)
        matcher.correct(world.depth_picture(), world.pose)
        for _ in range(40):  # 4 seconds of pictures
            x, y, _, _ = matcher.correct(world.depth_picture(), (4.2, 1.15, 1.2, 0))
        self.assertAlmostEqual(y, 1.0, delta=0.04)
        self.assertAlmostEqual(x, 4.2, delta=0.05)  # it can't know, so it leaves this alone

    def test_one_bad_match_cannot_throw_it_off(self):
        world, matcher = empty_world(3), WallMatcher()
        world.pose = (1.0, 1.0, 1.2, 45)
        matcher.correct(world.depth_picture(), world.pose)
        with mock.patch.object(matcher, "_line_up", return_value=(np.array((0.5, 0, 12.0)), 0)):
            x, _, _, heading = matcher.correct(world.depth_picture(), world.pose)
        self.assertLess(x - 1.0, 0.06)
        self.assertLess(heading - 45, 1.5)

    def test_nothing_to_go_on_changes_nothing(self):
        matcher, pose = WallMatcher(), (1.0, 2.0, 1.0, 30.0)
        self.assertEqual(matcher.correct(np.full((720, 960), np.nan, np.float32), pose), pose)
        self.assertEqual(matcher.correct(np.full((720, 960), 9.0, np.float32), pose), pose)
        nan = float("nan")
        matcher.correct(np.full((720, 960), 2.0, np.float32), (nan, 0, 0, 0))
        self.assertTrue(np.isfinite(matcher.fix).all())


if __name__ == "__main__":
    unittest.main()

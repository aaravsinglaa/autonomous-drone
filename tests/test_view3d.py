import sys
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
import view3d
from view3d import View3D


def thing(name, x, y, **more):
    return dict(dict(id=1, name=name, x=x, y=y, x_speed=0, y_speed=0, uncertainty=0.05,
                     confirmed=True), **more)


class View3DTest(unittest.TestCase):
    def changed(self, things, pose=(0, 0, 1.0, 0), **more):
        """Which pixels are different because of these things."""
        plain = View3D().draw(dict(time=0, pose=pose, **more))
        full = View3D().draw(dict(time=0, pose=pose, things=things, **more))
        return np.abs(full.astype(int) - plain).max(axis=2) > 12

    def test_ahead_is_in_the_middle_and_right_is_on_the_right(self):
        for heading, ahead, right in ((0, (0, 1), (1, 0)), (90, (1, 0), (0, -1)),
                                      (180, (0, -1), (-1, 0)), (270, (-1, 0), (0, 1))):
            pose = (2.0, 3.0, 1.0, heading)
            for side, low, high in ((0, 600, 680), (1.5, 760, 1200), (-1.5, 80, 520)):
                x = 2.0 + 4 * ahead[0] + side * right[0]
                y = 3.0 + 4 * ahead[1] + side * right[1]
                columns = np.where(self.changed([thing("person", x, y)], pose))[1]
                self.assertTrue(low < np.median(columns) < high, (heading, side))

    def test_nearer_looks_bigger_and_hides_what_is_behind(self):
        near = self.changed([thing("person", 0, 2.5)])
        far = self.changed([thing("person", 0, 6)])
        self.assertGreater(near.sum(), 1.5 * far.sum())
        car = [thing("car", 0, 3.5, id=2)]
        view = View3D().draw(dict(time=0, pose=(0, 0, 1, 0), things=car))
        both = View3D().draw(dict(time=0, pose=(0, 0, 1, 0),
                                  things=car + [thing("bottle", 0, 7)]))
        self.assertLess((np.abs(view.astype(int) - both).max(axis=2) > 12).sum(), 60)

    def test_things_behind_the_camera_are_not_drawn(self):
        self.assertEqual(self.changed([thing("car", 0, -12)]).sum(), 0)

    def test_walls_around_the_drone_do_not_fill_the_room(self):
        cells = np.zeros((40, 40), np.int8)
        cells[0] = cells[-1] = cells[:, 0] = cells[:, -1] = 100
        room = dict(cells=cells, origin=(-2.0, -2.0), cell_size=0.1)
        view = View3D()
        picture = view.draw(dict(time=0, pose=(0, 0, 1.0, 0), **room))
        self.assertGreater(len(view._walls), 10)
        spot = view.project((0.0, 0.8, 0.0))  # open floor in front of the drone
        self.assertLess(picture[int(spot[1]), int(spot[0])].max(), 110)
        view.set_camera("top")
        view.draw(dict(time=0, pose=(0, 0, 1.0, 0), **room))

    def test_unknown_space_is_darker_than_free_space(self):
        cells = np.full((60, 60), -1, np.int8)
        cells[:, :30] = 0
        view = View3D()
        picture = view.draw(dict(time=0, pose=(0, 0, 1.0, 0), cells=cells,
                                 origin=(-3.0, -3.0), cell_size=0.1))
        free, unknown = (view.project((x, 1.4, 0)) for x in (-1.4, 1.4))
        self.assertGreater(int(picture[int(free[1]), int(free[0])].max()),
                           int(picture[int(unknown[1]), int(unknown[0])].max()) + 8)

    def test_turning_past_360_is_smooth(self):
        view = View3D()
        view.draw(dict(time=0.0, pose=(0, 0, 1, 358)))
        view.draw(dict(time=0.1, pose=(0, 0, 1, 2)))
        self.assertTrue(358 <= view._pose[3] <= 362)

    def test_movement_glides_but_never_between_two_ids(self):
        view = View3D()
        view.draw(dict(time=0.0, things=[thing("person", 0, 3)]))
        view.draw(dict(time=0.05, things=[thing("person", 1, 3)]))
        self.assertTrue(0 < list(view._things.values())[0]["x"] < 1)
        view.draw(dict(time=0.1, things=[thing("person", 3, 3, id=2)]))
        self.assertEqual(max(shown["x"] for shown in view._things.values()), 3)

    def test_old_scene_says_so(self):
        scene = dict(time=5.0, pose=(0, 0, 1, 0))
        fresh, old = View3D().draw(scene, now=5.2), View3D().draw(scene, now=7.0)
        self.assertLess(old.mean(), fresh.mean() / 2)

    def test_nothing_and_nonsense_do_not_crash(self):
        nan = float("nan")
        for scene in (None, {}, dict(pose=(nan, 0, 0, 0)), dict(things=[None, {}, thing("x", nan, 1)]),
                      dict(path=[(nan, 1), (1, 1)], things="no", cells=[1], battery="x"),
                      dict(things=[thing("person", 0, 0, uncertainty=nan)], path=[(0, 0), (0, 0)])):
            self.assertEqual(View3D().draw(scene).shape, (720, 1280, 3))

    def test_same_scene_gives_the_same_picture(self):
        scene = view3d.street(3.0)
        np.testing.assert_array_equal(View3D().draw(scene), View3D().draw(scene))

    def test_every_shape_draws_and_it_is_fast_enough(self):
        for name in view3d.SHAPES:
            self.assertGreater(self.changed([thing(name, 0, 3)]).sum(), 30, name)
        view = View3D()
        view.draw(view3d.street(0))
        started = time.perf_counter()
        for tick in range(20):
            view.draw(view3d.street(1 + tick / 20))
        self.assertLess((time.perf_counter() - started) / 20, 0.2)


if __name__ == "__main__":
    unittest.main()

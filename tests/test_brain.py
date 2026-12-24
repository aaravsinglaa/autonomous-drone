"""Run with:  python -m unittest discover tests"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import brain as b

W, H = 960, 540
CENTRED = (408, 144, 144, 144)
RIGHT = (780, 144, 144, 144)
CLOSE = (340, 80, 280, 280)


class BrainTest(unittest.TestCase):
    def setUp(self):
        self.brain = b.Brain()
        self.brain.take_off(0)

    def test_only_take_off_starts_the_drone(self):
        brain = b.Brain()
        for name in ("follow", "come back", "spin", "stop", "land", "land on hand"):
            brain.command(name, 1)
            self.assertEqual(brain.mode, b.LANDED)
            self.assertEqual(brain.update(RIGHT, W, H, 1), b.Sticks())

    def test_follow_turns_towards_the_face(self):
        self.brain.command("follow", 1)
        self.assertGreater(self.brain.update(RIGHT, W, H, 1.1).turn, 0)
        self.assertEqual(self.brain.update(CENTRED, W, H, 1.2), b.Sticks())

    def test_lost_face_hovers(self):
        self.brain.command("follow", 1)
        self.assertEqual(self.brain.update(None, W, H, 2), b.Sticks())
        self.assertEqual(self.brain.mode, b.FOLLOW)
        self.brain.update(None, W, H, 5)
        self.assertEqual(self.brain.mode, b.HOVER)

    def test_stop_ends_everything_except_landing(self):
        for name in ("follow", "come back", "spin", "land on hand"):
            self.brain.command(name, 1)
            self.brain.command("stop", 2)
            self.assertEqual(self.brain.mode, b.HOVER)
        self.brain.command("land", 3)
        for name in ("stop", "follow", "spin"):
            self.brain.command(name, 3.5)
            self.assertEqual(self.brain.mode, b.LANDING)
        self.brain.update(RIGHT, W, H, 9)
        self.assertEqual(self.brain.mode, b.LANDED)

    def test_come_back_moves_closer_then_hovers(self):
        self.brain.command("come back", 1)
        self.assertGreater(self.brain.update(CENTRED, W, H, 1.1).forward, 0)
        self.brain.update(CLOSE, W, H, 2)
        self.assertEqual(self.brain.mode, b.HOVER)

    def test_spin_returns_to_following(self):
        self.brain.command("follow", 1)
        self.brain.command("spin", 2)
        self.assertEqual(self.brain.update(RIGHT, W, H, 3).turn, 100)
        self.brain.update(RIGHT, W, H, 6.5)
        self.assertEqual(self.brain.mode, b.FOLLOW)

    def test_held_sign_counts_once(self):
        photos = 0
        for frame in range(30):
            self.brain.gesture("photo", frame / 30)
            photos += self.brain.take_photo()
        self.assertEqual(photos, 1)
        self.brain.gesture(None, 2)
        self.brain.gesture("photo", 3)
        self.assertTrue(self.brain.take_photo())

    def hold(self, name, start, end):
        now, acted = start, 0
        while now < end:
            acted += self.brain.gesture(name, now) is not None
            now += 0.05
        return acted

    def test_fist_must_be_held_to_land(self):
        self.assertEqual(self.hold("land", 1, 5.5), 0)
        self.assertEqual(self.brain.mode, b.HOVER)
        self.hold(None, 5.5, 7)  # letting go starts the count again
        self.assertEqual(self.hold("land", 7, 11), 0)
        self.assertEqual(self.brain.mode, b.HOVER)
        self.assertEqual(self.hold("land", 11, 13), 1)
        self.assertEqual(self.brain.mode, b.LANDING)

    def test_flicker_does_not_restart_the_hold(self):
        self.hold("land", 1, 3)
        self.hold(None, 3, 3.3)
        self.assertEqual(self.hold("land", 3.3, 6.5), 1)

    def test_saying_land_is_instant(self):
        self.brain.command("land", 1)
        self.assertEqual(self.brain.mode, b.LANDING)


if __name__ == "__main__":
    unittest.main()

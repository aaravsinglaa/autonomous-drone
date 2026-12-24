import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from follow import Sticks
from safety import Safety


class SafetyTest(unittest.TestCase):
    def setUp(self):
        self.safety = Safety()

    def check(self, sticks=Sticks(), battery=100, height=100, last=0, now=0):
        return self.safety.check(sticks, battery, height, last, now)

    def test_battery_under_fifteen_lands(self):
        for battery in (14.9, 0):
            with self.subTest(battery=battery):
                self.safety.reset()
                sticks, action, reason = self.check(battery=battery)
                self.assertEqual(action, "land")
                self.assertEqual(sticks, Sticks())
                self.assertIn("15", reason)

    def test_battery_under_twenty_five_only_warns(self):
        sticks, action, reason = self.check(
            Sticks(sideways=10), battery=24.9
        )
        self.assertIsNone(action)
        self.assertIn("25", reason)
        self.assertEqual(sticks.sideways, 10)

    def test_battery_exactly_twenty_five_is_not_low(self):
        _, action, reason = self.check(battery=25)
        self.assertIsNone(action)
        self.assertNotIn("25", reason)

    def test_signal_for_one_second_hovers(self):
        sticks, action, reason = self.check(last=0, now=1)
        self.assertEqual(action, "hover")
        self.assertEqual(sticks, Sticks())
        self.assertIn("1 second", reason)

    def test_signal_for_five_seconds_lands_and_is_latched(self):
        sticks, action, reason = self.check(last=0, now=5)
        self.assertEqual(action, "land")
        self.assertEqual(sticks, Sticks())
        self.assertIn("5 seconds", reason)
        self.assertEqual(
            self.check(now=100),
            (Sticks(), "land", "Landing latched; call reset() to clear."),
        )

    def test_reset_clears_landing_latch(self):
        self.check(last=0, now=5)
        self.safety.reset()
        sticks, action, _ = self.check(last=100, now=100)
        self.assertIsNone(action)
        self.assertEqual(sticks, Sticks())

    def test_height_above_200_never_climbs(self):
        sticks, action, reason = self.check(
            Sticks(sideways=10, climb=30), height=200.1
        )
        self.assertIsNone(action)
        self.assertEqual(sticks.climb, 0)
        self.assertIn("200", reason)
        sticks, _, _ = self.check(Sticks(climb=-30), height=200)
        self.assertLessEqual(sticks.climb, 0)

    def test_height_exactly_200_allows_climb(self):
        sticks, _, _ = self.check(Sticks(climb=30), height=200)
        self.assertEqual(sticks.climb, 15)

    def test_height_above_250_sinks_slowly(self):
        sticks, action, reason = self.check(Sticks(climb=40), height=250.1)
        self.assertIsNone(action)
        self.assertLess(sticks.climb, 0)
        self.assertGreaterEqual(sticks.climb, -15)
        self.assertIn("250", reason)

    def test_height_exactly_250_never_climbs_but_does_not_sinks(self):
        sticks, _, _ = self.check(Sticks(climb=40), height=250)
        self.assertEqual(sticks.climb, 0)

    def test_every_stick_is_capped_at_40(self):
        for _ in range(5):
            sticks, _, _ = self.check(Sticks(100, -100, 100, -100))
        self.assertEqual(sticks, Sticks(40, -40, 40, -40))

    def test_sticks_build_up_gradually(self):
        sticks, _, _ = self.check(
            Sticks(sideways=100, forward=-100, climb=100, turn=-100)
        )
        self.assertEqual(
            sticks,
            Sticks(sideways=15, forward=-15, climb=15, turn=-15),
        )

    def test_stick_change_is_limited_to_15(self):
        seen = [self.check(Sticks(sideways=40))[0].sideways for _ in range(4)]
        self.assertEqual(seen, [15, 30, 40, 40])

    def test_changing_direction_stops_the_old_one_at_once(self):
        for _ in range(4):
            self.check(Sticks(forward=40))
        self.assertEqual(self.check(Sticks(forward=-40))[0].forward, -15)

    def test_never_climbs_above_250_even_after_a_jump(self):
        for _ in range(4):
            self.check(Sticks(climb=40), height=190)
        self.assertEqual(self.check(Sticks(climb=40), height=260)[0].climb, -10)

    def test_stopping_is_instant(self):
        self.check(Sticks(sideways=40, forward=40, climb=40, turn=40))
        sticks, _, _ = self.check(Sticks())
        self.assertEqual(sticks, Sticks())

    def test_missing_or_impossible_battery_hovers(self):
        for battery in (None, -1, 101, float("nan"), float("inf")):
            with self.subTest(battery=battery):
                sticks, action, reason = self.check(
                    Sticks(sideways=40), battery=battery
                )
                self.assertEqual(action, "hover")
                self.assertEqual(sticks, Sticks())
                self.assertIn("battery", reason)

    def test_missing_or_impossible_height_hovers(self):
        for height in (None, -1, float("nan"), float("inf")):
            with self.subTest(height=height):
                sticks, action, reason = self.check(
                    Sticks(climb=40), height=height
                )
                self.assertEqual(action, "hover")
                self.assertEqual(sticks, Sticks())
                self.assertIn("height", reason)

    def test_low_battery_and_lost_signal_two_problems(self):
        sticks, action, reason = self.check(
            Sticks(sideways=40), battery=20, last=0, now=5
        )
        self.assertEqual(sticks, Sticks())
        self.assertEqual(action, "land")
        self.assertIn("25", reason)
        self.assertIn("5 seconds", reason)

    def test_low_battery_and_high_height_two_problems(self):
        sticks, action, reason = self.check(
            Sticks(climb=40), battery=20, height=251
        )
        self.assertLess(sticks.climb, 0)
        self.assertIsNone(action)
        self.assertIn("25", reason)
        self.assertIn("250", reason)

    def test_two_bad_sensors_prefer_landing_or_hover(self):
        sticks, action, reason = self.check(
            battery=None, height=-1, last=0, now=5
        )
        self.assertEqual(sticks, Sticks())
        self.assertEqual(action, "land")
        self.assertIn("5 seconds", reason)

        self.safety.reset()
        sticks, action, reason = self.check(
            battery=None, height=-1, last=0, now=1
        )
        self.assertEqual(sticks, Sticks())
        self.assertEqual(action, "hover")
        self.assertIn("1 second", reason)


if __name__ == "__main__":
    unittest.main()

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from follow import Sticks
from mission import (
    APPROACH,
    ARRIVED,
    CONFIRM,
    FindMission,
    NOT_FOUND,
    SCAN,
    STOPPED,
)


W, H = 960, 540
CENTRED = (408, 144, 144, 144, 0.9)
RIGHT = (780, 144, 144, 144, 0.9)
CLOSE = (340, 80, 280, 280, 0.9)


class FindMissionTest(unittest.TestCase):
    def test_starts_scanning_and_turns_then_holds(self):
        mission = FindMission("dog")
        sticks, state, reason = mission.update(None, None, None, W, H, 0)
        self.assertEqual(state, SCAN)
        self.assertGreater(sticks.turn, 0)
        sticks, state, _ = mission.update(None, None, None, W, H, 1)
        self.assertEqual(state, SCAN)
        self.assertEqual(sticks, Sticks())
        sticks, state, _ = mission.update(None, 3, None, W, H, 3)
        self.assertEqual(state, SCAN)
        self.assertGreater(sticks.turn, 0)

    def test_waits_for_a_slow_finder_before_turning_on(self):
        mission = FindMission("dog")
        mission.update(None, None, None, W, H, 0)
        mission.update(None, 0, None, W, H, 1)
        self.assertEqual(mission.update(None, 0.5, None, W, H, 3.5)[0], Sticks())
        self.assertGreater(mission.update(None, 1.5, None, W, H, 3.6)[0].turn, 0)

    def test_false_and_old_sightings_do_not_confirm(self):
        mission = FindMission("dog")
        mission.update(None, None, None, W, H, 0)
        low_score = (408, 144, 144, 144, 0.1)
        mission.update(low_score, 0, None, W, H, 0)
        mission.update(CENTRED, -2.5, None, W, H, 0)
        self.assertEqual(mission.state, SCAN)
        mission.update(CENTRED, 0, None, W, H, 1)
        self.assertEqual(mission.state, CONFIRM)
        mission.update(CENTRED, 1, None, W, H, 4)
        self.assertEqual(mission.state, SCAN)

    def test_confirm_requires_three_agreeing_sightings(self):
        mission = FindMission("bottle")
        mission.update(CENTRED, 0, None, W, H, 0)
        self.assertEqual(mission.state, CONFIRM)
        mission.update(CENTRED, 0.5, None, W, H, 0.5)
        self.assertEqual(mission.state, CONFIRM)
        mission.update(RIGHT, 1, None, W, H, 1)
        self.assertEqual(mission.state, CONFIRM)
        self.assertEqual(len(mission._confirm_sightings), 1)
        mission.update(CENTRED, 1.5, None, W, H, 1.5)
        mission.update(CENTRED, 2, None, W, H, 2)
        mission.update(CENTRED, 2.5, None, W, H, 2.5)
        self.assertEqual(mission.state, APPROACH)

    def test_lucky_guess_never_starts_approach(self):
        mission = FindMission("person")
        mission.update(CENTRED, 0, None, W, H, 0)
        mission.update(CENTRED, 0.1, None, W, H, 0.1)
        self.assertEqual(mission.state, CONFIRM)

    def test_approach_uses_steer_and_arrives_when_close_and_centred(self):
        mission = FindMission("person")
        mission.update(CENTRED, 0, None, W, H, 0)
        mission.update(CENTRED, 0.5, None, W, H, 0.5)
        mission.update(CENTRED, 1, None, W, H, 1)
        sticks, state, _ = mission.update(RIGHT, 2, 2, W, H, 2)
        self.assertEqual(state, APPROACH)
        self.assertGreater(sticks.turn, 0)
        sticks, state, reason = mission.update(CLOSE, 3, 2, W, H, 3)
        self.assertEqual(state, ARRIVED)
        self.assertEqual(sticks, Sticks())
        self.assertIn("confirm", reason)

    def approaching(self, name="person"):
        mission = FindMission(name)
        for now in (0, 0.5, 1):
            mission.update(CENTRED, now, 2, W, H, now)
        self.assertEqual(mission.state, APPROACH)
        return mission

    def test_never_moves_forward_when_blocked_or_unknown(self):
        for distance in (0.5, None, float("nan"), float("inf")):
            sticks, state, _ = self.approaching().update(CENTRED, 2, distance, W, H, 2)
            self.assertEqual(sticks.forward, 0)
            self.assertEqual(state, APPROACH)

    def test_carries_on_after_one_missing_distance(self):
        mission = self.approaching()
        mission.update(CENTRED, 1.5, None, W, H, 1.5)
        sticks, _, _ = mission.update(CENTRED, 2, 3, W, H, 2)
        self.assertGreater(sticks.forward, 0)

    def test_small_object_arrives_when_as_close_as_is_safe(self):
        mission = self.approaching("cup")
        small = (440, 180, 60, 60, 0.9)
        self.assertEqual(mission.update(small, 2, 0.9, W, H, 2)[1], APPROACH)
        self.assertEqual(mission.update(small, 3, 0.9, W, H, 3)[1], ARRIVED)

    def test_the_same_picture_only_counts_once(self):
        mission = FindMission("person")
        for frame in range(10):
            mission.update(CENTRED, 0, 2, W, H, frame * 0.05)
        self.assertEqual(mission.state, CONFIRM)

    def test_unconfirmed_sighting_goes_back_to_searching(self):
        mission = FindMission("person")
        mission.update(CENTRED, 0, 2, W, H, 0)
        _, state, _ = mission.update(None, None, 2, W, H, 3)
        self.assertEqual(state, SCAN)

    def test_lost_sighting_returns_to_scan_after_three_seconds(self):
        mission = FindMission("person")
        mission.update(CENTRED, 0, 2, W, H, 0)
        mission.update(CENTRED, 0.5, 2, W, H, 0.5)
        mission.update(CENTRED, 1, 2, W, H, 1)
        mission.update(CENTRED, 2, 2, W, H, 2)
        sticks, state, _ = mission.update(None, None, 2, W, H, 5)
        self.assertEqual(state, SCAN)
        self.assertGreater(sticks.turn, 0)

    def test_full_circle_reaches_not_found(self):
        mission = FindMission("cat")
        mission.update(None, None, None, W, H, 0)
        for segment in range(8):
            mission.update(None, None, None, W, H, 1 + segment * 3)
            mission.update(None, 3 + segment * 3, None, W, H, 3 + segment * 3)
        self.assertEqual(mission.state, NOT_FOUND)

    def test_three_minute_timeout(self):
        mission = FindMission("cat")
        mission.update(None, None, None, W, H, 0)
        sticks, state, reason = mission.update(
            None, None, None, W, H, 180
        )
        self.assertEqual(sticks, Sticks())
        self.assertEqual(state, NOT_FOUND)
        self.assertIn("three minutes", reason)

    def test_stop_is_instant_from_every_state(self):
        for setup in ("scan", "confirm", "approach", "arrived", "not_found"):
            mission = FindMission("person")
            if setup == "confirm":
                mission.update(CENTRED, 0, 2, W, H, 0)
            elif setup == "approach":
                mission.update(CENTRED, 0, 2, W, H, 0)
                mission.update(CENTRED, 0.5, 2, W, H, 0.5)
                mission.update(CENTRED, 1, 2, W, H, 1)
            elif setup == "arrived":
                mission.update(CENTRED, 0, 2, W, H, 0)
                mission.update(CENTRED, 0.5, 2, W, H, 0.5)
                mission.update(CENTRED, 1, 2, W, H, 1)
                mission.update(CLOSE, 2, 2, W, H, 2)
            elif setup == "not_found":
                mission.update(None, None, None, W, H, 0)
                mission.update(None, None, None, W, H, 180)
            sticks = mission.stop()
            _, state, reason = mission.update(
                RIGHT, 181, 2, W, H, 181
            )
            self.assertEqual(sticks, Sticks())
            self.assertEqual(state, STOPPED)
            self.assertIn("Stopped", reason)

    def test_whole_simulated_mission(self):
        mission = FindMission("dog")
        now = 0
        sticks, state, _ = mission.update(None, None, None, W, H, now)
        self.assertEqual(state, SCAN)
        now = 1
        mission.update(None, None, None, W, H, now)
        now = 2
        mission.update(CENTRED, now, 2, W, H, now)
        self.assertEqual(mission.state, CONFIRM)
        now = 2.5
        mission.update(CENTRED, now, 2, W, H, now)
        now = 3
        mission.update(CENTRED, now, 2, W, H, now)
        self.assertEqual(mission.state, APPROACH)
        now = 3.5
        mission.update(CLOSE, now, 2, W, H, now)
        self.assertEqual(mission.state, ARRIVED)


if __name__ == "__main__":
    unittest.main()

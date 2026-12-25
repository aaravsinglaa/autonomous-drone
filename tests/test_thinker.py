import math
import random
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from thinker import (
    ASK, CONFIRM, EXPLORE, FOLLOW, GO_TO, HOVER, LAND, LOOK_AROUND,
    RETURN, WAIT, Thinker, understand,
)


class UnderstandTest(unittest.TestCase):
    def test_supported_orders_and_variations(self):
        cases = [
            ("find the red backpack", "FIND red backpack"),
            ("please look for my keys", "FIND keys"),
            ("search for the dog", "FIND dog"),
            ("locate a bottle", "FIND bottle"),
            ("find my keys then come back", "FIND keys"),
            ("go look around", "EXPLORE"),
            ("look around the room", "EXPLORE"),
            ("follow me", "FOLLOW ME"),
            ("please follow me", "FOLLOW ME"),
            ("where did you last see the dog", "REMEMBER dog"),
            ("where was the backpack last seen", "REMEMBER backpack"),
            ("stop", "STOP"),
            ("please halt", "STOP"),
            ("land", "LAND"),
            ("touch down", "LAND"),
        ]
        for words, expected in cases:
            with self.subTest(words=words):
                plan = understand(words)
                self.assertEqual(plan[0], expected)

    def test_unclear_and_negated_orders_do_nothing(self):
        for words in ("", "make some toast", "maybe turn around",
                      "don't follow me", "do not follow me",
                      "never follow me"):
            with self.subTest(words=words):
                plan = understand(words)
                self.assertIn(plan[0], ("ASK",))

    def test_at_least_thirty_order_differences(self):
        orders = [
            "find the red backpack", "find a cup", "locate keys",
            "look for my keys", "search for the dog", "find the cat",
            "find bottle", "find chair", "find person", "find phone",
            "find laptop", "find red bag", "find black keys",
            "find keys then return", "find keys and come back",
            "go look around", "look around", "explore",
            "search the room", "follow me", "please follow me",
            "where did you last see dog", "where was keys last seen",
            "stop", "halt", "freeze", "land", "touch down",
            "do not follow me", "do something weird",
        ]
        self.assertGreaterEqual(len(orders), 30)
        for order in orders:
            with self.subTest(order=order):
                result = understand(order)
                self.assertIsInstance(result, list)


class MemoryAndPlanningTest(unittest.TestCase):
    def scene(self, now=0, pose=(0, 0, 0, 0), battery=100,
              things=None, cells=None):
        scene = {"time": now, "pose": pose, "battery": battery}
        if things is not None:
            scene["things"] = things
        if cells is not None:
            scene["cells"] = cells
            scene["origin"] = (-1, -1)
            scene["cell_size"] = 1
        return scene

    def test_memory_is_updated_and_remembers_before_explore(self):
        thinker = Thinker()
        thinker.give_order("find the red backpack", 0)
        scene = self.scene(0, things=[{
            "name": "red backpack", "x": 4, "y": 3,
            "confirmed": True, "uncertainty": 0.1,
        }])
        first = thinker.update(scene, 0)
        self.assertIn("red backpack", [name for name, _ in thinker.memory.items()])
        second = thinker.update(self.scene(1), 1)
        self.assertEqual(second.action, GO_TO)
        self.assertEqual(second.goal, (4.0, 3.0))

    def test_memory_for_two_minute_old_backpack_beats_new_explore(self):
        thinker = Thinker()
        thinker.memory.confirm("red backpack", (4, 3), 0, 0.9)
        thinker.give_order("find the red backpack", 120)
        decision = thinker.update(self.scene(120), 120)
        self.assertEqual(decision.action, GO_TO)
        self.assertEqual(decision.goal, (4.0, 3.0))

    def test_memory_decay_is_faster_for_people_and_animals(self):
        thinker = Thinker()
        thinker.memory.confirm("chair", (1, 1), 0, 0.9)
        thinker.memory.confirm("dog", (2, 2), 0, 0.9)
        thinker.memory.confirm("person", (3, 3), 0, 0.9)
        thinker.memory.decay(20)
        self.assertGreater(thinker.memory.get("chair").confidence,
                           thinker.memory.get("dog").confidence)
        self.assertGreater(thinker.memory.get("dog").confidence,
                           thinker.memory.get("person").confidence)

    def test_looking_where_item_is_gone_forgets_place(self):
        thinker = Thinker()
        thinker.memory.confirm("keys", (5, 5), 0, 0.9)
        scene = self.scene(2)
        scene["gone_at"] = (5, 5)
        thinker.update(scene, 2)
        self.assertIsNone(thinker.memory.get("keys"))

    def test_no_new_search_spot_is_visited_twice(self):
        thinker = Thinker()
        thinker.give_order("go look around", 0)
        visited = set()
        for now in range(20):
            decision = thinker.update(self.scene(now), now)
            if decision.goal:
                self.assertNotIn(decision.goal, visited)
                visited.add(decision.goal)

    def test_search_gives_up_when_area_is_exhausted(self):
        thinker = Thinker()
        thinker.give_order("find cat", 0)
        scene = self.scene(0, cells=np.zeros((2, 2), dtype=np.int8))
        for now in range(200):
            decision = thinker.update(scene, now)
        self.assertIn("Not found", decision.reason)

    def test_random_houses_never_freeze(self):
        rng = random.Random(12345)
        for seed in range(200):
            rng.seed(seed)
            thinker = Thinker()
            size = rng.randint(2, 8)
            grid = np.full((size, size), -1, dtype=np.int8)
            grid[1:-1, 1:-1] = 0
            thinker.give_order("find dog", 0)
            for now in range(200):
                scene = self.scene(now)
                scene["cells"] = grid
                scene["origin"] = (-size / 2, -size / 2)
                scene["cell_size"] = 1
                decision = thinker.update(scene, now)
                self.assertIn(decision.action,
                              ("LOOK_AROUND", "EXPLORE", "GO_TO", "CONFIRM",
                               "WAIT", "FOLLOW", "RETURN", "HOVER", "ASK",
                               "LAND"))


class InterruptionTest(unittest.TestCase):
    def scene(self, now=0, **extra):
        scene = {"time": now, "pose": (0, 0, 0, 0), "battery": 100}
        scene.update(extra)
        return scene

    def test_stop_is_instant_from_every_state(self):
        setups = ("fresh", "follow", "search", "memory", "land")
        for setup in setups:
            with self.subTest(setup=setup):
                thinker = Thinker()
                if setup == "follow":
                    thinker.give_order("follow me", 0)
                elif setup == "search":
                    thinker.give_order("find dog", 0)
                elif setup == "memory":
                    thinker.memory.confirm("dog", (2, 2), 0, 0.9)
                    thinker.give_order("find dog", 0)
                elif setup == "land":
                    thinker.give_order("land", 0)
                else:
                    thinker.give_order("go look around", 0)
                self.assertEqual(thinker.stop().action, HOVER)
                self.assertEqual(thinker.update(
                    self.scene(1), 1).action, HOVER)

    def test_stop_overrides_low_battery_and_other_interruptions(self):
        thinker = Thinker()
        thinker.give_order("find dog", 0)
        scene = self.scene(1, battery=10, person_too_close=True,
                           pose_uncertain=True)
        scene["stop"] = True
        self.assertEqual(thinker.update(scene, 1).action, HOVER)

    def test_low_battery_15_asks_for_landing(self):
        thinker = Thinker()
        thinker.give_order("find dog", 0)
        decision = thinker.update(self.scene(1, battery=15), 1)
        self.assertEqual(decision.action, ASK)
        self.assertIn("land", decision.reason.lower())

    def test_low_battery_30_returns_home(self):
        thinker = Thinker()
        thinker.give_order("find dog", 0)
        decision = thinker.update(self.scene(1, battery=30), 1)
        self.assertEqual(decision.action, RETURN)
        self.assertEqual(decision.goal, (0.0, 0.0))

    def test_location_then_person_close_priority(self):
        thinker = Thinker()
        thinker.give_order("follow me", 0)
        first = thinker.update(
            self.scene(1, pose_uncertain=True, person_too_close=True), 1)
        self.assertEqual(first.action, HOVER)
        second = thinker.update(
            self.scene(2, person_too_close=True), 2)
        self.assertEqual(second.action, HOVER)

    def test_person_moves_away_continues_old_plan(self):
        thinker = Thinker()
        thinker.give_order("follow me", 0)
        thinker.update(self.scene(1, person_too_close=True), 1)
        decision = thinker.update(self.scene(2), 2)
        self.assertEqual(decision.action, FOLLOW)

    def beside(self, thinker, place, start, seconds, name="person"):
        """What it decides at the end of someone being at place(t) for a while."""
        for tick in range(int(seconds * 5) + 1):
            now = start + tick / 5
            x, y = place(now)
            thing = dict(id=1, name=name, x=x, y=y, confirmed=True, last_seen=now)
            decision = thinker.update(self.scene(now, things=[thing]), now)
        return decision

    def test_goes_around_someone_who_stands_still(self):
        thinker = Thinker(home=(9.0, 9.0))
        thinker.give_order("come back", 0)
        # The position jumps about a little, as it does in flight.
        still = lambda now: (0.7 + 0.1 * math.sin(9 * now), 0.0)
        self.assertEqual(self.beside(thinker, still, 1, 4).action, HOVER)
        self.assertEqual(self.beside(thinker, still, 5, 2).action, RETURN)
        # One moment without seeing them isn't a new person.
        thinker.update(self.scene(9), 9)
        self.assertEqual(self.beside(thinker, still, 9.2, 0).action, RETURN)
        # They walk to the other side, so it waits again.
        self.assertEqual(self.beside(thinker, lambda now: (0.0, 0.7), 9.4, 1).action, HOVER)

    def test_keeps_waiting_for_someone_who_moves(self):
        thinker = Thinker(home=(9.0, 9.0))
        thinker.give_order("come back", 0)
        pacing = lambda now: (0.6 * math.sin(now), 0.6 * math.cos(now))
        self.assertEqual(self.beside(thinker, pacing, 1, 20).action, HOVER)

    def test_keeps_waiting_beside_the_person_it_follows(self):
        thinker = Thinker()
        thinker.give_order("follow me", 0)
        self.assertEqual(self.beside(thinker, lambda now: (0.7, 0.0), 1, 20).action, HOVER)

    def test_lost_target_then_recovery_continues_plan(self):
        thinker = Thinker()
        thinker.give_order("find dog", 0)
        thinker.update(self.scene(1, lost_target=True), 1)
        decision = thinker.update(self.scene(2, cells=np.zeros((9, 9), np.int8),
                                             origin=(-1, -1), cell_size=1), 2)
        self.assertIn(decision.action,
                      (LOOK_AROUND, GO_TO, CONFIRM, WAIT, EXPLORE))

    def test_all_decisions_are_logged_with_time(self):
        thinker = Thinker()
        thinker.give_order("go look around", 10)
        thinker.update(self.scene(11), 11)
        thinker.update(self.scene(12), 12)
        self.assertEqual(len(thinker.log), 2)  # the same decision twice is one entry
        self.assertEqual(thinker.log[0]["time"], 10)

    def test_explain_has_two_sentences(self):
        thinker = Thinker()
        thinker.give_order("follow me", 0)
        explanation = thinker.explain()
        self.assertEqual(len([x for x in explanation.split(".") if x.strip()]), 2)


class HoldOnToItTest(unittest.TestCase):
    """The camera misses things that are in plain view, so one gap mustn't undo a search."""

    def setUp(self):
        self.thinker = Thinker()
        self.now = 0.0
        self.things = []
        self.thinker.give_order("find the red backpack", 0)

    def fly(self, seconds, pose, sees=(), confirmed=True):
        """Hold one pose, with a camera that answers every 0.4 s."""
        for step in range(round(seconds / 0.1)):
            self.now += 0.1
            if step % 4 == 0:
                self.things = [t for t in self.things if self.now - t["last_seen"] < 1.5
                               and t["name"] not in [name for name, _ in sees]]
                self.things += [dict(id=name, name=name, x=x, y=y, confirmed=confirmed,
                                     uncertainty=0.1, last_seen=self.now)
                                for name, (x, y) in sees]
            decision = self.thinker.update(dict(
                time=self.now, pose=pose, things=self.things, origin=(-5.0, -5.0),
                cells=np.zeros((100, 100), np.int8), cell_size=0.1), self.now)
        return decision

    def test_a_gap_does_not_make_it_forget_a_sure_backpack(self):
        self.fly(4, (0, 0, 1, 0), [("red backpack", (0, 3))])
        self.fly(3, (0, 0, 1, 0))
        self.assertIsNotNone(self.thinker.memory.get("red backpack"))
        self.fly(6, (0, 0, 1, 0))
        self.assertIsNone(self.thinker.memory.get("red backpack"))  # it really has gone

    def test_it_soon_forgets_one_it_was_never_sure_of(self):
        self.fly(1, (0, 0, 1, 0), [("red backpack", (0, 3))])
        self.fly(3.5, (0, 0, 1, 0))
        self.assertIsNone(self.thinker.memory.get("red backpack"))

    def test_an_unproven_sighting_is_worth_flying_to_after_two_looks(self):
        self.assertNotEqual(self.fly(0.3, (0, 0, 1, 0), [("red backpack", (0, 3))], False).action,
                            GO_TO)
        self.assertEqual(self.fly(0.6, (0, 0, 1, 0), [("red backpack", (0, 3))], False).action,
                         GO_TO)

    def test_an_odd_sighting_does_not_replace_a_better_one(self):
        self.fly(4, (0, 0, 1, 0), [("red backpack", (0, 3))])
        self.assertEqual(self.fly(0.4, (0, 0, 1, 0), [("red backpack", (3, 4))]).goal, (0, 3))

    def test_it_checks_from_where_the_floor_is_still_in_the_picture(self):
        self.assertEqual(self.fly(1, (0, 0, 1, 0), [("red backpack", (0, 2.5))]).action, GO_TO)
        self.assertEqual(self.fly(0.4, (0, 0.7, 1, 0), [("red backpack", (0, 2.5))]).action, HOVER)
        self.assertEqual(self.fly(3, (0, 0.7, 1, 0), [("red backpack", (0, 2.5))]).action, GO_TO)

    def test_what_it_was_called_before_counts(self):
        self.fly(0.8, (0, 0, 1, 0), [("yellow suitcase", (0, 3))])
        self.fly(4, (0, 0, 1, 0), [("red backpack", (0, 3))])
        self.assertIsNone(self.thinker.memory.get("red backpack"))

    def test_a_backpack_beside_a_chair_it_saw_first(self):
        self.fly(4, (0, 0, 1, 0), [("blue chair", (0.3, 3))])
        self.fly(0.4, (0, 0, 1, 0), [("red backpack", (0, 3))])  # looks like a mix-up
        self.fly(4, (0, 0, 1, 0), [("blue chair", (0.3, 3)), ("red backpack", (0, 3))])
        self.assertEqual(self.thinker.memory.get("red backpack").place, (0, 3))

    def test_small_things_it_could_not_see_this_close_do_not_count(self):
        self.fly(6, (0, 0, 1, 0), [("red backpack", (0, 0.7))])
        self.assertFalse(self.found())
        self.assertIsNone(self.thinker.memory.get("red backpack"))
        self.thinker.give_order("find the door", self.now)
        self.fly(4, (0, 0, 1, 0), [("door", (0, 0.7))])
        self.assertIn("Found the door.", self.thinker._result)

    def test_one_look_from_close_by_is_never_enough(self):
        # Too close for that look to count, and then it drifts back a little.
        self.fly(0.1, (0, 0.65, 1, 0), [("red backpack", (0, 1.6))])
        self.fly(0.3, (0, 0.5, 1, 0))
        self.assertFalse(self.found())

    def found(self):
        return any(entry["action"] == CONFIRM for entry in self.thinker.log)

    def test_confirms_one_that_just_left_the_bottom_of_the_picture(self):
        self.fly(4, (0, 0, 1, 0), [("red backpack", (0, 2.5))])
        self.fly(1.5, (0, 1.3, 1, 0))
        self.assertTrue(self.found())

    def test_does_not_confirm_a_place_that_looked_empty_on_the_way(self):
        self.fly(4, (0, 0, 1, 0), [("red backpack", (0, 2.5))])
        self.fly(2.5, (0, 0.8, 1, 0))
        self.fly(1.5, (0, 1.3, 1, 0))
        self.assertFalse(self.found())


class WholeMissionTest(unittest.TestCase):
    def test_finds_the_backpack_and_comes_back(self):
        import thinker as brain
        mind, world = brain.practise("find the red backpack then come back", seed=2)
        self.assertFalse(world.collided)
        reasons = [entry["reason"] for entry in mind.log]
        self.assertIn("This is the red backpack.", reasons)
        self.assertEqual(reasons[-1], "I'm back.")
        self.assertLess(math.dist(world.pose[:2], mind.home), 0.8)

    def test_keeps_the_same_goal_until_it_gets_there(self):
        cells = np.full((60, 60), -1, dtype=np.int8)
        cells[10:50, 10:50] = 0
        mind = Thinker()
        mind.give_order("look around", 0)
        goals = []
        for tick in range(400):
            scene = {"pose": (3.0, 3.0, 1.0, tick * 9 % 360), "cells": cells,
                     "origin": (0.0, 0.0), "cell_size": 0.1}
            decision = mind.update(scene, tick / 10)
            if decision.goal:
                goals.append(decision.goal)
        self.assertGreater(len(goals), 50)
        self.assertEqual(len(set(goals)), 1)

    def test_words_that_must_not_move_it(self):
        for words in ("don't land", "don't find the dog", "don't stop", "find", "find it",
                      "find the dog and juggle"):
            self.assertEqual(understand(words), ["ASK"], words)
        self.assertEqual(understand("don\u2019t follow me"), ["ASK"])
        self.assertEqual(understand("don't move"), ["STOP"])
        self.assertEqual(understand("go to the red backpack and then come back"),
                         ["FIND red backpack", "RETURN"])

    def test_no_map_means_hover(self):
        mind = Thinker()
        mind.give_order("find the dog", 0)
        self.assertEqual(mind.update({"pose": (0, 0, 1, 0)}, 1).action, HOVER)


if __name__ == "__main__":
    unittest.main()

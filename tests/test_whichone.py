import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from thinker import ASK, EXPLORE, GO_TO, HOVER, LOOK_AROUND, RETURN, Thinker
from whichone import NOT_SEEN, PICKED, UNCLEAR, WhichOne


def thing(number, name, right, ahead, heading=0, seen=0.0):
    a = math.radians(heading)
    return dict(id=number, name=name, confirmed=True, last_seen=seen, uncertainty=0.1,
                x=right * math.cos(a) + ahead * math.sin(a),
                y=ahead * math.cos(a) - right * math.sin(a))


def room(heading=0, seen=0.0):
    places = [("left door", "door", -2, 4), ("right door", "door", 2, 4),
              ("left chair", "blue chair", -1.5, 2), ("right chair", "chair", 1.2, 2.2),
              ("back chair", "chair", 0.3, -2), ("red", "red backpack", 1.6, 3),
              ("blue", "blue backpack", -3, 1), ("bed", "bed", -3.4, 1.4),
              ("case", "yellow suitcase", 2.2, 3.6)]
    return [thing(number, name, right, ahead, heading, seen)
            for number, name, right, ahead in places]


ORDERS = {"go to the left door": "left door", "the door on the right": "right door",
          "the leftmost door": "left door", "second door from the left": "right door",
          "first door from the right": "right door", "the chair behind you": "back chair",
          "the rightmost chair": "right chair", "the blue chair": "left chair",
          "the nearest chair": "back chair", "the backpack next to the bed": "blue",
          "find the red backpack": "red", "the suitcase by the door": "case",
          "go to the backpack": ASK, "go to that door": ASK, "find the bag": ASK,
          "the red chair": NOT_SEEN, "find the dog": NOT_SEEN, "the third door from the left":
          NOT_SEEN, "not the red backpack": UNCLEAR, "the backpack that isn't red": UNCLEAR,
          "go away from the bed": UNCLEAR, "don't go to the door": UNCLEAR, "stop": UNCLEAR,
          "": UNCLEAR, None: UNCLEAR}


class WhichOneTest(unittest.TestCase):
    def test_orders_from_any_direction(self):
        for heading in (0, 90, 215):
            for words, right in ORDERS.items():
                with self.subTest(words=words, heading=heading):
                    got = WhichOne().choose(words, room(heading), (0, 0, 1.2, heading), 0)
                    self.assertEqual(got.thing["id"] if got.thing else got.status, right)

    def test_answers_mean_what_they_meant_when_it_asked(self):
        chooser = WhichOne()
        self.assertEqual(chooser.choose("the door", room(), (0, 0, 1.2, 0), 0).status, ASK)
        # It has turned round since, but your left hasn't changed.
        got = chooser.choose("the left one", room(), (0, 0, 1.2, 180), 5)
        self.assertEqual(got.thing["id"], "left door")
        got = chooser.choose("no, the other one", room(), (0, 0, 1.2, 180), 9)
        self.assertEqual(got.thing["id"], "right door")

    def test_a_click(self):
        column = 480 + 686 * math.tan(math.atan2(1.6, 3))
        got = WhichOne().choose("that", room(), (0, 0, 1.2, 0), 0, click=(column, 400))
        self.assertIn(got.thing["id"], ("red", "right chair"))
        got = WhichOne().choose("that backpack", room(), (0, 0, 1.2, 0), 0, click=(column, 400))
        self.assertEqual(got.thing["id"], "red")

    def test_people_are_not_remembered(self):
        people = [thing(1, "person", 0, 3)]
        chooser = WhichOne()
        self.assertEqual(chooser.choose("the person", people, (0, 0, 1.2, 0), 1).status, PICKED)
        self.assertEqual(chooser.choose("the person", people, (0, 0, 1.2, 0), 9).status, NOT_SEEN)


class ThinkerTest(unittest.TestCase):
    def scene(self, now, things=None):
        return dict(time=now, pose=(0, 0, 1.2, 0), cells=np.zeros((120, 120), np.int8),
                    things=room(seen=now) if things is None else things,
                    origin=(-6, -6), cell_size=0.1)

    def test_it_asks_and_then_goes_to_the_right_one(self):
        thinker = Thinker()
        thinker.update(self.scene(0), 0)
        thinker.give_order("go to the door then come back", 0.1)
        asked = thinker.update(self.scene(0.2), 0.2)
        self.assertEqual((asked.action, asked.goal), (ASK, None))
        self.assertEqual(thinker.update(self.scene(3), 3).action, ASK)
        thinker.give_order("the left one", 4)
        got = thinker.update(self.scene(4.1), 4.1)
        self.assertEqual(got.action, GO_TO)
        self.assertLess(math.dist(got.goal, (-2, 4)), 0.1)
        self.assertEqual(thinker.plan[-1], "RETURN")
        thinker.give_order("no the other one", 5)
        got = thinker.update(self.scene(5.1), 5.1)
        self.assertLess(math.dist(got.goal, (2, 4)), 0.1)

    def test_it_goes_straight_to_a_clear_one(self):
        thinker = Thinker()
        thinker.update(self.scene(0), 0)
        thinker.give_order("go to the backpack next to the bed", 0.1)
        got = thinker.update(self.scene(0.2), 0.2)
        self.assertLess(math.dist(got.goal, (-3, 1)), 0.1)

    def test_it_waits_for_the_one_next_to_the_bed(self):
        thinker = Thinker()
        chairs = [t for t in room() if t["id"] == "right chair"]
        thinker.give_order("go to the chair next to the bed", 0)
        got = thinker.update(self.scene(0.1, [dict(chairs[0], last_seen=0.1)]), 0.1)
        self.assertNotEqual(got.action, GO_TO)

    def test_no_answer_and_stop(self):
        thinker = Thinker()
        thinker.update(self.scene(0), 0)
        thinker.give_order("go to the door", 0.1)
        thinker.update(self.scene(0.2), 0.2)
        self.assertEqual(thinker.update(self.scene(70), 70).action, HOVER)
        self.assertEqual(thinker.plan, [])
        thinker.give_order("go to the door", 71)
        thinker.update(self.scene(71.1), 71.1)
        thinker.give_order("stop", 72)
        self.assertEqual(thinker.update(self.scene(72.1), 72.1).action, HOVER)

    def test_it_looks_again_when_there_is_no_way_home(self):
        thinker = Thinker(home=(4, 4))
        thinker.give_order("come back", 0)
        actions = [thinker.update(self.scene(now, []), now).action for now in range(12)]
        self.assertEqual(actions[0], RETURN)
        self.assertIn(LOOK_AROUND, actions)

    def test_a_look_alike_is_ruled_out(self):
        """The camera calls one suitcase "red backpack" two times in three."""
        thinker = Thinker()
        thinker.give_order("find the red backpack", 0)
        for look in range(60):
            now = look * 0.4
            wrong = look % 3 == 0
            seen = [dict(thing(1 + wrong, "yellow suitcase" if wrong else "red backpack", 0, 1.2),
                         last_seen=now)]
            got = thinker.update(self.scene(now, seen), now)
            self.assertNotIn("This is", " ".join(e["reason"] for e in thinker.log))
        self.assertEqual(len(thinker.not_it), 1)
        self.assertIn("Not found", thinker._result)  # there's nowhere else to look here

    def test_a_suitcase_beside_the_real_one_is_not_a_look_alike(self):
        thinker = Thinker()
        thinker.give_order("find the red backpack", 0)
        for look in range(20):
            now = look * 0.4
            seen = [dict(thing(1, "red backpack", 0, 1.2), last_seen=now),
                    dict(thing(2, "yellow suitcase", 0.4, 1.2), last_seen=now)]
            thinker.update(self.scene(now, seen), now)
        self.assertIn("Found the red backpack.", [thinker._result])


if __name__ == "__main__":
    unittest.main()

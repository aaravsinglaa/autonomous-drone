"""Decides what the drone should do next, and says why.

It chooses where to go and what to look for. planner.py finds the route and safety.py
has the last word, so there are no stick movements here. It never takes off.
"""

import math
import random
import re
from dataclasses import dataclass
from typing import NamedTuple, Optional

import cv2
import numpy as np

import whichone


LOOK_AROUND = "LOOK_AROUND"
EXPLORE = "EXPLORE"
GO_TO = "GO_TO"
CONFIRM = "CONFIRM"
WAIT = "WAIT"
FOLLOW = "FOLLOW"
RETURN = "RETURN"
HOVER = "HOVER"
ASK = "ASK"
LAND = "LAND"

# score = chance of success - distance - battery used - risk, each times its weight.
SUCCESS_WEIGHT = 1.0
DISTANCE_WEIGHT = 0.04  # per metre
BATTERY_WEIGHT = 0.01  # per percent
RISK_WEIGHT = 0.4
BETTER_BY = 0.25  # only change plans for something clearly better

BATTERY_PER_METRE = 0.5  # a rough guess, to be measured on the real drone
HOME_BATTERY, LAND_BATTERY = 30, 15  # percent
LOST_METRES = 0.5  # hover if the position could be further off than this
PERSON_METRES = 1.0
STILL_SECONDS = 5.0  # someone who hasn't moved for this long is something to go around
STILL_METRES = 0.5  # moving less than this is only the position jumping about
FORGET_PERSON = 3.0  # seconds; the camera can miss someone who is still there
THERE = 0.6  # metres; planner.py may stop a little short of the exact point
FOUND_THERE = 1.3  # close enough to something to say it's found
CHECK_FROM = 2.0  # check what it is from here; any closer and the floor is out of the picture
TOO_CLOSE = 1.0  # metres; small things this close are below the picture, so it can't see one
LOOK_SECONDS = 10.0  # longest time to spend turning on the spot
CHECK_SECONDS = 1.5  # how long a place must look empty before forgetting it
SURE_SECONDS = 5.0  # the same for a target it's sure of; the camera misses things in plain view
VIEW_DEGREES, VIEW_METRES = 60, 3.5
SEARCHED_METRES = 0.8  # don't explore this close to a spot already searched
SMALLEST_EDGE = 3  # cells; ignore tiny gaps in the map
TRIP_SECONDS = 45.0  # give up on one place after this long
SEARCH_SECONDS = 300.0
STUCK_SECONDS = 6.0  # not moving for this long means there's no way through yet
DETOUR_SECONDS = 25.0  # then explore for a while before trying again
DRONE_ROOM = 0.35  # metres it needs on every side, the same as OccupancyMap.safe_cells()
REACH = 0.9  # an edge can be looked at from this far away
SAME_PLACE = 0.3  # metres; sightings jump about a little
OTHER_ONE = 0.8  # metres; further than this from the one you chose, it's another one
SAME_THING = 0.5  # metres; two names this close are probably two guesses about one thing

# Guesses to be measured on the real camera. The right thing is called something else in
# about 1 look in 10, a look-alike in about 4 in 10. Each look moves the score by the log
# of how much better one explains it than the other.
RIGHT_NAME, WRONG_NAME = math.log(0.9 / 0.6), math.log(0.1 / 0.4)
SURE = math.log(9)  # 9 to 1 either way

# How much less sure it gets each second. People move, chairs don't.
FADES = {"person": 0.025, "animal": 0.018, "furniture": 0.0005, "other": 0.002}
ANIMALS = {"dog", "cat", "bird", "horse", "cow", "sheep"}
FURNITURE = {"chair", "bench", "table", "couch", "bed", "desk", "cabinet", "sofa", "door"}
BIG = FURNITURE | {"person", "people"}
TOO_UNSURE = 0.2  # below this, a memory isn't worth flying to


def _number(value):
    return (isinstance(value, (int, float, np.integer, np.floating))
            and not isinstance(value, bool) and math.isfinite(value))


def _place(value):
    """The first two numbers of a place or pose, or None."""
    if isinstance(value, (tuple, list)) and len(value) >= 2 and all(map(_number, value[:2])):
        return float(value[0]), float(value[1])
    return None


def _words(value):
    if not isinstance(value, str):
        return ""
    value = re.sub(r"[\u2018\u2019']", "", value.lower())  # don't -> dont
    return re.sub(r"[^a-z0-9]+", " ", value).strip()


class Decision(NamedTuple):
    action: str
    goal: Optional[tuple] = None
    target: Optional[str] = None
    reason: str = ""
    confidence: float = 1.0


@dataclass
class MemoryEntry:
    name: str
    place: tuple
    seen_at: float
    confidence: float  # now
    sure_then: float  # when it was last seen


class Memory:
    """Where each thing was last seen. One place per name."""

    def __init__(self):
        self.records = {}

    @staticmethod
    def _fade(name):
        words = set(name.split())
        if words & {"person", "people"}:
            return FADES["person"]
        if words & ANIMALS:
            return FADES["animal"]
        return FADES["furniture" if words & FURNITURE else "other"]

    def decay(self, now):
        if not _number(now):
            return
        for name, entry in self.records.items():
            age = max(0.0, now - entry.seen_at)
            entry.confidence = max(0.0, entry.sure_then - self._fade(name) * age)

    def confirm(self, name, place, now, confidence=0.9):
        name, place = _words(name), _place(place)
        if not name or place is None or not _number(now) or not _number(confidence):
            return None
        sure = max(0.0, min(1.0, float(confidence)))
        self.records[name] = MemoryEntry(name, place, float(now), sure, sure)
        return self.records[name]

    remember = confirm

    def get(self, name):
        """The exact name, or the surest thing that is one: "backpack" fits "red backpack"."""
        wanted = _words(name)
        if wanted in self.records:
            return self.records[wanted]
        fits = [entry for known, entry in self.records.items()
                if wanted and set(wanted.split()) <= set(known.split())]
        return max(fits, key=lambda entry: entry.confidence, default=None)

    def forget(self, name):
        self.records.pop(_words(name), None)

    def forget_place(self, place):
        place = _place(place)
        if place:
            self.records = {name: entry for name, entry in self.records.items()
                            if math.dist(entry.place, place) >= 0.01}

    def items(self):
        return list(self.records.items())


def understand(words):
    """Turn an order into steps. Anything unclear becomes ["ASK"], which never moves."""
    text = _words(words)
    if not text:
        return ["ASK"]
    if re.search(r"\b(dont|do not|never) (move|go|fly)\b", text):
        return ["STOP"]
    if re.search(r"\b(dont|do not|never|not|cant|shouldnt)\b", text):
        return ["ASK"]
    if re.search(r"\b(stop|halt|freeze)\b", text):
        return ["STOP"]

    seen = (re.search(r"\bwhere\b.*\b(?:see|saw)\b (.+)", text)
            or re.search(r"\bwhere (?:was|is|were|are) (.+?)(?: last seen)?$", text))
    if seen:
        target = _target(seen.group(1))
        return ["REMEMBER " + target] if target else ["ASK"]

    steps = []
    for part in re.split(r"\b(?:and then|then|and)\b", text):
        part = part.strip()
        if not part:
            continue
        find = re.search(r"\b(?:find|look for|search for|locate|"
                         r"(?:go|fly|head)(?: over)? to) (.+)", part)
        if re.search(r"\b(come|go|fly|return)\b.*\b(back|home)\b|^return$", part):
            steps.append("RETURN")
        elif find and _target(find.group(1)):
            steps.append("FIND " + _target(find.group(1)))
        elif re.search(r"\blook around\b|\bsearch the (room|house)\b|\bexplore\b", part):
            steps.append("EXPLORE")
        elif re.search(r"\bfollow me\b", part):
            steps.append("FOLLOW ME")
        elif re.search(r"\b(land|touch down)\b", part):
            steps.append("LAND")
        else:
            return ["ASK"]  # one unclear part makes the whole order unclear
    return steps or ["ASK"]


def _target(words):
    target = re.sub(r"^(?:(?:for|the|a|an|my|me) )+", "", words.strip())
    target = re.sub(r"(?: please| now| for me)+$", "", target).strip()
    return "" if target in ("", "it", "that", "this", "there", "the", "me", "please") else target


class Thinker:
    def __init__(self, home=(0.0, 0.0)):
        self.home = tuple(home)
        self.memory = Memory()
        self.log = []  # each change of mind, with its time
        self.last_decision = None
        self.rejected = []
        self._now = 0.0
        self.whichone = whichone.WhichOne()
        self._seen = ([], None)  # the latest things and pose
        self._clear("nothing")

    def _clear(self, _why):
        self.plan = []
        self.target = None
        self.stopped = False
        self.searched = []  # places it has looked around from
        self._started = None
        self._trip = None  # (goal, started, why)
        self._looking = None  # (started, last heading, degrees turned)
        self._empty = {}  # seconds each place has been in view with nothing there
        self._still_since = None  # (place, time) it last really moved
        self._detour_until = -math.inf
        self._result = ""
        self._standing = []  # [place, since, last seen] for each person close by
        self._looks = {}  # each thing's id: when it was last counted
        self._doubts = []  # [place, score] for each possible target
        self._others = []  # [place, looks] for everything called something else
        self._separate = set()  # ids of other things seen beside the target, so not confused
        self.not_it = []  # places of look-alikes

    # --- orders ------------------------------------------------------------
    def understand(self, words):
        return understand(words)

    def give_order(self, words, now):
        steps = understand(words)
        now = now if _number(now) else self._now
        if steps == ["STOP"]:
            return self.stop(now)
        answer = self._answer(words, steps, now)
        if answer:
            return answer
        if steps == ["ASK"]:
            # Forget the old plan too: an unclear order must not start or carry on a flight.
            self._clear("unclear")
            return self._say(ASK, None, "I didn't understand that. What should I do?", 1.0, now)
        if steps[0].startswith("REMEMBER "):
            name = steps[0][9:]
            entry = self.memory.get(name)
            if entry is None:
                return self._say(HOVER, None, f"I haven't seen the {name}.", 1.0, now)
            ago = max(0, round(now - entry.seen_at))
            return self._say(HOVER, None, f"I last saw the {entry.name} {ago} seconds ago at "
                             f"({entry.place[0]:.1f}, {entry.place[1]:.1f}).",
                             entry.confidence, now)
        self._clear("new order")
        self.plan = steps
        self._started = now
        self._next_target()
        return self._first_move(now)

    def _next_target(self):
        first = self.plan[0] if self.plan else ""
        self.target = self._wanted = first[5:] if first.startswith("FIND ") else None
        self._chosen = None  # where it is, once one is picked out of several
        self._question = None  # (what it asked, when)
        if self.target:
            # "the left door" is looked for as "door". Which door is settled in _choose().
            self.target = " ".join(whichone.split(self.target)[0]) or self.target
        self._trip = None
        self._looking = None

    def _answer(self, words, steps, now):
        """Is this about its last question or choice, like "the left one"? None if not."""
        vague = steps == ["ASK"] or (steps[0].startswith("FIND ")
                                     and not whichone.split(steps[0][5:])[0])
        things, pose = self._seen
        if not vague or pose is None or not self.whichone.asked:
            return None
        choice = self.whichone.choose(words, things, pose, now)
        if choice.status not in (whichone.PICKED, whichone.ASK):
            return None
        if self._question is None:  # "no, the other one", after it set off
            self._clear("new choice")
            self._started = now
            self.plan = ["FIND it"]
        self._take(choice, now)
        return self.last_decision

    def _take(self, choice, now):
        if choice.status == whichone.ASK:
            self._question = (choice.say, now)
            return self._say(ASK, None, choice.say, 1.0, now)
        thing = choice.thing
        self._question = self._wanted = None
        self.target = _words(thing["name"])
        self._chosen = (thing["x"], thing["y"])
        self.memory.confirm(self.target, self._chosen, thing["last_seen"])
        return self._say(GO_TO, self._chosen, choice.say, 0.9, now)

    def _choose(self, now):
        """Settle which one is meant, asking if needed. None once that's done."""
        if self._question:
            if now - self._question[1] > whichone.ANSWER_SECONDS:
                return self._finish(now, "I didn't hear which one you meant.")
            return self._say(ASK, None, self._question[0], 1.0, now)
        things, pose = self._seen
        if not self._wanted or pose is None:
            return None
        things = [thing for thing in things if not self._too_close(thing)]
        choice = self.whichone.choose(self._wanted, things, pose, now)
        if choice.status in (whichone.PICKED, whichone.ASK):
            return self._take(choice, now)
        if not whichone.split(self._wanted)[1]:
            self._wanted = None  # not seen yet, so the first one it finds will do
        return None

    def _first_move(self, now):
        step = self.plan[0]
        if step == "LAND":
            return self._say(LAND, None, "You asked me to land.", 1.0, now)
        if step == "FOLLOW ME":
            return self._say(FOLLOW, None, "Following you.", 0.9, now)
        if step == "RETURN":
            return self._say(RETURN, self.home, "Coming back.", 0.9, now)
        entry = self.memory.get(self.target) if self.target else None
        if entry and entry.confidence >= TOO_UNSURE:
            return self._say(GO_TO, entry.place, f"I remember where the {self.target} was.",
                             entry.confidence, now)
        what = f"for the {self.target}" if self.target else "at the room"
        return self._say(LOOK_AROUND, None, f"Looking around {what}.", 0.8, now)

    def stop(self, now=None):
        self._clear("stop")
        self.stopped = True
        return self._say(HOVER, None, "Stopped. Waiting for a new order.", 1.0,
                         self._now if now is None else now)

    # --- each moment -------------------------------------------------------
    def update(self, scene, now):
        scene = scene if isinstance(scene, dict) else {}
        if not _number(now):
            now = self._now
        if scene.get("stop") is True and not self.stopped:
            return self.stop(now)
        if self.stopped:
            return self._say(HOVER, None, "Stopped. Waiting for a new order.", 1.0, now)
        pose = scene.get("pose")
        good = _place(pose) and len(pose) >= 4 and _number(pose[3])
        self._seen = ([t for t in self._things(scene) if _number(t.get("last_seen"))],
                      pose if good else None)
        self._judge(scene)
        self._remember(scene, now)
        if not self.plan:
            return self._say(HOVER, None, self._result or "Waiting for an order.", 1.0, now)
        return self._interruption(scene, now) or self._continue(scene, now)

    def _is_target(self, thing):
        return bool(self.target) and set(self.target.split()) <= set(_words(thing["name"]).split())

    def _too_close(self, thing):
        """Too close to be real. Things it imagines pile up on a wall right in front of it."""
        pose = self._seen[1]
        return (pose is not None and math.dist(pose[:2], (thing["x"], thing["y"])) < TOO_CLOSE
                and not set(_words(thing["name"]).split()) & BIG)

    def _ruled_out(self, thing):
        if not self._is_target(thing):
            return False
        place = (thing["x"], thing["y"])
        if self._chosen and math.dist(self._chosen, place) > OTHER_ONE:
            return True
        if self._too_close(thing):
            return True
        # "The chair next to the bed" isn't any chair, so wait until that one is found.
        if self._wanted and whichone.split(self._wanted)[1]:
            return True
        return any(math.dist(spot, place) < SAME_THING for spot in self.not_it)

    def _judge(self, scene):
        """Count what the camera calls each possible target, to catch look-alikes."""
        if not self.target:
            return
        new = []
        for thing in self._things(scene, confirmed=False):
            seen = thing.get("last_seen")
            if (_number(seen) and self._looks.get(thing.get("id")) != seen
                    and _words(thing["name"]) != "person"):
                self._looks[thing.get("id")] = seen
                new.append((thing, (thing["x"], thing["y"])))
        self._side_by_side(new)
        targets = [place for thing, place in new
                   if self._is_target(thing) and not self._ruled_out(thing)]
        for place in targets:
            doubt = min(self._doubts, key=lambda d: math.dist(d[0], place), default=None)
            if doubt is None or math.dist(doubt[0], place) > SAME_THING:
                # What it was called before this counts too.
                before = sum(looks for spot, looks in self._others
                             if math.dist(spot, place) < SAME_THING)
                self._doubts.append([place, RIGHT_NAME + WRONG_NAME * before])
            else:
                doubt[0] = place
                doubt[1] += RIGHT_NAME
                self._worth_a_look(doubt, new)
        for thing, place in new:
            if self._is_target(thing) or thing.get("id") in self._separate:
                continue
            for doubt in self._doubts:
                if math.dist(doubt[0], place) < SAME_THING:
                    doubt[1] += WRONG_NAME
            other = min(self._others, key=lambda o: math.dist(o[0], place), default=None)
            if other is None or math.dist(other[0], place) > SAME_THING:
                self._others.append([place, 1])
            else:
                other[0] = place
                other[1] += 1
        for doubt in [d for d in self._doubts if d[1] <= -SURE]:
            self._doubts.remove(doubt)
            self.not_it.append(doubt[0])
            self._chosen = None
            for name, entry in self.memory.items():
                if (set(self.target.split()) <= set(name.split())
                        and math.dist(entry.place, doubt[0]) < SAME_THING):
                    self.memory.forget(name)

    def _side_by_side(self, new):
        """The target and something else in one picture are two things, so neither is a mistake."""
        targets = [place for thing, place in new if self._is_target(thing)]
        for thing, place in new:
            if self._is_target(thing) or not any(
                    math.dist(place, target) < SAME_THING for target in targets):
                continue
            self._separate.add(thing.get("id"))
            self._others = [o for o in self._others if math.dist(o[0], place) >= SAME_THING]
            self.not_it = [spot for spot in self.not_it if math.dist(spot, place) >= SAME_THING]

    def _worth_a_look(self, doubt, new):
        """Two looks that agree are worth flying to, unless somewhere else looks better."""
        place, score = doubt
        entry = self.memory.get(self.target)
        if entry is None or score >= self._score_at(entry.place):
            seen = max(thing["last_seen"] for thing, spot in new if spot == place)
            self.memory.confirm(self.target, place, seen)

    def _score_at(self, place):
        return max((score for spot, score in self._doubts
                    if math.dist(spot, place) < SAME_THING), default=-math.inf)

    def _is_sure(self, place):
        """Has the camera agreed often enough that the target here is the real one?"""
        # _judge() doesn't mark people, because someone may stand in front of anything.
        return self.target == "person" or self._score_at(place) >= SURE

    def _remember(self, scene, now):
        self.memory.decay(now)
        for thing in self._things(scene):
            seen = thing.get("last_seen")
            seen = seen if _number(seen) else now
            unsure = thing.get("uncertainty")
            unsure = unsure if _number(unsure) else 0.1
            place = (thing["x"], thing["y"])
            known = self.memory.get(self.target) if self._is_target(thing) else None
            if known and math.dist(known.place, place) >= SAME_THING and (
                    self._score_at(known.place) > self._score_at(place)):
                continue  # one odd sighting mustn't make it forget a better one
            if now - seen <= 1.0 and not self._ruled_out(thing):
                self.memory.confirm(thing["name"], (thing["x"], thing["y"]), seen,
                                    max(0.5, 1.0 - unsure))
        for key in ("gone_at", "missing_at"):
            self.memory.forget_place(scene.get(key))
        self._forget_missing(scene, now)
        self.memory.decay(now)

    @staticmethod
    def _things(scene, confirmed=True):
        things = scene.get("things")
        for thing in things if isinstance(things, (list, tuple)) else ():
            if (isinstance(thing, dict) and thing.get("name")
                    and (thing.get("confirmed") is True or not confirmed)
                    and _number(thing.get("x")) and _number(thing.get("y"))):
                yield thing

    def _can_see(self, scene, place, furthest):
        """Is this place in the picture, with nothing on the map in the way?"""
        pose = scene.get("pose")
        here = _place(pose)
        if here is None or len(pose) < 4 or not _number(pose[3]):
            return False
        gap = math.dist(here, place)
        angle = math.degrees(math.atan2(place[0] - here[0], place[1] - here[1]))
        off = abs((angle - pose[3] + 180) % 360 - 180)
        return (FOUND_THERE < gap < furthest and off < VIEW_DEGREES / 2 - 5
                and self._line_clear(scene, here, place, gap))

    def _forget_missing(self, scene, now):
        """If it can clearly see the place and the thing isn't there, the thing has gone."""
        # Even a sighting it isn't sure of yet means the place isn't empty.
        glimpses = [(_words(thing["name"]), (thing["x"], thing["y"]))
                    for thing in self._things(scene, confirmed=False)
                    if _number(thing.get("last_seen")) and now - thing["last_seen"] <= 1.0]
        for name, entry in self.memory.items():
            seen = now - entry.seen_at <= 0.5 or any(
                name == other and math.dist(entry.place, place) < SAME_THING
                for other, place in glimpses)
            if seen:
                self._empty.pop(name, None)
            elif self._can_see(scene, entry.place, VIEW_METRES):
                self._empty[name] = self._empty.get(name, 0.0) + max(0.0, now - self._now)
                if self._empty[name] >= (
                        SURE_SECONDS if self._is_sure(entry.place) else CHECK_SECONDS):
                    self.memory.forget(name)
                    self._empty.pop(name)

    def _grid(self, scene):
        cells, origin, size = scene.get("cells"), _place(scene.get("origin")), scene.get("cell_size")
        if (not isinstance(cells, np.ndarray) or cells.ndim != 2 or origin is None
                or not _number(size) or size <= 0):
            return None
        return cells, origin, size

    def _line_clear(self, scene, a, b, gap):
        grid = self._grid(scene)
        if grid is None:
            return False
        cells, origin, size = grid
        # Stop just short of the thing, which may be marked as blocked itself.
        for part in np.arange(0, max(0.0, gap - 0.5), size / 2) / gap:
            column = int((a[0] + (b[0] - a[0]) * part - origin[0]) // size)
            row = int((a[1] + (b[1] - a[1]) * part - origin[1]) // size)
            if (not (0 <= row < cells.shape[0] and 0 <= column < cells.shape[1])
                    or cells[row, column] != 0):
                return False
        return True

    def _interruption(self, scene, now):
        """The most important first. The plan is kept, so it carries on afterwards."""
        battery, error = scene.get("battery"), scene.get("pose_error")
        if _number(battery) and battery <= LAND_BATTERY:
            return self._say(ASK, None, f"Battery is {battery:.0f}%. Can I land now?", 1.0, now)
        if ((_number(error) and error > LOST_METRES) or scene.get("pose_uncertain") is True
                or scene.get("location_uncertain") is True):
            return self._say(HOVER, None, "I'm not sure where I am, so I'm hovering.", 1.0, now)
        here = _place(scene.get("pose"))
        close = self._wait_for_someone(scene, here, now) or scene.get("person_too_close") is True
        if close and self.plan[0] != "LAND":
            return self._say(HOVER, None, "Someone is close, so I'm waiting.", 1.0, now)
        if _number(battery) and battery <= HOME_BATTERY and self.plan[0] not in ("RETURN", "LAND"):
            self.plan = ["RETURN"]
            self._next_target()
            self._result = f"Battery is {battery:.0f}%, so I came home."
            return self._say(RETURN, self.home, f"Battery is {battery:.0f}%, so I'm going home.",
                             1.0, now)
        if scene.get("lost_target") is True:
            return self._say(HOVER, None, "I lost sight of it, so I'm waiting a moment.", 1.0, now)
        return None

    def _wait_for_someone(self, scene, here, now):
        """Is anyone close, unless they've stood still so long that it can go around them?

        planner.py keeps its distance from them and still stops if they step into the way.
        """
        self._standing = [s for s in self._standing if now - s[2] < FORGET_PERSON]
        if here is None:
            return False
        wait = False
        for thing in self._things(scene, confirmed=False):  # better to wait for nobody
            place = (thing["x"], thing["y"])
            if _words(thing["name"]) != "person" or math.dist(here, place) >= PERSON_METRES:
                continue
            known = min(self._standing, key=lambda s: math.dist(s[0], place), default=None)
            if known is None or math.dist(known[0], place) > STILL_METRES:
                known = [place, now, now]
                self._standing.append(known)
            known[2] = now
            # When following, the one standing still is the one it follows.
            wait = wait or now - known[1] < STILL_SECONDS or self.plan[0] == "FOLLOW ME"
        return wait

    def _finish(self, now, reason):
        """This step is done. Start the next one, or hover."""
        self.plan.pop(0)
        self._next_target()
        self._result = reason
        if self.plan:
            return self._first_move(now)
        return self._say(HOVER, None, reason, 1.0, now)

    def _continue(self, scene, now):
        step, here = self.plan[0], _place(scene.get("pose"))
        if step == "LAND":
            return self._say(LAND, None, "You asked me to land.", 1.0, now)
        if step == "FOLLOW ME":
            return self._say(FOLLOW, None, "Following you.", 0.9, now)
        choosing = self._choose(now) if self.target else None
        if choosing:
            return choosing
        if step == "RETURN":
            if here and math.dist(here, self.home) < THERE:
                return self._finish(now, self._result if "Battery" in self._result
                                    else "I'm back.")
            if self._looking is None and self._stuck(here, now):
                self._looking = (now, None, 0.0)
            if self._looking and not self._looked_enough(scene, now):
                # Someone walking past can leave a wall on the map that isn't really there.
                return self._say(LOOK_AROUND, None, "I can't find a way back, so I'm looking "
                                 "again.", 0.5, now)
            self._looking = None
            return self._say(RETURN, self.home, "Coming back.", 0.9, now)

        if now - self._started > SEARCH_SECONDS:
            return self._finish(now, "Not found: I ran out of time."
                                if self.target else "I ran out of time to look around.")
        if self.target:
            entry = self.memory.get(self.target)
            if entry and entry.confidence >= TOO_UNSURE:
                # Up close, something on the floor drops out of the bottom of the picture.
                sure = self._is_sure(entry.place)
                # Something that hides it can make it look closer than it is, so that only
                # counts if this place didn't look empty on the way.
                unseen = self._empty.get(entry.name, 0.0)
                fresh = now - entry.seen_at <= (SURE_SECONDS if sure and unseen < 1.0 else 1.0)
                place = entry.place
                last = self.last_decision
                if last and last.action == GO_TO and math.dist(last.goal, place) < SAME_PLACE:
                    place = last.goal
                near = here is not None and math.dist(here, entry.place) <= FOUND_THERE
                if fresh and not sure and (
                        near or self._can_see(scene, entry.place, CHECK_FROM)):
                    return self._say(HOVER, None, f"That might not be the {self.target}, "
                                     "so I'm looking again.", 0.5, now)
                if near and fresh:
                    self._say(CONFIRM, entry.place, f"This is the {self.target}.",
                              entry.confidence, now)
                    return self._finish(now, f"Found the {self.target}.")
                if now >= self._detour_until and not self._stuck(here, now):
                    self._trip = self._looking = None
                    return self._say(GO_TO, place, f"Going to the {self.target}.",
                                     entry.confidence, now)
        return self._explore(scene, here, now)

    def _stuck(self, here, now):
        """No progress towards it, so there's probably no known way there yet."""
        if here is None:
            return False
        last = self.last_decision
        moving = last is not None and last.action in (GO_TO, EXPLORE, RETURN)
        if (not moving or self._still_since is None
                or math.dist(here, self._still_since[0]) > SAME_PLACE):
            self._still_since = (here, now)
        elif now - self._still_since[1] > STUCK_SECONDS:
            self._still_since = None
            if last.action == GO_TO:
                self._detour_until = now + DETOUR_SECONDS
            return True
        return False

    def _explore(self, scene, here, now):
        if self._grid(scene) is None:
            return self._say(HOVER, None, "I don't have a map yet, so I'm hovering.", 1.0, now)
        if here is None:
            return self._say(HOVER, None, "I don't know where I am, so I'm hovering.", 1.0, now)
        if self._trip:
            goal, since, _ = self._trip
            if (math.dist(here, goal) >= THERE and now - since < TRIP_SECONDS
                    and not self._stuck(here, now)):
                better = self._best_edge(scene, here)
                if (better is None or better[0] < self._score(math.dist(here, goal), 1.0)
                        + BETTER_BY or math.dist(better[1], goal) < 1.0):
                    return self._say(EXPLORE, goal, self._trip[2], 0.6, now)
            else:
                # There, or it couldn't get there. Either way, don't pick it again.
                self.searched.append(goal)
                if math.dist(here, goal) < THERE:
                    self._looking = (now, None, 0.0)
            self._trip = None
        elif not self.searched and self._looking is None:
            self._looking = (now, None, 0.0)
            self.searched.append(here)

        if self._looking and not self._looked_enough(scene, now):
            return self._say(LOOK_AROUND, None, f"Looking around for the {self.target}."
                             if self.target else "Looking around.", 0.8, now)
        self._looking = None

        edge = self._best_edge(scene, here)
        if edge is None:
            return self._finish(now, f"Not found: I searched everywhere I can reach for the "
                                f"{self.target}." if self.target
                                else "I've seen everywhere I can reach.")
        score, goal, area, distance, others = edge
        self._trip = (goal, now, f"Exploring a new area {distance:.1f} m away.")
        self.rejected = [f"an area {d:.1f} m away" for d in others[:1]] or ["giving up"]
        return self._say(EXPLORE, goal, self._trip[2], max(0.2, min(0.9, score)), now)

    def _looked_enough(self, scene, now):
        started, last, turned = self._looking
        pose = scene.get("pose")
        if len(pose) >= 4 and _number(pose[3]):
            if last is not None:
                turned += abs((pose[3] - last + 180) % 360 - 180)
            last = pose[3]
        self._looking = (started, last, turned)
        return turned >= 330 or now - started >= LOOK_SECONDS

    @staticmethod
    def _score(distance, success):
        return (SUCCESS_WEIGHT * success - DISTANCE_WEIGHT * distance
                - BATTERY_WEIGHT * BATTERY_PER_METRE * distance - RISK_WEIGHT * 0.1)

    def _best_edge(self, scene, here):
        """Where known free space meets the unknown, with the most to see for the least flying."""
        grid = self._grid(scene)
        if grid is None:
            return None
        cells, origin, size = grid
        unknown = cv2.dilate((cells == -1).astype(np.uint8), np.ones((3, 3), np.uint8))
        edge = ((cells == 0) & (unknown > 0)).astype(np.uint8)
        count, groups = cv2.connectedComponents(edge, connectivity=8)
        spots_free = self._reachable(cells, origin, size, here)
        if spots_free is None:
            return None
        options = []
        entry = self.memory.get(self.target) if self.target else None
        for group in range(1, count):
            rows, columns = np.where(groups == group)
            if len(rows) < min(SMALLEST_EDGE, 0.3 / size):
                continue
            spots = np.column_stack((origin[0] + (columns + 0.5) * size,
                                     origin[1] + (rows + 0.5) * size))
            middle = spots[np.hypot(*(spots - spots.mean(axis=0)).T).argmin()]
            # Fly to the closest place with enough room, not to the edge itself.
            gaps = np.hypot(*(spots_free - middle).T)
            if gaps.min() > REACH:
                continue
            goal = tuple(float(value) for value in spots_free[gaps.argmin()])
            if any(math.dist(goal, old) < SEARCHED_METRES for old in self.searched):
                continue
            distance = math.dist(here, goal)
            width = len(rows) * size
            success = min(1.0, 0.3 + width / 3)
            if entry:  # it knows where the target is, so look for a way there
                success = max(0.1, 1.0 - math.dist(goal, entry.place) / 6)
            options.append((self._score(distance, success), goal, width, distance))
        if not options:
            return None
        options.sort(reverse=True)
        return (*options[0], [option[3] for option in options[1:]])

    @staticmethod
    def _reachable(cells, origin, size, here):
        """Every spot the drone can get to with room to spare, or None if there are none."""
        free = np.pad((cells == 0).astype(np.uint8), 1)
        blocked = np.pad((cells != 100).astype(np.uint8), 1, constant_values=1)
        room = cv2.distanceTransform(blocked, cv2.DIST_L2, 5) * size > DRONE_ROOM
        _, areas = cv2.connectedComponents((room & (free > 0)).astype(np.uint8), connectivity=4)
        areas = areas[1:-1, 1:-1]
        rows, columns = np.where(areas > 0)
        if len(rows) == 0:
            return None
        spots = np.column_stack((origin[0] + (columns + 0.5) * size,
                                 origin[1] + (rows + 0.5) * size))
        near = np.hypot(*(spots - here).T).argmin()
        return spots[areas[rows, columns] == areas[rows[near], columns[near]]]

    # --- saying why --------------------------------------------------------
    def _say(self, action, goal, reason, confidence, now):
        decision = Decision(action, goal, self.target, reason, confidence)
        self._now = now
        last = self.last_decision
        # Only changes of mind go in the log, or it would fill up 20 times a second.
        if last is None or (last.action, last.goal, last.reason) != (action, goal, reason):
            if action != EXPLORE:
                self.rejected = ["carrying on" if action in (HOVER, ASK) else "hovering"]
            self.log.append({"time": now, "decision": decision, "action": action, "goal": goal,
                             "target": self.target, "reason": reason, "confidence": confidence,
                             "rejected": list(self.rejected)})
        self.last_decision = decision
        return decision

    def explain(self):
        if self.last_decision is None:
            return "I'm waiting for an order. I haven't decided anything yet."
        first = re.split(r"[.?](?:\s|$)", self.last_decision.reason)[0]
        return f"{first}. I decided against {self.rejected[0]}."


def practise(order, seed=1, seconds=300, show=None, drift=False, mistakes=False,
             lookalike=0.0):
    """Carry out one order in the simulated room. Returns the thinker and the world.

    show(scene, world) is called every moment, and can return False to stop.
    drift: only know the position roughly, with an error that grows, like a real drone.
    mistakes: a camera that misses things, imagines others and takes 0.4 s to answer.
    lookalike: how often the suitcase is mistaken for the red backpack, 0 to 1.
    """
    from follow import Sticks
    from occupancy import OccupancyMap
    from planner import Planner, stop_short
    from scanmatch import WallMatcher
    from tracks import Tracker, distance_to, to_map
    from world import World

    world, room = World(seed), OccupancyMap(centre=(4.0, 4.0))
    planner, tracker = Planner(), Tracker()
    thinker = Thinker(home=world.pose[:2])
    thinker.give_order(order, 0.0)
    things, cells = [], room.cells
    matcher = WallMatcher()
    mixed_up = random.Random(seed)
    waiting = []  # what the camera saw, until the answer is ready
    for tick in range(int(seconds * 20)):
        now = tick / 20
        pose = world.measured_pose() if drift else world.pose
        pose = matcher.apply(pose)
        if tick % 2 == 0:
            depth = world.depth_picture()
            seen = world.sightings()
            if drift:
                measured = tuple(p - f for p, f in zip(pose, (*matcher.fix[:2], 0, matcher.fix[2])))
                pose = matcher.correct(depth, measured,
                                       [box for name, box, _ in seen if name == "person"])
            room.add_depth(depth, pose, now,
                           [box for name, box, _ in seen if name == "person"])
            cells = room.safe_cells()
            if not mistakes or tick % 8 == 0:
                if mistakes:
                    seen = world.sightings(miss_probability=0.25, false_probability=0.04)
                    # What it imagines is as likely to be the target as anything else.
                    seen = [("red backpack" if name == "unknown" else name, box, score)
                            for name, box, score in seen]
                if lookalike:
                    seen = [("red backpack" if "suitcase" in name and mixed_up.random() < lookalike
                             else name, box, score) for name, box, score in seen]
                waiting.append((now + (0.4 if mistakes else 0), now, seen, depth, pose))
        while waiting and waiting[0][0] <= now:
            _, taken, seen, old_depth, old_pose = waiting.pop(0)
            found = []
            for name, box, score in seen:
                others = [other for _, other, _ in seen if other is not box]
                distance = distance_to(box, old_depth, others)
                if distance is not None:
                    place = to_map(box, distance, old_pose, name)
                    found.append((name, place, score))
            things = [dict(id=t.id, name=t.name, x=t.position[0], y=t.position[1],
                           confirmed=t.confirmed, x_speed=t.velocity[0], y_speed=t.velocity[1],
                           last_seen=t.last_seen, uncertainty=t.uncertainty)
                      for t in tracker.update(found, taken)]
        scene = dict(time=now, pose=pose, things=things, cells=room.cells,
                     origin=room.origin, cell_size=room.cell_size)
        decision = thinker.update(scene, now)
        sticks = Sticks()
        if decision.action == LOOK_AROUND:
            sticks = Sticks(turn=50)
        elif decision.goal:
            people = [(t["x"], t["y"], t["x_speed"], t["y_speed"], t["uncertainty"])
                      for t in things if t["name"] == "person"]
            sticks, _, _ = planner.update(cells, room.origin, room.cell_size, pose,
                                          decision.goal, people, now)
        world.step(stop_short(sticks, depth), 1 / 20)
        if show:
            scene.update(state=decision.action, reason=decision.reason, target=thinker.target,
                         goal=decision.goal, path=planner.path if decision.goal else [])
            if not show(scene, world):
                break
        if world.collided or not thinker.plan:
            break
    return thinker, world


def _demo():
    print("Try: find the red backpack then come back")
    while True:
        try:
            order = input("Order (Enter to quit): ")
        except (EOFError, KeyboardInterrupt):
            break
        if not order:
            break
        thinker, world = practise(order)
        for entry in thinker.log:
            print(f"{entry['time']:6.1f} s  {entry['action']:<12} {entry['reason']}")
        if world.collided:
            print(f"Crashed into: {world.collided_with}")


if __name__ == "__main__":
    _demo()

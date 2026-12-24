"""Work out which thing you mean: "the left door", "the chair next to the bed", "that one".

It only chooses between things already seen, and asks when more than one fits. thinker.py
decides what to do about it.
"""
import math
import re
from typing import NamedTuple, Optional

NEXT_TO = 1.5  # metres
STRAIGHT_AHEAD = 35  # degrees either side of the middle of the camera
CLICK_DEGREES = 8
FOCAL, CAMERA_WIDTH = 686, 960
ANSWER_SECONDS = 60.0
PERSON_SECONDS = 2.0  # people don't stay where they were

PICKED, ASK, NOT_SEEN, UNCLEAR = "PICKED", "ASK", "NOT_SEEN", "UNCLEAR"
COLOURS = {"red", "blue", "green", "yellow", "orange", "purple", "pink", "black", "white",
           "grey", "brown"}
KINDS = {"bag": {"bag", "backpack", "handbag", "suitcase"}, "sofa": {"sofa", "couch"},
         "couch": {"sofa", "couch"}, "guy": {"person"}, "man": {"person"}, "woman": {"person"}}
NUMBERS = {"first": 1, "second": 2, "third": 3, "fourth": 4}
# Words that say where, or nothing at all, so they aren't part of a name.
FILLER = set("""a an the to at in on of from for my me your you please go fly take head find look
    search locate over there here now can could would i mean want no nah it is s one ones thing
    things that this other left right leftmost rightmost middle centre center front ahead behind
    nearest closest nearer closer near furthest farthest further farther far first second third
    fourth straight side and um uh""".split())
REFUSE = re.compile(r"\b(stop|land|not|dont|isnt|except|without|away|avoid|never)\b")


class Choice(NamedTuple):
    status: str
    thing: Optional[dict] = None
    say: str = ""


def _words(text):
    text = re.sub(r"[\u2018\u2019']", "", text.lower()) if isinstance(text, str) else ""
    return re.sub(r"[^a-z0-9]+", " ", text).replace("gray", "grey").split()


def _single(word):
    if word == "people":
        return "person"
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def split(text):
    """"the left door next to the bed" -> (["door"], ["bed"], "the left door ")."""
    text = " ".join(_words(text))
    match = re.search(r"\b(?:next to|beside|near|by|close to|with)\b(.+)", text)
    beside = [_single(w) for w in match.group(1).split() if w not in FILLER] if match else []
    if beside:
        text = text[:match.start()]
    return [_single(w) for w in text.split() if w not in FILLER], beside, text


def _fits(wanted, name):
    known = {_single(word) for word in _words(name)}
    return bool(wanted) and all(KINDS.get(word, {word}) & known for word in wanted)


def _bearing(pose, thing):
    """Degrees to the right of straight ahead, from -180 to 180."""
    angle = math.degrees(math.atan2(thing["x"] - pose[0], thing["y"] - pose[1]))
    return (angle - pose[3] + 180) % 360 - 180


def _distance(pose, thing):
    return math.dist(pose[:2], (thing["x"], thing["y"]))


class WhichOne:
    def __init__(self):
        self.asked = []  # what it is choosing between
        self.asked_at = -math.inf
        self.asked_pose = None  # "left" means left when the question was asked
        self.last = None  # the last thing picked

    def choose(self, words, things, pose, now, click=None):
        """things: the scene's things. click: (column, row) in the picture, or None."""
        text = " ".join(_words(words))
        waiting = self.asked if now - self.asked_at <= ANSWER_SECONDS else []
        rejected = re.fullmatch(r"(?:no |nah )*(?:not that one|not that|the other one|other one)",
                                text)
        if rejected:
            return self._pick([t for t in waiting if self.last is None
                               or t["id"] != self.last["id"]], self.asked_pose or pose, now)
        if not text or REFUSE.search(text):
            return Choice(UNCLEAR, say="Tell me which one to go to.")
        if text in ("it", "go to it", "that one", "this one") and self.last and click is None:
            return self._pick([self.last], pose, now)

        known = [t for t in things if t.get("confirmed") and now - t["last_seen"] <=
                 (PERSON_SECONDS if t["name"] == "person" else math.inf)]
        name, beside, text = split(text)
        if waiting and (not name or set(name) <= COLOURS
                        or all(_fits(name, t["name"]) for t in waiting)):
            known, pose = waiting, self.asked_pose  # an answer to the question
        if not name and not waiting and click is None and "that" not in text.split():
            return Choice(UNCLEAR, say="What should I look for?")
        found = [t for t in known if not name or _fits(name, t["name"])]
        if beside:
            others = [t for t in things if t.get("confirmed") and _fits(beside, t["name"])]
            found = [t for t in found if any(
                t["id"] != o["id"] and math.dist((t["x"], t["y"]), (o["x"], o["y"])) <= NEXT_TO
                for o in others)]
        if click is not None:
            angle = math.degrees(math.atan((click[0] - CAMERA_WIDTH / 2) / FOCAL))
            found = [t for t in found if abs(_bearing(pose, t) - angle) <= CLICK_DEGREES]
            found = sorted(found, key=lambda t: _distance(pose, t))[:1]
        if not found:
            what = " ".join(name) or "thing"
            return Choice(NOT_SEEN, say=f"I haven't seen a {what}"
                          + (f" next to a {' '.join(beside)}." if beside else " there."))
        return self._pick(self._where(text, found, pose), pose, now)

    @staticmethod
    def _where(text, found, pose):
        """Narrow it down by the words that say where."""
        words = set(text.split())
        # Left and right are about what's ahead, unless it's all behind.
        ahead = [t for t in found if abs(_bearing(pose, t)) <= 90] or found
        across = sorted(ahead, key=lambda t: _bearing(pose, t))
        order = re.search(r"\b(first|second|third|fourth)\b(?!.*\bright\b)", text)
        from_right = re.search(r"\b(first|second|third|fourth)\b.*\bright\b", text)
        if order or from_right:
            number = NUMBERS[(order or from_right).group(1)]
            across = across if order else across[::-1]
            return across[number - 1:number]
        if words & {"behind"}:
            found = [t for t in found if abs(_bearing(pose, t)) > 90]
        if words & {"front", "ahead", "that", "this"}:
            seen = [t for t in found if abs(_bearing(pose, t)) <= STRAIGHT_AHEAD]
            found = seen or ([] if words & {"front", "ahead"} else found)
        if words & {"nearest", "closest", "nearer", "closer"}:
            return sorted(found, key=lambda t: _distance(pose, t))[:1]
        if words & {"furthest", "farthest", "further", "farther", "far"}:
            return sorted(found, key=lambda t: -_distance(pose, t))[:1]
        if words & {"leftmost"}:
            return across[:1]
        if words & {"rightmost"}:
            return across[-1:]
        if words & {"middle", "centre", "center"}:
            return across[len(across) // 2:][:1] if len(across) % 2 else across
        if words & {"left", "right"} and len(found) > 1:
            side = -1 if "left" in words else 1
            if len(across) <= 2:
                return across[:1] if side < 0 else across[-1:]
            return [t for t in across if _bearing(pose, t) * side > 0]
        return found

    def _pick(self, found, pose, now):
        if not found:
            return Choice(NOT_SEEN, say="I can't see one there.")
        if len(found) == 1:
            self.last = found[0]
            if self.asked and not any(t["id"] == self.last["id"] for t in self.asked):
                self.asked = []  # a new subject, so "the other one" has no meaning yet
            self.asked_at = now
            return Choice(PICKED, self.last, f"Going to the {self.last['name']}.")
        self.asked, self.asked_at, self.asked_pose = found, now, tuple(pose)
        names = {t["name"] for t in found}
        what = f"{len(found)} {found[0]['name']}s" if len(names) == 1 else f"{len(found)} of those"
        bearings = sorted(_bearing(pose, t) for t in found)
        if len(names) == len(found):
            which = " or ".join(f"the {name}" for name in sorted(names))
        elif len(found) == 2 and bearings[1] - bearings[0] < 10:
            which = "the nearer one or the farther one"
        elif len(found) == 2:
            which = "the left one or the right one"
        else:
            which = "which one, counting from the left"
        return Choice(ASK, say=f"I see {what}. {which[0].upper() + which[1:]}?")

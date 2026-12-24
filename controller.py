"""Fly with a real game controller, and take over from the autopilot instantly.

Try it with a pretend drone:  python controller.py          (--setup asks about buttons again)

This file only suggests Sticks and events. It never talks to a drone, and whatever uses it
must still pass the sticks through safety.py.

    sticks, events, touching = controller.read(now)
    if controller.autopilot:
        sticks = ...  # the autopilot's own sticks

Events are plain words: "take off", "land", "stop", "photo", "come back", "autopilot on",
"autopilot off", "motors off warning", "motors off", "connected" and "disconnected".
"""
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import NamedTuple

import pygame
from pygame._sdl2 import controller as gamepads

from follow import Sticks

DEAD_ZONE = 0.2  # worn sticks can rest this far from the middle
FULL = 0.95  # many sticks never quite reach 1
GENTLE = 0.6  # 0 is a straight line, 1 is the softest start
SPEEDS = {"slow": 30, "normal": 50, "fast": 70}  # percent of full stick
TAKE_OFF_SECONDS = 1.0
MOTORS_OFF_SECONDS = 2.0
LAND_AFTER = 5.0  # seconds without a controller
LOW_BATTERY = 25  # percent, the same as safety.py
CLOSE = 0.6  # metres
LONGEST_GAP = 0.5  # readings further apart than this can't prove a button stayed down

TAKE_OFF = ("take off 1", "take off 2")
MOTORS_OFF = ("motors off 1", "motors off 2")

# What each button does. Pygame names buttons by their place on an Xbox controller.
BUTTONS = {
    pygame.CONTROLLER_BUTTON_B: "stop",
    pygame.CONTROLLER_BUTTON_A: "land",
    pygame.CONTROLLER_BUTTON_X: "photo",
    pygame.CONTROLLER_BUTTON_Y: "come back",
    pygame.CONTROLLER_BUTTON_START: "autopilot",
    pygame.CONTROLLER_BUTTON_DPAD_DOWN: "slower",
    pygame.CONTROLLER_BUTTON_DPAD_UP: "faster",
    pygame.CONTROLLER_BUTTON_LEFTSHOULDER: TAKE_OFF[0],
    pygame.CONTROLLER_BUTTON_RIGHTSHOULDER: TAKE_OFF[1],
    # One in each hand and hard to press together by accident. Squeezing both sticks isn't.
    pygame.CONTROLLER_BUTTON_DPAD_LEFT: MOTORS_OFF[0],
    pygame.CONTROLLER_BUTTON_RIGHTSTICK: MOTORS_OFF[1],
}
AXES = (pygame.CONTROLLER_AXIS_LEFTX, pygame.CONTROLLER_AXIS_LEFTY,
        pygame.CONTROLLER_AXIS_RIGHTX, pygame.CONTROLLER_AXIS_RIGHTY)
PAD_EVENTS = (
    pygame.JOYAXISMOTION, pygame.JOYBALLMOTION, pygame.JOYHATMOTION, pygame.JOYBUTTONDOWN,
    pygame.JOYBUTTONUP, pygame.JOYDEVICEADDED, pygame.JOYDEVICEREMOVED,
    pygame.CONTROLLERAXISMOTION, pygame.CONTROLLERBUTTONDOWN, pygame.CONTROLLERBUTTONUP,
    pygame.CONTROLLERDEVICEADDED, pygame.CONTROLLERDEVICEREMOVED,
    pygame.CONTROLLERDEVICEREMAPPED,
)
SETTINGS = {
    "SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS": "1",  # stop must work behind other windows too
    "SDL_GAMECONTROLLER_USE_BUTTON_LABELS": "0",  # same places on a Switch controller
    "SDL_JOYSTICK_HIDAPI_PS4_RUMBLE": "1",  # vibrate over Bluetooth
    "SDL_JOYSTICK_HIDAPI_PS5_RUMBLE": "1",
}
SAVED = Path.home() / ".config" / "autonomous-drone" / "controllers.json"


class PadState(NamedTuple):
    """One controller at one moment."""

    key: object  # different for every controller, and for every time one is plugged in
    name: str
    axes: tuple  # left x, left y, right x, right y, from -1 to 1. Up is NEGATIVE.
    down: frozenset = frozenset()  # what the held buttons do, such as "land"
    tapped: frozenset = frozenset()  # pressed since the last reading, even if let go again
    flicked: bool = False  # a stick moved since the last reading, even if it's back


class Reading(NamedTuple):
    sticks: Sticks
    events: list
    touching: bool  # a stick is pushed or stop is pressed. Other buttons don't count.


class _Memory:
    """What one controller was doing at the last reading."""

    def __init__(self, state):
        # Held since before we could see it, so not a new press. Stop and land always count.
        self.stale = set(state.down) - {"stop", "land"}
        self.down = set(self.stale)
        self.used = True  # a controller must be seen at rest before a touch is a new touch
        self.centred = False  # sticks do nothing until they have been let go once


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def shape(value, limit):
    """Stick position (-1 to 1) to speed: zero when resting, gentle first, then up to the limit."""
    push = min(1.0, (abs(value) - DEAD_ZONE) / (FULL - DEAD_ZONE))
    if push <= 0:
        return 0
    return round(math.copysign(((1 - GENTLE) * push + GENTLE * push ** 3) * limit, value))


def _moved(state):
    return state.flicked or any(abs(value) > DEAD_ZONE for value in state.axes)


def _working(state):
    """A controller sending nonsense counts as unplugged."""
    try:
        return (len(state.axes) == 4 and all(_number(value) for value in state.axes)
                and all(isinstance(held, (set, frozenset)) for held in (state.down, state.tapped)))
    except (AttributeError, TypeError):
        return False


def _good_answers(saved):
    """True if saved setup answers are complete enough to fly with."""
    try:
        axes, buttons = saved["axes"], saved["buttons"]
        return (
            len(axes) == 4 and len({number for number, _ in axes}) == 4
            and all(type(number) is int and number >= 0 and sign in (-1, 1)
                    for number, sign in axes)
            and {"stop", "land"} <= set(buttons) <= set(BUTTONS.values())
            and all(kind in ("button", "hat") and len(where) == (1 if kind == "button" else 3)
                    and all(type(part) is int for part in where) and where[0] >= 0
                    for kind, *where in buttons.values())
            and len({tuple(value) for value in buttons.values()}) == len(buttons)
        )
    except (KeyError, TypeError, ValueError, AttributeError):
        return False


class _Pad:
    """One open controller: a kind pygame knows, one set up by hand, or an unknown one."""

    def __init__(self, index, joystick, saved):
        self.joystick = joystick
        self.key = joystick.get_instance_id()
        self.guid, self.name = joystick.get_guid(), joystick.get_name()
        self.answers = saved.get(self.guid)
        self.standard = None
        if self.answers is None and gamepads.is_controller(index):
            self.standard = gamepads.Controller(index)
            self.name = self.standard.name or self.name
        self.known = self.standard is not None or self.answers is not None

    def raw(self):
        """Every axis, button and hat, for the setup."""
        pad = self.joystick
        return (tuple(pad.get_axis(i) for i in range(pad.get_numaxes())),
                tuple(pad.get_button(i) for i in range(pad.get_numbuttons())),
                tuple(pad.get_hat(i) for i in range(pad.get_numhats())))

    def _pressed(self, kind, number, across=0, up=0):
        pad = self.joystick
        if kind == "button":
            return number < pad.get_numbuttons() and pad.get_button(number)
        if number >= pad.get_numhats():
            return False
        x, y = pad.get_hat(number)
        return (across != 0 and x == across) or (up != 0 and y == up)

    def state(self, events):
        tapped, flicked = set(), False
        if self.standard is not None:
            axes = tuple(self.standard.get_axis(axis) / 32767 for axis in AXES)
            down = {name for button, name in BUTTONS.items() if self.standard.get_button(button)}
            for event in events:
                if event.type == pygame.CONTROLLERBUTTONDOWN and event.button in BUTTONS:
                    tapped.add(BUTTONS[event.button])
                elif event.type == pygame.CONTROLLERAXISMOTION and event.axis in AXES:
                    flicked |= abs(event.value / 32767) > DEAD_ZONE
        else:
            count = self.joystick.get_numaxes()
            axes = tuple(self.joystick.get_axis(number) * sign if number < count else math.nan
                         for number, sign in self.answers["axes"])
            sticks = {number for number, _ in self.answers["axes"]}
            buttons = self.answers["buttons"]
            down = {name for name, where in buttons.items() if self._pressed(*where)}
            for event in events:
                if event.type == pygame.JOYBUTTONDOWN:
                    tapped |= {name for name, where in buttons.items()
                               if where == ["button", event.button]}
                elif event.type == pygame.JOYHATMOTION:
                    tapped |= {name for name, (kind, *where) in buttons.items()
                               if kind == "hat" and where[0] == event.hat
                               and ((where[1] and event.value[0] == where[1])
                                    or (where[2] and event.value[1] == where[2]))}
                elif event.type == pygame.JOYAXISMOTION and event.axis in sticks:
                    flicked |= abs(event.value) > DEAD_ZONE
        return PadState(self.key, self.name, axes, frozenset(down), frozenset(tapped), flicked)


class PygamePads:
    """Every controller plugged in to this computer, by USB or Bluetooth.

    Must be used from the main thread. If your program has a pygame window, open it first, and
    call Controller.read() before your own pygame.event.get(), so quick taps aren't lost.
    """

    def __init__(self, saved_file=SAVED):
        self.saved_file = Path(saved_file)
        self.saved = self._load()
        self.unknown = None  # (key, name, raw values) of a controller that needs setting up
        self._open = {}
        for name, value in SETTINGS.items():
            os.environ.setdefault(name, value)
        if not pygame.display.get_init():
            # Pygame needs a screen for its events. A hidden one can't steal OpenCV's key presses.
            driver = os.environ.get("SDL_VIDEODRIVER")
            os.environ["SDL_VIDEODRIVER"] = "dummy"
            try:
                pygame.display.init()
            finally:
                del os.environ["SDL_VIDEODRIVER"]
                if driver is not None:
                    os.environ["SDL_VIDEODRIVER"] = driver
        # The settings above are only read when controllers start, so start them again.
        gamepads.quit()
        pygame.joystick.quit()
        pygame.joystick.init()
        gamepads.init()

    def poll(self):
        """The state of every controller that can fly."""
        events = {}
        for event in pygame.event.get(PAD_EVENTS):
            events.setdefault(getattr(event, "instance_id", None), []).append(event)
        found = {}
        for index in range(pygame.joystick.get_count()):
            joystick = pygame.joystick.Joystick(index)
            key = joystick.get_instance_id()
            pad = self._open.get(key)
            if pad is None or not pad.known and pad.guid in self.saved:
                pad = _Pad(index, joystick, self.saved)
            found[key] = pad
        self._open = found
        self.unknown = next(((pad.key, pad.name, pad.raw())
                             for pad in found.values() if not pad.known), None)
        return [pad.state(events.get(pad.key, ())) for pad in found.values() if pad.known]

    def rumble(self, key, low, high, milliseconds):
        """Vibrate. False if this controller can't."""
        pad = self._open.get(key)
        return pad is not None and bool((pad.standard or pad.joystick).rumble(
            low, high, milliseconds))

    # --- setup answers --------------------------------------------------------------
    def _load(self):
        try:
            saved = json.loads(self.saved_file.read_text())
            return {guid: answers for guid, answers in saved.items() if _good_answers(answers)}
        except FileNotFoundError:
            return {}
        except (OSError, ValueError, AttributeError) as error:
            print(f"Couldn't read {self.saved_file}, so controllers need setting up: {error}")
            return {}

    def save(self, key, answers):
        """Remember the answers for this kind of controller, now and next time."""
        self.saved[self._open[key].guid] = answers
        try:
            self.saved_file.parent.mkdir(parents=True, exist_ok=True)
            self.saved_file.write_text(json.dumps(self.saved, indent=2))
        except OSError as error:
            print(f"Couldn't save the controller setup, so it only lasts until you quit: {error}")


class Setup:
    """Asks for each stick and button in turn, for a controller pygame doesn't know."""

    STILL = 0.5  # seconds at rest before the first question
    STICKS = (("Push the LEFT stick RIGHT", 1), ("Push the LEFT stick UP", -1),
              ("Push the RIGHT stick RIGHT", 1), ("Push the RIGHT stick UP", -1))
    BUTTONS = (
        ("stop", "STOP"), ("land", "LAND"), (TAKE_OFF[0], "TAKE OFF, first of two"),
        (TAKE_OFF[1], "TAKE OFF, second of two"), (MOTORS_OFF[0], "MOTORS OFF, first of two"),
        (MOTORS_OFF[1], "MOTORS OFF, second of two"), ("autopilot", "AUTOPILOT ON"),
        ("come back", "COME BACK"), ("photo", "PHOTO"), ("slower", "SLOWER"),
        ("faster", "FASTER"),
    )

    def __init__(self, key, name):
        self.key, self.name = key, name
        self.axes, self.buttons = [], {}
        self.place = 0  # which question we are on
        self.note = ""
        self._rest = self._since = None
        self._ready = False  # everything must be let go between answers

    @property
    def done(self):
        return self.place == len(self.STICKS) + len(self.BUTTONS)

    @property
    def answers(self):
        return {"name": self.name, "axes": self.axes, "buttons": self.buttons}

    @property
    def question(self):
        if self._rest is None:
            return "New controller. Put it down for a moment"
        if self.place < len(self.STICKS):
            words = self.STICKS[self.place][0]
        else:
            words = f"Press the button for {self.BUTTONS[self.place - len(self.STICKS)][1]}"
        number = f"{self.place + 1} of {len(self.STICKS) + len(self.BUTTONS)}"
        return f"{number}: {words}" + (f" ({self.note})" if self.note else "")

    def skip(self):
        """Leave out a button this controller doesn't have. Sticks, stop and land are needed."""
        if not self.done and self.place >= len(self.STICKS) + 2:
            self.place, self._ready, self.note = self.place + 1, False, ""
            return True
        self.note = "this one is needed"
        return False

    def update(self, raw, now):
        axes, buttons, hats = raw
        if self.done or not _number(now) or not all(_number(value) for value in axes):
            return
        pressed = [["button", number] for number, down in enumerate(buttons) if down]
        for number, (x, y) in enumerate(hats):
            pressed += [["hat", number, x, 0]] if x else []
            pressed += [["hat", number, 0, y]] if y else []
        if self._rest is None:
            if self._since is None or pressed or max(
                    (abs(a - b) for a, b in zip(axes, self._since[1])), default=0) > 0.05:
                self._since = (now, axes)
            elif now - self._since[0] >= self.STILL:
                self._rest = axes
            return
        pushed = [(abs(value), number, value) for number, value in enumerate(axes)
                  if number < len(self._rest) and abs(self._rest[number]) < 0.3
                  and abs(value) > 0.6]
        if not self._ready:
            self._ready = not pressed and not pushed
        elif self.place < len(self.STICKS):
            if pushed:
                _, number, value = max(pushed)
                if number in [used for used, _ in self.axes]:
                    self._answer("that one is already used")
                else:
                    wanted = self.STICKS[self.place][1]
                    self.axes.append([number, wanted if value > 0 else -wanted])
                    self._answer()
        elif pressed:
            if pressed[0] in self.buttons.values():
                self._answer("that one is already used")
            else:
                self.buttons[self.BUTTONS[self.place - len(self.STICKS)][0]] = pressed[0]
                self._answer()

    def _answer(self, problem=""):
        self.note, self._ready = problem, False
        self.place += not problem


class Controller:
    def __init__(self, pads=None):
        self.autopilot = False  # True only after a person presses the button for it
        self.speed = "slow"
        self.message = "No controller. The keyboard still works."
        self.warning = ""  # must be shown large: the motors are about to stop
        self.hold = ("", 0.0)  # which two-button hold is running, and how far it is (0 to 1)
        self.state = None  # the controller in charge, for drawing
        self.setup = None  # questions still to answer for an unknown controller
        self._pads = PygamePads() if pads is None else pads
        self._memory = {}
        self._pad = None  # key of the controller in charge
        self._lost = None  # seconds since it disconnected
        self._land_asked = False
        self._held = {TAKE_OFF: None, MOTORS_OFF: None}  # seconds, or None when not held
        self._now = None
        self._touching = False
        self._trouble = ""
        self._buzzed = {}  # when each kind of vibration last started

    @property
    def connected(self):
        return self.state is not None

    def read(self, now, keyboard=False):
        """What the person wants right now. Pass keyboard=True while they fly with the keys."""
        step = self._time_since_last(now)
        try:
            states = [state for state in self._pads.poll() if _working(state)]
        except Exception as error:  # a broken controller must never stop the program
            if str(error) != self._trouble:
                self._trouble = str(error)
                print(f"Controller trouble: {error}")
            states = []
        events = []

        new = [state.key for state in states if state.key not in self._memory]
        self._memory = {state.key: self._memory.get(state.key) or _Memory(state)
                        for state in states}
        pressed = {state.key: self._presses(state) for state in states}
        self._choose_pad(states, new, pressed, step, keyboard, events)
        state = self.state

        # Stop, land and grabbing a stick work from any controller.
        anything = set().union(*pressed.values())
        stopping = "stop" in anything or any("stop" in s.down for s in states)
        moving = any(_moved(s) for s in states)
        self._touching = moving or stopping
        self._set_up(states)
        for name in ("stop", "land"):
            if name in anything:
                events.append(name)
                self.message = "Stopped" if name == "stop" else "Landing"
        by_hand = self._touching or keyboard or "land" in anything

        cutting = False
        if state is not None:
            mine = pressed[state.key]
            cutting = self._motors_off(state, mine, step, events)
            self._take_off(state, mine, step, moving or stopping, events)
            self._single_buttons(mine, by_hand or cutting, events)
        else:
            self._drop_holds()

        if self.autopilot and (by_hand or cutting):
            self._take_over(events)

        sticks = Sticks()
        for each in states:
            memory = self._memory[each.key]
            if stopping or "land" in anything:
                memory.centred = False
            elif not _moved(each):
                memory.centred = True
            elif each is state and not memory.centred:
                self.message = "Let go of both sticks first"
            elif each is state and not cutting:
                sticks = self._sticks(state)
            memory.down = set(each.down)
            memory.stale &= memory.down
            memory.used = _moved(each) or bool(each.down)
        return Reading(sticks, events, self._touching)

    def start_autopilot(self):
        """For the keyboard's autopilot key. Refused while a stick is pushed."""
        if self._touching or self._lost is not None:
            self.message = "Let go of both sticks first"
            return False
        self.autopilot = True
        self.message = "Autopilot on. Move a stick to take over"
        return True

    def stop(self):
        """For the keyboard's stop key. The sticks do nothing until they are let go."""
        if self.autopilot:
            self.autopilot = False
            self.message = "You have control"
        for memory in self._memory.values():
            memory.centred = False

    def feel(self, now, battery=None, nearest=None):
        """Vibrate for something close (metres) or a low battery (percent).

        Call it as often as you like. Returns what it vibrated for, or None. Unknown numbers
        don't vibrate, so a still controller never means the way is clear.
        """
        if not _number(now) or self._recent("take over", now, 0.4):
            return None
        if _number(nearest) and 0 <= nearest < CLOSE:
            if self._recent("close", now, 0.4):
                return None
            return self._buzz("close", now, 0.0, 1 - 0.7 * nearest / CLOSE, 150)
        if _number(battery) and 0 <= battery < LOW_BATTERY:
            if not self._recent("battery", now, 10):
                return self._buzz("battery", now, 0.6, 0.0, 600)
        return None

    # --- the parts of one reading ---------------------------------------------------
    def _time_since_last(self, now):
        """Seconds since the last reading. A missing or backwards time counts as none."""
        if not _number(now):
            return 0.0
        before, self._now = self._now, now
        return max(0.0, now - before) if before is not None else 0.0

    def _set_up(self, states):
        """Ask about an unknown controller, but only while no other one is flying."""
        unknown = getattr(self._pads, "unknown", None)
        if unknown is None or states:
            self.setup = None
            return
        key, name, raw = unknown
        if self.setup is None or self.setup.key != key:
            self.setup = Setup(key, name)
        self.setup.update(raw, self._now)
        self.message = self.setup.question if not self.setup.done else "Controller saved"
        if self.setup.done:
            self._pads.save(key, self.setup.answers)
            self.setup = None

    def _presses(self, state):
        memory = self._memory[state.key]
        return ((set(state.down) - memory.down) | set(state.tapped)) - memory.stale

    def _choose_pad(self, states, new, pressed, step, keyboard, events):
        """One controller flies. Another can take its place when nobody is using the first."""
        by_key = {state.key: state for state in states}
        if self._pad is not None and self._pad not in by_key:
            self._pad, self._lost, self._land_asked = None, 0.0, False
            step = 0.0
            self.message = "Controller disconnected. Hovering, then landing in 5 seconds"
            events.append("disconnected")
            if self.autopilot:
                self.autopilot = False
                events.append("autopilot off")
        if keyboard and self._lost is not None:
            self._lost = None
            self.message = "Flying with the keyboard"

        chosen = by_key.get(self._pad)
        touched = [s for s in states if not self._memory[s.key].used
                   and (_moved(s) or pressed[s.key])]
        if chosen is None:
            returned = [by_key[key] for key in new]
            options = returned or touched or (states if self._lost is None else [])
            chosen = options[0] if options else None
        elif not (_moved(chosen) or chosen.down or pressed[chosen.key]):
            chosen = next((s for s in touched if s is not chosen), chosen)

        if chosen is not None and chosen.key != self._pad:
            self._pad, self._lost = chosen.key, None
            self._drop_holds()
            self.message = f"Flying with {chosen.name}"
            events.append("connected")
        self.state = chosen

        if self._lost is not None:
            self._lost += step
            if self._lost >= LAND_AFTER and not self._land_asked:
                self._land_asked = True
                self.message = "Controller still gone. Landing"
                events.append("land")

    def _recent(self, why, now, seconds):
        return why in self._buzzed and 0 <= now - self._buzzed[why] < seconds

    def _buzz(self, why, now, low, high, milliseconds):
        """Vibration is a bonus: a controller that can't, or fails, changes nothing else."""
        if now is not None:
            self._buzzed[why] = now
        try:
            if self.state and self._pads.rumble(self.state.key, low, high, milliseconds):
                return why
        except Exception:
            pass
        return None

    def _take_over(self, events):
        self.autopilot = False
        events.append("autopilot off")
        self.message = "You have control"
        self._buzz("take over", self._now, 1.0, 1.0, 300)

    def _drop_holds(self):
        self._held = {TAKE_OFF: None, MOTORS_OFF: None}
        self.hold, self.warning = ("", 0.0), ""

    def _count_hold(self, pair, state, mine, step):
        """Seconds a pair of buttons has been held, or None. Letting go starts again."""
        stale = self._memory[state.key].stale
        if not all(button in state.down and button not in stale for button in pair):
            self._held[pair] = None
        elif self._held[pair] is None or any(button in mine for button in pair):
            self._held[pair] = 0.0  # a new press, even if it was only let go for a moment
        else:
            self._held[pair] += step
        return self._held[pair]

    def _take_off(self, state, mine, step, touching, events):
        """Everything must be calm for the whole second, or it starts again."""
        before = self._held[TAKE_OFF]
        calm = not touching and set(state.down) <= set(TAKE_OFF) and step <= LONGEST_GAP
        if not calm and before is not None and before < TAKE_OFF_SECONDS:
            self._held[TAKE_OFF] = None
        held = self._count_hold(TAKE_OFF, state, mine, step)
        if held is None and before is not None and before < TAKE_OFF_SECONDS:
            self.message = "Take off cancelled"
        if held is None or (before is not None and before >= TAKE_OFF_SECONDS):
            return
        if not calm:
            self._held[TAKE_OFF] = 0.0
            return
        self.hold = ("Take off", min(1.0, held / TAKE_OFF_SECONDS))
        self.message = "Keep holding to take off"
        if held >= TAKE_OFF_SECONDS:
            self.autopilot = False  # a person always flies first
            self.message = "Taking off"
            events.append("take off")

    def _motors_off(self, state, mine, step, events):
        """Returns True while both buttons are down. Slow readings only make it take longer."""
        before = self._held[MOTORS_OFF]
        held = self._count_hold(MOTORS_OFF, state, mine, min(step, LONGEST_GAP))
        self.hold, self.warning = ("", 0.0), ""
        if held is None:
            return False
        if before is None or held < before:
            events.append("motors off warning")
        if before is None or before < MOTORS_OFF_SECONDS or held < before:
            left = max(0.0, MOTORS_OFF_SECONDS - held)
            self.hold = ("Motors off", 1 - left / MOTORS_OFF_SECONDS)
            self.warning = f"MOTORS OFF IN {left:.1f} s. THE DRONE WILL FALL. Let go to cancel"
            if not left:
                self.warning = "MOTORS OFF. THE DRONE FALLS"
                self.message = "Motors off"
                events.append("motors off")
        return True

    def _single_buttons(self, mine, by_hand, events):
        names = list(SPEEDS)
        change = ("faster" in mine) - ("slower" in mine)
        if change:
            place = max(0, min(len(names) - 1, names.index(self.speed) + change))
            self.speed = names[place]
            self.message = f"Speed: {self.speed}"
        if "photo" in mine:
            events.append("photo")
        for button, event in (("come back", "come back"), ("autopilot", "autopilot on")):
            if button not in mine:
                continue
            if by_hand:
                self.message = "Let go of both sticks first"
            else:
                # Coming back is the drone flying itself, so a stick must cancel that too.
                self.autopilot = True
                self.message = f"{event.capitalize()}. Move a stick to take over"
                events.append(event)

    def _sticks(self, state):
        limit = SPEEDS[self.speed]
        left_x, left_y, right_x, right_y = state.axes
        # Up is negative on a controller and positive for the drone. This is the only flip.
        return Sticks(sideways=shape(right_x, limit), forward=shape(-right_y, limit),
                      climb=shape(-left_y, limit), turn=shape(left_x, limit))


# --- the demo: a pretend drone in a pretend room ------------------------------------

SIZE = (1200, 760)
FRAMES = 60  # readings a second
BACK, CARD, LINE = (18, 19, 23), (30, 32, 38), (70, 74, 84)
WHITE, GREY = (238, 240, 244), (150, 155, 166)
GREEN, AMBER, RED, BLUE = (70, 205, 120), (255, 190, 70), (245, 80, 80), (90, 160, 255)

LAYOUTS = {  # stop, land, photo, come back, autopilot, both take off buttons
    "xbox": ("B", "A", "X", "Y", "Menu", "LB + RB"),
    "playstation": ("Circle", "Cross", "Square", "Triangle", "Options", "L1 + R1"),
    "switch": ("A", "B", "Y", "X", "+", "L + R"),
}


def layout(name):
    """The words printed on this controller. Unknown ones get the Xbox names."""
    name = str(name).lower()
    if any(word in name for word in ("ps3", "ps4", "ps5", "dualshock", "dualsense", "sony",
                                     "playstation")):
        return "playstation"
    if any(word in name for word in ("switch", "nintendo", "joy-con", "pro controller")):
        return "switch"
    return "xbox"


def keyboard_sticks(keys, speed):
    """The same keys as tello_remote.py."""
    limit = SPEEDS[speed]

    def axis(plus, minus):
        return (bool(keys[plus]) - bool(keys[minus])) * limit

    return Sticks(sideways=axis(pygame.K_d, pygame.K_a), forward=axis(pygame.K_w, pygame.K_s),
                  climb=axis(pygame.K_UP, pygame.K_DOWN), turn=axis(pygame.K_RIGHT, pygame.K_LEFT))


class Flight:
    """The pretend drone, its room, and a simple autopilot to take over from."""

    def __init__(self, seed=3):
        import cv2
        import numpy as np

        from planner import Planner
        from safety import Safety
        from world import World

        self.world, self.safety, self.planner = World(seed), Safety(), Planner()
        self.mode, self.height, self.battery = "on the ground", 0.0, 90.0
        self.goals, self.reason, self.nearest = [], "", None
        self._looked = None
        # The autopilot here is given the real map. It's only something to take over from.
        blocked = (self.world.cells == 100).astype(np.uint8)
        for target in self.world.targets:
            blocked[int(target["y"] / 0.1), int(target["x"] / 0.1)] = 1
        self.cells = cv2.dilate(blocked, np.ones((7, 7), np.uint8)).astype(np.int8) * 100

    def act(self, event):
        """Do what an event asks. Returns words to show, or None."""
        flying = self.mode in ("taking off", "flying")
        if event == "take off" and self.mode == "on the ground":
            self.safety.reset()
            self.goals, self.world.collided = [], False
            self.mode = "taking off"
        elif event == "land" and flying:
            self.mode = "landing"
        elif event == "motors off" and self.mode != "on the ground":
            self.mode, self.height = "on the ground", 0.0
            return "Motors off. The drone fell"
        elif event == "photo":
            return "Click! (a pretend photo)"
        elif event == "come back":
            self.goals = [self.world.start[:2]]
        elif event == "autopilot on":
            self.goals = [(target["x"], target["y"]) for target in self.world.targets]
        return None

    def autopilot(self, now):
        """Sticks from the planner, and whether it has finished."""
        if not self.goals:
            return Sticks(), True
        person = self.world.person
        sticks, status, _ = self.planner.update(
            self.cells, self.world.origin, self.world.cell_size, self.world.pose,
            self.goals[0], [(person.x, person.y, 0.0, 0.0, 0.1)], now)
        if status in ("ARRIVED", "NO_ROUTE"):
            self.goals.pop(0)
        return sticks, False

    def step(self, sticks, now, seconds):
        """Move the drone. Everything goes through safety.py first. Returns the final sticks."""
        if self.mode == "flying":
            sticks, action, self.reason = self.safety.check(
                sticks, self.battery, self.height * 100, now, now)
            if action == "land":
                self.mode = "landing"
        else:
            sticks, self.reason = Sticks(), ""
        if self.mode == "taking off":
            self.height = min(1.2, self.height + 0.8 * seconds)
            self.world.height = max(0.5, self.height)
            if self.height == 1.2:
                self.mode = "flying"
        elif self.mode == "landing":
            self.height = max(0.0, self.height - 0.6 * seconds)
            if self.height == 0:
                self.mode = "on the ground"
        self.world.step(sticks, seconds)
        if self.mode == "flying":
            self.height = self.world.height
            if self._looked is None or not 0 <= now - self._looked < 0.1:
                self._looked = now
                ahead = self.world.depth_picture(noise=False)[330:390, 320:640]
                self.nearest = float(ahead.min())
        else:
            self.nearest = None
        return sticks


class Screen:
    def __init__(self):
        self.window = pygame.display.set_mode(SIZE)
        pygame.display.set_caption("Game controller - pretend flight")
        self.fonts = {size: pygame.font.SysFont("helveticaneue,helvetica,arial", size)
                      for size in (15, 18, 24, 34)}

    def words(self, words, x, y, color=WHITE, size=18, middle=False):
        picture = self.fonts[size].render(words, True, color)
        where = picture.get_rect(center=(x, y)) if middle else picture.get_rect(topleft=(x, y))
        self.window.blit(picture, where)
        return where.right

    def card(self, x, y, width, height, color=CARD):
        pygame.draw.rect(self.window, color, (x, y, width, height), border_radius=14)

    def draw(self, control, flight, asked, sent, note, by_keys):
        self.window.fill(BACK)
        self._pad(control, by_keys)
        self._status(control, flight, asked, sent, note, by_keys)
        self._buttons(control)
        self._room(flight)
        if control.warning:
            self.card(150, 330, 900, 90, RED)
            self.words(control.warning, 600, 375, WHITE, 24, middle=True)
        elif control.setup:
            self.card(150, 320, 900, 110, BLUE)
            self.words(control.setup.question, 600, 360, WHITE, 24, middle=True)
            self.words("N  skip this button      R  start again", 600, 400, WHITE, 18, middle=True)
        pygame.display.flip()

    def _pad(self, control, by_keys):
        self.card(20, 20, 560, 300)
        state = control.state
        down = state.down if state else frozenset()
        axes = state.axes if state else (0.0,) * 4
        title = state.name if state else "No controller plugged in. The keyboard works"
        self.words(title[:52], 40, 32, WHITE if state else AMBER, 18)
        self.words(f"Speed: {control.speed} ({SPEEDS[control.speed]})", 420, 32, GREY, 18)

        def button(name, x, y, words="", radius=17, color=GREEN):
            lit = name in down
            pygame.draw.circle(self.window, color if lit else BACK, (x, y), radius)
            pygame.draw.circle(self.window, color if lit else LINE, (x, y), radius, 2)
            self.words(words, x, y, BACK if lit else GREY, 15, middle=True)

        kind = layout(state.name if state else "")
        for x, name, words in ((70, TAKE_OFF[0], 0), (400, TAKE_OFF[1], 1)):
            lit = name in down
            pygame.draw.rect(self.window, GREEN if lit else BACK, (x, 66, 130, 26), border_radius=9)
            pygame.draw.rect(self.window, LINE, (x, 66, 130, 26), 2, border_radius=9)
            self.words(LAYOUTS[kind][5].split(" + ")[words], x + 65, 79,
                       BACK if lit else GREY, 15, middle=True)
        for x, first, moves in ((160, 0, ("climb", "sink", "turn")),
                                (400, 2, ("forward", "back", "sideways"))):
            clicked = first == 2 and MOTORS_OFF[1] in down
            pygame.draw.circle(self.window, BACK, (x, 200), 62)
            pygame.draw.circle(self.window, RED if clicked else LINE, (x, 200), 62, 2)
            pygame.draw.circle(self.window, LINE, (x, 200), round(62 * DEAD_ZONE), 1)
            across, up = (max(-1.0, min(1.0, axis)) for axis in axes[first:first + 2])
            moved = max(abs(across), abs(up)) > DEAD_ZONE
            spot = (round(x + across * 46), round(200 + up * 46))
            pygame.draw.circle(self.window, GREEN if moved else GREY, spot, 15)
            self.words(moves[0], x, 128, GREY, 15, middle=True)
            self.words(moves[1], x, 274, GREY, 15, middle=True)
            self.words(moves[2], x, 296, GREY, 15, middle=True)
        for name, x, y, words in (("faster", 60, 172, "+"), ("slower", 60, 228, "-"),
                                  (MOTORS_OFF[0], 38, 200, "<")):
            button(name, x, y, words, 13, RED if name in MOTORS_OFF else GREEN)
        letters = LAYOUTS[kind]
        short = [w if len(w) == 1 else "" for w in letters]
        button("stop", 548, 200, short[0], 15, RED)
        button("land", 518, 230, short[1], 15, AMBER)
        button("photo", 488, 200, short[2], 15)
        button("come back", 518, 170, short[3], 15)
        button("autopilot", 280, 150, short[4], 13, BLUE)
        self.words(letters[4], 280, 126, GREY, 15, middle=True)

        name, amount = control.hold
        if name:
            color = RED if name == "Motors off" else GREEN
            pygame.draw.circle(self.window, LINE, (280, 220), 34, 6)
            box = pygame.Rect(246, 186, 68, 68)
            pygame.draw.arc(self.window, color, box, math.pi / 2 - amount * 2 * math.pi,
                            math.pi / 2, 6)
            self.words(name, 280, 274, color, 15, middle=True)

    def _status(self, control, flight, asked, sent, note, by_keys):
        self.card(20, 335, 560, 165)
        if control.autopilot:
            who, color = "AUTOPILOT", BLUE
        elif by_keys or not control.connected:
            who, color = "KEYBOARD", GREEN
        else:
            who, color = "YOU HAVE CONTROL", GREEN
        self.words(who, 40, 347, color, 34)
        self.words(note or control.message, 40, 392, AMBER, 18)
        for x, name, sticks in ((40, "Asked for", asked), (310, "After safety.py", sent)):
            self.words(name, x, 422, GREY, 15)
            for place, (label, value) in enumerate(zip(("side", "fwd", "climb", "turn"), sticks)):
                self.words(f"{value:+d}" if value else "0", x + place * 62, 442,
                           GREEN if value else GREY, 18)
                self.words(label, x + place * 62, 466, GREY, 15)

    def _buttons(self, control):
        self.card(20, 515, 560, 225)
        kind = layout(control.state.name if control.state else "")
        stop, land, photo, back, start, take_off = LAYOUTS[kind]
        rows = (("Take off", f"hold {take_off} for 1 s", "T"), ("Land", land, "L"),
                ("Stop", stop, "Space"), ("Autopilot on", start, "G"), ("Come back", back, "C"),
                ("Photo", photo, "P"), ("Speed", "D-pad up / down", "1 2 3"),
                ("Motors off", "hold D-pad left + press right stick, 2 s", "Backspace"))
        self.words("Controller", 180, 524, GREY, 15)
        self.words("Keyboard", 475, 524, GREY, 15)
        for place, (what, button, key) in enumerate(rows):
            y = 546 + place * 23
            self.words(what, 40, y, RED if what == "Motors off" else WHITE, 15)
            self.words(button, 180, y, GREY, 15)
            self.words(key, 475, y, GREY, 15)

    def _room(self, flight):
        import cv2

        room = cv2.cvtColor(flight.world.draw(), cv2.COLOR_BGR2RGB)
        room = cv2.resize(room, (580, 580), interpolation=cv2.INTER_AREA)
        self.window.blit(pygame.image.frombuffer(room.tobytes(), (580, 580), "RGB"), (600, 20))
        self.card(600, 615, 580, 125)
        self.words(flight.mode.capitalize(), 620, 626, WHITE, 24)
        low = flight.battery < LOW_BATTERY
        self.words(f"{flight.height:.1f} m high", 800, 632, GREY, 18)
        self.words(f"Battery {flight.battery:.0f}%", 910, 632, RED if low else GREY, 18)
        if flight.nearest is not None:
            close = flight.nearest < CLOSE
            self.words(f"{flight.nearest:.1f} m ahead", 1050, 632, RED if close else GREY, 18)
        if flight.world.collided:
            words, color = f"Bumped into the {flight.world.collided_with}", RED
        else:
            words, color = flight.reason, GREY
        self.words(words, 620, 666, color, 18)
        self.words("W A S D move    Arrows climb and turn    B pretend low battery    Q quit",
                   620, 704, GREY, 15)


KEYS = {pygame.K_t: "take off", pygame.K_l: "land", pygame.K_ESCAPE: "land",
        pygame.K_SPACE: "stop", pygame.K_p: "photo", pygame.K_c: "come back",
        pygame.K_g: "autopilot on", pygame.K_BACKSPACE: "motors off"}


class Demo:
    def __init__(self, control=None):
        pygame.init()
        self.screen, self.flight = Screen(), Flight()
        self.control = control or Controller()
        self.asked = self.sent = Sticks()
        self.note, self.note_until, self.before = "", 0.0, None

    def frame(self, now):
        """One reading, one step of the drone and one picture. False when it's time to quit."""
        control, flight = self.control, self.flight
        pygame.event.pump()
        keys = keyboard_sticks(pygame.key.get_pressed(), control.speed)
        if not pygame.key.get_focused():
            keys = Sticks()  # our window isn't in front
        # Read before pygame.event.get(), which would throw the controller's events away.
        reading = control.read(now, keyboard=any(keys))
        events, running = list(reading.events), True
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                running &= event.key != pygame.K_q
                events += self._key(event.key)

        for event in events:
            if event in ("autopilot on", "come back") and flight.mode != "flying":
                control.stop()
                words = "Take off first"
            else:
                words = flight.act(event)
            if words:
                self.note, self.note_until = words, now + 3
        if now > self.note_until or control.warning:
            self.note = ""

        self.asked = keys if any(keys) else reading.sticks
        if {"stop", "land", "motors off"} & set(events):
            self.asked = Sticks()
        elif control.autopilot:
            self.asked, finished = flight.autopilot(now)
            if finished:
                control.stop()
                self.note, self.note_until = "Autopilot finished. You have control", now + 3
        seconds = min(max(0.0, now - self.before), 0.1) if self.before is not None else 0.0
        self.before = now
        self.sent = flight.step(self.asked, now, seconds)
        control.feel(now, flight.battery, flight.nearest)
        self.screen.draw(control, flight, self.asked, self.sent, self.note, any(keys))
        return running

    def _key(self, key):
        """What a key does, as events. The same words the controller uses."""
        control, event = self.control, KEYS.get(key)
        if pygame.K_1 <= key <= pygame.K_3:
            control.speed = list(SPEEDS)[key - pygame.K_1]
        elif key == pygame.K_b:
            self.flight.battery = 90.0 if self.flight.battery < LOW_BATTERY else 20.0
        elif control.setup and key == pygame.K_n:
            control.setup.skip()
        elif control.setup and key == pygame.K_r:
            control.setup = None  # it starts again at the next reading
        if event in ("stop", "land", "motors off", "take off"):
            control.stop()
        elif event in ("come back", "autopilot on") and not control.start_autopilot():
            return []
        return [event] if event else []


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv == ["--setup"]:
        SAVED.unlink(missing_ok=True)
    elif argv:
        print(__doc__)
        return 1
    demo, clock = Demo(), pygame.time.Clock()
    try:
        while demo.frame(time.monotonic()):
            clock.tick(FRAMES)
    except KeyboardInterrupt:
        pass
    finally:
        pygame.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())

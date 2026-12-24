import ast
import ctypes
import json
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # no windows while testing

import pygame

sys.path.insert(0, str(Path(__file__).parent.parent))
import controller as c
from follow import Sticks

FRAME = 1 / 30
REST = (0.0, 0.0, 0.0, 0.0)
FORWARD = (0.0, 0.0, 0.0, -1.0)  # right stick up, which a controller calls negative
BUTTONS = ("stop", "land", "photo", "come back", "autopilot", "slower", "faster",
           *c.TAKE_OFF, *c.MOTORS_OFF)


class FakePad:
    def __init__(self, key="pad", name="Fake pad"):
        self.key, self.name = key, name
        self.axes, self.down, self.tapped, self.flicked = REST, set(), set(), False

    def state(self):
        state = c.PadState(self.key, self.name, self.axes, frozenset(self.down),
                           frozenset(self.tapped), self.flicked)
        self.tapped, self.flicked = set(), False
        return state


class FakePads:
    def __init__(self, *pads):
        self.pads = list(pads)
        self.buzzes = []

    def rumble(self, key, low, high, milliseconds):
        self.buzzes.append((key, low, high, milliseconds))
        return True

    def poll(self):
        return [pad.state() for pad in self.pads]


class ControllerTest(unittest.TestCase):
    def setUp(self):
        self.pad = FakePad()
        self.pads = FakePads(self.pad)
        self.control = c.Controller(self.pads)
        self.now = 100.0
        self.read()

    def read(self, seconds=FRAME, **more):
        self.now += seconds
        return self.control.read(self.now, **more)

    def run_for(self, seconds, **more):
        """Every event over some time, at 30 readings a second."""
        return [event for _ in range(round(seconds * 30)) for event in self.read(**more).events]

    def press(self, *buttons):
        self.pad.down = set(buttons)
        events = self.read().events
        self.pad.down = set()
        self.read()
        return events

    def fly_itself(self):
        self.press("autopilot")
        self.assertTrue(self.control.autopilot)


class StickTest(ControllerTest):
    def test_every_direction(self):
        for axes, expected in (
            ((0, -1, 0, 0), Sticks(climb=30)), ((0, 1, 0, 0), Sticks(climb=-30)),
            ((1, 0, 0, 0), Sticks(turn=30)), ((-1, 0, 0, 0), Sticks(turn=-30)),
            ((0, 0, 0, -1), Sticks(forward=30)), ((0, 0, 0, 1), Sticks(forward=-30)),
            ((0, 0, 1, 0), Sticks(sideways=30)), ((0, 0, -1, 0), Sticks(sideways=-30)),
        ):
            self.pad.axes = axes
            self.assertEqual(self.read().sticks, expected, axes)

    def test_speeds_are_limits(self):
        self.pad.axes = (1, -1, 1, -1)
        for speed in (30, 50, 70):
            self.assertEqual(self.read().sticks, Sticks(speed, speed, speed, speed))
            self.pad.down = {"faster"}
            self.read()
            self.pad.down = set()
        self.assertEqual(self.read().sticks, Sticks(70, 70, 70, 70))  # no faster than fast
        for _ in range(4):
            self.press("slower")
        self.assertEqual(self.read().sticks, Sticks(30, 30, 30, 30))

    def test_resting_stick_is_exactly_zero_and_letting_go_stops_at_once(self):
        self.pad.axes = (0.2, -0.2, 0.15, -0.19)
        self.assertEqual(self.read(), (Sticks(), [], False))
        self.pad.axes = FORWARD
        self.assertEqual(self.read().sticks.forward, 30)
        self.pad.axes = REST
        self.assertEqual(self.read().sticks, Sticks())

    def test_curve_is_gentle_smooth_and_even(self):
        speeds = [c.shape(value / 1000, 70) for value in range(1001)]
        self.assertEqual(speeds, sorted(speeds))
        self.assertLessEqual(max(b - a for a, b in zip(speeds, speeds[1:])), 1)  # no jumps
        self.assertLess(c.shape(0.5, 70), 70 * 0.25)  # half way is much less than half speed
        self.assertEqual(speeds[-1], 70)
        for value in (0.1, 0.3, 0.7, 1.0):
            self.assertEqual(c.shape(-value, 70), -c.shape(value, 70))

    def test_stick_beyond_its_range_stays_inside_the_limit(self):
        self.pad.axes = (5, -5, 5, -5)
        self.assertEqual(self.read().sticks, Sticks(30, 30, 30, 30))


class ButtonTest(ControllerTest):
    def test_single_buttons_happen_once_each(self):
        for button, event in (("land", "land"), ("stop", "stop"), ("photo", "photo"),
                              ("come back", "come back"), ("autopilot", "autopilot on")):
            control = self.control = c.Controller(self.pads)
            self.read()
            self.pad.down = {button}
            self.assertEqual(self.read().events, [event])
            self.assertEqual(self.run_for(3), [])
            self.pad.down = set()
            self.read()
            self.assertEqual(control.autopilot, button in ("come back", "autopilot"))

    def test_take_off_needs_both_buttons_for_a_second(self):
        self.pad.down = set(c.TAKE_OFF)
        self.assertEqual(self.run_for(0.98), [])
        self.assertEqual(self.run_for(0.2), ["take off"])
        self.assertEqual(self.run_for(5), [])  # once, however long it is held
        self.pad.down = set()
        self.read()
        self.pad.down = set(c.TAKE_OFF)
        self.assertEqual(self.run_for(1.2), ["take off"])

    def test_nothing_else_takes_off(self):
        everything = set(BUTTONS)
        for down in ([{b} for b in BUTTONS] + [everything - {b} for b in c.TAKE_OFF]
                     + [set(c.TAKE_OFF) | {b} for b in BUTTONS if b not in c.TAKE_OFF]):
            self.pad.down = down
            self.assertNotIn("take off", self.run_for(4), down)
            self.pad.down = set()
            self.read()

    def test_take_off_starts_again_after_any_doubt(self):
        def let_go():
            self.pad.down = {c.TAKE_OFF[0]}

        def tap():
            self.pad.tapped = {c.TAKE_OFF[1]}  # let go and pressed again between two readings

        def nudge():
            self.pad.axes = FORWARD

        for doubt in (let_go, tap, nudge):
            self.pad.down = set(c.TAKE_OFF)
            self.assertEqual(self.run_for(0.9), [])
            doubt()
            self.read()
            self.pad.down, self.pad.axes = set(c.TAKE_OFF), REST
            self.assertEqual(self.run_for(0.9), [], doubt.__name__)
            self.assertEqual(self.run_for(0.3), ["take off"])
            self.pad.down = set()
            self.read()

    def test_a_frozen_program_does_not_count_as_holding(self):
        self.pad.down = set(c.TAKE_OFF)
        self.read()
        self.assertEqual(self.read(seconds=30).events, [])
        self.assertEqual(self.run_for(1.1), ["take off"])

    def test_buttons_held_while_connecting_do_nothing(self):
        for pair in (c.TAKE_OFF, c.MOTORS_OFF):
            self.pad.down = set(pair)
            self.control = c.Controller(self.pads)
            self.assertEqual(self.run_for(4), ["connected"])
        # Plugging one in also reports its held buttons as if they were just pressed.
        self.pad.down = self.pad.tapped = {"autopilot"}
        self.control = c.Controller(self.pads)
        self.assertEqual(self.run_for(1), ["connected"])

    def test_two_controllers_cannot_share_a_hold(self):
        other = FakePad("other")
        self.pads.pads.append(other)
        self.read()
        for pair in (c.TAKE_OFF, c.MOTORS_OFF):
            self.pad.down, other.down = {pair[0]}, {pair[1]}
            self.assertFalse({"take off", "motors off"} & set(self.run_for(4)))
            self.pad.down, other.down = set(), set()
            self.read()

    def test_motors_off_needs_two_seconds_and_warns(self):
        self.pad.axes = FORWARD
        self.pad.down = set(c.MOTORS_OFF)
        reading = self.read()
        self.assertEqual(reading.events, ["motors off warning"])
        self.assertEqual(reading.sticks, Sticks())
        self.assertIn("THE DRONE WILL FALL", self.control.warning)
        self.assertEqual(self.run_for(1.9), [])
        self.assertEqual(self.run_for(0.2), ["motors off"])
        self.assertEqual(self.run_for(5), [])
        self.pad.down = set()
        self.read()
        self.assertEqual(self.control.warning, "")

    def test_letting_go_early_keeps_the_motors_on(self):
        for button in c.MOTORS_OFF:
            self.pad.down = set(c.MOTORS_OFF)
            self.assertEqual(self.run_for(1.9), ["motors off warning"])
            self.pad.down = {button}
            self.assertEqual(self.run_for(3), [])
            self.assertEqual(self.control.warning, "")
        self.assertEqual(self.control.hold, ("", 0.0))

    def test_motors_off_still_works_when_readings_are_slow(self):
        self.pad.down = set(c.MOTORS_OFF)
        events = [event for _ in range(6) for event in self.read(seconds=1).events]
        self.assertEqual(events, ["motors off warning", "motors off"])

    def test_one_long_freeze_does_not_stop_the_motors(self):
        self.pad.down = set(c.MOTORS_OFF)
        self.read()
        self.assertEqual(self.read(seconds=30).events, [])


class TakeOverTest(ControllerTest):
    def test_every_stick_direction_takes_over_in_one_reading(self):
        for axis in range(4):
            for value in (-1, -0.21, 0.21, 1):
                self.fly_itself()
                self.pad.axes = tuple(value if i == axis else 0 for i in range(4))
                reading = self.read()
                self.assertFalse(self.control.autopilot)
                self.assertTrue(reading.touching)
                self.assertEqual(reading.events, ["autopilot off"])
                if abs(value) == 1:
                    self.assertTrue(any(reading.sticks))  # already flying by hand
                self.pad.axes = REST
                self.assertEqual(self.run_for(2), [])
                self.assertFalse(self.control.autopilot)  # never comes back by itself

    def test_stop_and_land_take_over_even_as_a_tap_between_readings(self):
        for button in ("stop", "land"):
            for start in ("autopilot", "come back"):
                self.press(start)
                self.pad.tapped = {button}
                self.assertEqual(self.read().events, [button, "autopilot off"])
                self.assertFalse(self.control.autopilot)

    def test_a_flick_between_readings_takes_over(self):
        self.fly_itself()
        self.pad.flicked = True
        self.assertEqual(self.read().events, ["autopilot off"])

    def test_take_over_at_every_moment(self):
        """Two seconds of autopilot, grabbed at each reading in turn, whatever else is held."""
        for held in ((), ("photo",), ("autopilot",), c.TAKE_OFF, c.MOTORS_OFF[:1]):
            for moment in range(60):
                self.fly_itself()
                self.pad.down = set(held)
                for _ in range(moment):
                    self.read()
                self.pad.axes = FORWARD
                reading = self.read()
                self.assertFalse(self.control.autopilot, (held, moment))
                self.assertEqual(reading.sticks.forward, 30, (held, moment))
                self.pad.axes, self.pad.down = REST, set()
                self.read()

    def test_drift_is_not_touching(self):
        rng = random.Random(1)
        self.fly_itself()
        for _ in range(30 * 60):
            self.pad.axes = tuple(rng.uniform(-0.2, 0.2) for _ in range(4))
            self.assertEqual(self.read(), (Sticks(), [], False))
        self.assertTrue(self.control.autopilot)

    def test_photo_and_speed_leave_the_autopilot_on(self):
        self.fly_itself()
        for button in ("photo", "faster", "slower"):
            self.press(button)
        self.assertTrue(self.control.autopilot)

    def test_autopilot_will_not_start_while_a_stick_is_pushed_or_stop_is_held(self):
        self.pad.axes, self.pad.down = FORWARD, {"autopilot"}
        self.assertEqual(self.read().events, [])
        self.assertFalse(self.control.start_autopilot())
        self.pad.axes, self.pad.down = REST, {"stop", "autopilot"}
        self.read()
        self.assertFalse(self.control.autopilot)

    def test_after_stop_a_pushed_stick_must_be_let_go_first(self):
        self.pad.axes = FORWARD
        self.read()
        self.press("stop")
        self.assertEqual(self.read().sticks, Sticks())
        self.control.stop()  # the keyboard's stop does the same
        self.assertEqual(self.read().sticks, Sticks())
        self.pad.axes = REST
        self.read()
        self.pad.axes = FORWARD
        self.assertEqual(self.read().sticks.forward, 30)

    def test_keyboard_takes_over_too(self):
        self.fly_itself()
        self.assertEqual(self.read(keyboard=True).events, ["autopilot off"])
        self.assertTrue(self.control.start_autopilot())

    def test_take_off_always_starts_by_hand(self):
        self.fly_itself()
        self.pad.down = set(c.TAKE_OFF)
        self.assertEqual(self.run_for(1.2), ["take off"])
        self.assertFalse(self.control.autopilot)


class DisconnectTest(ControllerTest):
    def unplug(self):
        self.pads.pads = []

    def test_unplugged_while_a_stick_is_pushed(self):
        self.pad.axes = FORWARD
        self.assertEqual(self.read().sticks.forward, 30)
        self.unplug()
        self.assertEqual(self.read(), (Sticks(), ["disconnected"], False))
        self.assertIn("disconnected", self.control.message)
        self.assertEqual(self.run_for(4.9), [])
        self.assertEqual(self.run_for(0.2), ["land"])
        self.assertEqual(self.run_for(20), [])  # asks once

    def test_unplugged_on_autopilot_hovers(self):
        self.fly_itself()
        self.unplug()
        self.assertEqual(self.read(), (Sticks(), ["disconnected", "autopilot off"], False))
        self.assertFalse(self.control.start_autopilot())

    def test_coming_back_cancels_the_landing_but_not_with_a_pushed_stick(self):
        self.unplug()
        self.run_for(4)
        self.pad.axes = FORWARD
        self.pads.pads = [self.pad]
        self.assertEqual(self.read()[:2], (Sticks(), ["connected"]))
        self.assertEqual(self.read().sticks, Sticks())
        self.pad.axes = REST
        self.assertEqual(self.run_for(10), [])
        self.pad.axes = FORWARD
        self.assertEqual(self.read().sticks.forward, 30)

    def test_gone_and_back_between_two_readings_still_hovers(self):
        self.fly_itself()
        again = FakePad("new number")
        again.axes = FORWARD
        self.pads.pads = [again]
        reading = self.read()
        self.assertEqual(reading.sticks, Sticks())
        self.assertEqual(reading.events, ["disconnected", "autopilot off", "connected"])

    def test_keyboard_cancels_the_landing(self):
        self.unplug()
        self.run_for(4)
        self.read(keyboard=True)
        self.assertEqual(self.run_for(10), [])

    def test_no_controller_at_the_start_never_asks_to_land(self):
        self.control = c.Controller(FakePads())
        self.assertEqual(self.run_for(20), [])
        self.assertFalse(self.control.connected)

    def test_nonsense_and_crashes_count_as_unplugged(self):
        for bad in ((float("nan"), 0, 0, 0), (0, float("inf"), 0, 0), (0, 0, None, 0),
                    (0, 0, "1", 0), (1, 1), None):
            self.pad.axes = REST
            self.read()
            self.pad.axes = bad
            self.assertEqual(self.read(), (Sticks(), ["disconnected"], False), bad)
        self.pad.axes = REST
        self.read()
        self.pads.poll = lambda: 1 / 0
        self.assertEqual(self.read(), (Sticks(), ["disconnected"], False))

    def test_bad_times_never_finish_a_hold_or_crash(self):
        for pair in (c.TAKE_OFF, c.MOTORS_OFF):
            self.pad.down = set(pair)
            backwards = [50.0 - i for i in range(100)]
            for now in [None, float("nan"), float("inf"), "soon", True] * 20 + backwards:
                events = self.control.read(now).events
                self.assertFalse({"take off", "motors off"} & set(events))
            self.pad.down = set()
            self.read()
        self.pad.axes = FORWARD
        self.assertEqual(self.control.read(None).sticks.forward, 30)
        self.pads.pads = []
        self.assertEqual(self.control.read(None).sticks, Sticks())


class TwoControllersTest(ControllerTest):
    def setUp(self):
        super().setUp()
        self.other = FakePad("other", "Second pad")
        self.pads.pads.append(self.other)
        self.assertEqual(self.read().events, [])

    def test_only_one_flies(self):
        self.pad.axes, self.other.axes = FORWARD, (0, 0, 0, 1)
        self.assertEqual(self.read().sticks, Sticks(forward=30))
        self.assertEqual(self.read().sticks, Sticks(forward=30))

    def test_picking_up_the_second_takes_over_at_once(self):
        self.fly_itself()
        self.other.axes = FORWARD
        reading = self.read()
        self.assertEqual(reading.sticks, Sticks(forward=30))
        self.assertFalse(self.control.autopilot)
        self.assertEqual(self.control.state.name, "Second pad")

    def test_stop_and_land_work_from_either(self):
        for button in ("stop", "land"):
            self.pad.axes = REST
            self.read()
            self.pad.axes = FORWARD
            self.read()
            self.other.down = {button}
            reading = self.read()
            self.assertEqual((reading.sticks, reading.events), (Sticks(), [button]))
            self.other.down = set()

    def test_unplugging_the_spare_changes_nothing(self):
        self.pad.axes = FORWARD
        self.read()
        self.pads.pads = [self.pad]
        self.assertEqual(self.read()[:2], (Sticks(forward=30), []))

    def test_unplugging_the_one_in_charge_hovers_until_the_other_is_touched(self):
        self.pad.axes = FORWARD
        self.read()
        self.pads.pads = [self.other]
        self.assertEqual(self.read()[:2], (Sticks(), ["disconnected"]))
        self.assertEqual(self.run_for(3), [])
        self.other.axes = FORWARD
        self.assertEqual(self.read()[:2], (Sticks(forward=30), ["connected"]))
        self.other.axes = REST
        self.assertEqual(self.run_for(10), [])


class VibrationTest(ControllerTest):
    def test_taking_over(self):
        self.fly_itself()
        self.assertEqual(self.pads.buzzes, [])
        self.pad.axes = FORWARD
        self.run_for(1)
        self.assertEqual(self.pads.buzzes, [("pad", 1.0, 1.0, 300)])

    def test_close_things_buzz_harder_when_closer(self):
        for nearest in (0.59, 0.3, 0.0):
            self.now += 1
            self.assertEqual(self.control.feel(self.now, 90, nearest), "close")
        strengths = [high for _, _, high, _ in self.pads.buzzes]
        self.assertEqual(strengths, sorted(strengths))
        self.assertLessEqual(max(strengths), 1)

    def test_low_battery_is_a_reminder_and_not_constant(self):
        felt = [self.control.feel(self.now + i / 30, 24) for i in range(30 * 25)]
        self.assertEqual(felt.count("battery"), 3)

    def test_fine_unknown_or_broken_numbers_do_nothing(self):
        nan = float("nan")
        for battery, nearest in ((25, 0.6), (None, None), (nan, nan), (-1, -1), ("5", "0")):
            self.assertIsNone(self.control.feel(self.now, battery, nearest))
        self.assertIsNone(self.control.feel(nan, 5, 0.1))
        self.assertEqual(self.pads.buzzes, [])

    def test_a_controller_that_cannot_vibrate_still_takes_over(self):
        for rumble in (lambda *_: False, lambda *_: 1 / 0):
            self.pads.rumble = rumble
            self.fly_itself()
            self.pad.axes = FORWARD
            self.assertEqual(self.read()[:2], (Sticks(forward=30), ["autopilot off"]))
            self.assertIsNone(self.control.feel(self.now + 1, 5, 0.1))
            self.pad.axes = REST
            self.read()


class RandomFlightTest(unittest.TestCase):
    def test_safety_rules_hold_in_random_use(self):
        """Mash two controllers, unplug them and freeze the program, checking every reading."""
        grabbed = take_offs = 0
        for seed in range(200):
            rng = random.Random(seed)
            pads = [FakePad(0), FakePad(1)]
            source = FakePads(*pads)
            control = c.Controller(source)
            now, calm = 0.0, {pad: 0.0 for pad in pads}
            for turn in range(600):
                for pad in pads:
                    if rng.random() < 0.05:
                        pad.axes = rng.choice((REST, REST, FORWARD, (0.1, -0.2, 0.15, 0),
                                               tuple(rng.uniform(-1, 1) for _ in range(4))))
                    if rng.random() < 0.05:
                        pad.down = set(rng.choice(((), (), c.TAKE_OFF, c.TAKE_OFF, c.MOTORS_OFF,
                                                   ("autopilot",), (rng.choice(BUTTONS),))))
                if rng.random() < 0.01:
                    source.pads = rng.choice(([], pads, pads[:1], pads[1:]))
                step = rng.choice((FRAME, FRAME, 0.1, 2.0 if rng.random() < 0.02 else FRAME))
                now += step
                was_on = control.autopilot
                reading = control.read(now)

                here = [pad for pad in pads if pad in source.pads]
                pushed = any(abs(v) > c.DEAD_ZONE for pad in here for v in pad.axes)
                stop = any("stop" in pad.down for pad in here)
                if pushed or stop:
                    self.assertFalse(control.autopilot, (seed, turn))
                    grabbed += was_on
                if stop or not pushed:
                    self.assertEqual(reading.sticks, Sticks(), (seed, turn))
                if control.autopilot and not was_on:
                    self.assertTrue({"autopilot on", "come back"} & set(reading.events))
                self.assertLessEqual(max(map(abs, reading.sticks)), c.SPEEDS[control.speed])
                for pad in pads:
                    quiet = (pad in here and pad.down == set(c.TAKE_OFF) and not pushed
                             and step <= c.LONGEST_GAP)
                    calm[pad] = calm[pad] + step if quiet else 0.0
                if "take off" in reading.events:
                    take_offs += 1
                    self.assertGreaterEqual(max(calm.values()), 0.99, (seed, turn))
        self.assertGreater(grabbed, 100)  # so the checks above really were used
        self.assertGreater(take_offs, 100)


class VirtualPad:
    """A made-up controller inside SDL, the library pygame reads real ones with.

    So these tests go through the same code a real controller does, up to the USB cable.
    """

    def __init__(self, sdl, known=True, axes=6, buttons=15, hats=0):
        self.sdl = sdl
        self.index = sdl.SDL_JoystickAttachVirtual(int(known), axes, buttons, hats)
        pygame.event.pump()
        joystick = pygame.joystick.Joystick(self.index)
        self.pointer = ctypes.c_void_p(
            sdl.SDL_JoystickFromInstanceID(joystick.get_instance_id()))

    def axis(self, number, value):
        self.sdl.SDL_JoystickSetVirtualAxis(self.pointer, number, ctypes.c_int16(value))

    def button(self, number, down):
        self.sdl.SDL_JoystickSetVirtualButton(self.pointer, number, ctypes.c_uint8(down))

    def hat(self, number, value):
        self.sdl.SDL_JoystickSetVirtualHat(self.pointer, number, ctypes.c_uint8(value))

    def unplug(self):
        self.sdl.SDL_JoystickDetachVirtual(self.index)


def find_sdl():
    for path in Path(pygame.__file__).parent.glob(".dylibs/libSDL2-2*.dylib"):
        sdl = ctypes.CDLL(str(path))
        if hasattr(sdl, "SDL_JoystickAttachVirtual"):
            sdl.SDL_JoystickFromInstanceID.restype = ctypes.c_void_p
            return sdl
    return None


SDL = find_sdl()


@unittest.skipIf(SDL is None, "needs the SDL library that comes with pygame-ce on a Mac")
class RealPygameTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = Path(folder.name) / "new" / "controllers.json"
        self.start()
        self.addCleanup(self.unplug_all)
        if pygame.joystick.get_count():
            self.skipTest("a real controller is plugged in")

    def start(self):
        self.control = c.Controller(c.PygamePads(self.file))
        self.now = 0.0

    def unplug_all(self):
        while pygame.joystick.get_count():
            if SDL.SDL_JoystickDetachVirtual(0):
                break
            pygame.event.pump()

    def read(self, seconds=FRAME):
        self.now += seconds
        return self.control.read(self.now)

    def plug_in(self, **options):
        pad = VirtualPad(SDL, **options)
        self.read()
        return pad

    def test_every_direction_and_button(self):
        pad = self.plug_in()
        for axis, value, expected in (
            (pygame.CONTROLLER_AXIS_LEFTY, -32768, Sticks(climb=30)),
            (pygame.CONTROLLER_AXIS_LEFTY, 32767, Sticks(climb=-30)),
            (pygame.CONTROLLER_AXIS_LEFTX, 32767, Sticks(turn=30)),
            (pygame.CONTROLLER_AXIS_LEFTX, -32768, Sticks(turn=-30)),
            (pygame.CONTROLLER_AXIS_RIGHTY, -32768, Sticks(forward=30)),
            (pygame.CONTROLLER_AXIS_RIGHTY, 32767, Sticks(forward=-30)),
            (pygame.CONTROLLER_AXIS_RIGHTX, 32767, Sticks(sideways=30)),
            (pygame.CONTROLLER_AXIS_RIGHTX, -32768, Sticks(sideways=-30)),
        ):
            pad.axis(axis, value)
            self.assertEqual(self.read().sticks, expected)
            pad.axis(axis, 0)
            self.assertEqual(self.read().sticks, Sticks())
        for button, name in c.BUTTONS.items():
            pad.button(button, True)
            self.read()
            self.assertEqual(self.control.state.down, {name})
            pad.button(button, False)
            self.read()

    def test_both_holds(self):
        pad = self.plug_in()
        for buttons, seconds, expected in (((9, 10), 1, "take off"), ((13, 8), 2, "motors off")):
            for button in buttons:
                pad.button(button, True)
            events = [e for _ in range(round(seconds * 30 + 5)) for e in self.read().events]
            self.assertEqual(events[-1], expected)
            for button in buttons:
                pad.button(button, False)
            self.read()

    def test_a_tap_and_a_flick_between_readings_are_seen(self):
        pad = self.plug_in()
        self.control.start_autopilot()
        pad.button(pygame.CONTROLLER_BUTTON_B, True)
        pygame.event.pump()
        pad.button(pygame.CONTROLLER_BUTTON_B, False)
        pygame.event.pump()
        self.assertEqual(self.read().events, ["stop", "autopilot off"])
        self.read()
        self.control.start_autopilot()
        pad.axis(0, 30000)
        pygame.event.pump()
        pad.axis(0, 0)
        pygame.event.pump()
        self.assertEqual(self.read().events, ["autopilot off"])

    def test_unplugged_with_a_stick_pushed_then_back(self):
        pad = self.plug_in()
        pad.axis(3, -32768)
        self.assertEqual(self.read().sticks, Sticks(forward=30))
        pad.unplug()
        self.assertEqual(self.read()[:2], (Sticks(), ["disconnected"]))
        self.assertEqual(self.read(5).events, ["land"])
        pad = VirtualPad(SDL)
        self.assertEqual(self.read().events, ["connected"])

    def test_two_at_once(self):
        first, second = self.plug_in(), self.plug_in()
        first.axis(3, -32768)
        second.axis(3, 32767)
        self.assertEqual(self.read().sticks, Sticks(forward=30))
        second.button(pygame.CONTROLLER_BUTTON_B, True)
        self.assertEqual(self.read()[:2], (Sticks(), ["stop"]))

    def test_settings_reach_sdl(self):
        self.assertEqual(c.SETTINGS["SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS"], "1")
        for name in c.SETTINGS:
            value = SDL.SDL_GetHintBoolean(name.encode(), -1)
            self.assertEqual(value, int(c.SETTINGS[name]), name)

    def test_setup_of_an_unknown_controller(self):
        """Odd axis order, one stick upside down, a hat for the D-pad, and some mistakes."""
        pad = self.plug_in(known=False, axes=5, buttons=12, hats=1)
        self.assertFalse(self.control.connected)

        def settle(seconds=0.1):
            for _ in range(round(seconds * 30)):
                self.assertEqual(self.read()[:2], (Sticks(), []))

        def push(axis, value):
            pad.axis(axis, value)
            settle()
            pad.axis(axis, 0)
            settle()

        def press(button):
            pad.button(button, True)
            settle()
            pad.button(button, False)
            settle()

        settle(1)
        self.assertIn("LEFT stick RIGHT", self.control.setup.question)
        press(3)  # a button is no answer to a question about a stick
        self.assertFalse(self.control.setup.skip())
        push(2, 32767)
        push(2, 32767)  # the same stick again
        self.assertIn("already used", self.control.message)
        push(4, 32767)  # up is positive on this one
        push(0, 32767)
        push(1, -32768)
        self.assertIn("STOP", self.control.message)
        for button in (5, 5, 6, 0, 1, 2, 3, 4, 7):  # 5 twice: refused for LAND
            press(button)
        self.assertIn("PHOTO", self.control.message)
        self.assertTrue(self.control.setup.skip())
        settle()
        for direction in (4, 1):  # hat down, then up
            pad.hat(0, direction)
            if direction == 1:
                self.read()
                break
            settle()
            pad.hat(0, 0)
            settle()
        pad.hat(0, 0)
        self.read()
        self.assertTrue(self.control.connected)
        self.assertIsNone(self.control.setup)

        def check():
            pad.axis(4, 32767)
            self.assertEqual(self.read().sticks, Sticks(climb=30))
            pad.axis(4, 0)
            pad.axis(1, -32768)
            self.assertEqual(self.read().sticks, Sticks(forward=30))
            pad.axis(1, 0)
            self.read()
            pad.button(5, True)
            self.assertEqual(self.read().events, ["stop"])
            pad.button(5, False)
            self.read()
            pad.hat(0, 1)
            self.read()
            self.assertEqual(self.control.speed, "normal")
            pad.hat(0, 0)
            self.read()

        check()
        pad.unplug()
        self.read()
        self.start()  # a new run remembers the answers
        pad = self.plug_in(known=False, axes=5, buttons=12, hats=1)
        self.assertTrue(self.control.connected)
        check()

    def test_damaged_answers_ask_again(self):
        pad = self.plug_in(known=False, axes=4, buttons=12)
        guid = pygame.joystick.Joystick(0).get_guid()
        good = {"axes": [[0, 1], [1, 1], [2, 1], [3, 1]],
                "buttons": {"stop": ["button", 0], "land": ["button", 1]}}
        self.assertTrue(c._good_answers(good))
        pad.unplug()
        for bad in ("{", "[]", json.dumps({guid: 3}),
                    json.dumps({guid: {**good, "axes": [[0, 1]] * 4}}),
                    json.dumps({guid: {**good, "axes": [[0, 1], [1, 1], [2, 1], [3, 5]]}}),
                    json.dumps({guid: {**good, "buttons": {"stop": ["button", 0]}}}),
                    json.dumps({guid: {**good, "buttons": {"stop": ["button", 0],
                                                          "land": ["button", 0]}}})):
            self.file.parent.mkdir(exist_ok=True)
            self.file.write_text(bad)
            self.start()
            pad = self.plug_in(known=False, axes=4, buttons=12)
            self.assertFalse(self.control.connected, bad)
            self.assertIsNotNone(self.control.setup)
            pad.unplug()


class DemoTest(unittest.TestCase):
    def setUp(self):
        self.pad = FakePad()
        self.pads = FakePads(self.pad)
        self.demo = c.Demo(c.Controller(self.pads))
        self.keys = set()
        for name, value in (("get_focused", lambda: True),
                            ("get_pressed", lambda: {key: key in self.keys for key in (
                                pygame.K_w, pygame.K_a, pygame.K_s, pygame.K_d, pygame.K_UP,
                                pygame.K_DOWN, pygame.K_LEFT, pygame.K_RIGHT)})):
            patch = mock.patch.object(pygame.key, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.now = 0.0
        self.run_for(0.1)

    def run_for(self, seconds):
        for _ in range(round(seconds * 30)):
            self.now += FRAME
            self.running = self.demo.frame(self.now)

    def tap(self, key):
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key))
        self.run_for(0.04)

    def take_off(self):
        self.pad.down = set(c.TAKE_OFF)
        self.run_for(1.1)
        self.pad.down = set()
        self.run_for(2)
        self.assertEqual(self.demo.flight.mode, "flying")

    def test_controller_moves_the_pretend_drone_the_right_way(self):
        self.take_off()
        world = self.demo.flight.world
        for axes, axis, sign in ((FORWARD, "y", 1), ((0, 0, 0, 1), "y", -1),
                                 ((0, 0, 1, 0), "x", 1), ((0, 0, -1, 0), "x", -1),
                                 ((0, -1, 0, 0), "height", 1), ((0, 1, 0, 0), "height", -1)):
            before = getattr(world, axis)
            self.pad.axes = axes
            self.run_for(1)
            self.pad.axes = REST
            self.assertGreater((getattr(world, axis) - before) * sign, 0.15, axes)
            self.run_for(1)
        self.pad.axes = (1, 0, 0, 0)
        self.run_for(1)
        self.assertTrue(10 < world.heading < 40)  # clockwise
        self.pad.axes, self.pad.down = REST, {"land"}
        self.run_for(4)
        self.assertEqual(self.demo.flight.mode, "on the ground")

    def test_take_over_from_the_flying_autopilot(self):
        self.take_off()
        self.pad.down = {"autopilot"}
        self.run_for(0.1)
        self.pad.down = set()
        self.run_for(5)
        self.assertTrue(any(self.demo.sent))
        self.pad.axes = FORWARD
        self.run_for(0.04)
        self.assertEqual(self.demo.asked, Sticks(forward=30))
        self.pad.axes = REST
        self.run_for(0.04)
        self.assertEqual(self.demo.sent, Sticks())

    def test_keyboard_flies_without_a_controller(self):
        self.pads.pads = []
        self.run_for(0.1)
        self.tap(pygame.K_t)
        self.run_for(2)
        self.keys = {pygame.K_w}
        self.run_for(6)  # also longer than the time to land after disconnecting
        self.assertEqual(self.demo.flight.mode, "flying")
        self.assertEqual(self.demo.asked, Sticks(forward=30))
        self.keys = set()
        self.tap(pygame.K_l)
        self.run_for(3)
        self.assertEqual(self.demo.flight.mode, "on the ground")
        self.tap(pygame.K_q)
        self.assertFalse(self.running)

    def test_keyboard_stop_beats_a_pushed_stick(self):
        self.take_off()
        self.pad.axes = FORWARD
        self.run_for(0.2)
        self.tap(pygame.K_SPACE)
        self.assertEqual(self.demo.sent, Sticks())
        self.run_for(1)
        self.assertEqual(self.demo.sent, Sticks())

    def test_unplugging_lands_the_pretend_drone(self):
        self.take_off()
        self.pads.pads = []
        self.run_for(9)
        self.assertEqual(self.demo.flight.mode, "on the ground")

    def test_motors_off_drops_it(self):
        self.take_off()
        self.pad.down = set(c.MOTORS_OFF)
        self.run_for(1.8)
        self.assertEqual(self.demo.flight.mode, "flying")
        self.run_for(0.4)
        self.assertEqual(self.demo.flight.mode, "on the ground")

    def test_names_on_the_buttons(self):
        for name, kind in (("Xbox Series X Controller", "xbox"), ("PS5 Controller", "playstation"),
                           ("DualSense Wireless Controller", "playstation"), (None, "xbox"),
                           ("Nintendo Switch Pro Controller", "switch")):
            self.assertEqual(c.layout(name), kind)


class RulesTest(unittest.TestCase):
    def test_nothing_here_can_reach_the_real_drone(self):
        tree = ast.parse((Path(c.__file__)).read_text())
        names = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import)
                 for alias in node.names}
        names |= {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
        self.assertFalse(names & {"djitellopy", "socket", "tello_remote", "dronelink",
                                  "ground_test", "video_check", "preflight"})


if __name__ == "__main__":
    unittest.main()

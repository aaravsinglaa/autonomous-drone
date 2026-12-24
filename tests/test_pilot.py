import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
import brain as b
import pilot


W, H = pilot.SIZE
RIGHT_FACE = (780, 144, 144, 144)


class PretendDroneTest(unittest.TestCase):
    def test_takeoff_rises_to_one_metre_and_stays_in_range(self):
        drone = pilot.PretendDrone()
        drone.move(b.Sticks(), b.HOVER, 2)
        self.assertAlmostEqual(drone.height, 1.0)

        for _ in range(20):
            drone.move(b.Sticks(climb=100), b.HOVER, 0.1)
        self.assertGreaterEqual(drone.height, 0.5)
        self.assertLessEqual(drone.height, 2.5)

        for _ in range(30):
            drone.move(b.Sticks(climb=-100), b.HOVER, 0.1)
        self.assertGreaterEqual(drone.height, 0.5)
        self.assertLessEqual(drone.height, 2.5)

    def test_turn_and_forward_movement_are_in_the_right_direction(self):
        drone = pilot.PretendDrone()
        drone.move(b.Sticks(turn=100), b.HOVER, 1)
        self.assertGreater(drone.heading, 0)
        drone.move(b.Sticks(forward=100), b.HOVER, 1)
        self.assertGreater(drone.x, 0)
        self.assertAlmostEqual(drone.y, 0)

        drone.move(b.Sticks(turn=-100), b.HOVER, 1)
        self.assertAlmostEqual(drone.heading, 0)

    def test_landing_makes_height_zero(self):
        drone = pilot.PretendDrone()
        drone.move(b.Sticks(), b.HOVER, 2)
        drone.move(b.Sticks(), b.LANDING, 3)
        drone.move(b.Sticks(), b.LANDED, 1)
        self.assertEqual(drone.height, 0)


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        self.now += 0.1
        return self.now


class FakeCamera:
    def __init__(self, fail_after=None):
        self.fail_after = fail_after
        self.read_count = 0
        self.released = False

    def isOpened(self):
        return True

    def read(self):
        self.read_count += 1
        if self.fail_after is not None and self.read_count > self.fail_after:
            return False, None
        return True, np.zeros((H, W, 3), dtype=np.uint8)

    def release(self):
        self.released = True


class FakeVoice:
    def __init__(self, commands=None, crash=False, clock=None):
        self.commands = list(commands or [])  # (time, command)
        self.clock = clock
        self.crash = crash
        self.closed = False

    def next_command(self):
        if self.crash:
            raise RuntimeError("fake microphone crash")
        if self.commands and self.clock.now >= self.commands[0][0]:
            return self.commands.pop(0)[1]
        return None

    def close(self):
        self.closed = True


class PilotMainTest(unittest.TestCase):
    def run_main(self, camera, clock, voice=None, gesture_schedule=None,
                 face_schedule=None, quit_at=5.0, ctrl_c=False,
                 camera_open=True):
        pretend_drone_class = pilot.PretendDrone
        gesture_schedule = gesture_schedule or {}
        face_schedule = face_schedule or {}
        shown = []
        destroyed = []
        photos = []
        drones = []

        def wait_key(_delay):
            if ctrl_c:
                raise KeyboardInterrupt
            if clock.now >= quit_at:
                return ord("q")
            if clock.now >= 3.0 and wait_key.takeoff_pending:
                wait_key.takeoff_pending = False
                return ord("t")
            return -1

        wait_key.takeoff_pending = True

        def read_gesture(_frame):
            now = clock.now
            for start, end, sign in gesture_schedule:
                if start <= now < end:
                    return sign
            return None

        def find_faces(_detector, _frame):
            now = clock.now
            for start, end, faces in face_schedule:
                if start <= now < end:
                    return faces
            return []

        def make_detector(*_args, **_kwargs):
            return object()

        def make_camera(_camera_id):
            return camera

        def imshow(name, frame):
            shown.append((name, frame.copy()))

        def destroy():
            destroyed.append(True)

        def save_photo(frame):
            photos.append(frame.copy())

        def pretend_factory():
            drone = pretend_drone_class()
            drones.append(drone)
            return drone

        patches = [
            mock.patch.object(camera, "isOpened", return_value=camera_open),
            mock.patch.object(pilot.cv2.FaceDetectorYN, "create", side_effect=make_detector),
            mock.patch.object(pilot.cv2, "VideoCapture", side_effect=make_camera),
            mock.patch.object(pilot.cv2, "resize", side_effect=lambda frame, _size: frame),
            mock.patch.object(pilot.cv2, "imshow", side_effect=imshow),
            mock.patch.object(pilot.cv2, "setWindowProperty"),
            mock.patch.object(pilot.cv2, "waitKey", side_effect=wait_key),
            mock.patch.object(pilot.cv2, "destroyAllWindows", side_effect=destroy),
            mock.patch.object(pilot, "start_voice", return_value=voice),
            mock.patch.object(pilot.time, "monotonic", side_effect=clock.monotonic),
            mock.patch.object(pilot.gestures, "read_gesture", side_effect=read_gesture),
            mock.patch.object(pilot.gestures, "draw_hand"),
            mock.patch.object(pilot, "find_faces", side_effect=find_faces),
            mock.patch.object(pilot, "pick_face", side_effect=lambda faces: faces[0] if faces else None),
            mock.patch.object(pilot, "draw"),
            mock.patch.object(pilot, "save_photo", side_effect=save_photo),
            mock.patch.object(pilot, "PretendDrone", side_effect=pretend_factory),
        ]

        for patch in patches:
            patch.start()
        try:
            result = pilot.main()
        finally:
            for patch in reversed(patches):
                patch.stop()

        return result, shown, destroyed, photos, drones

    def test_full_scripted_flight(self):
        clock = FakeClock()
        camera = FakeCamera()
        voice = FakeVoice([(3.5, "follow")], clock=clock)
        gesture_schedule = [
            (0.0, 3.0, "land"),
            (8.2, 12.2, "land"),
            (12.3, 13.3, "photo"),
            (13.4, 19.4, "land"),
        ]
        face_schedule = [
            (3.1, 5.2, [RIGHT_FACE]),
            (5.2, 24.6, []),
        ]
        result, shown, destroyed, photos, drones = self.run_main(
            camera, clock, voice, gesture_schedule, face_schedule, quit_at=24.6
        )

        self.assertEqual(result, 0)
        self.assertTrue(shown)
        self.assertTrue(destroyed)
        self.assertTrue(camera.released)
        self.assertTrue(voice.closed)
        self.assertEqual(len(photos), 1)
        self.assertTrue(drones)
        self.assertEqual(drones[0].height, 0)
        # The face was on the right, so following it means turning right.
        self.assertGreater(drones[0].heading, 0)

    def test_a_fist_or_voice_alone_never_takes_off(self):
        clock = FakeClock()
        voice = FakeVoice([(0, "follow"), (1, "come back"), (2, "land")], clock=clock)
        _, _, _, _, drones = self.run_main(
            FakeCamera(), clock, voice, [(0.0, 2.8, "land")],
            [(0.0, 2.8, [RIGHT_FACE])], quit_at=2.8)
        self.assertEqual(drones[0].height, 0)
        self.assertEqual(drones[0].heading, 0)

    def test_voice_missing_does_not_stop_flight(self):
        clock = FakeClock()
        camera = FakeCamera()
        result, _, destroyed, _, _ = self.run_main(
            camera, clock, None, quit_at=3.2
        )
        self.assertEqual(result, 0)
        self.assertTrue(destroyed)
        self.assertTrue(camera.released)

    def test_voice_crash_is_not_fatal_and_q_closes_it(self):
        clock = FakeClock()
        camera = FakeCamera()
        voice = FakeVoice(crash=True)
        result, _, _, _, _ = self.run_main(
            camera, clock, voice, quit_at=3.2
        )
        self.assertEqual(result, 0)
        self.assertTrue(camera.released)
        self.assertTrue(voice.closed)

    def test_q_ctrl_c_and_camera_failure_release_resources(self):
        for ctrl_c in (False, True):
            with self.subTest(ctrl_c=ctrl_c):
                clock = FakeClock()
                camera = FakeCamera()
                voice = FakeVoice()
                quit_at = 3.2 if not ctrl_c else 100
                result, _, destroyed, _, _ = self.run_main(
                    camera, clock, voice, quit_at=quit_at, ctrl_c=ctrl_c
                )
                self.assertEqual(result, 0)
                self.assertTrue(destroyed)
                self.assertTrue(camera.released)
                self.assertTrue(voice.closed)

        clock = FakeClock()
        camera = FakeCamera(fail_after=1)
        voice = FakeVoice()
        result, _, destroyed, _, _ = self.run_main(
            camera, clock, voice, quit_at=100
        )
        self.assertEqual(result, 0)
        self.assertTrue(destroyed)
        self.assertTrue(camera.released)
        self.assertTrue(voice.closed)


if __name__ == "__main__":
    unittest.main()

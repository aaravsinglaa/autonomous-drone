"""Bugs found by inspecting the whole project, kept here so they can't come back."""
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))


class SafetyAndInterfacesTest(unittest.TestCase):
    def test_remote_does_not_take_off_with_nan_battery(self):
        fake_pygame = types.ModuleType("pygame")
        for name, value in {
            "K_1": 49, "K_2": 50, "K_3": 51,
            "K_t": 116, "K_l": 108, "K_ESCAPE": 27,
            "K_BACKSPACE": 8, "K_p": 112,
        }.items():
            setattr(fake_pygame, name, value)

        fake_djitellopy = types.ModuleType("djitellopy")

        class FakeTello:
            def __init__(self):
                pass

            def send_command_without_return(self, command):
                pass

            def get_current_state(self):
                return {}

            def get_own_udp_object(self):
                return {"responses": []}

        fake_djitellopy.Tello = FakeTello

        with mock.patch.dict(sys.modules, {
            "pygame": fake_pygame,
            "djitellopy": fake_djitellopy,
        }):
            sys.modules.pop("tello_remote", None)
            import tello_remote

            remote = tello_remote.Remote()
            remote.last_state = {"bat": float("nan")}
            remote.last_state_change = tello_remote.time.time()
            sent = []
            remote.send = sent.append
            remote.takeoff()
            self.assertEqual(sent, [])

    def test_remote_lost_signal_does_not_send_flying_sticks(self):
        fake_pygame = types.ModuleType("pygame")
        for name, value in {
            "K_1": 49, "K_2": 50, "K_3": 51,
            "K_t": 116, "K_l": 108, "K_ESCAPE": 27,
            "K_BACKSPACE": 8, "K_p": 112,
        }.items():
            setattr(fake_pygame, name, value)

        fake_djitellopy = types.ModuleType("djitellopy")

        class FakeTello:
            def __init__(self):
                pass

            def send_command_without_return(self, command):
                pass

            def get_current_state(self):
                return {}

            def get_own_udp_object(self):
                return {"responses": []}

        fake_djitellopy.Tello = FakeTello

        with mock.patch.dict(sys.modules, {
            "pygame": fake_pygame,
            "djitellopy": fake_djitellopy,
        }):
            sys.modules.pop("tello_remote", None)
            import tello_remote

            remote = tello_remote.Remote()
            remote.mode = "flying"
            remote.last_state_change = 0
            sent = []
            remote.send = sent.append
            with mock.patch.object(tello_remote.time, "time", return_value=10):
                remote.update((40, 40, 40, 40))
            self.assertEqual(sent, ["rc 0 0 0 0"])

    def test_face_tracker_crash_releases_camera(self):
        import face_tracker

        class FakeCamera:
            def __init__(self):
                self.released = False

            def isOpened(self):
                return True

            def read(self):
                return True, np.zeros((480, 640, 3), dtype=np.uint8)

            def release(self):
                self.released = True

        camera = FakeCamera()
        try:
            with mock.patch.object(face_tracker.cv2, "VideoCapture", return_value=camera), \
                 mock.patch.object(
                     face_tracker.cv2.FaceDetectorYN,
                     "create",
                     return_value=object(),
                 ), \
                 mock.patch.object(
                     face_tracker,
                     "find_faces",
                     side_effect=RuntimeError("fake detector crash"),
                 ):
                try:
                    face_tracker.main()
                except RuntimeError:
                    pass
        finally:
            self.assertTrue(camera.released)

    def test_negative_mission_distance_is_not_reported_as_blocked(self):
        from mission import APPROACH, FindMission

        mission = FindMission("person")
        sighting = (408, 144, 144, 144, 0.9)
        for now in (0, 0.5, 1):
            mission.update(sighting, now, 2, 960, 540, now)
        self.assertEqual(mission.state, APPROACH)
        _, state, reason = mission.update(sighting, 2, -1, 960, 540, 2)
        self.assertEqual(state, APPROACH)
        self.assertIn("unknown", reason.lower())


if __name__ == "__main__":
    unittest.main()

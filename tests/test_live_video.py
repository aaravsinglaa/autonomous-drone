"""Tests for live_video.py, with a pretend drone on this computer.

Run from the project folder:  python -m unittest discover tests
"""
import ast
import os
import socket
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import av
import numpy as np

import live_video
from live_video import PACKET, Arrivals, FrameBuilder, read_battery, status_lines

START = b"\x00\x00\x00\x01"
SETTINGS = START + b"\x67\x4d\x40\x28"
MORE_SETTINGS = START + b"\x68\xee\x38\x80"


def frame(size, kind=0x41, fill=b"\x55"):
    head = START + bytes([kind]) + b"\xe0"
    return head + fill * (size - len(head))


def pieces(data):
    return [data[i:i + PACKET] for i in range(0, len(data), PACKET)]


def feed(packets):
    builder, ready = FrameBuilder(), []
    for packet in packets:
        ready += builder.add(packet)
    return ready


class BuildingFrames(unittest.TestCase):
    def test_whole_frame_comes_back_unchanged(self):
        whole = frame(4000)
        self.assertEqual(feed(pieces(whole)), [whole])

    def test_settings_are_sent_with_the_next_frame(self):
        key = frame(5000, kind=0x65)
        ready = feed([SETTINGS, MORE_SETTINGS, *pieces(key)])
        self.assertEqual(ready, [SETTINGS + MORE_SETTINGS + key])

    def test_missing_end_does_not_swallow_the_next_frame(self):
        first, second = frame(4000), frame(3000, fill=b"\x66")
        ready = feed(pieces(first)[:-1] + pieces(second))
        self.assertEqual(ready, [first[:2 * PACKET], second])

    def test_frame_without_its_start_is_dropped(self):
        second = frame(2000)
        self.assertEqual(feed(pieces(frame(5000))[1:] + pieces(second)), [second])

    def test_repeated_settings_do_not_pile_up(self):
        builder = FrameBuilder()
        for _ in range(1000):
            builder.add(SETTINGS)
            builder.add(MORE_SETTINGS)
        self.assertEqual(builder.buffer, SETTINGS + MORE_SETTINGS)

    def test_endless_broken_frame_stays_small(self):
        builder = FrameBuilder()
        builder.add(frame(PACKET))
        for _ in range(1000):
            builder.add(b"\x55" * PACKET)
        self.assertLessEqual(len(builder.buffer), live_video.BIGGEST_FRAME + PACKET)

    def test_strange_packets_do_not_crash(self):
        for packet in (b"", b"\x00", START, b"\x00\x00\x01", b"hello", b"\xff" * 4096):
            with self.subTest(packet=packet[:8]):
                FrameBuilder().add(packet)


class Measuring(unittest.TestCase):
    def share(self, frames_a_second, seconds=6):
        arrivals = Arrivals(100.0)
        for n in range(frames_a_second * seconds):
            arrivals.add(100.0 + n / frames_a_second, frame(1000))
        return arrivals.measure(100.0 + seconds - 0.001)[0]

    def test_share_of_frames(self):
        self.assertAlmostEqual(self.share(30), 100, delta=2)
        self.assertAlmostEqual(self.share(15), 50, delta=2)
        self.assertAlmostEqual(self.share(2), 7, delta=1)

    def test_no_number_in_the_first_second(self):
        self.assertIsNone(Arrivals(5.0).measure(5.5)[0])

    def test_falls_to_zero_when_video_stops(self):
        arrivals = Arrivals(0.0)
        arrivals.add(1.0, frame(1000))
        self.assertEqual(arrivals.measure(10.0), (0, 0.0))


class ScreenText(unittest.TestCase):
    def text(self, *values):
        return " | ".join(line for line, _ in status_lines(*values))

    def test_says_what_is_wrong(self):
        self.assertIn("Measuring", self.text(None, 0, None, None))
        self.assertIn("No video", self.text(0, 0, None, 50))
        self.assertIn("Waiting", self.text(7, 30, None, 50))
        self.assertIn("missing video", self.text(7, 30, 0.1, 50))
        self.assertIn("OLD PICTURE: 5", self.text(7, 30, 5.0, 50))

    def test_good_video_has_no_warnings(self):
        self.assertEqual(len(status_lines(97, 400, 0.1, 80)), 1)

    def test_battery_replies(self):
        self.assertEqual(read_battery(b"38\r\n"), 38)
        for reply in (b"ok", b"", b"\xcc\x18", b"250", b"-5", b"unknown command: sdk?"):
            self.assertIsNone(read_battery(reply))


class ViewOnly(unittest.TestCase):
    def test_only_harmless_commands_can_be_sent(self):
        tree = ast.parse(Path(live_video.__file__).read_text())
        sent = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name = getattr(node.func, "attr", getattr(node.func, "id", ""))
                if name == "ask":
                    sent.add(node.args[1].value)
                elif name == "send":
                    sent.add(node.args[0].value)
        self.assertEqual(sent, {"command", "streamon", "streamoff", "battery?"})


def make_video(count=90):
    """Encode a moving test picture the way the drone does: a full picture every second."""
    encoder = av.CodecContext.create("libx264", "w")
    encoder.width, encoder.height, encoder.pix_fmt = 320, 240, "yuv420p"
    encoder.framerate = 30
    encoder.gop_size = 30
    encoder.max_b_frames = 0
    encoder.options = {
        "preset": "ultrafast", "tune": "zerolatency",
        "x264-params": "slices=1:sliced-threads=0:threads=1:repeat-headers=1",
    }
    noise = np.random.default_rng(1).integers(0, 255, (240, 320, 3), dtype=np.uint8)
    frames = []
    for n in range(count):
        picture = np.roll(noise, 4 * n, axis=1)
        for packet in encoder.encode(av.VideoFrame.from_ndarray(picture, format="rgb24")):
            frames.append(bytes(packet))
    return frames


class PretendDrone:
    """Answers commands and streams video on this computer, losing some packets."""

    def __init__(self, video_port, frames, keep):
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.bind(("127.0.0.1", 0))
        self.socket.settimeout(0.1)
        self.address = self.socket.getsockname()
        self.video_port, self.frames, self.keep = video_port, frames, keep
        self.heard, self.streaming, self.running = [], False, True
        self.threads = [threading.Thread(target=t, daemon=True) for t in (self.talk, self.stream)]
        for thread in self.threads:
            thread.start()

    def talk(self):
        while self.running:
            try:
                command, sender = self.socket.recvfrom(1024)
            except OSError:
                continue
            self.heard.append(command.decode())
            if command == b"streamon":
                self.streaming = True
            self.socket.sendto(b"64\r\n" if command == b"battery?" else b"ok", sender)

    def stream(self):
        random = np.random.default_rng(2)
        n = 0
        while self.running:
            if self.streaming:
                for piece in pieces(self.frames[n % len(self.frames)]):
                    if random.random() < self.keep:
                        self.socket.sendto(piece, ("127.0.0.1", self.video_port))
                n += 1
            time.sleep(1 / 30)

    def close(self):
        self.running = False
        for thread in self.threads:
            thread.join()
        self.socket.close()


class WithPretendDrone(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.frames = make_video()
        except (av.error.FFmpegError, ValueError) as error:
            raise unittest.SkipTest(f"no video encoder here: {error}")

    def watch(self, keep, seconds=4):
        video = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        video.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 2 * 1024 * 1024)
        video.bind(("127.0.0.1", 0))
        video.settimeout(0.2)
        control = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        control.bind(("127.0.0.1", 0))
        control.setblocking(False)
        drone = PretendDrone(video.getsockname()[1], self.frames, keep)
        with mock.patch.object(live_video, "DRONE", drone.address):
            viewer = live_video.Viewer(control, video)
            viewer.send("streamon")
            receiver = threading.Thread(target=viewer.receive, daemon=True)
            receiver.start()
            time.sleep(seconds)
            result = viewer.latest(time.monotonic())
            self.assertTrue(receiver.is_alive())
            viewer.running = False
            receiver.join()
        drone.close()
        control.close()
        video.close()
        self.assertLessEqual(set(drone.heard), {"command", "streamon", "battery?"})
        return result

    def test_good_link(self):
        picture, age, percent, _, battery = self.watch(keep=1.0)
        self.assertEqual(picture.shape, (240, 320, 3))
        self.assertLess(age, 0.5)
        self.assertGreater(percent, 80)
        self.assertEqual(battery, 64)

    def test_most_packets_lost(self):
        _, _, percent, _, battery = self.watch(keep=0.07)
        self.assertLess(percent, 25)
        self.assertEqual(battery, 64)

    def test_nothing_arrives(self):
        picture, age, percent, speed, _ = self.watch(keep=0.0, seconds=2)
        self.assertIsNone(picture)
        self.assertIsNone(age)
        self.assertEqual((percent, speed), (0, 0.0))


if __name__ == "__main__":
    unittest.main()

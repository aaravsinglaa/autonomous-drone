"""Tests for video_tests.py, with a pretend drone and a pretend Mac.

Run from the project folder:  python -m unittest discover tests
"""
import ast
import contextlib
import io
import json
import os
import re
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from random import Random
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import video_check
import video_tests
from video_tests import app_message, better, conclusions

NETSTAT_UDP = """udp:
\t52341 datagrams received
\t\t0 with incomplete header
\t\t17 dropped due to full socket buffers
"""
NETSTAT_WIFI = """Name       Mtu   Network       Address            Ipkts Ierrs     Ibytes    Opkts Oerrs     Obytes  Coll
en0        1500  <Link#11>   aa:bb:cc:dd:ee:ff  8412     0    9123456     5120     0     734003     0
en0        1500  192.168.10    192.168.10.2      8412     -    9123456     5120     -     734003     -
"""
LINK = """      Interfaces:
        en0:
          Current Network Information:
            TELLO-ABCDEF:
              PHY Mode: 802.11n
              Channel: 8 (2GHz, 20MHz)
              Signal / Noise: -28 dBm / -93 dBm
              Transmit Rate: 65
          Other Local Wi-Fi Networks:
            Neighbour:
              Channel: 11 (2GHz, 20MHz)
"""


def result(percent, kb=30.0, wifi=None, dropped=None):
    return {"percent": percent, "packets_per_second": 33.0, "kb_per_second": kb,
            "dropped_by_mac": dropped, "kb_per_second_at_wifi": wifi}


class Messages(unittest.TestCase):
    def test_matches_the_known_start_video_message(self):
        # Written down in the Tello protocol notes that Gobot and TelloPy follow.
        self.assertEqual(app_message(0x25, 0x60).hex(), "cc58007c60250000006c95")

    def test_wifi_report(self):
        report = app_message(0x1A, 0x88, 5, bytes([90, 12]))
        self.assertEqual(video_tests.read_wifi_report(report), (90, 12))
        for other in (b"", b"ok", b"conn_ack:\x67\x2b", app_message(0x25, 0x60)):
            self.assertIsNone(video_tests.read_wifi_report(other))


class MacNumbers(unittest.TestCase):
    def test_reads_them(self):
        self.assertEqual(video_tests.read_dropped(NETSTAT_UDP), 17)
        self.assertEqual(video_tests.read_received_bytes(NETSTAT_WIFI), 9123456)
        self.assertEqual(video_tests.read_ping("40 packets transmitted, 3 packets received, 92.5% packet loss"), 92.5)

    def test_link_ignores_the_neighbours(self):
        link = video_tests.read_link(LINK)
        self.assertEqual(link["Channel"], "8 (2GHz, 20MHz)")
        self.assertEqual(link["Transmit Rate"], "65")
        self.assertNotIn("Neighbour", str(link))

    def test_nothing_useful_is_not_a_crash(self):
        for read in (video_tests.read_dropped, video_tests.read_received_bytes, video_tests.read_ping):
            self.assertIsNone(read(""))
        self.assertEqual(video_tests.read_link(""), {})
        self.assertEqual(video_tests.run("no-such-command-here"), "")


class Meaning(unittest.TestCase):
    def says(self, **results):
        return " ".join(conclusions(results))

    def test_nothing_helps(self):
        said = self.says(normal=result(7, wifi=33.0, dropped=0), normal_again=result(8), app_normal=result(7),
                         app_low=result(9), airdrop_off=result(8), airdrop="stayed off",
                         ping_lost_percent={"small": 0.0, "big": 60.0})
        for part in ("lost before that", "AirDrop's link off makes no", "Lower quality makes no", "link itself is bad", "park test"):
            self.assertIn(part, said)

    def test_each_cause_is_named(self):
        bad = result(7, wifi=33.0, dropped=0)
        self.assertIn("Lower quality gets much more", self.says(normal=bad, app_normal=bad, app_low=result(60)))
        self.assertIn("off helps a lot", self.says(normal=bad, normal_again=bad, airdrop_off=result(80)))
        self.assertIn("connection works better", self.says(normal=bad, app_normal=result(95)))
        self.assertIn("look at the Mac", self.says(normal=result(7, wifi=400.0, dropped=0)))
        self.assertIn("look at the Mac", self.says(normal=result(7, dropped=900)))

    def test_change_over_time_is_not_credited_to_airdrop(self):
        self.assertIn("no clear difference", self.says(normal=result(7), normal_again=result(75), airdrop_off=result(80)))

    def test_unknown_mac_numbers_claim_nothing(self):
        self.assertNotIn("Our code gets everything", self.says(normal=result(7)))

    def test_small_changes_are_luck(self):
        self.assertFalse(better(result(12), result(5)))
        self.assertFalse(better(None, result(5)))

    def test_good_or_no_video(self):
        self.assertIn("arriving well", self.says(normal=result(95)))
        self.assertIn("far enough", self.says())


class NeverMoves(unittest.TestCase):
    def test_only_harmless_commands_can_be_sent(self):
        source = Path(video_tests.__file__).read_text()
        texts = {node.args[0].value for node in ast.walk(ast.parse(source))
                 if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "ask"
                 and isinstance(node.args[0], ast.Constant)}
        self.assertEqual(texts, {"command", "streamon", "streamoff", "battery?",
                                 "setbitrate 0", "setbitrate 1", "setresolution low", "setresolution high",
                                 "setfps middle", "setfps high"})
        app = set(re.findall(r"send_app\((\w+)", source)) - {"self"}
        self.assertEqual(app, {"SET_QUALITY", "START_VIDEO"})


class PretendDrone:
    """Speaks both ways of connecting, over a link that only carries so much."""

    def __init__(self, video_port, limit, new_firmware=False):
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.bind(("127.0.0.1", 0))
        self.socket.settimeout(0.1)
        self.address = self.socket.getsockname()
        self.video_port, self.limit, self.new_firmware = video_port, limit, new_firmware
        self.fps = 30
        self.heard, self.quality, self.mode, self.running = [], 0, None, True
        self.threads = [threading.Thread(target=t, daemon=True) for t in (self.talk, self.stream)]
        for thread in self.threads:
            thread.start()

    def talk(self):
        while self.running:
            try:
                message, sender = self.socket.recvfrom(1024)
            except OSError:
                continue
            self.heard.append(message)
            if message.startswith(b"conn_req:"):
                self.socket.sendto(b"conn_ack:" + message[9:], sender)
            elif message[0] == 0xCC:
                if message[5] == 0x20:
                    self.quality = message[9]
                self.mode = "app"
                self.socket.sendto(app_message(0x1A, 0x88, 1, bytes([90, 30])), sender)
            else:
                command, reply = message.decode(), b"ok"
                if command == "streamon":
                    self.mode = "sdk"
                elif command == "streamoff":
                    self.mode = None
                elif command == "battery?":
                    reply = b"78\r\n"
                elif command.startswith("set"):
                    if self.new_firmware:
                        self.fps = {"setfps middle": 15, "setfps high": 30}.get(command, self.fps)
                        self.quality = 1 if command == "setbitrate 1" else 0 if command == "setbitrate 0" else self.quality
                    else:
                        reply = b"unknown command: " + message
                self.socket.sendto(reply, sender)

    def stream(self):
        random, n = Random(1), 0
        while self.running:
            if self.mode:
                frame = b"\x00\x00\x00\x01\x41\xe0" + b"\x55" * (4000 if self.quality == 1 else 14000)
                keep = self.limit / (30 * len(frame))
                for part in range(0, len(frame), 1460):
                    piece = frame[part:part + 1460]
                    if random.random() < keep:
                        header = bytes([n & 0xFF, part // 1460]) if self.mode == "app" else b""
                        self.socket.sendto(header + piece, ("127.0.0.1", self.video_port))
                n += 1
            time.sleep(1 / self.fps)

    def close(self):
        self.running = False
        for thread in self.threads:
            thread.join()
        self.socket.close()


class PretendMac:
    def counters(self):
        return 0, None

    def ping(self, size):
        return 0.0 if size < 100 else 50.0


class WholeRun(unittest.TestCase):
    def fly_nothing(self, limit, new_firmware=False, airdrop=lambda *a, **k: True):
        """Run every test against a pretend drone. Returns (results, drone)."""
        control = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        control.bind(("127.0.0.1", 0))
        video = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        video.bind(("127.0.0.1", 0))
        drone = PretendDrone(video.getsockname()[1], limit, new_firmware)
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(video_tests, "DRONE", drone.address), \
                mock.patch.object(video_check, "DRONE", drone.address), \
                mock.patch.object(video_tests, "RESULTS", os.path.join(folder, "r.json")), \
                mock.patch.object(video_tests, "run", lambda *a, **k: "status: active"), \
                mock.patch.object(video_tests.Tests, "switch_airdrop", airdrop), \
                contextlib.redirect_stdout(io.StringIO()):
            tests = video_tests.Tests(control, video, PretendMac(), seconds=2, settle=0.1)
            tests.app_tests()
            tests.ask("command")
            tests.sdk_tests()
            tests.ping_tests()
            tests.airdrop_test()
            with open(video_tests.RESULTS) as file:
                saved = json.load(file)
        drone.close()
        control.close()
        video.close()
        self.assertEqual(saved, tests.results)
        return saved, drone

    def test_lower_quality_fits_through_a_slow_link(self):
        results, drone = self.fly_nothing(limit=130_000)
        self.assertGreater(results["app_low"]["percent"], 85)
        self.assertLess(results["normal"]["percent"], 60)
        self.assertEqual(results["battery"], "78")
        self.assertEqual(results["drone_wifi_report"], {"signal": 90, "interference": 30})
        self.assertNotIn("low", results)  # this drone doesn't know the setting
        self.assertEqual(drone.quality, 0)  # put back to normal
        self.assertIn("Lower quality gets much more", " ".join(conclusions(results)))

    def test_newer_firmware_is_put_back_to_normal(self):
        results, drone = self.fly_nothing(limit=130_000, new_firmware=True)
        self.assertGreater(results["low"]["percent"], 85)
        self.assertEqual((drone.quality, drone.fps), (0, 30))

    def test_mac_without_an_airdrop_link(self):
        tests = video_tests.Tests(None, None, PretendMac())
        with mock.patch.object(video_tests, "run", lambda *a, **k: ""), \
                mock.patch.object(tests, "save") as save, mock.patch.object(tests, "ask"), \
                mock.patch.object(tests, "video_test"), mock.patch.object(tests, "switch_airdrop") as switch, \
                contextlib.redirect_stdout(io.StringIO()):
            tests.airdrop_test()
        save.assert_called_once_with("airdrop", "no awdl0 on this Mac")
        switch.assert_not_called()

    def test_airdrop_is_switched_back_on(self):
        for stop in (False, True):
            with self.subTest(stopped_early=stop):
                calls = []

                def switch(tests, way, quiet=False):
                    calls.append(way)
                    if stop and way == "down":
                        raise KeyboardInterrupt
                    return True

                results, _ = self.fly_nothing(limit=30_000, airdrop=switch)
                self.assertEqual(calls, ["down", "up"])
                self.assertIn("normal_again", results)
                self.assertEqual("airdrop_off" in results, not stop)


if __name__ == "__main__":
    unittest.main()

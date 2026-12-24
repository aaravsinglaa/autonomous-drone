"""Finds out where the drone's video gets lost. Never takes off or moves the drone.

Turn the drone off and on, leave it on the ground, join the TELLO Wi-Fi, then run:
    python video_tests.py

It takes about 3 minutes and saves everything to video_tests.json. For one test
it asks for your Mac password, to switch AirDrop's radio link off for a few
seconds. It switches it back on afterwards. Press Control + C there to skip it.
"""
import json
import re
import socket
import subprocess
import sys
import time

from video_check import DRONE, FRAMES_PER_SECOND, VIDEO_PORT, ask, count_frames

RESULTS = "video_tests.json"
SECONDS = 10  # how long each video test lasts
SETTLE = 2  # seconds to wait after changing something
PINGS = 40

# The Tello phone app talks to the drone in small binary messages. The layout
# comes from the TelloPy and Gobot projects. Only these two are ever sent.
SET_QUALITY = 0x20
START_VIDEO = 0x25
WIFI_REPORT = 0x1A  # sent by the drone: signal and interference
AUTO, ONE_MEGABIT = 0, 1


# --- the app's messages ------------------------------------------------------
def checksum(data, value, polynomial):
    for byte in data:
        value ^= byte
        for _ in range(8):
            value = value >> 1 ^ polynomial if value & 1 else value >> 1
    return value


def app_message(command, kind, number=0, payload=b""):
    size = (len(payload) + 11) << 3
    head = bytes([0xCC, size & 0xFF, size >> 8])
    body = head + bytes([checksum(head, 0x77, 0x8C), kind])
    body += command.to_bytes(2, "little") + number.to_bytes(2, "little") + payload
    return body + checksum(body, 0x3692, 0x8408).to_bytes(2, "little")


def read_wifi_report(message):
    """(signal, interference) as the drone sees them, or None for other messages."""
    if len(message) < 13 or message[0] != 0xCC or message[5:7] != bytes([WIFI_REPORT, 0]):
        return None
    return message[9], message[10]


# --- reading the Mac's own numbers -------------------------------------------
def run(*command, seconds=20):
    """What a Mac command printed, or an empty string if it didn't work."""
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=seconds)
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout


def read_link(text):
    """Channel, signal and speed of the current network, from system_profiler."""
    current = text.partition("Current Network Information:")[2]
    current = current.partition("Other Local Wi-Fi Networks:")[0]
    link = {}
    for name in ("Channel", "Signal / Noise", "Transmit Rate", "PHY Mode"):
        found = re.search(rf"^\s*{name}:\s*(.+)$", current, re.MULTILINE)
        if found:
            link[name] = found.group(1).strip()
    return link


def read_dropped(text):
    """Packets the Mac threw away because a program read too slowly."""
    found = re.search(r"(\d+) dropped due to full socket buffers", text)
    return int(found.group(1)) if found else None


def read_received_bytes(text):
    """Bytes that reached the Mac's Wi-Fi, from netstat -b."""
    for line in text.splitlines():
        parts = line.split()
        if "<Link#" in line and len(parts) >= 9 and all(p.isdigit() for p in parts[-7:]):
            return int(parts[-5])
    return None


def read_ping(text):
    """Percent of pings that were lost."""
    found = re.search(r"([\d.]+)% packet loss", text)
    return float(found.group(1)) if found else None


class Mac:
    def __init__(self):
        found = re.search(r"interface: (\S+)", run("route", "-n", "get", DRONE[0]))
        self.wifi = found.group(1) if found else None

    def counters(self):
        dropped = read_dropped(run("netstat", "-s", "-p", "udp"))
        received = read_received_bytes(run("netstat", "-b", "-n", "-I", self.wifi)) if self.wifi else None
        return dropped, received

    def ping(self, size):
        return read_ping(run("ping", "-c", str(PINGS), "-i", "0.2", "-s", str(size), DRONE[0], seconds=40))


# --- measuring ---------------------------------------------------------------
def empty(sock):
    """Throw away anything still waiting from the last test."""
    sock.setblocking(False)
    try:
        while True:
            sock.recv(4096)
    except OSError:
        pass


def measure(video, mac, seconds, every_second=lambda: None, fps=FRAMES_PER_SECOND):
    """Count the video that arrives."""
    empty(video)
    video.settimeout(0.1)
    before = mac.counters()
    empty(video)  # the counters take a moment to read
    video.settimeout(0.1)
    packets = size = frames = 0
    start = next_call = time.monotonic()
    while (now := time.monotonic()) - start < seconds:
        if now >= next_call:
            every_second()
            next_call += 1
        try:
            packet = video.recv(4096)
        except OSError:
            continue
        packets += 1
        size += len(packet)
        frames += count_frames(packet)[0]
    after = mac.counters()
    result = {
        "percent": min(100, round(100 * frames / (seconds * fps))),
        "packets_per_second": round(packets / seconds, 1),
        "kb_per_second": round(size / 1024 / seconds, 1),
        "dropped_by_mac": None,
        "kb_per_second_at_wifi": None,
    }
    if None not in (before[0], after[0]):
        result["dropped_by_mac"] = after[0] - before[0]
    if None not in (before[1], after[1]):
        result["kb_per_second_at_wifi"] = round((after[1] - before[1]) / 1024 / seconds, 1)
    return result


def describe(result):
    return f"{result['percent']}% of frames, {result['kb_per_second']} KB/s"


class Tests:
    def __init__(self, control, video, mac, seconds=SECONDS, settle=SETTLE):
        self.control, self.video, self.mac = control, video, mac
        self.seconds, self.settle = seconds, settle
        self.results = {"started": time.strftime("%Y-%m-%d %H:%M:%S")}
        self.number = 0

    def save(self, name, value):
        self.results[name] = value
        with open(RESULTS, "w") as file:
            json.dump(self.results, file, indent=2)

    def video_test(self, name, title, **options):
        print(f"{title}...", flush=True)
        time.sleep(self.settle)
        result = measure(self.video, self.mac, self.seconds, **options)
        self.save(name, result)
        print(f"   {describe(result)}")
        return result

    def ask(self, command, **options):
        empty(self.control)
        self.control.settimeout(0.5)
        return ask(self.control, command, **options)

    # --- 1. the way the phone app does it ---
    def send_app(self, command, kind, payload=b""):
        self.number += 1
        number = 0 if command == START_VIDEO else self.number
        self.control.sendto(app_message(command, kind, number, payload), DRONE)

    def connect_app(self):
        empty(self.control)
        self.control.settimeout(0.5)
        for _ in range(6):
            self.control.sendto(b"conn_req:" + VIDEO_PORT.to_bytes(2, "little"), DRONE)
            try:
                if self.control.recv(2048).startswith(b"conn_ack"):
                    return True
            except socket.timeout:
                pass
        return False

    def app_tests(self):
        if not self.connect_app():
            print("The phone app's way of connecting got no answer, so I'm skipping it.")
            self.save("app", "no answer")
            return
        reports = []

        def keep_going(quality):
            self.send_app(SET_QUALITY, 0x68, bytes([quality]))
            self.send_app(START_VIDEO, 0x60)
            self.control.setblocking(False)
            try:
                while True:
                    report = read_wifi_report(self.control.recv(2048))
                    if report:
                        reports.append(report)
            except OSError:
                pass

        try:
            for name, title, quality in (
                ("app_normal", "App connection, normal quality", AUTO),
                ("app_low", "App connection, lowest quality", ONE_MEGABIT),
            ):
                keep_going(quality)
                self.video_test(name, title, every_second=lambda: keep_going(quality))
        finally:
            for _ in range(3):
                self.send_app(SET_QUALITY, 0x68, bytes([AUTO]))
        if reports:
            signal, interference = reports[-1]
            self.save("drone_wifi_report", {"signal": signal, "interference": interference})

    # --- 2. the way our own code does it ---
    def sdk_tests(self):
        self.save("battery", self.ask("battery?", tries=1))
        self.ask("streamon")
        self.video_test("normal", "Our connection, normal quality")

        replies = {
            "setbitrate 1": self.ask("setbitrate 1", tries=1),
            "setresolution low": self.ask("setresolution low", tries=1),
            "setfps middle": self.ask("setfps middle", tries=1),
        }
        self.save("quality_replies", replies)
        if "ok" in replies.values():
            try:
                # At 15 frames a second, 100% means 15 arrived.
                fps = 15 if replies["setfps middle"] == "ok" else FRAMES_PER_SECOND
                self.video_test("low", "Our connection, 480p, 15 FPS and 1 Mbps", fps=fps)
            finally:
                self.ask("setbitrate 0", tries=1)
                self.ask("setresolution high", tries=1)
                self.ask("setfps high", tries=1)
        else:
            print("The drone doesn't accept our quality settings.")

    def ping_tests(self):
        self.ask("streamoff", tries=1)
        time.sleep(self.settle)
        print("Small and big messages with the video off...", flush=True)
        lost = {"small": self.mac.ping(56), "big": self.mac.ping(1400)}
        self.save("ping_lost_percent", lost)
        print(f"   Lost: small {lost['small']}%, big {lost['big']}%")
        self.ask("command")
        self.ask("streamon")

    # --- 3. without AirDrop's radio link ---
    def airdrop_test(self):
        link = run("ifconfig", "awdl0")
        if "status: active" not in link:
            # Some Macs don't have a link called awdl0 at all.
            state = "already off" if link else "no awdl0 on this Mac"
            print(f"Skipping the AirDrop test: {state}.")
            self.save("airdrop", state)
        else:
            print("\nNext, AirDrop's radio link goes off for a few seconds. That needs your Mac")
            print("password. You won't see it as you type. Control + C skips this test.")
            off = False
            try:
                off = self.switch_airdrop("down")
                if off:
                    self.video_test("airdrop_off", "Without AirDrop's radio link")
                    still_off = "status: active" not in run("ifconfig", "awdl0")
                    self.save("airdrop", "stayed off" if still_off else "came back on during the test")
                else:
                    print("Skipped.")
                    self.save("airdrop", "skipped")
            except KeyboardInterrupt:
                print("\nSkipped.")
                self.save("airdrop", "skipped")
            finally:
                if self.switch_airdrop("up", quiet=True):
                    print("AirDrop's radio link is back on.")
                elif off:
                    print("Couldn't switch AirDrop's link back on. Restarting the Mac will do it.")
        # Again as normal, so a change over time isn't mistaken for a result.
        self.ask("command")
        self.ask("streamon", tries=1)
        self.video_test("normal_again", "Our connection again, normal quality")

    def switch_airdrop(self, way, quiet=False):
        # With -n, sudo uses the password it was just given and never asks again.
        command = ["sudo", *(["-n"] if quiet else []), "/sbin/ifconfig", "awdl0", way]
        try:
            return subprocess.run(command, stderr=subprocess.DEVNULL if quiet else None).returncode == 0
        except OSError:
            return False


# --- what it means -----------------------------------------------------------
def better(new, old):
    """A clear improvement, not just luck."""
    return bool(new and old) and new["percent"] >= old["percent"] + 15 and new["percent"] >= 2 * old["percent"]


def conclusions(results):
    """What the numbers point to, in plain words."""
    normal, again = results.get("normal"), results.get("normal_again")
    if not normal:
        return ["The tests didn't get far enough to say anything."]
    if normal["percent"] >= 90:
        return ["The video is arriving well right now."]
    says = []
    # Compare the test without AirDrop with the better of the two normal runs.
    usual = max((r for r in (normal, again) if r), key=lambda r: r["percent"])

    tests = [r for r in results.values() if isinstance(r, dict) and "percent" in r]
    dropped = sum(r["dropped_by_mac"] or 0 for r in tests)
    arrived = sum(r["packets_per_second"] for r in tests) * SECONDS
    extra = [r for r in tests if (r["kb_per_second_at_wifi"] or 0) > 1.5 * r["kb_per_second"] + 20]
    checked = any(r["dropped_by_mac"] is not None or r["kb_per_second_at_wifi"] is not None for r in tests)
    mac_loses = dropped > 0.05 * max(arrived, 1) or bool(extra)
    if mac_loses:
        says.append("The Mac gets more data than our code does, so look at the Mac or our code first.")
    elif checked:
        says.append("Our code gets everything that reaches the Mac. The video is lost before that.")

    if better(results.get("airdrop_off"), usual):
        says.append("Switching AirDrop's link off helps a lot. That's a big part of the problem.")
    elif "airdrop_off" in results:
        says.append("Switching AirDrop's link off makes no clear difference.")

    if better(results.get("app_normal"), usual):
        says.append("The phone app's connection works better than ours, so we should switch to it.")
    low = results.get("app_low")
    if better(low, results.get("app_normal")) or better(results.get("low"), usual):
        says.append("Lower quality gets much more of the video through. That could be a fix for home.")
    elif low or "low" in results:
        says.append("Lower quality makes no clear difference.")

    ping = results.get("ping_lost_percent") or {}
    if ping.get("small") is not None and ping.get("big") is not None:
        if ping["big"] >= ping["small"] + 20:
            says.append("Big messages get lost even with the video off, so the Wi-Fi link itself is bad.")
        elif max(ping["small"], ping["big"]) < 5:
            says.append("Big messages arrive fine with the video off. The link only fails under load.")

    if not any("helps a lot" in s or "works better" in s or "could be a fix" in s for s in says) and not mac_loses:
        says.append("That leaves crowded Wi-Fi or the drone's own radio. The park test tells them apart.")
    return says


def main():
    control = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    video = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    video.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 2 * 1024 * 1024)
    try:
        control.bind(("", 8889))
        video.bind(("", VIDEO_PORT))
    except OSError:
        print("Another drone program is still running. Close it, then try again.")
        return 1

    tests = Tests(control, video, Mac())
    finished = False
    try:
        print("Reading the Wi-Fi link...")
        tests.save("link", read_link(run("system_profiler", "SPAirPortDataType", seconds=30)))
        tests.app_tests()
        if tests.ask("command") is None:
            print("The drone did not answer. Check it is on and you are on its Wi-Fi.")
            return 1
        tests.sdk_tests()
        tests.ping_tests()
        tests.airdrop_test()
        finished = True
    except OSError as error:
        print(f"Can't reach the drone. Check you are on its Wi-Fi. ({error})")
    except KeyboardInterrupt:
        print("\nStopped")
    finally:
        try:
            control.sendto(b"streamoff", DRONE)
        except OSError:
            pass
        control.close()
        video.close()

    says = conclusions(tests.results)
    tests.save("conclusions", says)
    print("\nWHAT IT MEANS" if finished else "\nWHAT IT MEANS SO FAR")
    for line in says:
        print(f"- {line}")
    print(f"\nSaved to {RESULTS}. You can turn the drone off and go back to your normal Wi-Fi.")
    return 0 if finished else 1


if __name__ == "__main__":
    sys.exit(main())

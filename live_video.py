"""Watch the drone's camera live. View only: it can't take off or move the drone.

Join the TELLO Wi-Fi first, then run:  python live_video.py
Press Q or Esc, or close the window, to stop.

The top line shows how much of the video is arriving. When most of it is
missing, the picture smears and freezes. That's lost video, not this window.
"""
import socket
import sys
import threading
import time
from collections import deque

import av
import pygame

from video_check import DRONE, FRAMES_PER_SECOND, VIDEO_PORT, ask, count_frames

WINDOW = (960, 720)
PACKET = 1460  # the drone cuts each frame into pieces this big, and the last is smaller
BIGGEST_FRAME = 300_000  # bytes. Anything longer is several broken frames in a row
MEASURE_SECONDS = 3
OLD_PICTURE = 1.0  # seconds before the picture is marked as old
QUIET = 5.0  # seconds without video before asking for it again
BATTERY_EVERY = 5.0
WHITE, YELLOW, RED = (255, 255, 255), (255, 220, 90), (255, 90, 90)


class FrameBuilder:
    """Puts the drone's packets back together into frames, and copes with gaps."""

    def __init__(self):
        self.buffer = b""
        self.has_picture = False

    def finish(self):
        frame, self.buffer, self.has_picture = self.buffer, b"", False
        return frame

    def add(self, packet):
        """Add one packet. Returns the frames that are now ready to decode."""
        ready = []
        if packet.startswith((b"\x00\x00\x00\x01", b"\x00\x00\x01")):
            if self.has_picture:  # the end of the last frame never came
                ready.append(self.finish())
            kind = packet[packet.index(1) + 1:][:1]
            if kind and kind[0] & 0x1F == 7:  # new stream settings replace old ones
                self.buffer = b""
            self.buffer += packet
            self.has_picture = count_frames(packet)[0] > 0
        elif self.has_picture and len(self.buffer) < BIGGEST_FRAME:
            self.buffer += packet
        else:
            return ready  # its frame never started, so it can't be decoded
        if self.has_picture and len(packet) < PACKET:
            ready.append(self.finish())
        return ready


class Arrivals:
    """How much of the video arrived in the last few seconds."""

    def __init__(self, now):
        self.started = now
        self.packets = deque()  # (time, bytes, frames)

    def add(self, now, packet):
        self.packets.append((now, len(packet), count_frames(packet)[0]))

    def measure(self, now):
        """Returns (percent of frames, KB a second). Percent is None for the first second."""
        while self.packets and self.packets[0][0] <= now - MEASURE_SECONDS:
            self.packets.popleft()
        seconds = min(MEASURE_SECONDS, now - self.started)
        if seconds < 1:
            return None, 0.0
        frames = sum(packet[2] for packet in self.packets)
        size = sum(packet[1] for packet in self.packets)
        percent = min(100, round(100 * frames / (seconds * FRAMES_PER_SECOND)))
        return percent, size / 1024 / seconds


def read_battery(reply):
    """The battery percent in a drone reply, or None if the reply is something else."""
    text = reply.decode("ascii", "replace").strip()
    return int(text) if text.isdecimal() and int(text) <= 100 else None


def status_lines(percent, speed, picture_age, battery):
    """What to write on the screen, as (text, colour) pairs."""
    charge = "?" if battery is None else f"{battery}%"
    if percent is None:
        return [(f"Measuring...   Battery {charge}", WHITE)]
    colour = WHITE if percent >= 90 else YELLOW if percent >= 50 else RED
    lines = [(f"{percent}% of the video is arriving   {speed:.0f} KB/s   Battery {charge}", colour)]
    if speed == 0:
        lines.append(("No video is arriving. Check the drone is on and you're on its Wi-Fi", RED))
    elif picture_age is None:
        lines.append(("Waiting for the first picture. The packets that start one keep getting lost", YELLOW))
    elif percent < 90:
        lines.append(("Smears and freezes are missing video, not a problem with this window", YELLOW))
    if picture_age is not None and picture_age > OLD_PICTURE:
        lines.append((f"OLD PICTURE: {picture_age:.0f} seconds ago", RED))
    return lines


class Viewer:
    """Receives and decodes the video in the background."""

    def __init__(self, control, video):
        self.control, self.video = control, video
        self.running = True
        self.lock = threading.Lock()
        now = time.monotonic()
        self.arrivals = Arrivals(now)
        self.last_packet = now
        self.picture, self.picture_time = None, None
        self.battery, self.battery_time = None, None
        self.asked_battery = 0.0

    def send(self, command):
        try:
            self.control.sendto(command.encode(), DRONE)
        except OSError:
            pass  # off the drone's Wi-Fi. The screen already says no video is arriving

    def receive(self):
        """Runs until the window closes."""
        builder = FrameBuilder()
        decoder = new_decoder()
        while self.running:
            self.look_after_drone(time.monotonic())
            try:
                packet = self.video.recv(4096)
            except OSError:  # includes a timeout
                continue
            now = time.monotonic()
            with self.lock:
                self.last_packet = now
                self.arrivals.add(now, packet)
            for frame in builder.add(packet):
                try:
                    pictures = decoder.decode(av.Packet(frame))
                except av.error.FFmpegError:
                    continue  # too broken to show
                if pictures:
                    picture = pictures[-1].to_ndarray(format="rgb24")
                    with self.lock:
                        self.picture, self.picture_time = picture, time.monotonic()

    def look_after_drone(self, now):
        """Ask for the battery, and for the video again if it stopped."""
        if now - self.asked_battery >= BATTERY_EVERY:
            self.asked_battery = now
            self.send("battery?")
            if now - self.last_packet >= QUIET:
                self.send("command")
                self.send("streamon")
        try:
            battery = read_battery(self.control.recv(2048))
        except OSError:
            return
        if battery is not None:
            with self.lock:
                self.battery, self.battery_time = battery, now

    def latest(self, now):
        """Returns (picture, its age, percent, KB a second, battery)."""
        with self.lock:
            percent, speed = self.arrivals.measure(now)
            age = None if self.picture is None else now - self.picture_time
            fresh = self.battery is not None and now - self.battery_time < 3 * BATTERY_EVERY
            return self.picture, age, percent, speed, self.battery if fresh else None


def new_decoder():
    decoder = av.CodecContext.create("h264", "r")
    decoder.thread_count = 1  # more threads would hold pictures back
    return decoder


def draw(screen, font, viewer):
    picture, age, percent, speed, battery = viewer.latest(time.monotonic())
    screen.fill((20, 20, 24))
    if picture is not None:
        height, width = picture.shape[:2]
        surface = pygame.image.frombuffer(picture.tobytes(), (width, height), "RGB")
        screen.blit(pygame.transform.scale(surface, WINDOW), (0, 0))
    for row, (text, colour) in enumerate(status_lines(percent, speed, age, battery)):
        screen.blit(font.render(f" {text} ", True, colour, (0, 0, 0)), (12, 12 + 32 * row))
    pygame.display.flip()


def show(viewer):
    pygame.init()
    screen = pygame.display.set_mode(WINDOW)
    pygame.display.set_caption("Drone camera (view only)")
    font = pygame.font.Font(None, 28)
    clock = pygame.time.Clock()
    while viewer.running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key in (pygame.K_q, pygame.K_ESCAPE)
            ):
                return
        draw(screen, font, viewer)
        clock.tick(30)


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
    control.settimeout(0.5)
    video.settimeout(0.2)

    print("Connecting...")
    try:
        reply = ask(control, "command")
    except OSError as error:
        reply = None
        print(f"Network error: {error}")
    if reply is None:
        print("The drone did not answer. Check it is on and you are on its Wi-Fi.")
        return 1

    control.setblocking(False)
    viewer = Viewer(control, video)
    viewer.send("streamon")
    receiver = threading.Thread(target=viewer.receive, daemon=True)
    receiver.start()
    print("Live video is open. Press Q in the window to stop.")
    print("The drone has no fan, so turn it off after a few minutes.")
    try:
        show(viewer)
    except KeyboardInterrupt:
        print("Stopped")
    finally:
        viewer.running = False
        receiver.join(timeout=2)
        viewer.send("streamoff")
        pygame.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())

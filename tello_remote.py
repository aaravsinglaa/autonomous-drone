"""Fly a Tello from the keyboard, with live video.

Join the drone's Wi-Fi (TELLO-XXXXXX) first, then run:  python tello_remote.py

  T  take off              L or Esc   land
  W / S  forward / back    A / D      left / right
  Up / Down  climb / sink  Left / Right  turn
  1 / 2 / 3  slow / medium / fast
  P  save a photo          Backspace  EMERGENCY: motors off, the drone falls
Closing the window lands the drone first. Let go of all keys to hover.
"""
import logging
import sys
import threading
import time

import pygame
from djitellopy import Tello

SPEEDS = {pygame.K_1: 25, pygame.K_2: 45, pygame.K_3: 70}  # percent of full stick
MIN_TAKEOFF_BATTERY = 20
WINDOW = (960, 720)
LOOPS_PER_SECOND = 30
HELP = "T takeoff   L land   WASD move   Arrows climb/turn   1-3 speed   P photo   Backspace EMERGENCY"


class Remote:
    def __init__(self):
        self.tello = Tello()
        self.mode = "ground"  # ground, takeoff, flying, landing
        self.mode_since = time.time()
        self.speed = SPEEDS[pygame.K_1]
        self.message = ""
        self.message_until = 0
        self.reader = None
        self.video_status = "Starting video..."
        self.last_state = {}
        self.last_state_change = time.time()
        self.last_land_sent = 0

    def say(self, text, seconds=4):
        self.message, self.message_until = text, time.time() + seconds
        print(text)

    def set_mode(self, mode):
        self.mode, self.mode_since = mode, time.time()

    def send(self, command):
        # Sent once without waiting, so land and emergency always get through.
        # (The library's own takeoff() blocks, and retries if a reply is lost.)
        try:
            self.tello.send_command_without_return(command)
        except OSError as error:
            self.say(f"Could not reach the drone: {error}")

    # --- commands ---------------------------------------------------------
    def takeoff(self):
        if self.mode != "ground":
            return
        if self.signal_lost():
            self.say("No signal from the drone, so not taking off")
        elif not self.battery() >= MIN_TAKEOFF_BATTERY:  # also refuses a broken reading
            self.say(f"Battery {self.battery()}% is too low to take off")
        else:
            self.say("Taking off")
            self.set_mode("takeoff")
            self.send("takeoff")

    def land(self):
        if self.mode in ("takeoff", "flying"):
            self.say("Landing")
            self.set_mode("landing")
            self.last_land_sent = time.time()
            self.send("rc 0 0 0 0")
            self.send("land")

    def emergency(self):
        for _ in range(3):
            self.send("emergency")
        self.set_mode("ground")
        self.say("EMERGENCY: motors off", 8)

    def photo(self):
        frame = self.frame()
        if frame is None:
            self.say("No video yet")
            return
        name = time.strftime("tello_%Y%m%d_%H%M%S.png")
        pygame.image.save(to_surface(frame), name)
        self.say(f"Saved {name}")

    # --- drone status -----------------------------------------------------
    def battery(self):
        return self.last_state.get("bat", 0)

    def height(self):
        return self.last_state.get("h", 0)

    def signal_lost(self):
        return time.time() - self.last_state_change > 2

    def update(self, sticks):
        now = time.time()
        # Sensor readings always jitter, so an unchanged state means no signal.
        state = dict(self.tello.get_current_state())
        if state != self.last_state:
            self.last_state, self.last_state_change = state, now

        replies = self.tello.get_own_udp_object()["responses"]
        while replies:
            reply = replies.pop(0).decode("utf-8", "replace").strip()
            if reply.lower().startswith("error"):
                self.say(f"Drone says: {reply}")

        age = now - self.mode_since
        if self.mode == "takeoff":
            if age > 2 and self.height() >= 30:
                self.set_mode("flying")
            elif age > 8:
                # Unsure whether it is up, so tell it to land to be safe.
                self.say("Takeoff not confirmed. Landing to be safe")
                self.land()
        elif self.mode == "landing":
            if age > 3 and self.height() <= 0 and not self.signal_lost():
                self.set_mode("ground")
                self.say("Landed")
            elif now - self.last_land_sent > 2:
                self.last_land_sent = now
                self.send("land")
        elif self.mode == "flying":
            # Sent constantly: also stops the drone's 15 second auto-landing.
            # Without readings, hover instead of flying on blind.
            self.send("rc {} {} {} {}".format(*((0, 0, 0, 0) if self.signal_lost() else sticks)))
        else:
            self.send("rc 0 0 0 0")

    # --- video --------------------------------------------------------------
    def start_video(self):
        try:
            self.reader = self.tello.get_frame_read()
        except Exception as error:
            self.video_status = f"No video: {error}"
            print(self.video_status)

    def frame(self):
        if self.reader is None:
            return None
        frame = self.reader.frame
        # 400x300 is the library's blank placeholder, not real video.
        return None if frame.shape[:2] == (300, 400) else frame


def to_surface(frame):
    height, width = frame.shape[:2]
    return pygame.image.frombuffer(frame.tobytes(), (width, height), "RGB")


def read_sticks(speed):
    if not pygame.key.get_focused():
        return (0, 0, 0, 0)  # window not in front: hover
    keys = pygame.key.get_pressed()

    def axis(plus, minus):
        return (keys[plus] - keys[minus]) * speed

    return (
        axis(pygame.K_d, pygame.K_a),
        axis(pygame.K_w, pygame.K_s),
        axis(pygame.K_UP, pygame.K_DOWN),
        axis(pygame.K_RIGHT, pygame.K_LEFT),
    )


def draw(screen, font, remote):
    screen.fill((20, 20, 24))
    frame = remote.frame()
    if frame is not None:
        screen.blit(pygame.transform.scale(to_surface(frame), WINDOW), (0, 0))

    def text(line, x, y, color=(255, 255, 255)):
        screen.blit(font.render(line, True, color, (0, 0, 0)), (x, y))

    if frame is None:
        text(remote.video_status, 12, WINDOW[1] // 2)
    battery = remote.battery()
    text(
        f" Battery {battery}%   Height {remote.height()} cm   "
        f"Speed {remote.speed}%   {remote.mode.upper()} ",
        12, 12, (255, 90, 90) if battery < 25 else (255, 255, 255),
    )
    if remote.signal_lost():
        text(" NO SIGNAL FROM DRONE ", 12, 44, (255, 90, 90))
    if time.time() < remote.message_until:
        text(f" {remote.message} ", 12, 76, (255, 220, 90))
    text(f" {HELP} ", 12, WINDOW[1] - 32)
    pygame.display.flip()


def main():
    Tello.LOGGER.setLevel(logging.ERROR)
    remote = Remote()
    print("Connecting...")
    try:
        remote.tello.connect()
    except Exception as error:
        print(f"Could not connect: {error}")
        print("Join the TELLO Wi-Fi, then run ground_test.py to check the drone.")
        return 1
    try:
        remote.tello.streamon()
        threading.Thread(target=remote.start_video, daemon=True).start()
    except Exception as error:
        remote.video_status = f"No video: {error}"

    pygame.init()
    screen = pygame.display.set_mode(WINDOW)
    pygame.display.set_caption("Tello remote")
    font = pygame.font.Font(None, 26)
    clock = pygame.time.Clock()
    closing = False
    actions = {
        pygame.K_t: remote.takeoff,
        pygame.K_l: remote.land,
        pygame.K_ESCAPE: remote.land,
        pygame.K_BACKSPACE: remote.emergency,
        pygame.K_p: remote.photo,
    }

    try:
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    closing = True
                    remote.land()
                elif event.type == pygame.KEYDOWN:
                    if event.key in SPEEDS:
                        remote.speed = SPEEDS[event.key]
                    elif event.key in actions and not (closing and event.key == pygame.K_t):
                        actions[event.key]()
            remote.update(read_sticks(remote.speed))
            draw(screen, font, remote)
            if closing and (
                remote.mode == "ground" or time.time() - remote.mode_since > 15
            ):
                break
            clock.tick(LOOPS_PER_SECOND)
    except KeyboardInterrupt:
        print("Stopped")
    finally:
        # Also covers Ctrl-C and crashes: never leave the drone in the air.
        if remote.mode != "ground":
            for _ in range(3):
                remote.send("land")
                time.sleep(0.3)
        remote.send("streamoff")
        remote.tello.stream_on = False
        remote.tello.end()
        pygame.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())

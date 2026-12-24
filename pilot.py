"""Everything together: follow me, hand signals and voice, flying a pretend drone.

Uses the webcam and never connects to the real drone. Run:  python pilot.py

  T  take off     Space  stop     L  land     Q  quit
"""
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import gestures
from brain import HAND_LANDING, LANDED, LANDING, Brain
from face_tracker import CAMERA, MODEL, draw, find_faces, pick_face
from follow import describe

WINDOW = "Autonomous Drone - pretend flight"
SIZE = (960, 540)
BAR_HEIGHT = 52
WHITE, GREEN, RED, AMBER = (255, 255, 255), (0, 220, 0), (60, 60, 255), (0, 190, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


class PretendDrone:
    """Moves a drone on a small map, so you can see where it would go."""

    def __init__(self):
        self.x = self.y = self.height = self.heading = 0.0  # metres and degrees
        self.trail = []
        self.rising = True  # until it reaches 1 metre after take off

    def move(self, sticks, mode, seconds):
        # Full stick is taken as 1 metre, or 90 degrees, per second.
        self.heading += sticks.turn / 100 * 90 * seconds
        angle = math.radians(self.heading)
        forward = sticks.forward / 100 * seconds
        self.x += math.sin(angle) * forward
        self.y += math.cos(angle) * forward
        if mode == LANDED:
            self.height, self.rising = 0.0, True
        elif mode in (LANDING, HAND_LANDING):
            self.height = max(0.0, self.height - 0.5 * seconds)
        elif self.rising:
            self.height += 0.5 * seconds
            self.rising = self.height < 1.0
        else:
            self.height = min(2.5, max(0.5, self.height + sticks.climb / 100 * seconds))
        if not self.trail or math.dist(self.trail[-1], (self.x, self.y)) > 0.03:
            self.trail = (self.trail + [(self.x, self.y)])[-200:]

    def draw(self, frame):
        size, metre = 170, 40
        left, top = SIZE[0] - size - 14, 14
        darken(frame, left, top, left + size, top + size)

        def spot(x, y):
            # Wrap around the edge so the drone never leaves the map.
            return (
                left + int(size / 2 + x * metre) % size,
                top + int(size / 2 - y * metre) % size,
            )

        for point in self.trail:
            cv2.circle(frame, spot(*point), 1, AMBER, -1)
        nose = math.radians(self.heading)
        x, y = spot(self.x, self.y)
        corners = [(nose, 11), (nose + 2.5, 9), (nose - 2.5, 9)]
        tips = [(x + int(math.sin(a) * r), y - int(math.cos(a) * r)) for a, r in corners]
        for start, end in zip(tips, tips[1:] + tips[:1]):
            cv2.line(frame, start, end, GREEN, 2, cv2.LINE_AA)
        text(frame, f"{self.height:.1f} m high", (left + 10, top + size - 10), WHITE, 0.5)


def text(frame, words, where, color, scale=0.55, thick=1):
    cv2.putText(frame, words, where, FONT, scale, color, thick, cv2.LINE_AA)


def text_size(words, scale=0.55, thick=1):
    return cv2.getTextSize(words, FONT, scale, thick)[0]


def darken(frame, left, top, right, bottom):
    area = frame[top:bottom, left:right]
    area[:] = area // 4


def draw_status(frame, mode, moves, heard):
    """The card in the top left: what the drone is doing, and why."""
    lines = [(mode, RED if "land" in mode.lower() else GREEN, 0.9, 2), (moves, WHITE, 0.55, 1)]
    if heard:
        lines.append((heard, AMBER, 0.55, 1))
    width = max(text_size(words, scale, thick)[0] for words, _, scale, thick in lines)
    darken(frame, 14, 14, 14 + width + 28, 14 + 58 + 26 * (len(lines) - 1))
    y = 48
    for words, color, scale, thick in lines:
        text(frame, words, (28, y), color, scale, thick)
        y += 28


def draw_bar(voice_on):
    """The strip under the video: which keys do what, and whether voice is on."""
    bar = np.full((BAR_HEIGHT, SIZE[0], 3), 28, np.uint8)
    middle = BAR_HEIGHT // 2
    x = 16
    for key, meaning in (("T", "Take off"), ("SPACE", "Stop"), ("L", "Land"), ("Q", "Quit")):
        width, height = text_size(key, 0.5)
        box = max(28, width + 18)
        cv2.rectangle(bar, (x, middle - 14), (x + box, middle + 14), (90, 90, 90), 1, cv2.LINE_AA)
        text(bar, key, (x + (box - width) // 2, middle + height // 2), WHITE, 0.5)
        x += box + 10
        width, height = text_size(meaning)
        text(bar, meaning, (x, middle + height // 2), (200, 200, 200))
        x += width + 30
    words = "Voice on" if voice_on else "Voice off"
    width, height = text_size(words)
    x = SIZE[0] - 16 - width
    text(bar, words, (x, middle + height // 2), WHITE)
    cv2.circle(bar, (x - 14, middle), 5, GREEN if voice_on else RED, -1, cv2.LINE_AA)
    return bar


def start_voice():
    """Return a voice listener, or None so everything else still works without one."""
    try:
        from voice import OfflineVoiceCommands

        return OfflineVoiceCommands().start()
    except Exception as error:
        print(f"Voice is off: {error}")
        return None


def save_photo(frame):
    folder = Path(__file__).parent / "photos"
    folder.mkdir(exist_ok=True)
    path = folder / time.strftime("photo_%Y%m%d_%H%M%S.jpg")
    cv2.imwrite(str(path), frame)
    print(f"Saved {path}")


def main():
    detector = cv2.FaceDetectorYN.create(str(MODEL), "", SIZE, score_threshold=0.8)
    camera = cv2.VideoCapture(CAMERA)
    if not camera.isOpened():
        print("Could not open the camera. Close other camera windows and check that this")
        print("app is allowed in System Settings > Privacy & Security > Camera.")
        return 1
    voice = start_voice()
    brain, drone = Brain(), PretendDrone()
    heard, heard_at, flash_until = "", 0.0, 0.0
    before = time.monotonic()

    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("The camera stopped sending pictures.")
                break
            frame = cv2.resize(frame, SIZE)
            now = time.monotonic()

            if voice is not None:
                try:
                    while (command := voice.next_command()) is not None:
                        brain.command(command, now)
                        heard, heard_at = f'Heard "{command}"', now
                except RuntimeError as error:
                    print(f"Voice stopped working: {error}")
                    voice.close()
                    voice = None

            sign = gestures.read_gesture(frame)
            if brain.gesture(sign, now) is not None:
                heard, heard_at = f'Saw "{sign}"', now
            hold_left = brain.hold_left(now)
            if hold_left:
                heard, heard_at = f"Hold fist to land: {math.ceil(hold_left)}", now
            elif heard.startswith("Hold fist"):
                heard = ""

            faces = find_faces(detector, frame)
            face = pick_face(faces)
            sticks = brain.update(face, *SIZE, now)
            drone.move(sticks, brain.mode, min(now - before, 0.2))
            before = now

            if brain.take_photo():
                save_photo(frame)
                flash_until = now + 0.25

            draw(frame, faces, face)
            gestures.draw_hand(frame)
            drone.draw(frame)
            if brain.mode == LANDED:
                moves = "Press T to take off"
            elif brain.mode in (LANDING, HAND_LANDING):
                moves = "Going down"
            else:
                moves = describe(sticks).capitalize() if any(sticks) else "Holding still"
            draw_status(
                frame, brain.mode.capitalize(), moves, heard if now - heard_at < 2 else ""
            )
            if now < flash_until:
                frame[:] = 255 - (255 - frame) // 4

            cv2.imshow(WINDOW, np.vstack([frame, draw_bar(voice is not None)]))
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("t"):
                brain.take_off(now)
            elif key == ord(" "):
                brain.command("stop", now)
            elif key == ord("l"):
                brain.command("land", now)
    except KeyboardInterrupt:
        pass
    finally:
        camera.release()
        cv2.destroyAllWindows()
        if voice is not None:
            voice.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

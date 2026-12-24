"""Everything together: follow me, hand signals and voice, flying a pretend drone.

Uses the webcam and never connects to the real drone. Run:  python pilot.py

  T  take off     Space  stop     L  land     Q  quit
"""
import math
import sys
import time
from pathlib import Path

import cv2

import gestures
from brain import HAND_LANDING, LANDED, LANDING, Brain
from face_tracker import CAMERA, MODEL, draw, find_faces, pick_face
from follow import describe

WINDOW = "Autonomous drone (pretend)"
SIZE = (960, 540)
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
        area = frame[top : top + size, left : left + size]
        area[:] = area // 4
        cv2.rectangle(frame, (left, top), (left + size, top + size), WHITE, 1)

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
        text(frame, f"Height {self.height:.1f} m", (left, top + size + 22), WHITE, 0.55)


def text(frame, words, where, color, scale=0.7):
    x, y = where
    thickness = 2 if scale > 0.6 else 1
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1), (1, 1)):  # dark outline
        cv2.putText(frame, words, (x + dx, y + dy), FONT, scale, (0, 0, 0), thickness, cv2.LINE_AA)
    cv2.putText(frame, words, where, FONT, scale, color, thickness, cv2.LINE_AA)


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
                    voice = None

            sign = gestures.read_gesture(frame)
            if sign is not None and sign != brain.last_gesture:
                heard, heard_at = f'Saw "{sign}"', now
            brain.gesture(sign, now)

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
            color = RED if brain.mode in (LANDING, HAND_LANDING) else GREEN
            text(frame, brain.mode.upper(), (14, 40), color, 1.1)
            if brain.mode == LANDED:
                text(frame, "Press T to take off", (14, 72), WHITE)
            elif brain.mode in (LANDING, HAND_LANDING):
                text(frame, "Drone: going down", (14, 72), WHITE)
            else:
                text(frame, "Drone: " + describe(sticks), (14, 72), WHITE)
            if now - heard_at < 2:
                text(frame, heard, (14, 104), AMBER)
            voice_state = "voice on" if voice else "voice off"
            text(frame, f"T take off   Space stop   L land   Q quit   ({voice_state})",
                 (14, SIZE[1] - 16), WHITE, 0.55)
            if now < flash_until:
                frame[:] = 255 - (255 - frame) // 4

            cv2.imshow(WINDOW, frame)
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

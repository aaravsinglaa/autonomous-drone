import math
import os
import sys
import time
import urllib.request
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = os.path.expanduser("~/.cache/gestures/hand_landmarker.task")

# Which of the 21 hand points are joined by a line.
BONES = (
    (0, 1), (1, 2), (2, 3), (3, 4),  # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),  # index finger
    (9, 10), (10, 11), (11, 12),  # middle finger
    (13, 14), (14, 15), (15, 16),  # ring finger
    (0, 17), (17, 18), (18, 19), (19, 20),  # little finger
    (5, 9), (9, 13), (13, 17),  # knuckles
)

_task_landmarker = None
_last_landmarks = None  # hand points from the latest frame, for drawing
_candidate = None
_candidate_count = 0


def _distance(a, b):
    return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5


def _finger_is_extended(landmarks, tip_index, pip_index, mcp_index):
    tip_to_wrist = _distance(landmarks[tip_index], landmarks[0])
    pip_to_wrist = _distance(landmarks[pip_index], landmarks[0])
    tip_to_mcp = _distance(landmarks[tip_index], landmarks[mcp_index])
    pip_to_mcp = _distance(landmarks[pip_index], landmarks[mcp_index])
    return (
        tip_to_wrist > pip_to_wrist * 1.08
        and tip_to_mcp > pip_to_mcp * 1.12
    )


def _thumb_stands_up(landmarks, aspect):
    """Tell a thumbs up from a fist, where the thumb rests against the fingers.

    Sizes are compared with the palm, so distance from the camera doesn't matter.
    In test photos a thumbs up scored at least 0.36 and 0.54, and fists at most
    0.18 and 0.22, so the limits sit in between.
    """
    points = [(point.x * aspect, point.y) for point in landmarks]
    palm = math.dist(points[0], points[9])
    if palm == 0:
        return False
    thumb_tip, fingers = points[4], points[5:]
    height_above_fingers = (min(y for _, y in fingers) - thumb_tip[1]) / palm
    nearest_finger = min(math.dist(thumb_tip, point) for point in fingers) / palm
    return height_above_fingers > 0.27 and nearest_finger > 0.38


def _palm_direction(world):
    """Which way the palm faces, as (up or down, towards or away from the camera).

    Each number runs from 0 to 1. world holds MediaPipe's 3D hand points.
    """
    wrist, index, pinky = ((p.x, p.y, p.z) for p in (world[0], world[5], world[17]))
    a = [index[i] - wrist[i] for i in range(3)]
    b = [pinky[i] - wrist[i] for i in range(3)]
    across = (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )
    size = math.hypot(*across) or 1
    return abs(across[1]) / size, abs(across[2]) / size


def _is_spread(world):
    """Tell a flat open hand from a finger pointing at the camera.

    Adds up how far the thumb and the middle finger reach, compared with the palm.
    In test photos a flat hand scored at least 1.31 and pointing at most 1.21.
    """
    points = [(p.x, p.y, p.z) for p in world]
    palm = math.dist(points[0], points[9]) or 1
    thumb = math.dist(points[4], points[5]) / palm
    middle = math.dist(points[12], points[0]) / palm
    return thumb + 0.5 * middle > 1.25


def _classify_hand(landmarks, world, aspect=16 / 9):
    fingers = (
        (8, 6, 5),   # index
        (12, 10, 9), # middle
        (16, 14, 13),# ring
        (20, 18, 17),# pinky
    )
    extended = [_finger_is_extended(landmarks, *finger) for finger in fingers]
    fold_count = sum(not value for value in extended)

    # An open hand means stop when the palm faces the camera, and land on hand when
    # it is held out flat. In test photos a palm facing the camera scored at least 0.89
    # towards it, and a flat hand at most 0.28.
    if fold_count <= 1:
        up_or_down, towards_camera = _palm_direction(world)
        if towards_camera < 0.6:
            return "land on hand" if up_or_down > 0.4 and _is_spread(world) else None
    if fold_count == 0:
        return "stop"

    if fold_count == 4 and _thumb_stands_up(landmarks, aspect):
        return "photo"

    if fold_count == 4:
        return "land"

    return None


def _download_model():
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    if os.path.isfile(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 0:
        return MODEL_PATH

    temporary_path = MODEL_PATH + ".part"
    urllib.request.urlretrieve(MODEL_URL, temporary_path)
    os.replace(temporary_path, MODEL_PATH)
    return MODEL_PATH


def _get_task_landmarker():
    global _task_landmarker
    if _task_landmarker is not None:
        return _task_landmarker

    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import (
        HandLandmarker,
        HandLandmarkerOptions,
        RunningMode,
    )

    model_path = _download_model()
    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=RunningMode.IMAGE,
        num_hands=1,
    )
    _task_landmarker = HandLandmarker.create_from_options(options)
    return _task_landmarker


class MotionTracker:
    """Follows the hand over time, to spot it moving in a big circle."""

    LOOP_SECONDS = 3.0  # a circle has to be finished within this time
    LOOP_DEGREES = 450  # one and a quarter turns
    STILL_SECONDS = 0.35

    def __init__(self):
        self.points = deque()  # (time, knuckle x, knuckle y, hand size)
        self.spin_until = 0.0

    def add(self, now, landmarks, aspect):
        xs = [point.x * aspect for point in landmarks]
        ys = [point.y for point in landmarks]
        size = max(max(xs) - min(xs), max(ys) - min(ys))
        if self.points and now - self.points[-1][0] > 0.5:
            self.points.clear()  # the hand was gone too long to be one movement
        # The knuckle only moves with the whole hand, so wiggling a finger is ignored.
        self.points.append((now, xs[5], ys[5], size))
        while now - self.points[0][0] > self.LOOP_SECONDS:
            self.points.popleft()
        if self._drew_circle():
            self.points.clear()
            self.spin_until = now + 1.0

    def spinning(self, now):
        return now < self.spin_until

    def is_still(self, now):
        recent = [p for p in self.points if now - p[0] <= self.STILL_SECONDS]
        if len(recent) < 2:
            return False
        moved = math.hypot(
            max(p[1] for p in recent) - min(p[1] for p in recent),
            max(p[2] for p in recent) - min(p[2] for p in recent),
        )
        return moved < 0.45 * recent[-1][3]

    def _drew_circle(self):
        points = list(self.points)
        # Try the last second or so first, then longer stretches for slow circles.
        for seconds in (1.0, 1.5, 2.0, 2.5, 3.0):
            recent = [p for p in points if points[-1][0] - p[0] <= seconds]
            if len(recent) >= 8 and self._is_loop(recent):
                return True
        return False

    def _is_loop(self, points):
        xs, ys = [p[1] for p in points], [p[2] for p in points]
        centre = ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2)
        distances = [math.dist(centre, point) for point in zip(xs, ys)]
        average = sum(distances) / len(distances)
        hand_size = sorted(p[3] for p in points)[len(points) // 2]
        # The circle has to be big compared with the hand. Passing near the middle is a wave, not a loop.
        if average < 0.35 * hand_size or min(distances) < 0.3 * average:
            return False
        width, height = max(xs) - min(xs), max(ys) - min(ys)
        if min(width, height) < 0.3 * max(width, height):
            return False
        angles = [math.atan2(y - centre[1], x - centre[0]) for x, y in zip(xs, ys)]
        steps = [
            (after - before + math.pi) % (2 * math.pi) - math.pi
            for before, after in zip(angles, angles[1:])
        ]
        # A circle keeps going one way and doesn't jump across the middle.
        one_way = abs(sum(steps)) > 0.85 * sum(abs(step) for step in steps)
        smooth = max(abs(step) for step in steps) < math.radians(110)
        full_turn = abs(math.degrees(sum(steps))) >= self.LOOP_DEGREES
        return full_turn and one_way and smooth


_motion = MotionTracker()


def read_gesture(frame):
    """Return a gesture once it is certain, or None.

    Held signs need 10 matching frames in a row. "spin" needs a big circle.
    """
    global _candidate, _candidate_count, _last_landmarks
    _last_landmarks = None

    if frame is None or getattr(frame, "size", 0) == 0:
        _candidate = None
        _candidate_count = 0
        return None

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = _get_task_landmarker().detect(image)

    now = time.monotonic()
    detected = None
    if result.hand_landmarks:
        landmarks = _last_landmarks = result.hand_landmarks[0]
        aspect = frame.shape[1] / frame.shape[0]
        detected = _classify_hand(landmarks, result.hand_world_landmarks[0], aspect)
        _motion.add(now, landmarks, aspect)
        # A moving hand passes through other signs. Only stop counts while moving.
        if detected != "stop" and not _motion.is_still(now):
            detected = None

    if detected == _candidate:
        _candidate_count += 1
    else:
        _candidate = detected
        _candidate_count = 1 if detected is not None else 0

    if detected is not None and _candidate_count >= 10:
        return detected
    if detected != "stop" and _motion.spinning(now):
        return "spin"
    return None


def draw_hand(frame):
    """Draw the 21 points found in the last frame, joined into a skeleton."""
    if _last_landmarks is None:
        return
    height, width = frame.shape[:2]
    points = [(int(p.x * width), int(p.y * height)) for p in _last_landmarks]
    scale = max(1, height // 360)
    for start, end in BONES:
        cv2.line(frame, points[start], points[end], (255, 255, 255), scale, cv2.LINE_AA)
    for number, point in enumerate(points):
        is_fingertip = number in (4, 8, 12, 16, 20)
        color = (0, 140, 255) if is_fingertip else (0, 220, 0)
        cv2.circle(frame, point, 3 * scale, color, -1, cv2.LINE_AA)


def save_samples(capture, seconds=4, count=20):
    """Save photos of a sign, so the rules above can be checked against real hands."""
    folder = Path(__file__).parent / "gesture_samples" / time.strftime("%H%M%S")
    folder.mkdir(parents=True, exist_ok=True)
    start = last = time.monotonic()
    saved = 0
    while saved < count and time.monotonic() - start < seconds * 2:
        ok, frame = capture.read()
        if not ok:
            break
        if time.monotonic() - last >= seconds / count:
            last = time.monotonic()
            cv2.imwrite(str(folder / f"{saved:02}.jpg"), frame)
            saved += 1
        shown = frame.copy()
        text = f"Hold the sign: {saved}/{count}"
        cv2.putText(shown, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.imshow("MediaPipe Gestures", shown)
        cv2.waitKey(1)
    print(f"Saved {saved} photos in {folder}")


def main():
    capture = cv2.VideoCapture(0)
    if not capture.isOpened():
        print("Could not open webcam.", file=sys.stderr)
        return 1

    print("Show stop (palm to camera), photo (thumbs up), land (fist), land on hand (flat hand), or spin (big circle). Press c to save photos of a sign, q to quit.")
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                print("Could not read from webcam.", file=sys.stderr)
                return 1

            gesture = read_gesture(frame)
            draw_hand(frame)
            display = "Gesture: " + gesture if gesture is not None else "Gesture: --"
            cv2.putText(
                frame,
                display,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("MediaPipe Gestures", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                save_samples(capture)
    finally:
        capture.release()
        cv2.destroyAllWindows()
        if _task_landmarker is not None:
            _task_landmarker.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

import math
import os
import sys
import urllib.request

import cv2
import mediapipe as mp


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = os.path.expanduser("~/.cache/gestures/hand_landmarker.task")

_task_landmarker = None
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
            return "land on hand" if up_or_down > 0.6 else None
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


def read_gesture(frame):
    """Return a stable gesture after 10 consecutive matching frames."""
    global _candidate, _candidate_count

    if frame is None or getattr(frame, "size", 0) == 0:
        _candidate = None
        _candidate_count = 0
        return None

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = _get_task_landmarker().detect(image)

    detected = None
    if result.hand_landmarks:
        aspect = frame.shape[1] / frame.shape[0]
        detected = _classify_hand(
            result.hand_landmarks[0], result.hand_world_landmarks[0], aspect
        )

    if detected == _candidate:
        _candidate_count += 1
    else:
        _candidate = detected
        _candidate_count = 1 if detected is not None else 0

    if detected is not None and _candidate_count >= 10:
        return detected
    return None


def main():
    capture = cv2.VideoCapture(0)
    if not capture.isOpened():
        print("Could not open webcam.", file=sys.stderr)
        return 1

    print("Show stop (palm to camera), photo (thumbs up), land (fist), or land on hand (flat hand). Press q to quit.")
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                print("Could not read from webcam.", file=sys.stderr)
                return 1

            gesture = read_gesture(frame)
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

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()
        if _task_landmarker is not None:
            _task_landmarker.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

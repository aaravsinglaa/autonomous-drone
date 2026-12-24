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

_hands = None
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


def _classify_hand(landmarks):
    fingers = (
        (8, 6, 5),   # index
        (12, 10, 9), # middle
        (16, 14, 13),# ring
        (20, 18, 17),# pinky
    )
    extended = [_finger_is_extended(landmarks, *finger) for finger in fingers]
    fold_count = sum(not value for value in extended)

    if fold_count == 0:
        return "stop"

    thumb_tip = landmarks[4]
    thumb_ip = landmarks[3]
    thumb_mcp = landmarks[2]
    thumb_cmc = landmarks[1]

    thumb_reach = _distance(thumb_tip, thumb_cmc)
    thumb_joint_reach = _distance(thumb_ip, thumb_cmc)
    thumb_is_extended = thumb_reach > thumb_joint_reach * 1.05
    thumb_is_up = (
        thumb_tip.y < thumb_ip.y - 0.025
        and thumb_tip.y < thumb_mcp.y - 0.05
    )

    if fold_count == 4 and thumb_is_extended and thumb_is_up:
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


def _get_legacy_hands():
    global _hands
    if _hands is None:
        if not hasattr(mp, "solutions"):
            raise RuntimeError(
                "MediaPipe Hands is not available. "
                "Install mediapipe==0.10.30 or later."
            )
        _hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
    return _hands


def read_gesture(frame):
    """Return a stable gesture after 10 consecutive matching frames."""
    global _candidate, _candidate_count

    if frame is None or getattr(frame, "size", 0) == 0:
        _candidate = None
        _candidate_count = 0
        return None

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    landmarks = None

    if hasattr(mp, "tasks"):
        try:
            detector = _get_task_landmarker()
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = detector.detect(image)
            if result.hand_landmarks:
                landmarks = result.hand_landmarks[0]
        except (ImportError, AttributeError):
            landmarks = None
    elif hasattr(mp, "solutions"):
        hands = _get_legacy_hands()
        result = hands.process(rgb)
        if result.multi_hand_landmarks:
            landmarks = result.multi_hand_landmarks[0].landmark
    else:
        raise RuntimeError("This MediaPipe installation has no supported hand API.")

    detected = _classify_hand(landmarks) if landmarks is not None else None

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

    print("Show stop (open palm), photo (thumbs up), or land (fist). Press q to quit.")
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
        if _hands is not None:
            _hands.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

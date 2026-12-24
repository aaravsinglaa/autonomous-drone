"""Finds your face with the webcam and shows how the drone would move to follow it.

Nothing flies yet. The same code will later read the drone's camera.

Run:  python face_tracker.py     (press Q in the video window to quit)
"""
import sys
from pathlib import Path

import cv2

from follow import describe, steer

CAMERA = 0  # try 1 if the wrong camera opens, for example an iPhone
MODEL = Path(__file__).parent / "models" / "face_detection_yunet_2023mar.onnx"
GRAY, GREEN = (160, 160, 160), (0, 220, 0)


def pick_face(faces):
    """Choose the one face to follow.

    faces is a list of (x, y, width, height). Return one of them, or None.
    """
    if faces:
        return max(faces, key=lambda face: face[2] * face[3])

    return None


def find_faces(detector, frame):
    height, width = frame.shape[:2]
    detector.setInputSize((width, height))
    _, found = detector.detect(frame)
    if found is None:
        return []
    return [tuple(int(value) for value in face[:4]) for face in found]


def draw(frame, faces, target):
    for face in faces:
        x, y, width, height = face
        color = GREEN if face == target else GRAY
        cv2.rectangle(frame, (x, y), (x + width, y + height), color, 3)


def main():
    detector = cv2.FaceDetectorYN.create(str(MODEL), "", (640, 480), score_threshold=0.8)
    camera = cv2.VideoCapture(CAMERA)
    if not camera.isOpened():
        print("Could not open the camera. Allow Terminal in System Settings >")
        print("Privacy & Security > Camera, then restart Terminal.")
        return 1
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("The camera stopped sending pictures.")
                break
            faces = find_faces(detector, frame)
            target = pick_face(faces)
            draw(frame, faces, target)
            height, width = frame.shape[:2]
            moves = "Drone: " + describe(steer(target, width, height))
            frame = cv2.resize(frame, (640, 360))
            cv2.putText(frame, moves, (12, 345), cv2.FONT_HERSHEY_SIMPLEX, 0.7, GREEN, 2)
            cv2.imshow("Face tracker", frame)
            cv2.setWindowProperty("Face tracker", cv2.WND_PROP_TOPMOST, 1)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())

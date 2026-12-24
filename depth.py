"""Depth-based clearance for a drone camera.

This module has no drone connection. One depth camera estimates distance; it can
be badly wrong through glass, in mirrors, and on blank walls.

Download the model once, while you have internet: python depth.py --download
Then run the webcam demo with: python depth.py
"""

import sys
import threading
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as torch_resize
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from follow import Sticks


MODEL_NAME = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
STALE_SECONDS = 0.5
NEAR_PERCENT = 2  # low, so thin things like a chair leg still count
MIN_KNOWN = 0.5  # a zone with less than half its pixels known is unknown


class DepthCamera:
    """Estimates a metric depth map, optionally in a background worker."""

    def __init__(
        self,
        model_name=MODEL_NAME,
        device=None,
        processor=None,
        model=None,
    ):
        self.model_name = model_name
        if device is None:
            device = "mps" if torch.backends.mps.is_available() else (
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        self.device = torch.device(device)
        self.processor = processor
        self.model = model

        self._pending = None
        self._latest_map = None
        self._latest_time = None
        self.error = None  # why the last picture failed, if it did
        self.seconds = None  # how long the last picture took
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run_worker,
            name="depth-camera",
            daemon=True,
        )
        self._thread.start()

    def _load(self):
        # From this Mac only: the drone's Wi-Fi has no internet.
        try:
            if self.processor is None:
                self.processor = AutoImageProcessor.from_pretrained(
                    self.model_name, local_files_only=True)
            if self.model is None:
                model = AutoModelForDepthEstimation.from_pretrained(
                    self.model_name, local_files_only=True)
                self.model = model.to(self.device).eval()
        except Exception as error:
            raise RuntimeError(
                "The depth model isn't downloaded or can't be loaded. Run "
                "python depth.py --download with internet, then try again."
            ) from error
        return self.processor, self.model

    def measure(self, frame):
        """Return a metric depth map in metres, resized to the frame."""
        if frame is None or getattr(frame, "ndim", 0) != 3:
            raise ValueError("frame must be a non-empty OpenCV BGR image")
        height, width = frame.shape[:2]
        if height == 0 or width == 0:
            raise ValueError("frame must be a non-empty OpenCV BGR image")

        processor, model = self._load()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        inputs = processor(images=Image.fromarray(rgb), return_tensors="pt")
        inputs = {
            name: value.to(self.device) if hasattr(value, "to") else value
            for name, value in inputs.items()
        }

        with torch.no_grad():
            output = model(**inputs)
            predicted = output.predicted_depth
            if predicted.ndim == 2:
                predicted = predicted.unsqueeze(0).unsqueeze(0)
            elif predicted.ndim == 3:
                predicted = predicted.unsqueeze(1)
            predicted = torch_resize.interpolate(
                predicted,
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )

        depth_map = predicted.squeeze().detach().float().cpu().numpy()
        return np.asarray(depth_map, dtype=np.float32)

    def submit(self, frame, now):
        """Submit the newest frame to the background estimator."""
        if frame is None:
            return
        with self._lock:
            self._pending = (np.array(frame, copy=True), float(now))
        self._wake.set()

    def _run_worker(self):
        while not self._stop.is_set():
            self._wake.wait()
            self._wake.clear()
            if self._stop.is_set():
                break
            with self._lock:
                item = self._pending
                self._pending = None
            if item is None:
                continue
            frame, frame_time = item
            started, problem = time.monotonic(), None
            try:
                depth_map = self.measure(frame)
            except Exception as error:
                depth_map, problem = None, str(error)
                if problem != self.error:
                    print("Depth error:", problem, file=sys.stderr)
            with self._lock:
                self.error = problem
                self.seconds = time.monotonic() - started
                self._latest_map = depth_map
                self._latest_time = frame_time

    def latest(self, now=None):
        """Return (latest map, submitted frame time), or (None, None) if stale."""
        with self._lock:
            depth_map = self._latest_map
            frame_time = self._latest_time
        if depth_map is None or frame_time is None:
            return None, None
        if now is None:
            now = time.monotonic()
        if now - frame_time > STALE_SECONDS:
            return None, None
        return depth_map, frame_time

    def close(self):
        self._stop.set()
        self._wake.set()
        self._thread.join(timeout=1)


def clearance(depth_map):
    """Return (left, ahead, right) distances in metres, with None for unjudgeable zones."""
    if depth_map is None:
        return None, None, None
    depth = np.asarray(depth_map, dtype=np.float32)
    if depth.ndim != 2 or depth.size == 0:
        return None, None, None

    height, width = depth.shape
    top = int(height * 0.80)
    if top <= 0:
        return None, None, None

    cuts = (width // 3, (2 * width) // 3)

    def zone(left, right):
        region = depth[:top, left:right]
        known = region[np.isfinite(region) & (region > 0)]
        if region.size == 0 or known.size < MIN_KNOWN * region.size:
            return None
        return float(np.percentile(known, NEAR_PERCENT))

    return (
        zone(0, cuts[0]),
        zone(cuts[0], cuts[1]),
        zone(cuts[1], width),
    )


def avoid(sticks, clearance_values):
    """Return (Sticks, reason), blocking forward motion when unsafe or unknown."""
    if isinstance(clearance_values, dict):
        ahead = clearance_values.get("ahead")
    else:
        try:
            ahead = clearance_values[1]
        except (TypeError, IndexError, KeyError):
            ahead = None

    forward = sticks.forward
    if ahead is None:
        reason = "Forward blocked: distance unknown"
        if forward > 0:
            forward = 0
    elif not np.isfinite(ahead) or ahead < 1.0:
        reason = "Forward blocked"
        if forward > 0:
            forward = 0
    else:
        reason = "Ahead clear"

    safe = Sticks(
        sideways=sticks.sideways,
        forward=forward,
        climb=sticks.climb,
        turn=sticks.turn,
    )
    return safe, reason


def _colour_depth(depth_map):
    valid = np.isfinite(depth_map) & (depth_map > 0)
    if not valid.any():
        return np.zeros((*depth_map.shape, 3), dtype=np.uint8)
    values = depth_map[valid]
    low, high = float(np.percentile(values, 2)), float(np.percentile(values, 98))
    if high <= low:
        normal = np.zeros_like(depth_map, dtype=np.float32)
    else:
        normal = ((depth_map - low) / (high - low)).clip(0, 1)
    normal[~valid] = 0
    normal = (normal * 255).astype(np.uint8)
    return cv2.applyColorMap(normal, cv2.COLORMAP_TURBO)


def download():
    AutoImageProcessor.from_pretrained(MODEL_NAME)
    AutoModelForDepthEstimation.from_pretrained(MODEL_NAME)
    print("Model ready. It now works without internet.")


def main():
    if sys.argv[1:] == ["--download"]:
        download()
        return 0
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        print("Could not open webcam.", file=sys.stderr)
        return 1

    estimator = DepthCamera()
    try:
        print("Press q to quit.")
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Could not read from webcam.", file=sys.stderr)
                return 1

            now = time.monotonic()
            estimator.submit(frame, now)
            depth_map, _ = estimator.latest(now)
            if estimator.error:
                return 1
            speed = "Loading the model..."
            if estimator.seconds is not None:
                speed = f"{estimator.seconds * 1000:.0f} ms a picture"
                if estimator.seconds > STALE_SECONDS:
                    speed += " - too slow to use"
            if depth_map is not None:
                distances = clearance(depth_map)
                shown_depth = _colour_depth(depth_map)
                labels = ("left", "ahead", "right")
                for index, (label, distance) in enumerate(zip(labels, distances)):
                    text = f"{label}: {'?' if distance is None else f'{distance:.2f} m'}"
                    cv2.putText(
                        shown_depth,
                        text,
                        (20 + index * 180, 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
            else:
                shown_depth = frame
            cv2.putText(shown_depth, speed, (20, shown_depth.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow("Depth camera", shown_depth)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        estimator.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())

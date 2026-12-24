"""YOLOX object tracking without a drone dependency."""

import sys
import time
from pathlib import Path

import cv2
import numpy as np


COCO_NAMES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
)

DEFAULT_MODEL_PATH = Path("~/models/yolox.onnx").expanduser()
STRIDES = (8, 16, 32)
INPUT_SIZE = 640


def decode_predictions(raw, score_threshold=0.4, target_class=None, strides=STRIDES):
    """Decode a (1, 8400, 85) YOLOX output into xywh detections.

    Returns (x, y, width, height, score, class_id) tuples in 640-pixel
    letterboxed coordinates. This model's scores already run from 0 to 1.
    """
    raw = np.asarray(raw)
    if raw.ndim == 3 and raw.shape[0] == 1:
        raw = raw[0]
    if raw.ndim != 2 or raw.shape[1] < 5:
        raise ValueError("Expected YOLOX output shaped (1, 8400, 85)")

    detections = []
    offset = 0
    for stride in strides:
        side = INPUT_SIZE // stride
        grid_size = side * side
        if offset + grid_size > len(raw):
            break

        grid_y, grid_x = np.mgrid[0:side, 0:side]
        grid_x = grid_x.reshape(-1)
        grid_y = grid_y.reshape(-1)
        part = raw[offset:offset + grid_size]

        cx = (part[:, 0] + grid_x) * stride
        cy = (part[:, 1] + grid_y) * stride
        w = np.exp(part[:, 2]) * stride
        h = np.exp(part[:, 3]) * stride

        if part.shape[1] == 5:
            class_scores = np.ones(len(part))
        else:
            class_scores = part[:, 5:]

        object_scores = part[:, 4]
        if target_class is not None:
            scores = object_scores * class_scores[:, target_class]
            selected = np.flatnonzero(scores > score_threshold)
            class_ids = np.full(len(raw), target_class)
        else:
            class_ids = np.argmax(class_scores, axis=1)
            scores = object_scores * np.max(class_scores, axis=1)
            selected = np.flatnonzero(scores > score_threshold)

        for index in selected:
            x = cx[index] - w[index] / 2
            y = cy[index] - h[index] / 2
            detections.append(
                (float(x), float(y), float(w[index]), float(h[index]),
                 float(scores[index]), int(class_ids[index]))
            )
        offset += grid_size

    return detections


def nms(detections, iou_threshold=0.45):
    """Greedy class-independent NMS for decoded detections."""
    if not detections:
        return []

    remaining = sorted(detections, key=lambda item: item[4], reverse=True)
    kept = []
    while remaining:
        current = remaining.pop(0)
        kept.append(current)
        cx, cy, cw, ch = current[:4]
        left, top = cx, cy
        right, bottom = left + cw, top + ch

        filtered = []
        for candidate in remaining:
            bx, by, bw, bh = candidate[:4]
            c_left, c_top = bx, by
            c_right, c_bottom = c_left + bw, c_top + bh
            intersection = max(0.0, min(right, c_right) - max(left, c_left)) * \
                           max(0.0, min(bottom, c_bottom) - max(top, c_top))
            union = cw * ch + bw * bh - intersection
            iou = intersection / union if union > 0 else 0.0
            if iou <= iou_threshold:
                filtered.append(candidate)
        remaining = filtered
    return kept


class ObjectTracker:
    def __init__(self, target="sports ball", model_path=None, net=None,
                 score_threshold=0.4, iou_threshold=0.45):
        normalized = str(target).strip().lower().replace("_", " ").replace("-", " ")
        try:
            self.class_id = COCO_NAMES.index(normalized)
        except ValueError:
            raise ValueError(
                "Unknown COCO name {!r}. Choose one of: {}".format(
                    target, ", ".join(COCO_NAMES)
                )
            )
        self.target = normalized
        self.score_threshold = score_threshold
        self.iou_threshold = iou_threshold
        self._last_center = None
        self._last_seen = None

        self.model_path = Path(model_path).expanduser() if model_path else DEFAULT_MODEL_PATH
        if net is None:
            if not self.model_path.is_file():
                raise FileNotFoundError(
                    "YOLOX model is missing: {}. Place it at ~/models/yolox.onnx.".format(
                        self.model_path
                    )
                )
            net = cv2.dnn.readNetFromONNX(str(self.model_path))
        self.net = net

    def _letterbox(self, frame):
        height, width = frame.shape[:2]
        scale = min(INPUT_SIZE / width, INPUT_SIZE / height)
        resized_width = int(round(width * scale))
        resized_height = int(round(height * scale))
        resized = cv2.resize(frame, (resized_width, resized_height),
                             interpolation=cv2.INTER_LINEAR)
        pad_x = (INPUT_SIZE - resized_width) // 2
        pad_y = (INPUT_SIZE - resized_height) // 2
        padded = np.full((INPUT_SIZE, INPUT_SIZE, 3), 114, dtype=np.uint8)
        padded[pad_y:pad_y + resized_height, pad_x:pad_x + resized_width] = resized
        return padded, scale, pad_x, pad_y

    def find(self, frame, now=None):
        if frame is None or len(frame.shape) != 3 or frame.shape[2] != 3:
            raise ValueError("frame must be an OpenCV BGR image with three channels")

        current_time = time.monotonic() if now is None else float(now)
        if (self._last_seen is not None and
                current_time - self._last_seen >= 1.0):
            self._last_center = None
            self._last_seen = None

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        padded, scale, pad_x, pad_y = self._letterbox(rgb)
        blob = cv2.dnn.blobFromImage(
            padded, scalefactor=1.0, size=(INPUT_SIZE, INPUT_SIZE),
            swapRB=False, crop=False
        )
        self.net.setInput(blob)
        output = self.net.forward()
        if isinstance(output, (tuple, list)):
            output = output[0]

        detections = decode_predictions(
            output, score_threshold=self.score_threshold,
            target_class=self.class_id
        )
        detections = nms(detections, iou_threshold=self.iou_threshold)

        frame_height, frame_width = frame.shape[:2]
        matches = []
        for x, y, w, h, score, class_id in detections:
            original_x = (x - pad_x) / scale
            original_y = (y - pad_y) / scale
            original_w = w / scale
            original_h = h / scale
            left = max(0.0, min(float(frame_width), original_x))
            top = max(0.0, min(float(frame_height), original_y))
            right = max(0.0, min(float(frame_width), original_x + original_w))
            bottom = max(0.0, min(float(frame_height), original_y + original_h))
            box = (int(round(left)), int(round(top)),
                   int(round(right - left)), int(round(bottom - top)))
            center = (box[0] + box[2] / 2.0, box[1] + box[3] / 2.0)
            matches.append((box, center))

        if not matches:
            return None

        if self._last_center is None:
            best = matches[0]
        else:
            best = min(
                matches,
                key=lambda item: (
                    (item[1][0] - self._last_center[0]) ** 2 +
                    (item[1][1] - self._last_center[1]) ** 2
                )
            )

        self._last_center = best[1]
        self._last_seen = current_time
        return best[0]


def _camera_demo(target):
    tracker = ObjectTracker(target)
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("Could not open webcam 0")
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            box = tracker.find(frame)
            if box is not None:
                x, y, width, height = box
                cv2.rectangle(frame, (x, y), (x + width, y + height),
                              (0, 255, 0), 2)
                cv2.putText(frame, target, (x, max(20, y - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("YOLOX " + target, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print("Usage: python objects.py <COCO object name>")
        return 2
    target = " ".join(argv)
    try:
        _camera_demo(target)
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        print("Error:", error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

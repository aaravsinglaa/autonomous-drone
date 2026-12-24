"""Tests for YOLOX decoding and tracking; no webcam or model is used."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
import objects


class FakeNet:
    def __init__(self, output):
        self.output = output
        self.input = None

    def setInput(self, blob):
        self.input = blob

    def forward(self):
        return self.output


def raw_output_for_box(class_id, cx=320, cy=320, width=100, height=80,
                       score=0.9, stride_index=0):
    """Build a 8400 output with one strong target prediction."""
    raw = np.zeros((1, 8400, 85), dtype=np.float32)
    stride = objects.STRIDES[stride_index]
    side = 640 // stride
    gx = cx / stride
    gy = cy / stride
    gx0 = min(side - 1, int(gx))
    gy0 = min(side - 1, int(gy))
    offset = sum((640 // value) ** 2 for value in objects.STRIDES[:stride_index])
    row = offset + gy0 * side + gx0
    raw[0, row, :4] = (gx - gx0, gy - gy0,
                       np.log(width / stride), np.log(height / stride))
    raw[0, row, 4] = score
    raw[0, row, 5 + class_id] = score
    return raw


class DecodingTest(unittest.TestCase):
    def test_decodes_grid_stride_and_target_class(self):
        raw = raw_output_for_box(objects.COCO_NAMES.index("dog"),
                                 cx=320, cy=320, width=80, height=60)
        decoded = objects.decode_predictions(
            raw, score_threshold=0.5,
            target_class=objects.COCO_NAMES.index("dog")
        )
        self.assertEqual(len(decoded), 1)
        x, y, w, h, score, class_id = decoded[0]
        self.assertAlmostEqual(x, 280, delta=0.001)
        self.assertAlmostEqual(y, 290, delta=0.001)
        self.assertAlmostEqual(w, 80, delta=0.001)
        self.assertAlmostEqual(h, 60, delta=0.001)
        self.assertEqual(class_id, objects.COCO_NAMES.index("dog"))
        self.assertAlmostEqual(score, 0.81, delta=0.001)

    def test_nms_removes_overlap(self):
        detections = [
            (100, 100, 100, 100, 0.9, 0),
            (110, 110, 100, 100, 0.8, 0),
            (300, 300, 20, 20, 0.7, 0),
        ]
        kept = objects.nms(detections, iou_threshold=0.5)
        self.assertEqual(len(kept), 2)


class TrackingTest(unittest.TestCase):
    def make_tracker(self, raw_output):
        return objects.ObjectTracker(
            "dog", model_path=Path("/not/needed"), net=FakeNet(raw_output)
        )

    def test_unknown_name_error_names_coco_choices(self):
        with self.assertRaises(ValueError) as error:
            objects.ObjectTracker("not-a-coco-name")
        self.assertIn("Unknown COCO name", str(error.exception))

    def test_missing_model_has_clear_error(self):
        with self.assertRaises(FileNotFoundError) as error:
            objects.ObjectTracker(
                "dog", model_path=Path("/definitely/missing/yolox.onnx")
            )
        self.assertIn("YOLOX model is missing", str(error.exception))

    def test_stays_with_match_closest_to_last_one(self):
        raw = np.zeros((1, 8400, 85), dtype=np.float32)
        stride = 8
        offset = 0
        for cx, cy in ((200, 200), (400, 400)):
            gx, gy = cx // stride, cy // stride
            row = offset + gy * (640 // stride) + gx
            raw[0, row, :4] = (0, 0, np.log(40 / stride), np.log(40 / stride))
            raw[0, row, 4] = 0.9
            raw[0, row, 5 + objects.COCO_NAMES.index("dog")] = 0.9

        tracker = self.make_tracker(raw)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        first = tracker.find(frame, now=10)
        self.assertIsNotNone(first)

        raw2 = np.zeros((1, 8400, 85), dtype=np.float32)
        cx, cy = 400, 400
        gx, gy = cx // stride, cy // stride
        row = gy * (640 // stride) + gx
        raw2[0, row, :4] = (0, 0, np.log(40 / stride), np.log(40 / stride))
        raw2[0, row, 4] = 0.9
        raw2[0, row, 5 + objects.COCO_NAMES.index("dog")] = 0.9
        tracker.net.output = raw2
        second = tracker.find(frame, now=10.5)
        self.assertGreater(second[0], first[0])

    def test_weak_scores_find_nothing(self):
        # An empty scene gives small scores everywhere, not zeros.
        raw = np.full((1, 8400, 85), 0.1, dtype=np.float32)
        self.assertIsNone(self.make_tracker(raw).find(np.zeros((480, 640, 3), np.uint8)))

    def test_forgets_last_match_after_one_second(self):
        tracker = self.make_tracker(
            raw_output_for_box(objects.COCO_NAMES.index("dog"))
        )
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.assertIsNotNone(tracker.find(frame, now=1))
        tracker.net.output = np.zeros((1, 8400, 85), dtype=np.float32)
        self.assertIsNone(tracker.find(frame, now=2.0))
        self.assertIsNone(tracker._last_center)


if __name__ == "__main__":
    unittest.main()

"""Tests for OWLv2 finder coordinate conversion and background scheduling."""
import sys
import threading
import time
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
import finder


class FakeOutputs:
    def __init__(self, logits, pred_boxes):
        self.logits = logits
        self.pred_boxes = pred_boxes


class FakeProcessor:
    def __call__(self, text, images, return_tensors):
        return {"pixel_values": torch.zeros((1, 3, 960, 960))}

    def post_process_object_detection(
        self, outputs, threshold, target_sizes
    ):
        return [{
            "scores": torch.tensor([0.91]),
            "boxes": torch.tensor([[240.0, 120.0, 480.0, 360.0]]),
        }]


class FakeModel:
    def to(self, device):
        return self

    def eval(self):
        return self

    def __call__(self, **kwargs):
        return FakeOutputs(
            logits=torch.zeros((1, 1, 1)),
            pred_boxes=torch.zeros((1, 1, 4)),
        )


class FinderTest(unittest.TestCase):
    def test_finder_maps_wide_square_padded_boxes_to_original_pixels(self):
        model_finder = finder.Finder(
            processor=FakeProcessor(),
            model=FakeModel(),
            device="cpu",
        )
        frame = np.zeros((540, 960, 3), dtype=np.uint8)
        result = model_finder.look_for(frame, "red backpack")
        self.assertEqual(result[:4], (240, 120, 240, 240))
        self.assertAlmostEqual(result[4], 0.91)

    def test_blank_frame_gives_no_detection(self):
        class EmptyProcessor(FakeProcessor):
            def post_process_object_detection(
                self, outputs, threshold, target_sizes
            ):
                return [{
                    "scores": torch.empty((0,), dtype=torch.float32),
                    "boxes": torch.empty((0, 4), dtype=torch.float32),
                }]

        model_finder = finder.Finder(
            processor=EmptyProcessor(),
            model=FakeModel(),
            device="cpu",
        )
        frame = np.full((540, 960, 3), 128, dtype=np.uint8)
        self.assertIsNone(model_finder.look_for(frame, "red backpack"))

    def test_async_finder_drops_pending_frames(self):
        class SlowFinder:
            def __init__(self):
                self.started = threading.Event()
                self.release = threading.Event()

            def look_for(self, frame, description):
                self.started.set()
                self.release.wait(1.0)
                return (int(frame[0, 0, 0]), 0, 1, 1, 0.5)

        slow = SlowFinder()
        async_finder = finder.AsyncFinder(slow)
        try:
            async_finder.submit(
                np.full((2, 2, 3), 10, dtype=np.uint8),
                "first",
                1.0,
            )
            self.assertTrue(slow.started.wait(1.0))
            async_finder.submit(
                np.full((2, 2, 3), 20, dtype=np.uint8),
                "second",
                2.0,
            )
            async_finder.submit(
                np.full((2, 2, 3), 30, dtype=np.uint8),
                "latest",
                3.0,
            )
            slow.release.set()
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                result, frame_time = async_finder.latest()
                if result is not None:
                    break
                time.sleep(0.01)
            self.assertIsNotNone(result)
            self.assertEqual(frame_time, 3.0)
            self.assertEqual(result[0], 30)
        finally:
            async_finder.close()

    def test_drawing_on_the_picture_later_does_not_reach_the_model(self):
        release, seen = threading.Event(), []

        class SlowFinder:
            def look_for(self, frame, description):
                release.wait(1.0)
                seen.append(int(frame.max()))

        worker = finder.AsyncFinder(SlowFinder())
        try:
            frame = np.zeros((4, 4, 3), dtype=np.uint8)
            worker.submit(frame, "cup", 1.0)
            frame[:] = 255
            release.set()
            deadline = time.monotonic() + 2.0
            while not seen and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(seen, [0])
        finally:
            worker.close()

    def test_old_answer_is_dropped_when_the_search_changes(self):
        release = threading.Event()

        class CupFinder:
            def look_for(self, frame, description):
                if description == "dog":
                    release.wait(1.0)
                return (0, 0, 1, 1, 0.9)

        worker = finder.AsyncFinder(CupFinder())
        try:
            frame = np.zeros((4, 4, 3), dtype=np.uint8)
            worker.submit(frame, "cup", 1.0)
            deadline = time.monotonic() + 2.0
            while worker.latest()[0] is None and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertIsNotNone(worker.latest()[0])
            worker.submit(frame, "dog", 2.0)
            self.assertEqual(worker.latest(), (None, None))
        finally:
            release.set()
            worker.close()


if __name__ == "__main__":
    unittest.main()

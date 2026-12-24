"""Run with: python -m unittest discover tests"""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
import background as b


class FakeSegmenter:
    def __init__(self, mask):
        self.mask = mask

    def segment(self, image):
        class ConfidenceMask:
            def numpy_view(self):
                return self.mask

        class Result:
            pass

        confidence = ConfidenceMask()
        confidence.mask = self.mask
        result = Result()
        result.confidence_masks = [confidence]
        return result


class BackgroundTest(unittest.TestCase):
    def setUp(self):
        b.reset_background_mask()

    def tearDown(self):
        b.reset_background_mask()

    def test_fake_mask_keeps_person_and_blurs_background(self):
        frame = np.zeros((90, 120, 3), dtype=np.uint8)
        yy, xx = np.mgrid[0:90, 0:120]
        frame[:, :, 0] = (xx * 3) % 256
        frame[:, :, 1] = (yy * 2) % 256
        frame[:, :, 2] = ((xx + yy) * 2) % 256
        mask = np.zeros((45, 60), dtype=np.float32)
        mask[10:35, 20:45] = 1.0

        original = frame.copy()
        result = b.apply_fake_mask(frame, mask)

        self.assertEqual(result.shape, frame.shape)
        self.assertEqual(result.dtype, frame.dtype)
        self.assertFalse(np.array_equal(result, original))
        np.testing.assert_array_equal(frame, original)

    def test_no_person_blurs_every_pixel(self):
        frame = np.random.default_rng(7).integers(
            0, 256, (64, 64, 3), dtype=np.uint8
        )
        result = b.apply_fake_mask(frame, np.zeros((64, 64), dtype=np.float32))
        self.assertFalse(np.array_equal(result, frame))

    def test_faint_noise_is_not_a_person(self):
        rng = np.random.default_rng(3)
        frame = rng.integers(0, 256, (90, 160, 3), dtype=np.uint8)
        noise = (rng.random((90, 160)) * 0.05).astype(np.float32)
        nobody = b.apply_fake_mask(frame, None)
        np.testing.assert_array_equal(b.apply_fake_mask(frame, noise), nobody)

    def test_person_filling_the_picture_stays_sharp(self):
        frame = np.random.default_rng(4).integers(0, 256, (90, 160, 3), dtype=np.uint8)
        result = b.apply_fake_mask(frame, np.ones((45, 80), dtype=np.float32))
        self.assertLess(np.abs(result.astype(int) - frame).max(), 2)

    def test_blur_background_with_fake_segmenter(self):
        yy, xx = np.mgrid[0:80, 0:100]
        frame = np.stack(
            ((xx * 3) % 256, (yy * 2) % 256, ((xx + yy) * 2) % 256),
            axis=-1,
        ).astype(np.uint8)
        mask = np.zeros((40, 50), dtype=np.float32)
        mask[:, 10:40] = 1.0
        with patch.object(b, "_get_segmenter", return_value=FakeSegmenter(mask)):
            result = b.blur_background(frame)
        self.assertEqual(result.shape, frame.shape)
        self.assertFalse(np.array_equal(result, frame))

    def test_model_load_error_is_clear(self):
        def fail():
            raise RuntimeError("Could not load the MediaPipe Selfie Segmenter model")

        frame = np.zeros((20, 20, 3), dtype=np.uint8)
        with patch.object(b, "_get_segmenter", side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, "Selfie Segmenter"):
                b.blur_background(frame)

    def test_temporal_state_does_not_restore_unblurred_frame(self):
        frame = np.random.default_rng(11).integers(
            0, 256, (70, 90, 3), dtype=np.uint8
        )
        left = np.zeros((35, 45), dtype=np.float32)
        left[:, :15] = 1.0
        right = np.zeros((35, 45), dtype=np.float32)
        right[:, 30:] = 1.0

        first = b.apply_fake_mask(frame, left)
        second = b.apply_fake_mask(frame, right)
        self.assertFalse(np.array_equal(first, frame))
        self.assertFalse(np.array_equal(second, frame))


if __name__ == "__main__":
    unittest.main()

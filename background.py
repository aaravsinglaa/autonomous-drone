import os
import sys
import time
import urllib.request

import cv2
import mediapipe as mp


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite"
)
MODEL_PATH = os.path.expanduser("~/.cache/gestures/selfie_segmenter.tflite")

MIN_PERSON_SHARE = 0.005  # smaller than this is noise, not a person

_segmenter = None
_previous_mask = None


def _download_model():
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    if os.path.isfile(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 0:
        return MODEL_PATH

    temporary_path = MODEL_PATH + ".part"
    try:
        urllib.request.urlretrieve(MODEL_URL, temporary_path)
        if not os.path.isfile(temporary_path) or os.path.getsize(temporary_path) == 0:
            raise OSError("the downloaded file was empty")
        os.replace(temporary_path, MODEL_PATH)
    except Exception as error:
        if os.path.isfile(temporary_path):
            os.remove(temporary_path)
        raise RuntimeError(
            "Could not download the MediaPipe Selfie Segmenter model "
            f"to {MODEL_PATH}: {error}"
        ) from error
    return MODEL_PATH


def _get_segmenter():
    global _segmenter
    if _segmenter is not None:
        return _segmenter

    try:
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import (
            ImageSegmenter,
            ImageSegmenterOptions,
            RunningMode,
        )

        model_path = _download_model()
        options = ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=RunningMode.IMAGE,
            output_confidence_masks=True,
        )
        _segmenter = ImageSegmenter.create_from_options(options)
        return _segmenter
    except Exception as error:
        if isinstance(error, RuntimeError):
            raise
        raise RuntimeError(
            "Could not load the MediaPipe Selfie Segmenter model: "
            f"{error}"
        ) from error


def reset_background_mask():
    """Clear temporal state; useful between video clips and in tests."""
    global _previous_mask
    _previous_mask = None

def close_segmenter():
    """Release the cached MediaPipe segmenter."""
    global _segmenter
    if _segmenter is not None:
        _segmenter.close()
        _segmenter = None
    reset_background_mask()


def _confidence_from_result(result):
    if result is None:
        return None

    confidence_masks = getattr(result, "confidence_masks", None)
    if confidence_masks:
        mask = confidence_masks[0].numpy_view()
        return mask

    return None


def _prepare_mask(mask, width, height):
    """Turn the model's scores (0 to 1) into how sharp each pixel should be.

    The scores are used as they are. Stretching them to fill 0 to 1 would turn faint
    noise into a "person" and show the room when nobody is there.
    """
    mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_LINEAR)
    if (mask > 0.5).mean() < MIN_PERSON_SHARE:
        return None
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = ((mask - 0.3) / 0.4).clip(0.0, 1.0)
    return cv2.GaussianBlur(mask, (7, 7), 0)


def apply_fake_mask(frame, person_mask):
    """Apply one already-computed person mask, for tests and no-model use."""
    global _previous_mask

    if frame is None or getattr(frame, "ndim", 0) != 3:
        raise ValueError("frame must be a non-empty OpenCV BGR image")
    height, width = frame.shape[:2]
    if height == 0 or width == 0:
        raise ValueError("frame must be a non-empty OpenCV BGR image")

    if person_mask is None:
        mask = None
    else:
        array = person_mask
        if hasattr(array, "numpy_view"):
            array = array.numpy_view()
        mask = _prepare_mask(
            array.astype("float32", copy=False),
            width,
            height,
        )

    shape = (height, width)
    if mask is not None:
        if _previous_mask is not None and _previous_mask.shape == shape:
            mask = cv2.addWeighted(mask, 0.70, _previous_mask, 0.30, 0.0)
        _previous_mask = mask
    else:
        _previous_mask = None

    small = cv2.resize(frame, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 9)
    blurred = cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)

    if mask is None:
        return blurred

    return cv2.blendLinear(frame, blurred, mask, 1.0 - mask)


def blur_background(frame):
    """Blur everything except the segmented person.

    Raises a clear error if the MediaPipe model cannot be downloaded or loaded.
    If no person is segmented, the returned frame is fully blurred.
    """
    if frame is None or getattr(frame, "ndim", 0) != 3:
        raise ValueError("frame must be a non-empty OpenCV BGR image")
    height, width = frame.shape[:2]
    if height == 0 or width == 0:
        raise ValueError("frame must be a non-empty OpenCV BGR image")

    segmenter = _get_segmenter()
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    try:
        result = segmenter.segment(image)
    except Exception as error:
        raise RuntimeError(
            f"MediaPipe Selfie Segmenter failed while processing a frame: {error}"
        ) from error

    return apply_fake_mask(frame, _confidence_from_result(result))


def main():
    capture = cv2.VideoCapture(0)
    if not capture.isOpened():
        print("Could not open webcam.", file=sys.stderr)
        return 1

    times = []
    try:
        print("Press q to quit.")
        while True:
            ok, frame = capture.read()
            if not ok:
                print("Could not read from webcam.", file=sys.stderr)
                return 1

            started = time.perf_counter()
            result = blur_background(frame)
            times.append((time.perf_counter() - started) * 1000.0)
            average = sum(times) / len(times)
            cv2.putText(
                result,
                f"avg: {average:.1f} ms",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("MediaPipe Background Blur", result)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()
        close_segmenter()

    if times:
        print(f"Average time: {sum(times) / len(times):.2f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

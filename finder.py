"""Finds anything you describe in words, using the OWLv2 model.

Download the model once, while you have internet:  python finder.py --download
Then try it on the webcam:                         python finder.py "red backpack"
"""

import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch


MODEL_ID = "google/owlv2-base-patch16-ensemble"
MIN_SCORE = 0.2  # OWLv2 scores run low, so tune this on real pictures


class Finder:
    """Find a free-text object description in an OpenCV BGR image."""

    def __init__(
        self,
        model_id=MODEL_ID,
        processor=None,
        model=None,
        device=None,
        score_threshold=MIN_SCORE,
    ):
        self.score_threshold = float(score_threshold)
        if device is None:
            if torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        if processor is None or model is None:
            from huggingface_hub import snapshot_download
            from transformers import Owlv2ForObjectDetection, Owlv2Processor

            try:
                local_path = snapshot_download(
                    repo_id=model_id,
                    local_files_only=True,
                )
            except Exception as error:
                raise RuntimeError(
                    "OWLv2 model {!r} is not downloaded in the local Hugging Face "
                    "cache. Run python finder.py --download with internet, then retry."
                    .format(model_id)
                ) from error

            if not Path(local_path).is_dir():
                raise RuntimeError(
                    "OWLv2 model {!r} is not downloaded in the local Hugging Face "
                    "cache. Run python finder.py --download with internet, then retry."
                    .format(model_id)
                )

            try:
                processor = Owlv2Processor.from_pretrained(
                    local_path, local_files_only=True
                )
                model = Owlv2ForObjectDetection.from_pretrained(
                    local_path, local_files_only=True
                )
            except Exception as error:
                raise RuntimeError(
                    "OWLv2 model {!r} is not usable from the local Hugging Face "
                    "cache. Re-download it, then retry."
                    .format(model_id)
                ) from error

        self.processor = processor
        self.model = model
        self.model.to(self.device)
        self.model.eval()

    def look_for(self, frame, description):
        if frame is None or not isinstance(frame, np.ndarray):
            raise ValueError("frame must be an OpenCV BGR image")
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("frame must be an OpenCV BGR image with three channels")
        if not isinstance(description, str) or not description.strip():
            raise ValueError("description must be non-empty text")

        frame_height, frame_width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        inputs = self.processor(
            text=[description.strip()],
            images=rgb,
            return_tensors="pt",
        )
        model_inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
            if isinstance(value, torch.Tensor)
        }

        with torch.no_grad():
            outputs = self.model(**model_inputs)

        pixel_values = model_inputs.get("pixel_values")
        if pixel_values is None:
            processed_height = processed_width = 960
        else:
            processed_height = int(pixel_values.shape[-2])
            processed_width = int(pixel_values.shape[-1])

        target_sizes = torch.tensor(
            [(processed_height, processed_width)],
            dtype=torch.float32,
            device="cpu",
        )
        if hasattr(self.processor, "post_process_object_detection"):
            post_process = self.processor.post_process_object_detection
        else:
            post_process = self.processor.image_processor.post_process_object_detection
        results = post_process(
            outputs,
            threshold=self.score_threshold,
            target_sizes=target_sizes,
        )
        detections = results[0]
        if len(detections["scores"]) == 0:
            return None

        best_index = int(torch.argmax(detections["scores"]).item())
        box = detections["boxes"][best_index].detach().cpu().tolist()
        score = float(detections["scores"][best_index].detach().cpu().item())
        left, top, right, bottom = box

        square_size = max(frame_width, frame_height)
        scale_x = processed_width / square_size
        scale_y = processed_height / square_size
        left = left / scale_x
        right = right / scale_x
        top = top / scale_y
        bottom = bottom / scale_y

        left = max(0.0, min(float(frame_width), left))
        right = max(0.0, min(float(frame_width), right))
        top = max(0.0, min(float(frame_height), top))
        bottom = max(0.0, min(float(frame_height), bottom))

        x = int(round(left))
        y = int(round(top))
        width = int(round(right - left))
        height = int(round(bottom - top))
        if width <= 0 or height <= 0:
            return None
        return x, y, width, height, score


class AsyncFinder:
    """One-worker background finder that replaces pending frames."""

    def __init__(self, finder):
        self.finder = finder
        self._condition = threading.Condition()
        self._pending = None
        self._description = None
        self.seconds = None  # how long the last look took
        self._latest_result = None
        self._latest_time = None
        self._closed = False
        self._thread = threading.Thread(
            target=self._run,
            name="owlv2-finder",
            daemon=True,
        )
        self._thread.start()

    def submit(self, frame, description, now):
        with self._condition:
            if self._closed:
                return
            description = str(description)
            if description != self._description:
                # An answer about the last thing we looked for would be wrong now.
                self._description = description
                self._latest_result = self._latest_time = None
            # Copied, so drawing on the picture later can't change what the model sees.
            self._pending = (frame.copy(), description, float(now))
            self._condition.notify()

    def latest(self):
        with self._condition:
            return self._latest_result, self._latest_time

    def close(self):
        with self._condition:
            self._closed = True
            self._pending = None
            self._condition.notify()
        self._thread.join(timeout=1.0)

    def _run(self):
        while True:
            with self._condition:
                while self._pending is None and not self._closed:
                    self._condition.wait()
                if self._closed:
                    return
                frame, description, now = self._pending
                self._pending = None

            started = time.monotonic()
            try:
                result = self.finder.look_for(frame, description)
            except Exception as error:
                print("Finder error:", error, file=sys.stderr)
                result = None

            with self._condition:
                self.seconds = time.monotonic() - started
                if description != self._description:
                    continue
                self._latest_result = result
                self._latest_time = now


def download():
    from transformers import Owlv2ForObjectDetection, Owlv2Processor

    Owlv2Processor.from_pretrained(MODEL_ID)
    Owlv2ForObjectDetection.from_pretrained(MODEL_ID)
    print("Model ready. It now works without internet.")


def _camera_demo(description):
    finder = Finder()
    async_finder = AsyncFinder(finder)
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        async_finder.close()
        raise RuntimeError("Could not open webcam 0")

    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            now = cv2.getTickCount() / cv2.getTickFrequency()
            async_finder.submit(frame, description, now)
            result, result_time = async_finder.latest()
            if result is not None:
                x, y, width, height, score = result
                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + width, y + height),
                    (0, 255, 0),
                    2,
                )
                cv2.putText(
                    frame,
                    "{} {:.2f}".format(description, score),
                    (x, max(20, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
            if async_finder.seconds is not None:
                cv2.putText(
                    frame, "{:.0f} ms a look".format(async_finder.seconds * 1000),
                    (20, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
                )
            cv2.imshow("OWLv2 " + description, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        async_finder.close()
        camera.release()
        cv2.destroyAllWindows()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print('Usage: python finder.py "free text description"', file=sys.stderr)
        return 2
    if argv == ["--download"]:
        download()
        return 0
    description = " ".join(argv)
    try:
        _camera_demo(description)
    except (RuntimeError, FileNotFoundError, ValueError) as error:
        print("Error:", error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

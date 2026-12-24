import queue
import re
import threading
import time
from pathlib import Path
from typing import Optional


class OfflineVoiceCommands:
    """Listen for a small set of voice commands without connecting to the internet."""

    SAMPLE_RATE = 16000
    MODEL_NAMES = (
        "vosk-model-small-en-us-0.15",
        "vosk-model-en-us-0.22-lgraph",
    )

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: Optional[int | str] = None,
        queue_size: int = 32,
    ) -> None:
        try:
            import sounddevice as sd
            import vosk
        except ImportError as exc:
            raise RuntimeError(
                "Missing offline voice packages. Install with "
                "'python3 -m pip install vosk sounddevice'."
            ) from exc

        if model_path:
            resolved_model = Path(model_path).expanduser()
        else:
            candidates = [
                Path.cwd() / "models" / name
                for name in self.MODEL_NAMES
            ]
            candidates.extend(
                Path.home() / "models" / name
                for name in self.MODEL_NAMES
            )
            resolved_model = next(
                (candidate for candidate in candidates if candidate.is_dir()),
                None,
            )

        if resolved_model is None or not Path(resolved_model).is_dir():
            raise RuntimeError(
                "A local Vosk model was not found. Set model_path or place "
                "vosk-model-small-en-us-0.15 in ./models or ~/models."
            )

        vosk.SetLogLevel(-1)
        self._model = vosk.Model(str(resolved_model))
        self._recognizer = vosk.KaldiRecognizer(
            self._model,
            self.SAMPLE_RATE,
        )
        self._recognizer.SetWords(False)

        self._commands: queue.Queue[str] = queue.Queue(maxsize=queue_size)
        self._audio: queue.Queue[bytes] = queue.Queue(maxsize=queue_size)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._sd = sd
        self._device = device
        self._last_command: Optional[str] = None
        self._last_command_at = 0.0
        self._fired_in_sentence: set[str] = set()

    @staticmethod
    def _words(text: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()

    def _emit(self, command: str) -> None:
        now = time.monotonic()
        cooldown = 0.35 if command in ("stop", "land") else 0.7
        if (
            command == self._last_command
            and now - self._last_command_at < cooldown
        ):
            return

        try:
            self._commands.put_nowait(command)
        except queue.Full:
            try:
                self._commands.get_nowait()
            except queue.Empty:
                pass
            try:
                self._commands.put_nowait(command)
            except queue.Full:
                pass

        self._last_command = command
        self._last_command_at = now

    def _parse(self, text: str, partial: bool = False) -> Optional[str]:
        words = self._words(text)
        if not words:
            return None

        commands = self._parse_all(text)
        return commands[0] if commands else None

    def _parse_all(self, text: str) -> list[str]:
        words = self._words(text)
        if not words:
            return []

        found: list[str] = []

        # Safety commands are checked before all others and may appear in
        # partial results, so they are not held until final recognition.
        if re.search(r"(?:^|\s)stop(?:$|\s)", words):
            found.append("stop")
        if re.search(r"(?:^|\s)land(?:$|\s)", words):
            found.append("land")
        if re.search(r"(?:^|\s)come\s+back(?:$|\s)", words):
            found.append("come back")
        if re.search(r"(?:^|\s)follow\s+me(?:$|\s)", words):
            found.append("follow")

        unique: list[str] = []
        for command in found:
            if command not in unique:
                unique.append(command)
        return unique

    def _process_recognized(self, text: str, partial: bool) -> None:
        commands = self._parse_all(text)
        # Never start moving because of a sentence that also says stop or land.
        safety = [command for command in commands if command in ("stop", "land")]
        for command in safety or commands:
            if command not in self._fired_in_sentence:
                self._emit(command)
                self._fired_in_sentence.add(command)

        if not partial:
            self._fired_in_sentence.clear()

    def _audio_callback(
        self,
        indata,
        frames: int,
        time_info,
        status,
    ) -> None:
        if status:
            return
        try:
            self._audio.put_nowait(bytes(indata))
        except queue.Full:
            pass

    def _listen(self) -> None:
        try:
            with self._sd.RawInputStream(
                samplerate=self.SAMPLE_RATE,
                blocksize=1600,
                dtype="int16",
                channels=1,
                device=self._device,
                callback=self._audio_callback,
            ):
                while not self._stop_event.is_set():
                    try:
                        data = self._audio.get(timeout=0.1)
                    except queue.Empty:
                        continue

                    if self._recognizer.AcceptWaveform(data):
                        import json

                        result = json.loads(
                            self._recognizer.Result()
                        ).get("text", "")
                        self._process_recognized(result, partial=False)
                    else:
                        import json

                        partial = json.loads(
                            self._recognizer.PartialResult()
                        ).get("partial", "")
                        self._process_recognized(partial, partial=True)
        except Exception as exc:
            self._listen_error = exc

    def start(self) -> "OfflineVoiceCommands":
        if self._thread is not None and self._thread.is_alive():
            return self

        self._listen_error = None
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._listen,
            name="offline-voice-commands",
            daemon=True,
        )
        self._thread.start()
        return self

    def next_command(self) -> Optional[str]:
        """Return the next recognised command, or None without waiting."""
        if hasattr(self, "_listen_error") and self._listen_error:
            raise RuntimeError(
                f"Microphone listener failed: {self._listen_error}"
            ) from self._listen_error

        try:
            return self._commands.get_nowait()
        except queue.Empty:
            return None

    def close(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def __enter__(self) -> "OfflineVoiceCommands":
        return self.start()

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


def main() -> None:
    try:
        listener = OfflineVoiceCommands().start()
    except RuntimeError as exc:
        print(f"Voice setup error: {exc}", flush=True)
        return

    print(
        "Listening offline. Commands: follow, come back, stop, land",
        flush=True,
    )
    print("Press Ctrl+C to exit.", flush=True)

    try:
        while True:
            command = listener.next_command()
            if command is not None:
                print(command, flush=True)
            time.sleep(0.01)
    except KeyboardInterrupt:
        pass
    finally:
        listener.close()


if __name__ == "__main__":
    main()

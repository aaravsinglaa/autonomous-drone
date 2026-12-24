"""Crash-safe CSV flight logging and replay."""

import csv
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


HEADERS = ["time", "mode", "sideways", "forward", "climb", "turn", "x", "y", "height", "event"]


class FlightLog:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.path = None
        self._file = None
        self._writer = None
        self._disabled = False
        self._warned = False

        if self.folder.name == "flights":
            flights = self.folder
        else:
            flights = self.folder / "flights"

        try:
            flights.mkdir(parents=True, exist_ok=True)
            name = time.strftime("%Y%m%d_%H%M%S")
            path = flights / f"{name}.csv"
            suffix = 1
            while path.exists():
                path = flights / f"{name}_{suffix}.csv"
                suffix += 1
            self.path = path
            self._file = path.open("a", newline="", encoding="utf-8")
            self._writer = csv.writer(self._file, lineterminator="\n")
            self._writer.writerow(HEADERS)
            self._file.flush()
        except Exception as error:
            self._disabled = True
            self._warn(error)

    def _warn(self, error):
        if not self._warned:
            print(f"Flight logging disabled: {error}", file=sys.stderr)
            self._warned = True

    def add(self, now, mode, sticks, x, y, height, event=""):
        if self._disabled:
            return
        try:
            values = getattr(sticks, "_asdict", lambda: {})()
            if values:
                sideways = values.get("sideways", 0)
                forward = values.get("forward", 0)
                climb = values.get("climb", 0)
                turn = values.get("turn", 0)
            elif isinstance(sticks, dict):
                sideways = sticks.get("sideways", 0)
                forward = sticks.get("forward", 0)
                climb = sticks.get("climb", 0)
                turn = sticks.get("turn", 0)
            else:
                sideways, forward, climb, turn = (tuple(sticks) + (0, 0, 0, 0))[:4]
            row = [now, mode, sideways, forward, climb, turn, x, y, height, event]
            self._writer.writerow(row)
            self._file.flush()
        except Exception as error:
            self._disabled = True
            self._warn(error)

    def close(self):
        if self._file is not None:
            try:
                self._file.flush()
                self._file.close()
            except Exception as error:
                self._warn(error)
            finally:
                self._file = None
                self._writer = None


def _parse_time(value):
    text = str(value).strip()
    try:
        return float(text)
    except ValueError:
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
            return parsed.timestamp()
        except (ValueError, OverflowError, OSError):
            return None


def _header_index(header):
    names = [str(name).strip().lower() for name in header]
    aliases = {
        "time": ("time", "now", "timestamp"),
        "mode": ("mode", "state"),
        "sideways": ("sideways",),
        "forward": ("forward",),
        "climb": ("climb",),
        "turn": ("turn",),
        "x": ("x",),
        "y": ("y",),
        "height": ("height",),
        "event": ("event", "events"),
    }
    result = {}
    for key, choices in aliases.items():
        for choice in choices:
            if choice in names:
                result[key] = names.index(choice)
                break
    return result


def _read_flight(path):
    path = Path(path)
    if not path.exists():
        return None, "Flight log damaged: file does not exist."
    try:
        raw = path.read_bytes()
    except Exception as error:
        return None, f"Flight log damaged: could not read file ({error})."
    if not raw:
        return None, "Flight log is empty."
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None, "Flight log is damaged: it is not valid UTF-8."
    if not text.strip():
        return None, "Flight log is empty."

    cut_off = not text.endswith("\n")
    try:
        parsed = list(csv.reader(text.splitlines(), strict=True))
    except csv.Error as error:
        return None, f"Flight log is damaged or cut off: {error}"
    if not parsed:
        return None, "Flight log is empty."

    indices = _header_index(parsed[0])
    if not {"time", "mode", "x", "y", "height"}.issubset(indices):
        return None, "Flight log is damaged: the CSV header is missing required columns."

    rows = []
    bad_rows = 0
    partial_row = False
    for line in parsed[1:]:
        if not line or all(not item.strip() for item in line):
            continue
        width = len(parsed[0])
        if len(line) < width:
            bad_rows += 1
            partial_row = True
            continue
        try:
            when = _parse_time(line[indices["time"]])
            x = float(line[indices["x"]])
            y = float(line[indices["y"]])
            height = float(line[indices["height"]])
        except (ValueError, IndexError):
            bad_rows += 1
            continue
        if when is None or not all(map(math.isfinite, (when, x, y, height))):
            bad_rows += 1
            continue
        mode = line[indices["mode"]] if indices["mode"] < len(line) else ""
        event = line[indices["event"]] if "event" in indices and indices["event"] < len(line) else ""
        rows.append({
            "time": when,
            "mode": mode,
            "x": x,
            "y": y,
            "height": height,
            "event": event,
        })

    if not rows:
        if bad_rows or partial_row:
            return None, "Flight log is cut off or damaged: no complete flight rows were found."
        return None, "Flight log has no flight data."
    return (rows, bad_rows, partial_row, cut_off), None


def _mode_color(mode):
    colors = {
        "landed": (160, 160, 160),
        "hover": (80, 220, 80),
        "follow": (220, 170, 40),
        "come back": (40, 170, 220),
        "spin": (220, 40, 220),
        "landing": (40, 40, 220),
        "land on hand": (40, 100, 220),
    }
    text = str(mode).strip().lower()
    return colors.get(text, (200, 200, 200))


def _text(canvas, words, where, color=(230, 230, 230), scale=0.5, thickness=1):
    cv2.putText(canvas, words, where, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def replay(path):
    result, error = _read_flight(path)
    if error:
        print(error)
        return None
    rows, bad_rows, partial_row, cut_off = result

    times = [row["time"] for row in rows]
    first = times[0]
    elapsed = max(0.0, times[-1] - first)
    xs = [row["x"] for row in rows]
    ys = [row["y"] for row in rows]
    heights = [row["height"] for row in rows]
    distance = sum(math.dist((xs[i - 1], ys[i - 1]), (xs[i], ys[i])) for i in range(1, len(xs)))
    highest = max(heights)

    canvas = np.full((700, 1200, 3), 28, np.uint8)
    path_box = (40, 40, 720, 330)
    graph_box = (40, 390, 1160, 650)

    cv2.rectangle(canvas, path_box[:2], path_box[2:], (48, 48, 48), -1)
    cv2.rectangle(canvas, graph_box[:2], graph_box[2:], (48, 48, 48), -1)
    _text(canvas, "Flight path", (40, 28), scale=0.55, thickness=1)
    _text(canvas, "Height", (40, 378), scale=0.55, thickness=1)

    left, top, right, bottom = path_box
    # One scale for both directions, so a round flight looks round.
    span = max(max(xs) - min(xs), 1.0), max(max(ys) - min(ys), 1.0)
    scale = min((right - left - 50) / span[0], (bottom - top - 50) / span[1])
    middle_x, middle_y = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    px = [int((left + right) / 2 + (x - middle_x) * scale) for x in xs]
    py = [int((top + bottom) / 2 - (y - middle_y) * scale) for y in ys]
    cv2.line(canvas, (left + 15, bottom - 12), (left + 15 + int(scale), bottom - 12), (180, 180, 180), 2)
    _text(canvas, "1 m", (left + 15, bottom - 20), scale=0.4)
    for i in range(1, len(rows)):
        cv2.line(canvas, (px[i - 1], py[i - 1]), (px[i], py[i]),
                 _mode_color(rows[i]["mode"]), 3, cv2.LINE_AA)
    cv2.circle(canvas, (px[0], py[0]), 7, (80, 220, 80), -1, cv2.LINE_AA)
    cv2.circle(canvas, (px[-1], py[-1]), 7, (40, 40, 220), -1, cv2.LINE_AA)

    left, top, right, bottom = graph_box
    cv2.line(canvas, (left, bottom), (right, bottom), (180, 180, 180), 1, cv2.LINE_AA)
    cv2.line(canvas, (left, top), (left, bottom), (180, 180, 180), 1, cv2.LINE_AA)
    min_height = min(0.0, min(heights))
    max_height = max(1.0, max(heights))
    span_height = max(max_height - min_height, 0.001)
    span_time = max(times[-1] - times[0], 1e-9)
    gx = [int(left + 20 + (t - times[0]) / span_time * (right - left - 40)) for t in times]
    gy = [int(bottom - 20 - (h - min_height) / span_height * (bottom - top - 40)) for h in heights]
    for i in range(1, len(rows)):
        cv2.line(canvas, (gx[i - 1], gy[i - 1]), (gx[i], gy[i]),
                 _mode_color(rows[i]["mode"]), 2, cv2.LINE_AA)
    for i, row in enumerate(rows):
        if row["event"]:
            cv2.circle(canvas, (gx[i], gy[i]), 5, (0, 190, 255), -1, cv2.LINE_AA)
            cv2.line(canvas, (gx[i], gy[i]), (gx[i], bottom), (0, 190, 255), 1, cv2.LINE_AA)
            label = str(row["event"])[:24]
            cv2.putText(canvas, label, (gx[i] + 3, gy[i] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 190, 255), 1, cv2.LINE_AA)

    _text(canvas, f"Flight time: {elapsed:.1f} s", (760, 70), scale=0.7)
    _text(canvas, f"Distance: {distance:.2f} m", (760, 110), scale=0.7)
    _text(canvas, f"Highest point: {highest:.2f} m", (760, 150), scale=0.7)

    output = Path(path).with_suffix(".png")
    try:
        if not cv2.imwrite(str(output), canvas):
            print(f"Could not save replay image: {output}")
            return None
    except Exception as error:
        print(f"Could not save replay image: {error}")
        return None

    print(f"Flight time: {elapsed:.1f} s")
    print(f"Distance: {distance:.2f} m")
    print(f"Highest point: {highest:.2f} m")
    print(f"Replay saved: {output}")
    if partial_row or bad_rows:
        print("Warning: replay skipped damaged or cut-off rows.")
    elif cut_off:
        print("Warning: cut-off file ended without a newline; replayed complete rows.")
    return {
        "flight_time": elapsed,
        "distance": distance,
        "highest": highest,
        "image": output,
    }


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("Usage: python flight_log.py flights/FILE.csv")
        return 1
    replay(argv[0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Mark the real finder and depth models on your own photos, before trusting them in the air.

    python visioncheck.py --take "red backpack" --metres 2.0   (tape measure from the camera)
    python visioncheck.py --empty "red backpack"               (it isn't in the photo)
    python visioncheck.py --run

Photos stay in photos/visioncheck, which git ignores.
"""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

FOLDER = Path("photos") / "visioncheck"
LABELS = FOLDER / "labels.json"
LOWEST_SCORE = 0.05  # run the finder this low once, then try every higher limit on the answers
LIMITS = [limit / 100 for limit in range(5, 61)]
FALSE_ALARM_COST, MISS_COST = 3, 1  # flying to the wrong thing is worse than looking again
ENOUGH = 10  # photos with it, and without it, before suggesting a limit
SLOW_FINDER, SLOW_DEPTH = 1.0, 0.5  # seconds; older answers aren't used in flight


def overlap(a, b):
    """How well two (x, y, width, height) boxes agree, 0 to 1."""
    width = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    height = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    both = width * height
    return both / (a[2] * a[3] + b[2] * b[3] - both)


def likely_range(count, total):
    """Where the true rate probably is (95%, Wilson). Few photos give a wide range."""
    if not total:
        return 0.0, 1.0
    rate, z = count / total, 1.96
    middle = rate + z * z / (2 * total)
    spread = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total))
    return tuple(max(0.0, min(1.0, (middle + side * spread) / (1 + z * z / total)))
                 for side in (-1, 1))


def rate(count, total):
    if not total:
        return "no photos yet"
    low, high = likely_range(count, total)
    return f"{count} of {total} (really somewhere from {low:.0%} to {high:.0%})"


def verdict(answer, box, limit):
    """found, wrong place, missed, false alarm or clear."""
    if answer is None or answer[4] < limit:
        return "clear" if box is None else "missed"
    if box is None:
        return "false alarm"
    return "found" if overlap(answer[:4], box) >= 0.5 else "wrong place"


def count_verdicts(results, limit):
    verdicts = [verdict(r["answer"], r["box"], limit) for r in results]
    return {name: verdicts.count(name)
            for name in ("found", "wrong place", "missed", "false alarm", "clear")}


def best_limit(results):
    """The score limit with the cheapest mistakes. Each kind of photo counts as a share."""
    there = sum(r["box"] is not None for r in results)
    empty = len(results) - there
    if min(there, empty) < ENOUGH:
        return None

    def cost(limit):
        got = count_verdicts(results, limit)
        return (FALSE_ALARM_COST * (got["false alarm"] / empty + got["wrong place"] / there)
                + MISS_COST * got["missed"] / there)

    cheapest = min(map(cost, LIMITS))
    # Several limits are often equally good. The middle one is the safest choice.
    good = [limit for limit in LIMITS if cost(limit) <= cheapest + 1e-9]
    return good[len(good) // 2]


def tested_limit(results):
    """Choose on half the photos and mark on the other half, both ways round.

    Marking a limit on the photos that chose it would make it look better than it is.
    """
    there = [r for r in results if r["box"] is not None]
    empty = [r for r in results if r["box"] is None]
    halves = there[::2] + empty[::2], there[1::2] + empty[1::2]
    total = dict.fromkeys(("found", "wrong place", "missed", "false alarm", "clear"), 0)
    for chosen_on, marked_on in (halves, halves[::-1]):
        limit = best_limit(chosen_on)
        if limit is None:
            return None
        for name, count in count_verdicts(marked_on, limit).items():
            total[name] += count
    return total


def look(photos, finder, depth):
    """Run both models once on each photo."""
    results = []
    for photo in photos:
        picture = photo["picture"]
        started = time.monotonic()
        answer = finder.look_for(picture, photo["words"])
        finder_seconds = time.monotonic() - started
        measured = depth_seconds = None
        if photo["box"] is not None and photo["metres"] and depth is not None:
            started = time.monotonic()
            picture_depth = depth.measure(picture)
            depth_seconds = time.monotonic() - started
            x, y, width, height = photo["box"]
            # The same middle patch that thinker.py uses to place things on the map.
            patch = picture_depth[int(y + height / 4):int(y + 3 * height / 4) + 1,
                                  int(x + width / 3):int(x + 2 * width / 3) + 1]
            if np.isfinite(patch).any():
                measured = float(np.nanmedian(patch))
        results.append(dict(photo, answer=answer, measured=measured, seconds=finder_seconds,
                            depth_seconds=depth_seconds))
    return results


def report(results, limit):
    """The marks, as lines to print."""
    got = count_verdicts(results, limit)
    there = got["found"] + got["wrong place"] + got["missed"]
    lines = [f"With the score limit at {limit:.2f}:",
             f"  Found it:      {rate(got['found'], there)}",
             f"  Wrong place:   {rate(got['wrong place'], there)}",
             f"  False alarms:  {rate(got['false alarm'], got['false alarm'] + got['clear'])}"]
    for name, low, high in (("under 1.5 m", 0, 1.5), ("1.5 to 3 m", 1.5, 3),
                            ("over 3 m", 3, math.inf)):
        near = [r for r in results if r["box"] and r["metres"] and low <= r["metres"] < high]
        if near:
            lines.append(f"  Found {name}: {rate(count_verdicts(near, limit)['found'], len(near))}")

    suggested = best_limit(results)
    if suggested is None:
        lines.append(f"To suggest a limit it needs {ENOUGH} photos with the thing and "
                     f"{ENOUGH} without.")
    else:
        lines.append(f"Best limit for these photos: {suggested:.2f}")
        fair = tested_limit(results)
        if fair:
            there = fair["found"] + fair["wrong place"] + fair["missed"]
            empty = fair["false alarm"] + fair["clear"]
            lines.append(f"  On photos it wasn't chosen on: found {fair['found']} of {there}, "
                         f"false alarms {fair['false alarm']} of {empty}")

    pairs = [(r["measured"], r["metres"]) for r in results if r["measured"]]
    if pairs:
        factor = float(np.median([measured / real for measured, real in pairs]))
        errors = [abs(measured / factor - real) for measured, real in pairs]
        lines += [f"Depth reads {factor:.2f} times the real distance ({len(pairs)} photos).",
                  f"  After dividing by that, it's off by {np.median(errors):.2f} m usually, "
                  f"{max(errors):.2f} m at worst."]
    for name, key, slow in (("Finder", "seconds", SLOW_FINDER),
                            ("Depth", "depth_seconds", SLOW_DEPTH)):
        # The first look also warms the model up.
        times = [r[key] for r in results if r[key] is not None][1:]
        if times:
            typical = float(np.median(times))
            lines.append(f"{name}: {typical:.2f} s a look"
                         + (", too slow to fly with." if typical > slow else "."))
    return lines


def usable(row):
    """A whole label: a file name, and a box and distance or neither."""
    if not isinstance(row, dict) or not isinstance(row.get("file"), str):
        return False
    if not isinstance(row.get("words"), str) or not {"box", "metres"} <= row.keys():
        return False
    box, metres = row["box"], row["metres"]
    if box is None:
        return metres is None
    numbers = [*box, metres] if isinstance(box, list) and len(box) == 4 else []
    return (len(numbers) == 5 and all(type(n) in (int, float) and math.isfinite(n) for n in numbers)
            and min(numbers[:2]) >= 0 and min(numbers[2:]) > 0)


def read_labels(labels):
    """Everything in the labels file, or None if it's damaged."""
    try:
        rows = json.loads(labels.read_text()) if labels.exists() else []
    except ValueError:
        return None
    return rows if isinstance(rows, list) else None


def load(folder=FOLDER):
    """The labelled photos, and a list of any it couldn't use."""
    photos, problems = [], []
    labels = folder / LABELS.name
    rows = read_labels(labels)
    if rows is None:
        return [], [f"{labels} is damaged."]
    for number, row in enumerate(rows, 1):
        if not usable(row):
            problems.append(f"Label {number} in {labels.name} is damaged or incomplete.")
            continue
        picture = cv2.imread(str(folder / row["file"]))
        if picture is None:
            problems.append(f"{row['file']} is missing or damaged.")
        else:
            photos.append(dict(row, picture=picture))
    return photos, problems


def save(picture, words, box, metres, folder=FOLDER):
    folder.mkdir(parents=True, exist_ok=True)
    labels = folder / LABELS.name
    rows = read_labels(labels)
    if rows is None:  # keep it, in case it can be repaired by hand
        labels.rename(folder / f"labels-damaged-{time.time_ns()}.json")
        rows = []
    name = f"{time.time_ns()}.png"  # never reused, even after deleting a photo
    if not cv2.imwrite(str(folder / name), picture):
        raise OSError("The photo couldn't be saved.")
    rows.append({"file": name, "words": words, "box": box, "metres": metres})
    labels.write_text(json.dumps(rows, indent=1))
    return name


def take(words, metres):
    """metres is None when the thing isn't in the photo."""
    if subprocess.run(["git", "check-ignore", "-q", str(FOLDER / "x.png")]).returncode:
        return "photos/ isn't ignored by git, so nothing was saved."
    camera = cv2.VideoCapture(0)
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                return "No picture from the webcam."
            shown = frame.copy()
            cv2.putText(shown, "Space: take it   Q: cancel", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("Vision check", shown)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                return "Cancelled."
            if key == ord(" "):
                break
        box = None
        if metres is not None:
            box = [int(v) for v in cv2.selectROI("Vision check", frame, False)]
            if not box[2] or not box[3]:
                return "No box was drawn, so nothing was saved."
        return f"Saved {save(frame, words, box, metres)}."
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Mark the finder and depth on your own photos.")
    parser.add_argument("--take", metavar="WORDS", help="photo of the thing, then draw a box")
    parser.add_argument("--metres", type=float, help="how far away it really is")
    parser.add_argument("--empty", metavar="WORDS", help="photo without the thing")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    if args.take:
        if not args.metres or not 0.1 < args.metres < 20:
            parser.error("--take needs --metres, measured with a tape.")
        print(take(args.take, args.metres))
    elif args.empty:
        print(take(args.empty, None))
    elif args.run:
        photos, problems = load()
        print("\n".join(problems))
        if not photos:
            print('No photos yet. Start with: python visioncheck.py --take "red backpack" '
                  "--metres 2")
            return 1
        from depth import DepthCamera
        from finder import MIN_SCORE, Finder
        try:
            depth = DepthCamera()
        except (OSError, RuntimeError, ImportError) as error:
            depth = None  # the finder can still be marked
            print(f"The depth model didn't start, so only the finder is marked: {error}")
        print("\n".join(report(look(photos, Finder(score_threshold=LOWEST_SCORE), depth),
                               MIN_SCORE)))
    else:
        parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())

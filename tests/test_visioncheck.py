import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import visioncheck as check

BOX = [400, 300, 100, 120]


def made_up(rng, count, right=0.8, wrong=0.05, alarm=0.1):
    """Results from a pretend finder with known faults. Good answers mostly score higher."""
    results = []
    for number in range(count):
        there = number % 2 == 0
        answer, roll = None, rng.random()
        if there and roll < right:
            answer = (*BOX, rng.uniform(0.3, 0.9))
        elif (there and roll < right + wrong) or (not there and roll < alarm):
            answer = (10, 10, 50, 50, rng.uniform(0.05, 0.25))
        results.append(dict(box=BOX if there else None, answer=answer, metres=2.0 if there else None,
                            measured=1.6 if there else None, seconds=0.1, depth_seconds=0.1))
    return results


class VisionCheckTest(unittest.TestCase):
    def test_overlap(self):
        self.assertEqual(check.overlap(BOX, BOX), 1)
        self.assertEqual(check.overlap((0, 0, 10, 10), (10, 0, 10, 10)), 0)
        self.assertAlmostEqual(check.overlap((0, 0, 10, 10), (5, 0, 10, 10)), 1 / 3)
        self.assertAlmostEqual(check.overlap((0, 0, 10, 10), (0, 0, 5, 10)), 0.5)

    def test_verdicts(self):
        there, wrong = (*BOX, 0.5), (0, 0, 20, 20, 0.5)
        self.assertEqual(check.verdict(there, BOX, 0.2), "found")
        self.assertEqual(check.verdict(there, BOX, 0.6), "missed")
        self.assertEqual(check.verdict(wrong, BOX, 0.2), "wrong place")
        self.assertEqual(check.verdict(there, None, 0.2), "false alarm")
        self.assertEqual(check.verdict(None, None, 0.2), "clear")

    def test_the_likely_range_holds_the_truth(self):
        rng = np.random.default_rng(1)
        for truth in (0.05, 0.5, 0.9):
            hits = rng.binomial(20, truth, 2000)
            held = np.mean([low <= truth <= high for low, high in
                            (check.likely_range(int(hit), 20) for hit in hits)])
            self.assertGreater(held, 0.9)

    def test_it_measures_the_faults_it_was_given(self):
        got = check.count_verdicts(made_up(np.random.default_rng(2), 4000), 0.05)
        self.assertAlmostEqual(got["found"] / 2000, 0.8, delta=0.03)
        self.assertAlmostEqual(got["wrong place"] / 2000, 0.05, delta=0.02)
        self.assertAlmostEqual(got["false alarm"] / 2000, 0.1, delta=0.02)

    def test_the_best_limit_is_between_wrong_and_right_answers(self):
        results = made_up(np.random.default_rng(3), 200)
        self.assertTrue(0.2 < check.best_limit(results) < 0.4)
        fair = check.tested_limit(results)
        self.assertGreater(fair["found"], 70)
        self.assertLess(fair["false alarm"], 5)

    def test_few_photos_give_no_limit(self):
        results = made_up(np.random.default_rng(4), 10)
        self.assertIsNone(check.best_limit(results))
        self.assertIn("needs", " ".join(check.report(results, 0.2)))

    def test_report_gives_the_depth_factor(self):
        words = "\n".join(check.report(made_up(np.random.default_rng(5), 60), 0.2))
        self.assertIn("reads 0.80 times", words)
        self.assertNotIn("too slow", words)

    def test_the_whole_way_from_photo_to_result(self):
        class Finder:
            def look_for(self, picture, words):
                return (*BOX, 0.7) if picture.max() else None

        class Depth:
            def measure(self, picture):
                return np.full(picture.shape[:2], 1.5, np.float32)

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            full, empty = np.full((720, 960, 3), 90, np.uint8), np.zeros((720, 960, 3), np.uint8)
            check.save(full, "red backpack", BOX, 2.0, folder)
            check.save(empty, "red backpack", None, None, folder)
            gone = check.save(full, "red backpack", BOX, 2.0, folder)
            (folder / gone).unlink()
            photos, problems = check.load(folder)
        self.assertEqual((len(photos), len(problems)), (2, 1))
        results = check.look(photos, Finder(), Depth())
        self.assertEqual([check.verdict(r["answer"], r["box"], 0.2) for r in results],
                         ["found", "clear"])
        self.assertAlmostEqual(results[0]["measured"], 1.5)

    def test_damaged_labels_are_reported_and_never_lose_a_photo(self):
        picture = np.full((720, 960, 3), 90, np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            labels = folder / "labels.json"
            check.save(picture, "red backpack", BOX, 2.0, folder)
            good = json.loads(labels.read_text())[0]
            bad = [{}, 5, None, dict(good, file=None), dict(good, box=[1, 2]), dict(good, metres="2"),
                   dict(good, box=[0, 0, 0, 5]), dict(good, metres=None),
                   {key: value for key, value in good.items() if key != "box"}]
            labels.write_text(json.dumps([good, *bad]))
            photos, problems = check.load(folder)
            self.assertEqual((len(photos), len(problems)), (1, len(bad)))
            for damage in ("{not json", '{"file": 1}', "null"):
                labels.write_text(damage)
                self.assertEqual(len(check.load(folder)[1]), 1)
                name = check.save(picture, "red backpack", BOX, 2.0, folder)
                self.assertTrue((folder / name).exists())
                self.assertEqual(len(check.load(folder)[0]), 1)
            kept = [path.read_text() for path in folder.glob("labels-damaged-*.json")]
            self.assertEqual(sorted(kept), sorted(("{not json", '{"file": 1}', "null")))


if __name__ == "__main__":
    unittest.main()

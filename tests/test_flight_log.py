import csv
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from flight_log import FlightLog, replay
from follow import Sticks


class FlightLogTest(unittest.TestCase):
    def test_adds_and_closes_one_flight(self):
        with tempfile.TemporaryDirectory() as tmp:
            flight = FlightLog(tmp)
            flight.add(0.0, "hover", Sticks(), 1.0, 2.0, 0.5)
            flight.add(1.0, "follow", Sticks(forward=10), 2.0, 2.0, 1.0, "follow")
            flight.close()

            self.assertTrue(flight.path.exists())
            self.assertTrue(flight.path.name.endswith(".csv"))
            with flight.path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["mode"], "hover")
            self.assertEqual(rows[1]["forward"], "10")
            self.assertEqual(rows[1]["event"], "follow")

    def test_missing_folder_warns_once_and_logging_continues(self):
        with tempfile.TemporaryDirectory() as tmp:
            flights = Path(tmp) / "flights"
            flights.mkdir()
            flight = FlightLog(tmp)
            flight.close()
            flight.path.unlink()
            flights.rmdir()
            error = io.StringIO()
            with redirect_stderr(error):
                flight.add(0, "hover", Sticks(), 0, 0, 0)
                flight.add(1, "hover", Sticks(), 1, 1, 1)
                flight.close()
            self.assertIn("Flight logging disabled", error.getvalue())
            self.assertEqual(error.getvalue().count("Flight logging disabled"), 1)

    def test_replay_empty_and_damaged_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp) / "empty.csv"
            empty.write_text("", encoding="utf-8")
            output = io.StringIO()
            old = sys.stdout
            sys.stdout = output
            try:
                self.assertIsNone(replay(empty))
            finally:
                sys.stdout = old
            self.assertIn("empty", output.getvalue())

            damaged = Path(tmp) / "damaged.csv"
            damaged.write_text("not,a,flight\n", encoding="utf-8")
            output = io.StringIO()
            old = sys.stdout
            sys.stdout = output
            try:
                self.assertIsNone(replay(damaged))
            finally:
                sys.stdout = old
            self.assertIn("damaged", output.getvalue().lower())

    def test_replay_saves_png_and_reports_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "flight.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["time", "mode", "sideways", "forward", "climb", "turn", "x", "y", "height", "event"])
                writer.writerow([0, "hover", 0, 0, 0, 0, 0, 0, 1, "start"])
                writer.writerow([2, "follow", 0, 10, 0, 0, 3, 4, 2.5, ""])
            result = replay(path)
            self.assertIsNotNone(result)
            self.assertAlmostEqual(result["flight_time"], 2.0)
            self.assertAlmostEqual(result["distance"], 5.0)
            self.assertAlmostEqual(result["highest"], 2.5)
            self.assertTrue(result["image"].exists())
            self.assertEqual(result["image"], path.with_suffix(".png"))

    def test_impossible_numbers_are_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.csv"
            path.write_text(
                "time,mode,sideways,forward,climb,turn,x,y,height,event\n"
                "0,hover,0,0,0,0,0,0,1,\n1,hover,0,0,0,0,nan,0,1,\n2,hover,0,0,0,0,3,4,inf,\n",
                encoding="utf-8",
            )
            result = replay(path)
            self.assertEqual(result["distance"], 0)
            self.assertEqual(result["highest"], 1)

    def test_cut_off_row_is_reported_and_valid_rows_are_replayed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cut.csv"
            path.write_text(
                "time,mode,sideways,forward,climb,turn,x,y,height,event\n"
                "0,hover,0,0,0,0,0,0,1,",
                encoding="utf-8",
            )
            output = io.StringIO()
            old = sys.stdout
            sys.stdout = output
            try:
                result = replay(path)
            finally:
                sys.stdout = old
            self.assertIsNotNone(result)
            self.assertIn("cut-off", output.getvalue())


if __name__ == "__main__":
    unittest.main()

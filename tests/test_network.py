import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
import network as n
from follow import Sticks

STATE, GOAL = (0.2, 0, 0, 1.0, 0, 20, 0, 0), (0.0, 3.0)


class LearningTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.file = Path(cls.folder.name) / "net.pt"
        cls.learn, cls.check, cls.new = n.practice(1200, 1), n.practice(200, 2), n.practice(300, 3)
        cls.net = n.train(cls.learn, cls.check, cls.file, rounds=16, device="cpu", say=None)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_goes_round_the_right_side_on_new_pictures(self):
        self.assertGreater(n.right_side(self.net, self.new), 0.95)

    def test_warns_before_most_crashes(self):
        seen, answer = n._tensors(self.new, np.arange(300), "cpu")
        with torch.no_grad():
            warned = torch.sigmoid(self.net(*seen)["crash"]) > n.RISK_LIMIT
        crash = answer["crash"] == 1
        self.assertGreater(warned[crash].float().mean().item(), 0.8)
        self.assertLess(warned[~crash].float().mean().item(), 0.2)

    def test_learns_nothing_from_shuffled_answers(self):
        order = np.random.default_rng(0).permutation(len(self.learn["goal"]))
        mixed = dict(self.learn, **{name: self.learn[name][order] for name in n.ANSWERS})
        net = n.train(mixed, self.check, Path(self.folder.name) / "mixed.pt", rounds=8,
                      device="cpu", flips=False, say=None)
        self.assertLess(abs(n.right_side(net, self.new) - 0.5), 0.15)

    def test_can_learn_twenty_examples_by_heart(self):
        few = {name: values[:20] for name, values in self.learn.items()}
        torch.manual_seed(0)
        net = n.train(few, few, Path(self.folder.name) / "few.pt", rounds=120, batch=20,
                      patience=120, device="cpu", flips=False, say=None)
        seen, answer = n._tensors(few, np.arange(20), "cpu")
        with torch.no_grad():
            off = (net(*seen)["path"] - answer["path"]).abs().mean().item()
        self.assertLess(off, 0.08)

    def test_saved_network_gives_the_same_answers(self):
        seen, _ = n._tensors(self.new, np.arange(5), "cpu")
        again = n.load(self.file, "cpu")
        with torch.no_grad():
            for name, value in self.net(*seen).items():
                torch.testing.assert_close(value, again(*seen)[name])

    def test_pilot_flies_and_knows_when_to_hover(self):
        pilot = n.LearnedPilot(self.net)
        row = int(np.flatnonzero(self.new["crash"] == 0)[0])
        depth = np.where(self.new["known"][row, -1], self.new["near"][row, -1] * n.FAR, np.nan)
        sticks, details = pilot.act(depth, STATE, GOAL, 1.0)
        self.assertGreater(sticks.forward, 0)
        self.assertLessEqual(sticks.forward, n.FORWARD_LIMIT)
        self.assertEqual(n.draw(details).shape, (540, 480, 3))
        nan = float("nan")
        for arguments in ((None, STATE, GOAL, 2.0), (depth, STATE, GOAL, 2.0, 1.4),
                          (np.full((720, 960), nan), STATE, GOAL, 2.0),
                          (depth, (nan,) * 8, GOAL, 2.0), (depth, STATE, (nan, 1), 2.0)):
            self.assertEqual(pilot.act(*arguments)[0], Sticks())
        # Judge it on many crashes: training gives slightly different networks on a Mac
        # and on Linux, so one picture alone could go either way.
        hovers = []
        for number, row in enumerate(np.flatnonzero(self.new["crash"] == 1)):
            near = np.where(self.new["known"][row, -1], self.new["near"][row, -1] * n.FAR, np.nan)
            sticks, _ = pilot.act(near, STATE, GOAL, 100.0 + 5 * number)
            hovers.append(sticks == Sticks())
        self.assertGreater(np.mean(hovers), 0.7)
        pilot.stop()
        self.assertEqual(pilot.act(depth, STATE, GOAL, 1000.0)[0], Sticks())
        pilot.start()
        self.assertNotEqual(pilot.act(depth, STATE, GOAL, 1000.0)[0], Sticks())

    def test_broken_or_unsure_network_hovers(self):
        depth = np.full((720, 960), 4.0, np.float32)
        for output, value in (("sticks", float("nan")), ("unsure", 5.0)):
            net = n.load(self.file, "cpu")
            with torch.no_grad():
                getattr(net, output).bias.fill_(value)
            self.assertEqual(n.LearnedPilot(net).act(depth, STATE, GOAL, 1.0)[0], Sticks())


class DataTest(unittest.TestCase):
    def test_thin_pole_survives_and_unknown_never_looks_clear(self):
        depth = np.full((720, 960), 4.0, np.float32)
        depth[:, 503] = 0.8
        depth[:100, :100] = np.nan
        near, known = n.shrink(depth)
        self.assertAlmostEqual(float(near[40, 50]), 0.16, places=3)
        self.assertEqual(near[:10, :10].max(), 0)
        self.assertFalse(known[:10, :10].any())
        self.assertTrue(known[20:].all())

    def test_mirror_twice_is_the_original_and_once_is_right(self):
        examples = n.practice(6, 4)
        examples["state"][:] = np.arange(1, 9)
        once = n.mirror(examples)
        for name, values in n.mirror(once).items():
            np.testing.assert_array_equal(values, examples[name], name)
        np.testing.assert_array_equal(once["state"][0], (1, -2, -3, 4, -5, 6, 7, -8))
        np.testing.assert_array_equal(once["sticks"][:, 3], -examples["sticks"][:, 3])
        np.testing.assert_array_equal(once["near"][0, 0, :, 0], examples["near"][0, 0, :, -1])

    def test_views_undo_each_other(self):
        for heading, ahead in ((0, (2, 5)), (90, (4, 3)), (180, (2, 1))):
            pose = (2.0, 3.0, 1.0, heading)
            np.testing.assert_allclose(n.to_drone_view([ahead], pose), [(0, 2)], atol=1e-9)
            points = np.random.default_rng(1).uniform(-5, 5, (20, 2))
            np.testing.assert_allclose(n.to_map_view(n.to_drone_view(points, pose), pose), points)

    def test_files_and_whole_flights(self):
        examples = n.practice(40, 5)
        examples["flight"] = np.repeat(np.arange(8), 5)
        with tempfile.TemporaryDirectory() as folder:
            files = [Path(folder) / f"{i}.npz" for i in range(2)]
            for file in files:
                n.save_examples(file, examples)
            back = n.load_examples(files)
        self.assertEqual(len(np.unique(back["flight"])), 16)
        np.testing.assert_allclose(back["near"][:40], examples["near"], atol=0.003)
        learn, check = n.split_flights(back)
        self.assertFalse(set(learn["flight"]) & set(check["flight"]))
        self.assertEqual(len(learn["goal"]) + len(check["goal"]), 80)

    def test_missing_a_wall_costs_more_than_imagining_one(self):
        guess = {"path": torch.zeros(1, 10, 2), "unsure": torch.ones(1, 10),
                 "sticks": torch.zeros(1, 4), "crash": torch.zeros(1)}
        answer = {"path": guess["path"], "sticks": guess["sticks"], "crash": guess["crash"]}
        missed = n.loss(dict(guess, occupancy=torch.full((1, 32, 32), -3.0)),
                        dict(answer, occupancy=torch.ones(1, 32, 32)))["occupancy"]
        imagined = n.loss(dict(guess, occupancy=torch.full((1, 32, 32), 3.0)),
                          dict(answer, occupancy=torch.zeros(1, 32, 32)))["occupancy"]
        self.assertGreater(missed, 2 * imagined)


if __name__ == "__main__":
    unittest.main()

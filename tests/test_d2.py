import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from src.forecast.d2_data import Windows, fixtures, load_frame, permute_weather, read_labels
from src.forecast.d2_train import train, predict
from src.forecast.protocol import week


def samples(t=6):
    return [dict(fruit_id=f"1_{i}", origin=week(t), history=[week(k) for k in range(t-2,t+1)],
                 target_weeks=[week(t+i) for i in range(1,5)]) for i in range(1,10)]


class D2(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.root = tempfile.TemporaryDirectory()
        self.addCleanup(self.root.cleanup)
        self.p = Path(self.root.name)
        self.met = np.arange(108, dtype=np.float32).reshape(9,3,4)
        self.rows = samples()

    def test_labels_never_cross_cutoff(self):
        p = self.p / "labels.jsonl"
        row = dict(fruit_id="1_1", week=week(11), stage=1, reviewed=True)
        p.write_text(json.dumps(row))
        with self.assertRaises(ValueError):
            read_labels(p)
        self.assertEqual(read_labels(p, scoring=True)[0][("1_1", week(11))], 1)
        for bad in [dict(row, reviewed=False), dict(row, stage=4)]:
            p.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                read_labels(p, scoring=True)

    def test_feature_contract(self):
        folder = self.p / "fold_1/week_06"
        folder.mkdir(parents=True)
        path = folder / "1_1__week_05.npz"
        xy = np.arange(6).reshape(3,2)
        values = dict(fruit_id="1_1", week="week_05", origin="week_06", held_fold=1,
                      version="r1", support_max_week=5, normal_max_week=6, keep=[True,False,True],
                      patch=np.zeros((3,1024)), xy=xy, residual_xy=xy, residual=np.ones((3,1)))
        def load(**overrides):
            np.savez(path, **dict(values, **overrides))
            return load_frame(self.p, 1, week(6), "1_1", week(5), True, "r1")
        self.assertEqual(load().shape, (2,1025))
        for change in [dict(residual_xy=xy[::-1]), dict(normal_max_week=7), dict(support_max_week=7),
                       dict(held_fold=3), dict(version="old"), dict(keep=[False]*3)]:
            with self.assertRaises(ValueError):
                load(**change)

    def test_permutation_preserves_week_and_repeated_observation(self):
        rows = self.rows * 2
        wx = np.concatenate([self.met]*2)
        shuffled = permute_weather(rows, wx, 17)
        np.testing.assert_array_equal(shuffled[:9], shuffled[9:])
        self.assertFalse(np.array_equal(shuffled, wx))
        for i in range(3):
            self.assertEqual(sorted(map(tuple, shuffled[:,i])), sorted(map(tuple, wx[:,i])))

    def test_last_and_order_controls(self):
        def batch(name):
            dataset = Windows(self.rows, self.met, 1, 17, name)
            x, y = dataset.batch(range(9), torch.device("cpu"))
            self.assertIsNone(y)
            return x["patch"]
        last, history, shuffled = map(batch, ["last", "history", "order_shuffle"])
        torch.testing.assert_close(last, history[:, -1:])
        torch.testing.assert_close(last, shuffled[:, -1:])
        self.assertFalse(torch.equal(shuffled, history))

    def test_resume_identical(self):
        device = torch.device("cpu")
        ds = Windows(self.rows, self.met, 1, 17, "full", labels=fixtures(self.rows))
        held = Windows(samples(10), self.met, 1, 17, "full")
        args = dict(epochs=2, batch_size=4, lr=0.001, lock="test", resume=True)
        model = train(ds, self.p/"once", device, **args)
        train(ds, self.p/"resume", device, until=1, **args)
        resumed = train(ds, self.p/"resume", device, **args)
        for a,b in zip(model.parameters(), resumed.parameters()):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        prob, _ = predict(model, held, 4, device)
        np.testing.assert_allclose(prob.sum(-1), 1, atol=1e-6)
        with self.assertRaises(ValueError):
            train(ds, self.p/"resume", device, **dict(args, lock="different"))
        with self.assertRaises(ValueError):
            predict(model, ds, 4, device)

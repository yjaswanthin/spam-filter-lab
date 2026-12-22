import json
import unittest

import numpy as np
from sklearn.metrics import confusion_matrix

from spamfilter.data import DEFAULT_DATA, acquire, prepare, read_csv, verify
from spamfilter.model import WEB, Model
from spamfilter.train import metrics, split, sweep


class TrainingTests(unittest.TestCase):
    def test_duplicate_and_conflict_removal(self):
        docs, labels, stats = prepare([
            ("Plan attached", 0), ("PLAN ATTACHED!", 0), ("***", 0),
            ("Maybe", 1), ("maybe", 0), ("Maybe?", 1), ("Winner", 1),
        ])
        self.assertEqual(docs, ["plan attached", "winner"])
        self.assertEqual(labels, [0, 1])
        self.assertEqual(stats, {"raw": 7, "empty": 1, "duplicates": 1, "conflicting": 3, "retained": 2})

    def test_reject_changed_snapshot(self):
        with self.assertRaises(ValueError):
            verify(b"different dataset")

    def test_split_is_reproducible_and_disjoint(self):
        y = np.array([0, 1] * 50)
        indices = split(y)
        self.assertEqual(list(map(len, indices)), [60, 20, 20])
        np.testing.assert_array_equal(np.sort(np.concatenate(indices)), np.arange(len(y)))
        for a, b in zip(indices, split(y), strict=True):
            np.testing.assert_array_equal(a, b)
            self.assertEqual(y[a].sum(), len(a) / 2)

    def test_sweep_boundary(self):
        points = list(sweep(np.array([0, 1, 1, 0]), np.array([.1, .49, .5, .7])))
        self.assertEqual(len(points), 99)
        self.assertEqual(points[49], {"threshold": .5, **metrics(1, 1, 1, 1)})
        self.assertEqual(points[-1]["precision"], 0)

    def test_report_consistency(self):
        report = json.loads((WEB / "metrics.json").read_text())
        winner = max(report["trials"], key=lambda r: (r["f1"], r["precision"]))
        model = Model.load()
        self.assertEqual(winner["threshold"], model.threshold)
        self.assertEqual(winner["bigrams"], model.bigrams)
        self.assertEqual(winner["C"], report["model"]["C"])
        self.assertEqual(len(report["curve"]), 99)
        sample = report["splits"]["test"]
        for i, (t, tp, fp, fn, tn) in enumerate(report["curve"], 1):
            self.assertEqual(t, i / 100)
            self.assertEqual(tp + fn, sample["spam"])
            self.assertEqual(tn + fp, sample["ham"])
            if t == model.threshold:
                for key, value in metrics(tp, fp, fn, tn).items():
                    self.assertAlmostEqual(report["test"][key], value)

    @unittest.skipUnless(DEFAULT_DATA.exists(), "Run training first to check the original dataset")
    def test_recompute_all_held_out_counts(self):
        report = json.loads((WEB / "metrics.json").read_text())
        docs, labels, stats = prepare(read_csv(acquire()))
        self.assertEqual(stats, report["audit"])
        self.assertEqual(len(set(docs)), len(docs))
        y = np.array(labels)
        _, _, test = split(y)
        model = Model.load()
        scores = np.array([model.score(docs[i]) for i in test])
        for t, tp, fp, fn, tn in report["curve"]:
            actual = confusion_matrix(y[test], scores >= t)
            np.testing.assert_array_equal(actual, [[tn, fp], [fn, tp]])


if __name__ == "__main__":
    unittest.main()

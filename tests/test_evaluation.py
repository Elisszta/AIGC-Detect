import tempfile
import unittest
from pathlib import Path

import numpy as np

from track1.data import f1_metrics, read
from track1.evaluation import bootstrap, edit_distance, format_text, paired, slice_masks, thresholds
from track1.train import report


class Evaluation(unittest.TestCase):
    def test_fixed_quartiles_and_error_directions(self):
        train = [dict(text="a"*i, original="a"*i, label=0) for i in range(1, 9)]
        train.extend(dict(text=x, original="abcd", label=2) for x in ("abcd", "abcx", "abxx", "xxxx"))
        cuts = thresholds(train)
        self.assertEqual(cuts["length_chars"], [3.75, 5.25])
        self.assertTrue(0 < cuts["hlt_edit"][0] < cuts["hlt_edit"][1] < 1)
        rows = [dict(id=i, text=t, original=h, label=y, lang=l, cluster=str(i//2))
                for i, (t, h, y, l) in enumerate([("x", "x", 0, "ar"), ("z"*9, "a", 1, "de"),
                                                   ("same", "same", 2, "xx"), ("b"*10, "a"*10, 2, "zh")])]
        p = np.eye(3)[[2, 1, 0, 1]]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            result = report(folder, rows, p, slice_masks(rows, cuts), {"linear": ("runs/ref", bootstrap(rows, p))})
            self.assertEqual(read(folder / "metrics.json"), result)
            self.assertEqual([v["id"] for v in read(folder / "dev_predictions.json")], list(range(4)))
        self.assertEqual(result["train_quartiles"], cuts)
        self.assertEqual(result["errors"], {"HWT->HLT": 1, "HLT->HWT": 1, "HLT->LGT": 1})
        self.assertEqual(set(result["by_language"]), set("ar de en es fr pt ru zh unknown".split()))
        self.assertEqual(result["by_language"]["es"]["n"], 0)
        self.assertEqual(result["by_language"]["unknown"]["hlt_n"], 1)
        self.assertEqual(result["by_language"]["de"]["macro_f1"], 1/3)
        slices = result["slices"]
        self.assertEqual([slices[k]["n"] for k in ("short", "long", "light_hlt", "heavy_hlt")], [1, 2, 1, 1])
        self.assertEqual(slices["light_hlt"]["hlt_recall"], 0.)
        self.assertEqual(slices["light_hlt"]["errors"]["HLT->HWT"], 1)
        self.assertEqual(slices["heavy_hlt"]["errors"]["HLT->LGT"], 1)
        self.assertEqual(result["paired_by_cluster"]["linear"]["ci95"], [0., 0.])
        self.assertEqual(edit_distance(dict(text=" ", original="")), 0)
        self.assertEqual(edit_distance(dict(text="x", original="")), 1)
        self.assertEqual(edit_distance(dict(text="ba", original="ab")), .5)
        self.assertEqual(edit_distance(dict(text="Ａ   B", original="a b")), 0)

    def test_format_slice_uses_repredicted_labels(self):
        texts = ["  ＡＢ\tC\r\n •  Keep-Case", "  2)   **bold**", "*   短文", "a-b"]
        expected = ["AB C Keep-Case", "**bold**", "短文", "a-b"]
        self.assertEqual([format_text(t) for t in texts], expected)
        self.assertEqual([format_text(t) for t in expected], expected)
        rows = [dict(id=i, text=t, lang="unknown", label=y) for i, (t, y) in enumerate(zip(texts, (0, 1, 2, 2)))]
        seen = []

        def infer(items):
            seen.extend((r["id"], r["text"]) for r in items)
            return np.eye(3)[[1, 1, 2, 2]]

        with tempfile.TemporaryDirectory() as tmp:
            result = report(Path(tmp), rows, np.eye(3)[[0, 1, 0, 2]], format_predict=infer)
            transformed = read(Path(tmp) / "dev_format_predictions.json")
        self.assertEqual(seen, list(enumerate(expected)))
        self.assertEqual([r["text"] for r in rows], texts)
        self.assertEqual(np.argmax([r["p"] for r in transformed], axis=1).tolist(), [1, 1, 2, 2])
        fmt = result["slices"]["format_normalized"]
        self.assertAlmostEqual(fmt["macro_f1"], (0 + 2/3 + 1)/3)
        self.assertEqual((fmt["n"], fmt["label_flips"], fmt["label_flip_rate"]), (4, 2, .5))

    def test_paired_cluster_resampling_matches_row_expansion(self):
        y = np.array([0, 1, 2, 1, 2, 2, 0])
        groups = np.array(["a"] * 4 + ["b"] * 2 + ["c"])
        rows = [dict(cluster=g, label=i) for g, i in zip(groups, y)]
        a, b = np.array([0, 1, 2, 1, 0, 0, 0]), np.array([2, 0, 1, 0, 2, 2, 0])
        actual = paired(rows, np.eye(3)[a], np.eye(3)[b], seed=9)
        rng = np.random.default_rng(9)
        values = []
        for _ in range(1000):
            idx = np.concatenate([np.flatnonzero(groups == g) for g in rng.choice(["a", "b", "c"], 3)])
            values.append(f1_metrics(y[idx], a[idx])["macro_f1"] - f1_metrics(y[idx], b[idx])["macro_f1"])
        np.testing.assert_allclose(actual["ci95"], np.quantile(values, [.025, .975]))
        self.assertAlmostEqual(actual["delta"], f1_metrics(y, a)["macro_f1"] - f1_metrics(y, b)["macro_f1"])
        reverse = paired(rows, np.eye(3)[b], np.eye(3)[a], seed=9)
        np.testing.assert_allclose(reverse["ci95"], -np.array(actual["ci95"])[::-1])

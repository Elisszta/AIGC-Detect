import copy
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from research import eval_ru_es_panel as panel


class KeyedPanelReplayTest(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(engine=engine, target_lang=lang, source_id=f"id-{label}", label=label,
                 source_cluster_id=f"cluster-{label}")
            for lang in ("es", "ru") for engine in ("engine-A", "engine-B") for label in range(3)
        ]
        predictions = [0, 1, 2, 0, 2, 2, 1, 1, 2, 0, 1, 0]
        self.probs = (.1 + .7 * np.eye(3)[predictions]).tolist()
        self.saved = panel.keyed_probabilities(self.rows, self.probs, "example-run-hash")

    def test_reverse_language_blocks_and_shuffle_rows(self):
        original = panel.panel_metrics(self.rows, {"candidate": np.array(self.probs)}, draws=50)
        rng = random.Random(41)
        rng.shuffle(self.saved["records"])
        reversed_blocks = self.rows[6:] + self.rows[:6]
        shuffled = rng.sample(self.rows, k=len(self.rows))
        for rows in (reversed_blocks, shuffled):
            with self.subTest(keys=[panel.row_key(row) for row in rows]):
                aligned = panel.align_probabilities(rows, self.saved)
                self.assertEqual(panel.panel_metrics(rows, {"candidate": aligned}, draws=50), original)
        self.assertNotEqual(self.saved["ordered_panel_sha256"], panel.panel_sha256(reversed_blocks))

    def test_reject_duplicate_missing_and_wrong_class_order(self):
        duplicate = copy.deepcopy(self.saved)
        duplicate["records"][-1] = duplicate["records"][0]
        missing = copy.deepcopy(self.saved)
        missing["records"].pop()
        wrong_classes = dict(self.saved, class_order=[2, 1, 0])
        for saved, message in ((duplicate, "重复"), (missing, "缺少"), (wrong_classes, "类别顺序")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                panel.align_probabilities(self.rows, saved)

    def test_bare_array_requires_matching_order_manifest(self):
        with self.assertRaisesRegex(ValueError, "顺序清单"):
            panel.align_probabilities(self.rows, self.probs)
        manifest = panel.order_manifest(self.rows, self.probs, "example-run-hash")
        np.testing.assert_array_equal(panel.align_probabilities(self.rows[::-1], self.probs, manifest),
                                      np.array(self.probs[::-1]))
        with self.assertRaisesRegex(ValueError, "概率数组.*指纹"):
            panel.align_probabilities(self.rows, self.probs[::-1], manifest)
        wrong_order = dict(manifest, ordered_keys=manifest["ordered_keys"][::-1])
        with self.assertRaisesRegex(ValueError, "有序面板指纹"):
            panel.align_probabilities(self.rows, self.probs, wrong_order)

    def test_reject_wrong_engine_and_source_cluster(self):
        for field, value, message in (("engine", "engine-C", "未知键"),
                                      ("source_cluster_id", "other", "来源簇不一致")):
            saved = copy.deepcopy(self.saved)
            saved["records"][0][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                panel.align_probabilities(self.rows, saved)

    def test_inference_export_can_replay_two_arbitrary_aliases(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "work"
            paths = [Path(tmp) / name for name in ("model-a", "model-b")]
            for path in paths:
                panel.write(path / "config.json", dict(family="example"))
            rows = [dict(row, text="例文") for row in self.rows]
            panel_path, reverse_path, saved_path, output = (work / name for name in
                                                           ("panel.json", "reverse.json", "saved.json", "replay.json"))
            panel.write(panel_path, rows)
            panel.write(reverse_path, rows[::-1])
            with patch.object(panel, "predict_run", side_effect=[self.probs, self.probs[::-1]]):
                panel.main(["--work", str(work), "--panel-json", str(panel_path), "--run-dirs",
                            f"candidate-v4={paths[0]}", f"candidate-v35={paths[1]}", "--output", str(saved_path)])
            panel.main(["replay", "--panel-json", str(reverse_path), "--member", "candidate-v4", str(saved_path),
                        "--member", "candidate-v35", str(saved_path), "--blend",
                        "half-and-half", "candidate-v4=50", "candidate-v35=50", "--draws", "1000",
                        "--output", str(output)])
            export, replay = panel.read(saved_path), panel.read(output)
        pooled = replay["populations"]["pooled"]
        for name in ("candidate-v4", "candidate-v35"):
            self.assertEqual(pooled[name]["confusion"], export["results"][name]["pooled"]["confusion"])
            self.assertEqual(replay["metadata"]["sources"][name]["run_hash"],
                             export["results"][name]["keyed_probabilities"]["run_hash"])
        expected = panel.population_metrics(self.rows, {"average": np.mean([self.probs, self.probs[::-1]], axis=0)})
        self.assertEqual(pooled["half-and-half"]["confusion"], expected["average"]["confusion"])


if __name__ == "__main__":
    unittest.main()

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from research import eval_ru_es_panel as panel
from track1.data import digest, read, write


class RuEsPanelTest(unittest.TestCase):
    def test_single_text_cli_blends_and_cluster_pairing(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp).resolve()
            rows = [
                dict(id=f"{cluster}/{label}", label=label, lang=lang, text=f"{lang} {cluster} {label}",
                     parent_group_id=cluster, source_cluster_id=cluster)
                for lang in ("ru", "es") for cluster in ("a", "b") for label in range(3)
            ]
            paths = [work / f"{lang}.json" for lang in ("ru", "es")]
            for path in paths:
                write(path, [row for row in rows if row["lang"] == path.stem])
            design = work / "aug/ru_es_design_sources.json"
            write(design, rows[:6])
            write(design.parent / "manifest_summary.json",
                  dict(partition="train", split_sha256="base",
                       manifests=dict(design=dict(file=design.name, sha256=digest(design)))))

            folders = {}
            for family, alias in panel.FAMILIES.items():
                folder = work / "runs" / alias
                candidate = "lexical-context" if alias == "L" else f"{family}-B"
                write(folder / "config.json",
                      dict(family=family, candidate=candidate, split="base" if alias in ("Q", "B") else alias))
                folders[alias] = folder
            train = work / "m-train-sources.json"
            write(train, [dict(parent_group_id="other", source_cluster_id="other")])

            # 用与 CLI 不同的成员顺序验证 Wave 4 权重按 run 身份对齐。
            wave4 = work / "wave4.json"
            write(wave4, dict(ensemble=dict(
                members=[dict(run="runs/B", config_sha256=digest(folders["B"] / "config.json")),
                         dict(run="runs/Q")],
                weights=[.25, .75], temperatures=[2., 1.], bias=[.1, -.2, 0.], method="calibrated_oof",
            )))
            output = work / "out.json"
            probs_by_label = np.array([[.8, .1, .1], [.1, .8, .1], [.1, .1, .8]])

            def neural(folder, inputs, device, *, single):
                self.assertTrue(single)
                self.assertEqual(inputs, [dict(text=row["text"], lang=row["lang"]) for row in rows])
                result = []
                for row, model_input in zip(rows, inputs, strict=True):
                    label = row["label"]
                    if label == 2 and (folder.name, model_input["lang"]) in (("Q", "es"), ("B", "ru")):
                        label = 0
                    result.append(probs_by_label[label])
                return np.array(result)

            def lexical(model, texts):
                self.assertEqual(len(texts), 1)
                return probs_by_label[[int(texts[0][-1])]]

            with (patch.object(panel, "predict_rows", side_effect=neural) as predict,
                  patch.object(panel.lexical, "load_weights", return_value={"config": {"candidate": "lexical-context"}})
                  as load, patch("track1.context_stack.predict_batch", side_effect=lexical) as predict_lexical):
                panel.main(["--work", str(work), "--panel-json", *map(str, paths), "--run-dirs",
                            "runs/Q", "runs/B", "runs/M", "runs/L", "--train-sources", "runs/M", str(train),
                            "--wave4", str(wave4), "--output", str(output)])
            self.assertEqual(predict.call_count, 3)
            load.assert_called_once_with(folders["L"] / "lexical.joblib")
            self.assertEqual([call.args[1] for call in predict_lexical.call_args_list], [[r["text"]] for r in rows])
            report = read(output)

        self.assertEqual([(r["lang"], r["id"]) for r in report["rows"]], [(r["lang"], r["id"]) for r in rows])
        runs = report["metadata"]["runs"]
        self.assertTrue(runs["Q"]["source_parents_in_training"])
        self.assertEqual(runs["Q"]["overlapping_source_clusters"], 2)
        self.assertEqual(runs["Q"]["evaluation_scope"], "directional_stress_test")
        self.assertFalse(runs["M"]["source_parents_in_training"])
        self.assertEqual(runs["M"]["evaluation_scope"], "panel_excluded")
        self.assertIsNone(runs["L"]["source_parents_in_training"])
        self.assertEqual(runs["L"]["evaluation_scope"], "unknown")

        results = report["results"]
        self.assertEqual(set(results), {"Q", "B", "M", "L", "QB", "QL", "QBM", "QBML", "wave4"})
        probabilities = {name: np.array(result["probabilities"]) for name, result in results.items()}
        for name in ("QB", "QL", "QBM", "QBML"):
            np.testing.assert_allclose(probabilities[name], np.mean([probabilities[m] for m in name], axis=0))
        adjusted_b = np.sqrt(probabilities["B"][2])
        adjusted_b /= adjusted_b.sum()
        expected = (.25 * adjusted_b + .75 * probabilities["Q"][2]) * np.exp([.1, -.2, 0.])
        np.testing.assert_allclose(probabilities["wave4"][2], expected / expected.sum())

        q = results["Q"]["pooled"]
        self.assertAlmostEqual(q["macro_f1"], 37 / 45)
        np.testing.assert_allclose(q["class_f1"], [.8, 1, 2 / 3])
        self.assertEqual(q["hlt_recall"], .5)
        self.assertEqual(q["confusion"], [[4, 0, 0], [0, 4, 0], [2, 0, 2]])
        self.assertEqual(q["paired_by_cluster"]["B"], dict(delta=0., ci95=[0., 0.]))
        self.assertEqual(results["Q"]["by_language"]["ru"]["hlt_recall"], 1.)
        self.assertEqual(results["Q"]["by_language"]["es"]["hlt_recall"], 0.)
        self.assertGreater(results["Q"]["by_language"]["ru"]["paired_by_cluster"]["B"]["ci95"][0], 0.)

    def test_rejects_duplicate_within_language(self):
        row = dict(id="a", label=0, lang="ru", text="текст", source_cluster_id="a")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "panel.json"
            write(path, [row, row])
            with self.assertRaisesRegex(ValueError, "重复"):
                panel.load_panel([path])


if __name__ == "__main__":
    unittest.main()

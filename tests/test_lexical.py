import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from track1 import lexical
from track1.__main__ import main
from track1.data import FIELDS, dataset, digest, read, write
from track1.ensemble import mix
from track1.evaluation import evaluate, format_metrics, format_text, paired, slice_masks, thresholds
from track1.experiment import blind, train_suite
from track1.freeze import freeze, frozen, predict_target
from track1.runs import completed, weight_file
from track1.smoke import tiny_models
from track1.train import predict_rows

CPU = torch.device("cpu")


class LexicalCandidates(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.source, self.split = self.work / "raw/train.json", self.work / "split.json"
        groups, assignments = [], {}
        for i in range(38):
            gid = f"doc-{i}"
            phase = "train" if i < 28 else "dev" if i < 36 else "blind"
            tag = f"{phase}word {i} "
            texts = [f"my draft — {tag}好？", f"{tag} Generated fluent prose. " * 3,
                     f"＊  **{tag}修订稿**\n\n-  edited،  رقم"]
            groups.append(dict(group_id=gid, **dict(zip(FIELDS, texts))))
            assignments[gid] = [phase, ("zh", "en")[i % 2], f"{phase}-{i // 2}"]
        write(self.source, groups)
        write(self.split, dict(source_sha256=digest(self.source), groups=assignments))
        self.train = dataset(self.source, self.split, "train")
        self.dev = dataset(self.source, self.split, "dev")

    def cli(self, *args):
        with patch.object(sys, "argv", ["track1", *map(str, args), "--work", str(self.work)]), redirect_stdout(StringIO()):
            main()

    def train_cpu(self, *names):
        with patch("track1.__main__.sources", return_value=(self.source, self.split)):
            self.cli("run", "--models", *names)
        return {r["candidate"]: self.work / r["dir"] for r in read(self.work / "comparison.json")["runs"]}

    def test_train_df_sublinear_tf_and_empty_word_channel(self):
        texts = ["x x y", "x y", "x y", "x", "z z z"]
        vector = lexical.VECTORS[1]
        matrix, (columns, idf) = lexical.fit_channel(texts, vector, 3)
        x, y = (vector.transform([word]).indices.item() for word in ("x", "y"))
        xy, = set(vector.transform(["x y"]).indices) - {x, y}
        indices = columns[[x, y, xy]]
        self.assertEqual(sorted(indices), [0, 1, 2])
        expected_idf = 1 + np.log([6 / 5, 6 / 4, 6 / 4])
        np.testing.assert_allclose(idf[indices], expected_idf)
        first = expected_idf * [1 + np.log(2), 1., 1.]
        np.testing.assert_allclose(matrix.toarray()[0, indices], first / np.linalg.norm(first))
        self.assertEqual(matrix[-1].nnz, 0)

        punct = ["!!!!"] * 4
        char, _ = lexical.fit_channel(punct, lexical.VECTORS[0], 4)
        word, _ = lexical.fit_channel(punct, vector, 3)
        self.assertEqual(word.shape, (4, 0))
        np.testing.assert_allclose(lexical.combine(char, word).toarray(), char.toarray())

    def test_training_reports_cache_and_frozen_predictions(self):
        self.train_cpu("linear")
        runs = self.train_cpu("lexical", "lexical-style")
        linear_probs = predict_rows(runs["linear"], self.dev, CPU)
        cuts = slice_masks(self.dev, thresholds(self.train))
        normalized = [dict(r, text=format_text(r["text"])) for r in self.dev]
        with patch.object(lexical, "fit", side_effect=AssertionError("重复训练")), patch.object(
                lexical, "predict", side_effect=AssertionError("重复预测")):
            self.assertEqual(self.train_cpu("lexical", "lexical-style"), runs)

        texts = ["", "？\n", self.dev[0]["text"], self.dev[1]["text"], self.dev[2]["text"],
                 "稿子 " * 1500 + "my draft " * 100, "稿子 " * 1500 + "Generated " * 100]
        rows = [dict(text=text) for text in texts]
        # 同一篇落在不同批次、不同位置，也可携带不同元数据。
        indices = np.random.default_rng(17).integers(len(rows), size=lexical.BATCH_SIZE + 13)
        mixed = [dict(rows[j], id=i, lang="ar", group=j, original="other", label=2) for i, j in enumerate(indices)]
        predictions = {}
        for name in ("lexical", "lexical-style"):
            with self.subTest(candidate=name):
                folder = runs[name]
                run = completed(self.work, folder, self.dev, digest(self.split))
                scores = read(folder / "metrics.json")
                expected = evaluate(self.dev, run.probs, cuts)
                self.assertEqual(scores["by_language"], expected["by_language"])
                self.assertEqual(scores["train_quartiles"], cuts[0])
                for key, report in expected["slices"].items():
                    self.assertEqual(scores["slices"][key], report)
                np.testing.assert_array_equal(run.normalized, predict_rows(folder, normalized, CPU))
                self.assertEqual(scores["slices"]["format_normalized"], format_metrics(self.dev, run.probs, run.normalized))
                self.assertEqual(scores["paired_by_cluster"]["linear"],
                                 dict(run=str(runs["linear"].relative_to(self.work)), **paired(self.dev, run.probs, linear_probs)))
                state = joblib.load(weight_file(folder, run.cfg))
                self.assertEqual("style" in state, name == "lexical-style")
                # 这个词出现在每篇开发文档里，训练 IDF 仍须将该桶排除。
                dev_bucket = lexical.VECTORS[1].transform(["devword"]).indices.item()
                self.assertEqual(state["word"][0][dev_bucket], -1)
                target, fp = freeze(self.work, run_dir=folder, device=CPU)
                self.assertEqual(fp["model"], name)
                self.assertEqual(fp["weights_sha256"], scores["weights_sha256"])
                self.assertEqual(fp["inference"]["style_weight"], .35 if name == "lexical-style" else 0.)
                single = np.vstack([predict_target(self.work, target, [r], CPU) for r in rows])
                predictions[name] = single
                self.assertFalse(np.array_equal(single[-2], single[-1]))
                np.testing.assert_array_equal(predict_target(self.work, target, mixed, CPU), single[indices])
                np.testing.assert_array_equal(predict_target(self.work, target, [], CPU), np.empty((0, 3)))
                if name == "lexical-style":
                    with threadpool_limits(limits=1):
                        style_probs = state["style"].predict_proba(np.asarray([lexical.style(t) for t in texts], np.float32))
                    self.assertGreater(np.ptp(style_probs[:, 0]), .1)
                    np.testing.assert_allclose(single, .65 * predictions["lexical"].astype(np.float32) + .35 * style_probs,
                                               rtol=1e-7, atol=1e-9)
                    self.assertEqual(blind(self.work, CPU)["frozen"], fp)
                else:
                    (self.work / "freeze.json").unlink()

    def test_corrupt_weights_are_rejected_and_retrained(self):
        runs = self.train_cpu("lexical", "lexical-style")
        for name, folder in runs.items():
            cfg = read(folder / "config.json")
            path = weight_file(folder, cfg)
            original = path.read_bytes()
            scores = read(folder / "metrics.json")

            def check():
                return completed(self.work, folder, self.dev, digest(self.split))

            path.write_bytes(original + b"changed")
            with self.assertRaisesRegex(ValueError, "指纹"):
                check()
            path.write_bytes(original)
            cases = ["columns", "idf", "coef", "classes", "style"] if name == "lexical" else ["missing", "tree", "leaf"]
            for case in cases:
                model = joblib.load(path)
                if case == "columns":
                    model["char"][0][model["char"][0].argmax()] += 1
                elif case == "idf":
                    model["word"][1][0] = np.nan
                elif case == "coef":
                    model["logistic"].coef_ = model["logistic"].coef_[:, :-1]
                elif case == "classes":
                    model["logistic"].classes_ = np.array([2, 1, 0])
                elif case == "style":
                    model["style"] = None
                elif case == "missing":
                    del model["style"]
                elif case == "tree":
                    model["style"]._predictors[0].pop()
                elif case == "leaf":
                    model["style"]._predictors[-1][-1].nodes["value"][-1] = np.nan
                joblib.dump(model, path)
                write(folder / "metrics.json", dict(scores, weights_sha256=digest(path)))
                with self.subTest(candidate=name, case=case), self.assertRaisesRegex(ValueError, "权重"):
                    check()
                path.write_bytes(original)
            write(folder / "metrics.json", scores)
            check()

        bad = weight_file(runs["lexical-style"], read(runs["lexical-style"] / "config.json"))
        bad.write_bytes(b"broken joblib")
        with patch.object(lexical, "fit", wraps=lexical.fit) as fit:
            self.train_cpu("lexical", "lexical-style")
        self.assertEqual([c.args[2]["candidate"] for c in fit.call_args_list], ["lexical-style"])
        completed(self.work, runs["lexical-style"], self.dev, digest(self.split))

    def test_all_four_fingerprints_required_for_lexical_runs(self):
        for name, folder in self.train_cpu("lexical", "lexical-style").items():
            metrics = folder / "metrics.json"
            scores = read(metrics)
            for key in ("weights_sha256", "config_sha256", "dev_sha256", "format_sha256"):
                missing = scores.copy()
                del missing[key]
                records = [missing] + [scores | {key: value} for value in ("", " ", None, 41)]
                for record in records:
                    write(metrics, record)
                    with self.subTest(candidate=name, key=key, value=record.get(key)), self.assertRaisesRegex(ValueError, key):
                        completed(self.work, folder, self.dev, digest(self.split))

            path = folder / "lexical.joblib"
            with path.open("ab") as stream:
                stream.write(b"garbage")
            write(metrics, {"macro_f1": scores["macro_f1"]})
            with self.assertRaisesRegex(ValueError, "指纹"):
                freeze(self.work, run_dir=folder, device=CPU)
            self.assertFalse((self.work / "freeze.json").exists())

    def test_rehashed_trailing_bytes_and_finite_overflow(self):
        for name, folder in self.train_cpu("lexical", "lexical-style").items():
            path = folder / "lexical.joblib"
            scores = read(folder / "metrics.json")
            model = joblib.load(path)
            with path.open("ab") as stream:
                stream.write(b"trailing garbage.")
            write(folder / "metrics.json", dict(scores, weights_sha256=digest(path)))
            with self.subTest(candidate=name, case="trailing"), self.assertRaisesRegex(ValueError, "尾随"):
                completed(self.work, folder, self.dev, digest(self.split))

            coef = model["logistic"].coef_
            model["logistic"].coef_ = np.full_like(coef, np.finfo(coef.dtype).max)
            self.assertTrue(np.isfinite(model["logistic"].coef_).all())
            joblib.dump(model, path)
            write(folder / "metrics.json", dict(scores, weights_sha256=digest(path)))
            with self.subTest(candidate=name, case="overflow"), self.assertRaisesRegex(ValueError, "溢出|概率"):
                completed(self.work, folder, self.dev, digest(self.split))
            with self.subTest(candidate=name, case="predict"), self.assertRaisesRegex(ValueError, "溢出|概率"):
                predict_rows(folder, self.dev[:1], CPU)
            if name == "lexical-style":
                model["logistic"].coef_ = coef
                for trees in model["style"]._predictors[:2]:
                    trees[0].nodes["value"].fill(np.finfo(np.float64).max)
                joblib.dump(model, path)
                write(folder / "metrics.json", dict(scores, weights_sha256=digest(path)))
                # 每个节点仍有限，只有经过实际的加法推理才会暴露溢出。
                with np.errstate(over="ignore"), self.assertRaisesRegex(ValueError, "溢出|概率"):
                    completed(self.work, folder, self.dev, digest(self.split))

    def test_ensemble_with_linear_and_neural_model(self):
        models = tiny_models(self.work, ["my", "draft", "Generated", "edited"])
        args = SimpleNamespace(models=["linear", "lexical", "lexical-style", "xlm-A"], seeds=[41],
                               epochs=1, tokens=12, batch=8, accum=1, save_steps=100)
        train_suite(self.work, self.source, self.split, args, CPU, models=models, quantized=False)
        dirs = [r["dir"] for r in read(self.work / "comparison.json")["runs"]]
        self.cli("ensemble", "--run-dirs", *dirs, "--folds", 2)
        self.cli("freeze", "--ensemble", self.work / "ensemble.json")
        target, fp = frozen(self.work, device=CPU)
        self.assertEqual({m["model"] for m in fp["members"]}, {"linear", "lexical", "lexical-style", models["xlm"][0]})
        self.assertEqual(blind(self.work, CPU)["frozen"], fp)
        order = [4, 2, 5, 0, 3, 1]
        rows = [dict(text=r["text"], id=str(i) if i % 2 else i) for i, r in enumerate(self.dev[:6])]
        members = [predict_rows(self.work / m["run"], rows, CPU, single=True) for m in target["members"]]
        # 开发 JSON 反序列化为 float64，词法成员在线返回 float32。温度校准必须逐项相同。
        params = [.25] * 4, [.75] * 4
        np.testing.assert_array_equal(mix(members, *params), mix([p.astype(float) for p in members], *params))
        expected = mix(members, target["weights"], target["temperatures"])
        p = predict_target(self.work, target, rows, CPU)
        np.testing.assert_allclose(p, expected, atol=1e-14, rtol=0)
        shuffled = [rows[i] for i in order]
        np.testing.assert_array_equal(p[order], predict_target(self.work, target, shuffled, CPU))
        for i, row in enumerate(rows):
            np.testing.assert_array_equal(p[i:i + 1], predict_target(self.work, target, [row], CPU))
        input_path, output = self.work / "input.json", self.work / "out.json"
        write(input_path, shuffled)
        self.cli("predict", "--input", input_path, "--output", output)
        self.assertEqual(read(output), [dict(id=rows[i]["id"], label=int(p[i].argmax())) for i in order])

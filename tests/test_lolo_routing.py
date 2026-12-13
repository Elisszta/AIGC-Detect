import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import numpy as np

from research import lolo_routing as lolo


class LoloWorkspaceTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.groups = {
            "train-en": ["train", "en", "en-source"],
            "train-pt": ["train", "pt", "pt-source"],
            "train-pt-neighbor": ["train", "de", "pt-source"],
            "train-ar": ["train", "ar", "ar-source"],
            "train-ar-neighbor": ["train", "fr", "ar-source"],
            "dev-pt-1": ["dev", "pt", "dev-pt-shared"],
            "dev-pt-2": ["dev", "pt", "dev-pt-shared"],
            "dev-pt-3": ["dev", "pt", "dev-pt-other"],
            "dev-fr-neighbor": ["dev", "fr", "dev-pt-shared"],
            "dev-ar-1": ["dev", "ar", "dev-ar-shared"],
            "dev-ar-2": ["dev", "ar", "dev-ar-shared"],
            "sealed-group": ["blind", "ar", "sealed-cluster"],
        }
        self.source_sha = lolo.sha256(b"sealed official source placeholder")
        self.parent = self.work / "split.json"
        self.official_blob = self.write_split()
        trusted_split = patch.object(lolo, "OFFICIAL_SPLIT_SHA256", lolo.sha256(self.official_blob))
        trusted_split.start()
        self.addCleanup(trusted_split.stop)

    def write_split(self):
        blob = lolo.json_bytes(dict(source_sha256=self.source_sha, groups=self.groups))
        self.parent.write_bytes(blob)
        return blob

    def prepared(self, lang):
        path = lolo.prepare_lolo(self.work, lang)
        selection = json.loads((path.parent / "split.json").read_bytes())["groups"]
        return selection, json.loads(path.read_bytes())

    def test_evaluate_48h_cli_accepts_explicit_prediction_files_without_model_runs(self):
        argv = ["lolo_routing", "evaluate-48h", "--stage", "full", "--work", str(self.work)]
        for lang in lolo.LANGUAGES:
            lolo.prepare_lolo(self.work, lang)
            _, panels, _ = lolo.native_partition(self.work, *lolo.official_train_dev(self.work), lang)
            for model in lolo.NATIVE_MODELS:
                for panel, groups in panels.items():
                    path = self.work / f"{lang}-{model}-{panel}.json"
                    records = []
                    hlt = [1., 0., 0.] if model == "Q4" else [.1, 0., .9]
                    for id_, label, _ in lolo.native_examples(groups):
                        p = hlt if label == 2 else np.eye(3)[label].tolist()
                        records.append(dict(id=id_, p=p))
                    path.write_bytes(lolo.json_bytes(records))
                    argv.extend(["--predictions", lang, model, panel, str(path)])

        output = io.StringIO()
        with (patch("sys.argv", argv), redirect_stdout(output),
              patch.object(lolo, "read_native_run", side_effect=AssertionError("显式预测不应读取模型目录"))):
            lolo.main()
        report = json.loads(output.getvalue())
        self.assertEqual(report["decision"], "ACCEPT")
        self.assertEqual(report["prediction_source"], "explicit_overrides")
        self.assertNotIn("complete_models", report["checks"])
        self.assertEqual(report["pooled_excluded_train_lgt_f1"], {"G": 1., "R": 1.})
        self.assertEqual(report["pooled_dev_lgt_f1"], {"G": 1., "R": 1.})
        output = io.StringIO()
        with (patch("sys.argv", argv), redirect_stdout(output),
              patch.object(lolo, "OFFICIAL_SOURCE_SHA256", self.source_sha)):
            lolo.main()
        report = json.loads(output.getvalue())
        self.assertEqual(report["decision"], "REJECT")
        self.assertFalse(report["checks"]["complete_models"])

    def test_both_holdouts_exclude_entire_clusters_and_keep_triplets(self):
        for lang, other, dev_groups, dev_clusters in (("pt", "ar", 3, 2), ("ar", "pt", 2, 1)):
            with self.subTest(lang=lang):
                selection, report = self.prepared(lang)
                self.assertEqual({gid for gid, row in selection.items() if row[0] == "train"},
                                 {"train-en", f"train-{other}", f"train-{other}-neighbor"})
                self.assertEqual({gid for gid, row in selection.items() if row[0] == "dev"},
                                 {f"dev-{lang}-{i + 1}" for i in range(dev_groups)})
                self.assertEqual(report["counts"]["train"],
                                 dict(groups=3, clusters=2, class_counts=dict.fromkeys(lolo.CLASSES, 3)))
                self.assertEqual(report["counts"]["excluded_train"],
                                 dict(groups=2, clusters=1, class_counts=dict.fromkeys(lolo.CLASSES, 2)))
                self.assertEqual(report["counts"]["dev"], dict(groups=dev_groups, clusters=dev_clusters,
                                 class_counts=dict.fromkeys(lolo.CLASSES, dev_groups)))
                self.assertEqual(report["cluster_overlap"], {"train/dev": 0, "train/blind": 0, "train/holdout_lang": 0})
                self.assertEqual(report["official_source_sha256"], self.source_sha)
                self.assertEqual(report["official_split_sha256"], lolo.sha256(self.official_blob))
                blob = (self.work / f"lolo_{lang}" / "split.json").read_bytes()
                self.assertEqual(report["lolo_split_sha256"], lolo.sha256(blob))
                self.assertEqual(lolo.dev_examples(selection), [
                    (f"{gid}/{label}", label, self.groups[gid][2])
                    for gid in sorted(selection) if selection[gid][0] == "dev" for label in range(3)
                ])
        self.assertEqual(self.parent.read_bytes(), self.official_blob)

    def test_prepare_opens_only_split_metadata_and_decodes_only_train_dev_entries(self):
        original_read = Path.read_bytes
        original_decode = json.loads

        def read_only_metadata(path):
            self.assertTrue(path == self.parent or path.parent == self.work / "lolo_pt", path)
            return original_read(path)

        def decode_only_train_dev(blob):
            self.assertNotIn(b"sealed", blob)
            return original_decode(blob)

        with (
            patch.object(Path, "read_bytes", read_only_metadata),
            patch.object(lolo.json, "loads", side_effect=decode_only_train_dev),
        ):
            lolo.prepare_lolo(self.work, "pt")

    def test_parent_fingerprint_required_and_overlap_rejected(self):
        self.groups["sealed-group"][2] = "en-source"
        self.write_split()
        with patch.object(lolo.json, "loads", side_effect=AssertionError("禁止解码未经核验的索引")):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                lolo.prepare_lolo(self.work, "pt")
        self.assertFalse((self.work / "lolo_pt").exists())
        self.groups["dev-pt-1"][2] = "en-source"
        with patch.object(lolo, "OFFICIAL_SPLIT_SHA256", lolo.sha256(self.write_split())):
            with self.assertRaisesRegex(ValueError, "来源簇存在重叠"):
                lolo.prepare_lolo(self.work, "pt")

    def test_prepare_is_idempotent_and_detects_tampering(self):
        manifest = lolo.prepare_lolo(self.work, "pt")
        before = manifest.stat().st_mtime_ns
        self.assertEqual(lolo.prepare_lolo(self.work, "pt"), manifest)
        self.assertEqual(manifest.stat().st_mtime_ns, before)
        manifest.write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "产物"):
            lolo.prepare_lolo(self.work, "pt")
        self.assertEqual(manifest.read_bytes(), b"{}")
        with self.assertRaisesRegex(ValueError, "产物"):
            lolo.evaluate_lolo(self.work, {"pt": {}})

    def write_predictions(self, lang):
        selection, manifest = self.prepared(lang)
        paths = {}
        for model, hlt_probs in (("Q35_lolo", [.39, .02, .59]), ("B_lolo", [.97, .02, .01]),
                                 ("Q4_lolo", [.05, .02, .93])):
            vectors = [[.9, .05, .05], [.05, .9, .05], hlt_probs]
            records = [dict(id=id_, p=vectors[y]) for id_, y, _ in reversed(lolo.dev_examples(selection))]
            saved = records if model != "Q4_lolo" else dict(records=records, augmentation=False,
                      training_split_sha256=manifest["lolo_split_sha256"], class_order=list(lolo.CLASSES))
            path = self.work / f"{lang}-{model}.json"
            path.write_bytes(lolo.json_bytes(saved))
            paths[model] = path
        return paths

    def test_cli_evaluates_two_languages_and_distinct_fixed_routes(self):
        argv = ["lolo_routing", "evaluate-lolo", "--work", str(self.work)]
        paths_by_lang = {}
        for lang in lolo.LANGUAGES:
            paths_by_lang[lang] = self.write_predictions(lang)
            for model, path in paths_by_lang[lang].items():
                argv.extend(["--predictions", lang, model, str(path)])
        output = io.StringIO()
        with patch("sys.argv", argv), redirect_stdout(output):
            lolo.main()
        report = json.loads(output.getvalue())
        self.assertEqual(report["bootstrap"], dict(draws=20_000, seed=41, unit="source_cluster", paired=True))
        self.assertEqual(report["astra_gate"]["route_q4_q35_b"]["verdict"], "pass")
        self.assertEqual(report["astra_gate"]["route_q4_b"]["verdict"], "fail")
        self.assertEqual(report["astra_gate"]["route_q4_b"]["mean_delta"], 0)
        for lang, n in (("pt", 3), ("ar", 2)):
            with self.subTest(lang=lang):
                result = report["by_language"][lang]
                self.assertEqual(result["recipes"]["global"]["confusion"], [[n, 0, 0], [0, n, 0], [n, 0, 0]])
                self.assertEqual(result["recipes"]["global"]["class_f1"], {"HWT": 2/3, "LGT": 1., "HLT": 0.})
                self.assertEqual(result["recipes"]["global"]["hlt_recall"], 0.)
                self.assertAlmostEqual(result["recipes"]["global"]["macro_f1"], 5/9)
                self.assertEqual(result["recipes"]["route_q4_q35_b"]["hlt_recall"], 1.)
                self.assertEqual(result["candidates"]["Q4_lolo"]["macro_f1"], 1.)
                comparison = result["paired_vs_global"]["route_q4_q35_b"]
                self.assertAlmostEqual(comparison["delta"], 4/9)
                np.testing.assert_allclose(comparison["ci95"], [4/9, 4/9])
                self.assertEqual(result["paired_vs_global"]["route_q4_b"]["ci95"], [0., 0.])
                self.assertEqual(result["inputs"]["Q4_lolo"]["sha256"],
                                 lolo.sha256(paths_by_lang[lang]["Q4_lolo"].read_bytes()))

    def test_one_language_reports_scores_and_an_incomplete_gate(self):
        report = lolo.evaluate_lolo(self.work, {"pt": self.write_predictions("pt")})
        self.assertEqual(set(report["by_language"]), {"pt"})
        self.assertEqual(report["astra_gate"]["route_q4_q35_b"],
                         dict(verdict="incomplete", delta_by_language={"pt": 4/9}, mean_delta=None))

    def test_probability_validation(self):
        records = [dict(id="doc/0", p=[.2, .3, .5]), dict(id="doc/1", p=[.1, .8, .1])]
        path = self.work / "predictions.json"
        for bad, reason in (
            (records[:1], "缺少"),
            ([records[0], records[0]], "重复"),
            ([records[0], dict(records[1], id="outside/1")], "切片外"),
            ([dict(records[0], p=[1, 1, 0]), records[1]], "三类概率"),
            ([dict(records[0], p=[True, 0, 0]), records[1]], "三类概率"),
            ([dict(records[0], p=[-.1, .1, 1.]), records[1]], "三类概率"),
            (dict(records=records, training_split_sha256="other", augmentation=False), "训练切分"),
            (dict(records=records, training_split_sha256="split", augmentation=True), "增强"),
            (dict(records=records, training_split_sha256="split", augmentation=False, class_order=["HLT", "LGT", "HWT"]),
             "概率列顺序"),
        ):
            with self.subTest(reason=reason, bad=bad):
                path.write_bytes(lolo.json_bytes(bad))
                with self.assertRaisesRegex(ValueError, reason):
                    lolo.load_probabilities(path, ["doc/0", "doc/1"], "split")

    def test_forbidden_paths_rejected_before_open(self):
        protected = self.work / "blind_predictions.json"
        alias = self.work / "predictions.json"
        alias.symlink_to(protected)
        with patch.object(Path, "read_bytes", side_effect=AssertionError("禁止打开封存文件")):
            for path in (protected, alias, self.work / "raw" / "train.json"):
                with self.subTest(path=path):
                    with self.assertRaisesRegex(ValueError, "只能读取"):
                        lolo.load_probabilities(path, ["doc/0"], "split")


class BootstrapAndGateTest(unittest.TestCase):
    def test_paired_cluster_bootstrap_matches_document_expansion(self):
        labels = np.tile([0, 1, 2], 4)
        clusters = np.repeat(["a", "a", "b", "c"], 3)
        global_labels = np.array([0, 1, 0, 0, 1, 0, 0, 1, 2, 0, 1, 2])
        routed_labels = np.array([0, 1, 2, 0, 1, 2, 0, 2, 2, 0, 1, 2])
        predictions = (np.eye(3)[global_labels], np.eye(3)[routed_labels], np.eye(3)[global_labels])
        tables = lolo.cluster_confusions(labels, clusters, predictions)
        self.assertEqual(tables[:, 0].sum(axis=(1, 2)).tolist(), [6, 3, 3])

        draws, seed = 250, 41
        scores = lolo.bootstrap_macro_f1(tables, draws, seed)
        np.testing.assert_array_equal(scores, lolo.bootstrap_macro_f1(tables, draws, seed))
        np.testing.assert_array_equal(scores[:, 0] - scores[:, 2], np.zeros(draws))
        rng = np.random.default_rng(seed)
        members = [np.flatnonzero(clusters == c) for c in ("a", "b", "c")]

        def direct_f1(y, p):
            return np.mean([2 * np.sum((y == c) & (p == c)) / (np.sum(y == c) + np.sum(p == c))
                            for c in range(3)])

        differences = []
        for _ in range(draws):
            rows = np.concatenate([members[i] for i in rng.integers(3, size=3)])
            differences.append(direct_f1(labels[rows], routed_labels[rows]) -
                               direct_f1(labels[rows], global_labels[rows]))
        np.testing.assert_allclose(scores[:, 1] - scores[:, 0], differences)
        np.testing.assert_allclose(np.quantile(scores[:, 1] - scores[:, 0], [.025, .975]),
                                   np.quantile(differences, [.025, .975]))
        self.assertLess(min(differences), 0)
        self.assertGreater(max(differences), 0)

    def test_gate_uses_unweighted_mean_strict_positivity_and_per_language_floor(self):
        for pt, ar, verdict, mean in (
            (.007, -.005, "pass", .001),
            (-.005, .007, "pass", .001),
            (.050, -.00501, "fail", .022495),
            (.005, -.005, "fail", 0),
            (.001, -.002, "fail", -.0005),
            (Fraction(1, 3), -Fraction(1, 3), "fail", 0),
        ):
            with self.subTest(pt=pt, ar=ar):
                result = lolo.astra_gate({"pt": pt, "ar": ar})
                self.assertEqual(result["verdict"], verdict)
                self.assertEqual(result["mean_delta"], mean)
        self.assertEqual(lolo.astra_gate({"pt": .1}),
                         dict(verdict="incomplete", delta_by_language={"pt": .1}, mean_delta=None))


class Routing48hTest(unittest.TestCase):
    def test_stratified_paired_bootstrap_preserves_each_languages_cluster_count(self):
        good = np.eye(3, dtype=int)
        bad = np.array([[1, 0, 0], [0, 1, 0], [1, 0, 0]])
        pt = np.array([[bad * 2, good * 2], [good, bad]])
        ar = np.array([[bad, good], [good, good], [bad * 3, good * 3]])
        draws = 300
        rng = np.random.default_rng(41)
        expected = np.zeros(draws)
        for stratum in (pt, ar):
            for i in range(draws):
                indices = rng.integers(len(stratum), size=len(stratum))
                g, r = stratum[indices].sum(axis=0)
                expected[i] += float(lolo.exact_macro_f1(r) - lolo.exact_macro_f1(g)) / 2
        np.testing.assert_allclose(lolo.stratified_delta([pt, ar], draws), expected, atol=1e-15)

    def test_pt_only_requires_positive_excluded_and_inclusive_dev_floor(self):
        for excluded, dev, decision in (
            (Fraction(1, 1000), -Fraction(1, 200), "PROCEED_AR"),
            (0, 0, "REJECT_ABORT_AR"),
            (Fraction(1, 1000), -Fraction(6, 1000), "REJECT_ABORT_AR"),
        ):
            with self.subTest(excluded=excluded, dev=dev):
                result = lolo.routing_gate("pt-only", {"pt": dict(excluded_train=excluded, dev=dev)}, {})
                self.assertEqual(result["decision"], decision)

    def test_full_gate_checks_every_threshold(self):
        clean = np.eye(3, dtype=int) * 1000
        lgt_at_floor = np.array([[997, 3, 0], [3, 997, 0], [0, 0, 1000]])
        lgt_drop = clean.copy()
        lgt_drop[1] = [10, 990, 0]
        for pt, ar, pt_dev, ar_dev, lower, r_dev, failure in (
            (5, 5, -5, 5, .001, clean, None),
            (5, 5, 0, 0, .001, lgt_at_floor, None),
            (0, 20, 0, 0, .001, clean, "pt_excluded_train_positive"),
            (20, 0, 0, 0, .001, clean, "ar_excluded_train_positive"),
            (4, 5, 0, 0, .001, clean, "excluded_train_mean"),
            (5, 5, 0, 0, 0., clean, "bootstrap_lower_positive"),
            (5, 5, -5, 4, .001, clean, "dev_mean"),
            (5, 5, -6, 6, .001, clean, "dev_language_floor"),
            (5, 5, 0, 0, .001, lgt_drop, "pooled_dev_lgt_floor"),
        ):
            effects = {lang: dict(excluded_train=Fraction(e, 1000), dev=Fraction(d, 1000))
                       for lang, e, d in zip(lolo.LANGUAGES, (pt, ar), (pt_dev, ar_dev), strict=True)}
            tables = {lang: dict(excluded_train=np.array([[clean, lgt_at_floor]]), dev=np.array([[clean, r_dev]]))
                      for lang in lolo.LANGUAGES}
            with self.subTest(failure=failure), patch.object(lolo, "stratified_delta", return_value=np.array([lower])):
                report = lolo.routing_gate("full", effects, tables)
                self.assertEqual(report["decision"], "REJECT" if failure else "ACCEPT")
                self.assertEqual([key for key, value in report["checks"].items() if not value], [failure] if failure else [])

    def test_evaluate_48h_cli_selects_stage_and_custom_root(self):
        for stage in ("pt-only", "full"):
            for flags, allowed in (([], True), (["--lang-tag-allowed"], True), (["--no-lang-tag-allowed"], False)):
                output = io.StringIO()
                argv = ["lolo_routing", "evaluate-48h", "--stage", stage, "--work", "fixture",
                        "--out-root", "results", *flags]
                with (self.subTest(stage=stage, flags=flags), patch("sys.argv", argv), redirect_stdout(output),
                      patch.object(lolo, "evaluate_48h", return_value={"lang_tag_allowed": allowed}) as evaluate):
                    lolo.main()
                    evaluate.assert_called_once_with(Path("fixture"), Path("results"), stage,
                                                     lang_tag_allowed=allowed, predictions=None)
                    self.assertEqual(json.loads(output.getvalue()), {"lang_tag_allowed": allowed})

    def test_full_gate_rejects_pooled_excluded_train_lgt_drop_even_when_dev_passes(self):
        tables = {
            "pt": dict(excluded_train=np.array([[[[2100, 0, 900], [0, 3000, 0], [900, 0, 2100]],
                                                 [[2900, 100, 0], [220, 2780, 0], [0, 0, 3000]]]]),
                       dev=np.array([[np.eye(3, dtype=int) * 400] * 2])),
            "ar": dict(excluded_train=np.array([[[[1500, 0, 664], [0, 2164, 0], [664, 0, 1500]],
                                                 [[2073, 91, 0], [99, 2065, 0], [0, 0, 2164]]]]),
                       dev=np.array([[np.eye(3, dtype=int) * 245] * 2])),
        }
        for panel, docs in (("excluded_train", 15492), ("dev", 1935)):
            np.testing.assert_array_equal(sum(tables[lang][panel].sum(axis=(0, 2, 3)) for lang in lolo.LANGUAGES),
                                          [docs, docs])
        effects = {}
        for lang, panels in tables.items():
            effects[lang] = {}
            for panel, counts in panels.items():
                g, r = counts.sum(axis=0)
                effects[lang][panel] = lolo.exact_macro_f1(r) - lolo.exact_macro_f1(g)
        report = lolo.routing_gate("full", effects, tables)
        self.assertEqual(report["decision"], "REJECT")
        self.assertEqual(report["pooled_excluded_train_lgt_f1"], {"G": 1., "R": .95})
        self.assertEqual(report["pooled_excluded_train_lgt_delta"], -.05)
        self.assertEqual(report["pooled_dev_lgt_f1"], {"G": 1., "R": 1.})
        self.assertEqual(report["pooled_dev_lgt_delta"], 0.)
        self.assertEqual(report["pooled_lgt_f1_exact"]["excluded_train"], {"G": "1", "R": "19/20", "delta": "-1/20"})
        self.assertEqual([check for check, passed in report["checks"].items() if not passed],
                         ["pooled_excluded_train_lgt_floor"])


if __name__ == "__main__":
    unittest.main()

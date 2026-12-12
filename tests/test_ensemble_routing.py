import copy
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from track1 import linear
from track1.__main__ import main
from track1.data import FIELDS, dataset, digest, read, write
from track1.ensemble import build_ensemble, ensemble_folds, mix, validate_routing
from track1.evaluation import bootstrap, exposure_scenarios, format_text, paired
from track1.experiment import predict_one
from track1.freeze import freeze, frozen, member, predict_target
from track1.train import report

CPU = torch.device("cpu")


class EnsembleRouting(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.source, self.split = self.work / "raw/train.json", self.work / "split.json"
        self.output = self.work / "ensemble.json"
        texts = ("• handwritten journal draft", "generated advertising template", "carefully refined final edition")
        groups = [dict(group_id=f"g{i}", **dict(zip(FIELDS, (f"{t} {i}" for t in texts)))) for i in range(12)]
        clusters = ("a", "a", "b", "c", "d", "e", "f", "g")
        assignments = {f"g{i}": ["train", "en", f"t{i}"] for i in range(4)}
        assignments.update({f"g{i}": ["dev", "en", c] for i, c in enumerate(clusters, 4)})
        write(self.source, groups)
        write(self.split, dict(source_sha256=digest(self.source), groups=assignments))
        self.rows = dataset(self.source, self.split, "dev")

    def cli(self, *args):
        argv = ["track1", *map(str, args)]
        if args[0] != "phase2-exposure":
            argv += ["--work", str(self.work)]
        with patch("sys.argv", argv), redirect_stdout(StringIO()) as stdout:
            main()
        return stdout.getvalue()

    def make_runs(self):
        train = dataset(self.source, self.split, "train")
        normalized = [dict(r, text=format_text(r["text"])) for r in self.rows]
        dirs = []
        for seed, name, shift in ((41, "lexical-control", 0), (73, "encoder-control", 1)):
            folder = self.work / "runs" / name
            write(folder / "config.json", dict(candidate="linear", family="linear", seed=seed, split=digest(self.split)))
            weight = folder / "linear.joblib"
            linear.fit([dict(r, label=(r["label"] + shift) % 3) for r in train], weight, seed)
            report(folder, self.rows, linear.predict(self.rows, weight),
                   format_predict=lambda _: linear.predict(normalized, weight))
            dirs.append(folder)
        return dirs

    def route_spec(self):
        dirs = self.make_runs()
        base = build_ensemble(self.work, self.source, self.split, dirs, self.output)["ensemble"]
        base.update(weights=[.8, .2], temperatures=[.85, 1.15], bias=[.04, -.03, 0.])
        spec = dict(base, version=2, routing=dict(tag_normalization="strip_casefold_v1", fallback="G",
                                                 routes={"ru": {"weights": [0., 1.]}, "es": {"weights": [.35, .65]}}))
        return base, spec

    def test_audited_fold_map_merges_transitively_and_replays_both_oof_exports(self):
        pairs = [["g4/0", "g6/1"], ["g6/2", "g7/0"]]
        audit = {"near_duplicate_pairs": pairs}
        _, original_groups, default = ensemble_folds(self.rows, 5, None)
        original, merged, generated = ensemble_folds(self.rows, 5, audit)
        self.assertEqual(set(original_groups), {"a", "b", "c", "d", "e", "f", "g"})
        self.assertGreater(len(set(default[np.isin(original, ["a", "b", "c"])])), 1)
        self.assertEqual(set(merged[np.isin(original, ["a", "b", "c"])]), {"a"})
        self.assertEqual(len(set(generated[np.isin(original, ["a", "b", "c"])])), 1)
        with self.assertRaisesRegex(ValueError, "开发集文档 ID"):
            ensemble_folds(self.rows, 5, {"near_duplicate_pairs": [["g4/0", "g0/0"]]})

        audit["fold_by_cluster"] = dict(a=0, b=0, c=0, d=2, e=1, f=1, g=2)
        with self.assertRaisesRegex(ValueError, "不同折"):
            ensemble_folds(self.rows, 5, dict(audit, fold_by_cluster=dict(audit["fold_by_cluster"], b=1)))
        path = self.work / "fold-map.json"
        write(path, audit)
        dirs = self.make_runs()
        self.cli("ensemble", "--run-dirs", *dirs, "--fold-map", path, "--bootstrap-draws", 10001)
        doc = read(self.output)
        self.assertEqual(doc["audited_fold_map"], audit)
        self.assertEqual(doc["bootstrap_draws"], 10001)
        self.assertEqual([r["held_out_clusters"] for r in doc["folds"]], [["a", "b", "c"], ["e", "f"], ["d", "g"]])

        exported = {}
        for key, name in (("dev_predictions", "dev_predictions.json"),
                          ("dev_format_predictions", "dev_format_predictions.json")):
            saved = doc[key]
            self.assertEqual([r["id"] for r in saved], [r["id"] for r in self.rows])
            actual = np.array([r["calibrated_oof"] for r in saved])
            members = np.array([[r["p"] for r in read(folder / name)] for folder in dirs])
            for fold in doc["folds"]:
                held_out = np.isin(original, fold["held_out_clusters"])
                np.testing.assert_array_equal(actual[held_out], mix(members[:, held_out], fold["weights"], fold["temperatures"]))
            exported[key] = actual
        self.assertFalse(np.array_equal(*exported.values()))
        p = exported["dev_predictions"]
        q = np.array([r["p"] for r in read(dirs[0] / "dev_predictions.json")])
        sample = bootstrap(self.rows, p, draws=10001, clusters=merged)
        self.assertEqual(sample[1].shape, (10001,))
        expected = paired(self.rows, p, q, draws=10001, clusters=merged)
        self.assertEqual(doc["metrics"]["calibrated_oof"]["paired_by_cluster"]["strongest_member"],
                         dict(run="runs/lexical-control", **expected))
        self.assertEqual(paired(self.rows, p, p, draws=10001, clusters=merged), dict(delta=0., ci95=[0., 0.]))
        replay = build_ensemble(self.work, self.source, self.split, dirs, self.output, fold_map=doc["audited_fold_map"])
        self.assertEqual(replay["bootstrap_draws"], 10_000)
        self.assertEqual(replay["dev_predictions"], doc["dev_predictions"])

    def test_phase2_exposure_mixes_unit_mass_before_three_class_f1(self):
        native = np.diag([30, 30, 40])
        ru = np.array([[0, 2, 0], [0, 0, 0], [0, 0, 0]])
        es = np.array([[0, 0, 0], [0, 0, 0], [3, 0, 0]])
        scenarios = exposure_scenarios(native, ru, es)
        expected = {"0%": 1., "10%": (.54/.64 + .54/.59 + .72/.77)/3,
                    "25%_equal": (.45/.70 + .45/.575 + .60/.725)/3,
                    "25%_unequal": (.45/.70 + .45/.65 + .60/.65)/3}
        self.assertEqual(scenarios.keys(), expected.keys())
        for name, score in expected.items():
            self.assertAlmostEqual(scenarios[name]["macro_f1"], score)
            self.assertAlmostEqual(np.sum(scenarios[name]["confusion"]), 1.)
            self.assertEqual(scenarios[name]["estimate"], "native_only" if name == "0%" else "translation_sensitivity")
        self.assertNotAlmostEqual(scenarios["25%_equal"]["macro_f1"], .75)
        self.assertEqual(exposure_scenarios(100 * native, 9 * ru, 3 * es), scenarios)
        self.assertEqual(exposure_scenarios(np.diag([1, 0, 0]), ru, es)["0%"]["macro_f1"], 1/3)
        with self.assertRaises(ValueError):
            exposure_scenarios(native, np.zeros((3, 3)), es)
        with self.assertRaises(ValueError):
            exposure_scenarios(native, ru, es, unequal_ru_share=.125)
        path = self.work / "confusions.json"
        write(path, dict(native=native.tolist(), ru=ru.tolist(), es=es.tolist()))
        self.assertEqual(json.loads(self.cli("phase2-exposure", "--confusions", path)), scenarios)

    def test_routing_fallback_overrides_and_batch_single_parity(self):
        base, spec = self.route_spec()
        write(self.output, dict(ensemble=spec))
        self.cli("freeze", "--ensemble-spec", self.output)
        target, _ = frozen(self.work, device=CPU)
        text = self.rows[0]["text"]
        rows = [dict(id="missing", text=text)]
        rows.extend(dict(id=i, text=text, lang=lang) for i, lang in enumerate(
            [None, "", "  ", "unknown", "xx", "ru-RU", " EN ", 17, " RU\t", " Es "]))
        g = predict_target(self.work, base, rows, CPU)
        p = predict_target(self.work, target, rows, CPU)
        self.assertTrue(np.isfinite(p).all())
        self.assertEqual(p[:-2].tobytes(), g[:-2].tobytes())
        self.assertEqual(g.tobytes(), np.repeat(g[:1], len(g), axis=0).tobytes())
        members = [linear.predict([{"text": text}], self.work / m["run"] / "linear.joblib", size=1) for m in spec["members"]]
        for idx, lang in ((-2, "ru"), (-1, "es")):
            expected = mix(members, spec["routing"]["routes"][lang]["weights"], spec["temperatures"], spec["bias"])
            self.assertEqual(p[idx].tobytes(), expected[0].tobytes())
            self.assertNotEqual(p[idx].tobytes(), g[idx].tobytes())
        self.assertNotEqual(p[-2].argmax(), g[-2].argmax())
        order = [10, 3, 0, 8, 9, 2, 7, 1, 6, 4, 5]
        shuffled = [rows[i] for i in order]
        self.assertEqual(predict_target(self.work, target, shuffled, CPU).tobytes(), p[order].tobytes())
        for row, probs in zip(rows, p, strict=True):
            self.assertEqual(predict_target(self.work, target, [row], CPU)[0].tobytes(), probs.tobytes())
            self.assertEqual(predict_one(row["text"], row.get("lang"), work=self.work), probs.argmax())

        path, out = self.work / "input.json", self.work / "out.json"
        for batch in (shuffled, []):
            write(path, batch)
            self.cli("predict", "--input", path, "--output", out)
            self.assertEqual(read(out), [dict(id=rows[i]["id"], label=int(p[i].argmax())) for i in order] if batch else [])

        sparse_g = dict(target, weights=[0., 1.])
        for routed_spec, batch in ((target, [rows[-2]]), (target, [rows[-2]] * 2), (sparse_g, rows[:-1])):
            size = len(batch)
            scores = np.repeat(members[1], size, axis=0)
            with patch("track1.ensemble.predict_rows", return_value=scores) as predict:
                routed = predict_target(self.work, routed_spec, batch, CPU)
            predict.assert_called_once_with(self.work / spec["members"][1]["run"], [{"text": text}] * size, CPU, single=True)
            self.assertEqual(routed.tobytes(), np.repeat(p[-2:-1], size, axis=0).tobytes())

    def test_freeze_rejects_out_of_range_global_and_route_temperatures(self):
        base, spec = self.route_spec()
        for temperature in (1e-320, 0., -1., 1e6 + 1, float("inf"), float("-inf"), float("nan")):
            for candidate in (base, spec):
                with self.subTest(temperature=temperature, version=candidate["version"]):
                    invalid = dict(candidate, temperatures=[temperature, 1.])
                    # 直接写入外部输入，覆盖严格写入器会拒绝的非有限值。
                    self.output.write_text(json.dumps(invalid), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "温度"):
                        frozen(self.work, ensemble=self.output, device=CPU)
            with self.subTest(temperature=temperature, validation="route"):
                with self.assertRaisesRegex(ValueError, "温度"):
                    validate_routing(dict(spec, temperatures=[temperature, 1.]))

        valid = dict(spec, temperatures=[1e-6, 1e6])
        write(self.output, valid)
        self.assertEqual(frozen(self.work, ensemble=self.output, device=CPU)[0], valid)

    def test_mix_skips_zero_weights_and_rejects_nonfinite_output(self):
        ignored = np.array([[np.nan, np.inf, -np.inf]])
        member = np.array([[.25, .5, .25]])
        bias = [.04, -.03, 0.]
        expected = mix([member], [1.], [1.15], bias)
        with np.errstate(over="raise", invalid="raise"):
            actual = mix([ignored, member], [0., 1.], [1e-320, 1.15], bias)
        self.assertTrue(np.isfinite(actual).all())
        self.assertEqual(actual.tobytes(), expected.tobytes())

        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "有限"):
                mix([np.full_like(member, value), member], [1e-12, 1. - 1e-12], [1., 1.])

    def test_freeze_hash_stability_sensitivity_and_verification(self):
        _, spec = self.route_spec()

        def fingerprint(candidate):
            write(self.output, candidate)
            return frozen(self.work, ensemble=self.output, device=CPU)[1]

        baseline = fingerprint(spec)
        self.assertEqual(baseline["inference"]["optional_input"], ["lang"])
        rekeyed = json.loads(json.dumps(spec, sort_keys=True))
        self.assertEqual(fingerprint(rekeyed), baseline)
        for updates in (dict(weights=[.7, .3]), dict(temperatures=[1., 1.]), dict(bias=[.04, 0., 0.]),
                        dict(members=spec["members"][::-1]),
                        dict(routing=dict(spec["routing"], routes={"ru": {"weights": [.1, .9]}}))):
            changed = fingerprint(dict(spec, **updates))
            self.assertNotEqual(changed["ensemble_sha256"], baseline["ensemble_sha256"])
            self.assertNotEqual(changed["inference_sha256"], baseline["inference_sha256"])
        for routing in (dict(spec["routing"], fallback="ru"), dict(spec["routing"], tag_normalization="lower"),
                        dict(spec["routing"], routes={"unknown": {"weights": [0., 1.]}})):
            with self.assertRaisesRegex(ValueError, "路由"):
                fingerprint(dict(spec, routing=routing))

        def changed_settings(*args, **kwargs):
            info = member(*args, **kwargs)
            return dict(info, inference=dict(info["inference"], batch=99))

        with patch("track1.freeze.member", side_effect=changed_settings):
            changed = fingerprint(spec)
        self.assertEqual(changed["ensemble_sha256"], baseline["ensemble_sha256"])
        self.assertNotEqual(changed["inference_sha256"], baseline["inference_sha256"])

        _, locked = freeze(self.work, ensemble=self.output, device=CPU)
        self.assertEqual(locked["inference_sha256"], baseline["inference_sha256"])
        self.assertEqual(frozen(self.work, device=CPU), (spec, locked))
        modified = copy.deepcopy(spec)
        modified["routing"]["routes"]["ru"]["weights"] = [.1, .9]
        with self.assertRaisesRegex(ValueError, "指纹"):
            fingerprint(modified)
        weight = self.work / spec["members"][0]["run"] / "linear.joblib"
        weight.write_bytes(weight.read_bytes() + b"different")
        with self.assertRaisesRegex(ValueError, "校准时的指纹"):
            frozen(self.work, device=CPU)


if __name__ == "__main__":
    unittest.main()

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from transformers import BatchEncoding

from research import translate_nllb as nmt
from research.validate_aug import validate
from track1.data import digest, read, write


def sources():
    return [dict(id=f"de-group/{i}", parent_group_id="de-group", source_cluster_id="cluster", lang="de", label=i,
                 text=f"Wir gehen am alten Fluss durch unsere Stadt am Tag {i}.") for i in range(3)]


def translation(text, source, target):
    phrase = {"es": "Caminamos junto al río viejo por la ciudad el día",
              "ru": "В этот день мы гуляли у старой реки через весь город"}
    return f"{phrase[target]} {text[-2]}."


class TranslateNllb(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "shard.json"
        self.output = self.root / "shard_es_nllb.json"
        write(self.source, sources())

    def test_long_documents_chunk_and_restore_all_paragraphs(self):
        word = "Donaudampfschifffahrt" * 30
        text = "  Zwei kurze Sätze. Noch ein Satz.  \r\n\r\n" + word + "\n  \n" + "没有空格的中文。" * 100 + "终"
        chunks = []
        def identity(value):
            self.assertLessEqual(len(value) + 2, 28)
            chunks.append(value)
            return value

        result = nmt.translate_document(text, 28, lambda s: len(s) + 2, identity)
        compact = lambda s: "".join(s.split())
        self.assertEqual(compact("".join(chunks)), compact(text))
        self.assertEqual([compact(p) for p in text.splitlines()], [compact(p) for p in result.splitlines()])
        self.assertTrue(result.startswith("  Zwei kurze Sätze. Noch ein Satz.  \r\n\r\n"))
        self.assertIn("\n  \n", result)
        self.assertTrue(result.endswith("终"))
        self.assertGreater(len(chunks), 30)

    def test_generation_cap_retries_and_impossible_chunks_fail(self):
        calls = []
        def generate(text):
            calls.append(text)
            return text.upper() if len(text) <= 5 else None
        result = nmt.translate_document("eins zwei drei", 128, len, generate)
        self.assertEqual(result, "EINS ZWEI DREI")
        self.assertEqual(calls[0], "eins zwei drei")
        with self.assertRaisesRegex(ValueError, "单字符"):
            nmt.translate_document("字", 2, lambda _: 3, generate)
        with self.assertRaisesRegex(ValueError, "空译文"):
            nmt.translate_document("字", 3, len, lambda _: "  ")

    def test_model_receives_source_and_target_language_tokens(self):
        codes = dict(ar="arb_Arab", de="deu_Latn", en="eng_Latn", fr="fra_Latn", pt="por_Latn",
                     zh="zho_Hans", ru="rus_Cyrl", es="spa_Latn")
        vocab = {code: i + 5 for i, code in enumerate(codes.values())}
        tok = Mock(unk_token_id=0, model_max_length=512)
        tok.convert_tokens_to_ids.side_effect = vocab.get
        tok.decode.return_value = "traducción"
        def tokenize(text, truncation, return_tensors=None, **kwargs):
            self.assertIs(truncation, False)
            ids = [vocab[tok.src_lang], 99, 2]
            return BatchEncoding(dict(input_ids=torch.tensor([ids]))) if return_tensors else {"input_ids": ids}
        tok.side_effect = tokenize
        model = Mock()
        model.to.return_value = model.eval.return_value = model
        model.config.max_position_embeddings = 20
        model.config.eos_token_id = 2
        model.generation_config.max_length = 200
        model.generate.return_value = torch.tensor([[2, 8, 10, 2]])
        with patch("transformers.NllbTokenizer.from_pretrained", return_value=tok) as load_tok, patch(
                "transformers.AutoModelForSeq2SeqLM.from_pretrained", return_value=model) as load_model:
            translator = nmt.NllbTranslator(nmt.MODEL, nmt.REVISION, "cpu", 512)
        load_tok.assert_called_once_with(nmt.MODEL, revision=nmt.REVISION)
        load_model.assert_called_once_with(nmt.MODEL, revision=nmt.REVISION, dtype=torch.float32)
        self.assertIsNone(model.generation_config.max_length)
        for source in ("ar", "de", "en", "fr", "pt", "zh"):
            for target in ("ru", "es"):
                self.assertEqual(translator("text", source, target), "traducción")
                kwargs = model.generate.call_args.kwargs
                self.assertEqual(kwargs["input_ids"][0, 0].item(), vocab[codes[source]])
                self.assertEqual(kwargs["forced_bos_token_id"], vocab[codes[target]])
                self.assertEqual(kwargs["max_new_tokens"], 19)
                self.assertNotIn("padding", tok.call_args.kwargs)
        model.generate.return_value = torch.tensor([[2, 8, 10]])
        with self.assertRaisesRegex(ValueError, "单字符"):
            translator("x", "en", "ru")

    def test_batched_chunks_preserve_order_and_retry_only_decoder_limited_rows(self):
        tok = Mock(unk_token_id=0, model_max_length=512)
        tok.convert_tokens_to_ids.return_value = 7
        generation_inputs = []

        def tokenize(value, *, truncation, return_tensors=None, padding=False, **kwargs):
            self.assertIs(truncation, False)
            if return_tensors is None:
                return {"input_ids": [7, *map(ord, value), 2]}
            self.assertEqual(return_tensors, "pt")
            self.assertEqual(padding, isinstance(value, list))
            generation_inputs.append(value)
            values = value if padding else [value]
            rows = [[7, *map(ord, chunk), 2] for chunk in values]
            width = max(map(len, rows))
            input_ids = torch.tensor([row + [1] * (width - len(row)) for row in rows])
            return BatchEncoding(dict(input_ids=input_ids, attention_mask=input_ids.ne(1).long()))

        def decode(ids, *, skip_special_tokens):
            self.assertTrue(skip_special_tokens)
            self.assertEqual(len(ids), 3)
            self.assertEqual(list(map(int, ids[::2])), [2, 2])
            return chr(int(ids[1]))

        tok.side_effect = tokenize
        tok.decode.side_effect = decode
        model = Mock()
        model.to.return_value = model.eval.return_value = model
        model.config.max_position_embeddings = 8
        model.config.eos_token_id = 2
        model.generate.side_effect = [
            torch.tensor([[2, ord("A"), 2, 1, 1, 1, 1, 1],
                          [2, 11, 12, 13, 14, 15, 16, 17],
                          [2, 11, 12, 13, 14, 15, 16, 2]]),
            *(torch.tensor([[2, ord(value), 2]]) for value in "BCDEZ"),
        ]
        with patch("transformers.NllbTokenizer.from_pretrained", return_value=tok), patch(
                "transformers.AutoModelForSeq2SeqLM.from_pretrained", return_value=model):
            translator = nmt.NllbTranslator(nmt.MODEL, nmt.REVISION, "cpu", 8, batch_size=3)

        text = "  alpha beta  \r\n\r\nclip\u2028zeta\u2029 \t\n"
        self.assertEqual(translator(text, "de", "es"), "  A B C  \r\n\r\nD E\u2028Z\u2029 \t\n")
        self.assertEqual(generation_inputs, [["alpha", "beta", "clip"], "be", "ta", "cl", "ip", ["zeta"]])
        batch = model.generate.call_args_list[0].kwargs
        self.assertEqual(batch["attention_mask"].tolist(), [[1] * 7, [1] * 6 + [0], [1] * 6 + [0]])
        self.assertEqual(batch["forced_bos_token_id"], 7)
        self.assertEqual(batch["max_new_tokens"], 7)

    def test_model_loads_requested_precision(self):
        tok = Mock(unk_token_id=0, model_max_length=512)
        model = Mock()
        model.to.return_value = model.eval.return_value = model
        model.config.max_position_embeddings = 1024
        cases = [("cpu", "auto", True, torch.float32), ("mps", "auto", True, torch.float32),
                 ("cuda:1", "auto", True, torch.bfloat16), ("cuda:1", "auto", False, torch.float32),
                 ("cuda:1", "fp32", True, torch.float32), ("cuda:1", "bf16", False, torch.bfloat16),
                 (None, "fp16", True, torch.float16)]
        with patch("transformers.NllbTokenizer.from_pretrained", return_value=tok), patch(
                "transformers.AutoModelForSeq2SeqLM.from_pretrained", return_value=model) as load:
            for device, dtype, bf16_supported, expected in cases:
                with self.subTest(device=device, dtype=dtype, bf16_supported=bf16_supported), patch(
                        "torch.cuda.is_available", return_value=True), patch("torch.cuda.device") as cuda_device, patch(
                        "torch.cuda.is_bf16_supported", return_value=bf16_supported) as supports:
                    nmt.NllbTranslator(nmt.MODEL, nmt.REVISION, device, 512, dtype=dtype)
                    load.assert_called_with(nmt.MODEL, revision=nmt.REVISION, dtype=expected)
                    model.to.assert_called_with(device or "cuda")
                    if device == "cuda:1" and dtype == "auto":
                        cuda_device.assert_called_once_with(torch.device(device))
                        supports.assert_called_once_with(including_emulation=False)
                    else:
                        supports.assert_not_called()

    def test_atomic_resume_and_validator_compatibility(self):
        rows = sources()
        engine = "pinned-engine"
        interrupted = Mock(side_effect=[translation(rows[0]["text"], "de", "es"), RuntimeError("断电")])
        with self.assertRaisesRegex(RuntimeError, "断电"):
            nmt.translate_manifest(rows, "es", engine, interrupted, self.output)
        self.assertEqual([r["id"] for r in read(self.output)], [rows[0]["id"]])
        pending = Mock(side_effect=translation)
        result = nmt.translate_manifest(rows, "es", engine, pending, self.output, resume=True)
        self.assertEqual([call.args for call in pending.call_args_list], [(r["text"], "de", "es") for r in rows[1:]])
        translations = read(self.output)
        self.assertEqual(result, validate("validate-trans", rows, translations, "es"))
        self.assertTrue(result["ok"])
        for src, target in zip(rows, translations, strict=True):
            self.assertEqual(target, dict(src, text=translation(src["text"], "de", "es"), source_lang="de", lang="es",
                                          target_lang="es", engine=engine, source_sha256=hashlib.sha256(src["text"].encode()).hexdigest()))
        before = digest(self.output)
        pending.reset_mock()
        self.assertEqual(nmt.translate_manifest(rows, "es", engine, pending, self.output, True), result)
        pending.assert_not_called()
        for changed, tag in (([dict(rows[0], text="andere Quelle"), *rows[1:]], engine),
                             (rows[::-1], engine), (rows, "anderes Modell")):
            with self.assertRaisesRegex(ValueError, "断点"):
                nmt.translate_manifest(changed, "es", tag, pending, self.output, True)
        self.assertEqual(digest(self.output), before)

    def test_cli_two_targets_resume_and_qc_exit_status(self):
        flags = ["--sources", str(self.source), "--target-lang", "ru", "es", "--output-dir", str(self.root)]
        with patch.object(nmt, "NllbTranslator", return_value=translation) as load:
            self.assertEqual(nmt.main(flags), 0)
            load.assert_called_once_with(nmt.MODEL, nmt.REVISION, None, 512, batch_size=1, dtype="auto")
        for target in ("ru", "es"):
            self.assertEqual(read(self.root / f"shard_{target}_nllb_qc.json")["passed"], 3)
        with patch.object(nmt, "NllbTranslator", side_effect=AssertionError("不应加载模型")):
            self.assertEqual(nmt.main(flags + ["--resume"]), 0)
        custom = ["--sources", str(self.source), "--target-lang", "ru", "--model", "some/nllb", "--revision", "a"*40,
                  "--output-dir", str(self.root / "failed")]
        with patch.object(nmt, "NllbTranslator", return_value=lambda text, src, tgt: text) as load:
            self.assertEqual(nmt.main(custom), 1)
            load.assert_called_once_with("some/nllb", "a"*40, None, 512, batch_size=1, dtype="auto")
        self.assertEqual(read(self.root / "failed/shard_ru_nllb_qc.json")["error_counts"]["exact_copy"], 3)

    def test_cli_resumes_legacy_checkpoint_with_acceleration(self):
        rows = sources()
        engine = f"nllb:{nmt.MODEL}@{nmt.REVISION}/src512"
        first = rows[0]
        checkpoint = dict(first, text=translation(first["text"], "de", "es"), source_lang="de", lang="es",
                          target_lang="es", engine=engine, source_sha256=hashlib.sha256(first["text"].encode()).hexdigest())
        write(self.output, [checkpoint])
        flags = ["--sources", str(self.source), "--target-lang", "es", "--output-dir", str(self.root)]
        pending = Mock(side_effect=translation)
        with patch.object(nmt, "NllbTranslator", return_value=pending) as load:
            self.assertEqual(nmt.main(flags + ["--resume", "--batch-size", "4", "--dtype", "bf16"]), 0)
            load.assert_called_once_with(nmt.MODEL, nmt.REVISION, None, 512, batch_size=4, dtype="bf16")
        self.assertEqual([call.args for call in pending.call_args_list], [(r["text"], "de", "es") for r in rows[1:]])
        translated = read(self.output)
        self.assertEqual(translated[0], checkpoint)
        self.assertEqual([row["engine"] for row in translated], [engine] * 3)
        report = read(self.root / "shard_es_nllb_qc.json")
        self.assertEqual(report, validate("validate-trans", rows, translated, "es"))
        self.assertEqual(report["passed"], 3)

    def test_cli_rejects_nonpositive_batch_size(self):
        flags = ["--sources", str(self.source), "--target-lang", "es"]
        with patch("sys.stderr"):
            for size in ("0", "-1"):
                with self.subTest(size=size), self.assertRaises(SystemExit) as exc:
                    nmt.main(flags + ["--batch-size", size])
                self.assertEqual(exc.exception.code, 2)

    def test_invalid_sources_fail_before_first_checkpoint(self):
        rows = sources()
        for invalid in (rows[:2], [*rows[:2], dict(rows[2], source_sha256="changed")],
                        [*rows[:2], dict(rows[2], source_cluster_id=None)],
                        [*rows[:2], dict(rows[2], lang="unknown")]):
            translate = Mock(side_effect=AssertionError("不应加载模型"))
            with self.assertRaises(ValueError):
                nmt.translate_manifest(invalid, "es", "engine", translate, self.output)
            translate.assert_not_called()
            self.assertFalse(self.output.exists())

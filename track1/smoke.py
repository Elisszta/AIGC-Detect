"""用临时小模型验收训练路径，在 WSL 上用正式底座检查 NF4 和显存。"""
import gc
import random
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from track1.data import FIELDS, dataset, prepare, read, write
from track1.network import MODELS, Detector, encode, tokenizer
from track1.train import fit_neural, predict_rows


def examples():
    words = ["word" + str(i) for i in range(240)]
    rng = random.Random(17)
    groups = []
    for i in range(32):
        original = rng.sample(words, 60)
        groups.append(dict(group_id=f"demo-{i:02}", **dict(zip(FIELDS, [
            " ".join(original), " ".join(rng.sample(words, 60)), " ".join(original[30:] + original[:30])]))))
    return words, groups


def tiny_models(work, words):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import (PreTrainedTokenizerFast, Qwen3_5Config, Qwen3_5ForConditionalGeneration,
                              XLMRobertaConfig, XLMRobertaModel)

    vocab = {w: i for i, w in enumerate(["<pad>", "<s>", "</s>", "<unk>"] + words)}
    tok = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", bos_token="<s>",
                                  eos_token="</s>", unk_token="<unk>")
    base = dict(vocab_size=len(vocab), hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                num_attention_heads=2, pad_token_id=0, eos_token_id=2, bos_token_id=1)
    xlm = XLMRobertaModel(XLMRobertaConfig(**base, max_position_embeddings=128), add_pooling_layer=False)
    qwen = Qwen3_5ForConditionalGeneration(Qwen3_5Config(
        text_config=dict(**base, head_dim=16, num_key_value_heads=1, linear_num_key_heads=2, linear_num_value_heads=2,
                         linear_key_head_dim=8, linear_value_head_dim=8, layer_types=["linear_attention", "full_attention"]),
        vision_config=dict(depth=1, hidden_size=32, intermediate_size=48, num_heads=2, out_hidden_size=32,
                           patch_size=2, num_position_embeddings=16)))
    dirs = {}
    for name, model in (("xlm", xlm), ("qwen", qwen)):
        folder = work / name
        model.save_pretrained(folder)
        fast.save_pretrained(folder)
        dirs[name] = (str(folder), None)
    cfg = dict(family="qwen", model=dirs["qwen"][0], revision=None, quantized=False)
    actual = Detector(cfg, torch.device("cpu")).core.get_input_embeddings().weight
    torch.testing.assert_close(actual, qwen.model.language_model.embed_tokens.weight)
    return dirs


def smoke():
    from unittest.mock import patch
    from track1.experiment import blind, predict_one, train_suite
    torch.set_num_threads(1)
    torch.manual_seed(11)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        words, groups = examples()
        source, split = work / "groups.json", work / "split.json"
        write(source, groups)
        prepare(source, split)
        models = tiny_models(work, words)
        args = SimpleNamespace(models=["linear", "xlm-A", "xlm-B", "qwen-A", "qwen-B", "qwen-C", "qwen-D"],
                               seeds=[41, 73], batch=4, accum=2, tokens=16, epochs=1, save_steps=200)
        dev = torch.device("cpu")
        train_suite(work, source, split, args, dev, models=models, quantized=False)
        runs = read(work / "comparison.json")["runs"]
        assert len(runs) == 11
        rows = dataset(source, split, "dev")
        for record in runs:
            folder = work / record["dir"]
            probs = predict_rows(folder, [{"text": r["text"]} for r in reversed(rows)], dev)
            expected = read(folder / "dev_predictions.json")
            np.testing.assert_allclose(probs[::-1], [r["p"] for r in expected], rtol=1e-4, atol=1e-6)
            single = predict_rows(folder, [{"text": rows[0]["text"]}], dev)
            assert single[0].argmax() == np.argmax(expected[0]["p"])
        ref = next(r for r in runs if r["candidate"] == "qwen-C")
        weights = torch.load(work / ref["dir"] / "best.pt", weights_only=True)
        assert any("lora_B" in k and v.abs().max() > 0 for k, v in weights.items())
        cfg = read(work / ref["dir"] / "config.json")
        tok = tokenizer(cfg)
        items = encode(tok, dataset(source, split, "train"), cfg)
        validation = encode(tok, rows, cfg, supervised=False)
        folder = work / "interrupted"
        fit_neural(folder, cfg, items, validation, rows, tok.pad_token_id, dev, stop_at=2)
        assert (folder / "resume.pt").exists()
        fit_neural(folder, cfg, items, validation, rows, tok.pad_token_id, dev)
        expected = read(work / ref["dir"] / "dev_predictions.json")
        assert expected == read(folder / "dev_predictions.json")
        with patch("track1.experiment.sources", return_value=(source, split)):
            held_out = blind(work, dev)
        assert blind(work, dev) == held_out and held_out["metrics"]["n"] > 0
        best = read(work / "winner.json")
        first = read(work / best["dir"] / "dev_predictions.json")[0]
        assert predict_one(rows[0]["text"], work=work) == int(np.argmax(first["p"]))
        print("CPU 验收通过：11 组训练、权重重载、单篇及乱序推理、Qwen 中断恢复逐项一致。")


def check_gpu(device):
    if device.type != "cuda":
        raise SystemExit("WSL2 中未检测到 CUDA。请检查 Windows NVIDIA 驱动和 WSL 内 nvidia-smi。")
    name, rev = MODELS["qwen"]
    cfg = dict(family="qwen", model=name, revision=rev, quantized=True, tokens=96, batch=1, accum=1,
               variant="C", lr=1e-4, epochs=1, save_steps=10, seed=41)
    tok = tokenizer(cfg)
    _, groups = examples()
    rows = [dict(text=r[f], original=r[FIELDS[0]], id=f"{i}/{y}", group=str(i), lang="unknown", label=y)
            for i, r in enumerate(groups[:1]) for y, f in enumerate(FIELDS)]
    for row in rows:
        row["text"] = (row["text"] + " ") * 5
    items = encode(tok, rows, cfg)
    valid = encode(tok, rows, cfg, supervised=False)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    print(f"CUDA {torch.version.cuda} / {torch.cuda.get_device_name(device)} / "
          f"{torch.cuda.get_device_properties(device).total_memory / 2**30:.1f} GiB", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        start = time.monotonic()
        fit_neural(folder, cfg, items, valid, rows, pad, device, stop_at=1)
        gc.collect()
        torch.cuda.empty_cache()
        fit_neural(folder, cfg, items, valid, rows, pad, device)
        result = read(folder / "runtime.json")
        print(f'正式 Qwen NF4/LoRA 三步及恢复通过，恢复段峰值 {result["peak_bytes"] / 2**30:.2f} GiB，'
              f'含底座加载耗时 {time.monotonic() - start:.1f} 秒', flush=True)

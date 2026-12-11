"""用固定版本的本地 NLLB 翻译源文清单。运行 python -m research.translate_nllb --help。"""
import argparse
import fcntl
import hashlib
import json
import re
import sys
from functools import cache
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research.validate_aug import index_sources, validate
from track1.data import read, write

MODEL = "facebook/nllb-200-distilled-1.3B"
REVISION = "7be3e24664b38ce1cac29b8aeed6911aa0cf0576"
LANG_CODES = dict(ar="arb_Arab", de="deu_Latn", en="eng_Latn", fr="fra_Latn", pt="por_Latn",
                  zh="zho_Hans", ru="rus_Cyrl", es="spa_Latn")


def split_piece(text):
    """尽量在中部句末、其次在词间分开。超长无空格词也能继续切分。"""
    mid = len(text) // 2
    for pattern in (r"[.!?。！？؟](?:\s+|(?=[^\x00-\x7f]))", r"\s+"):
        ends = [m.end() for m in re.finditer(pattern, text) if len(text)/4 <= m.end() <= 3*len(text)/4]
        if ends:
            mid = min(ends, key=lambda i: abs(i - mid))
            break
    return text[:mid].rstrip(), text[mid:].lstrip()


def translate_document(text, budget, token_count, generate, *, batch_size=1, generate_batch=None):
    """按原文顺序组批；生成返回 None 时，拆开对应分块并逐块重译。"""
    def split(value):
        if len(value) == 1:
            raise ValueError("单字符仍超出编码或生成预算")
        return split_piece(value)

    def chunks(value):
        if token_count(value) <= budget:
            yield value
        else:
            for part in split(value):
                yield from chunks(part)

    def render(value, output):
        if output is None:
            return " ".join(render(chunk, generate(chunk)) for part in split(value) for chunk in chunks(part))
        if not output.strip():
            raise ValueError("模型返回了空译文")
        return output.strip()

    result = []
    pending = []

    def flush():
        values = [value for _, value in pending]
        outputs = map(generate, values) if generate_batch is None else generate_batch(values)
        for (index, value), output in zip(pending, outputs, strict=True):
            result[index] = render(value, output)
        pending.clear()

    for line in re.split(r"([\r\n\u2028\u2029]+)", text):
        value = line.strip()
        if not value:
            result.append(line)
            continue
        result.append(line[:len(line) - len(line.lstrip())])
        for i, chunk in enumerate(chunks(value)):
            if i:
                result.append(" ")
            # 记录译文的位置，批次可以跨越原有的换行和留白。
            pending.append((len(result), chunk))
            result.append("")
            if len(pending) == batch_size:
                flush()
        result.append(line[len(line.rstrip()):])
    if pending:
        flush()
    return "".join(result)


class NllbTranslator:
    def __init__(self, model, revision, device, budget, *, batch_size=1, dtype="auto"):
        import torch
        from transformers import AutoModelForSeq2SeqLM, NllbTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        if dtype == "auto":
            device = torch.device(self.device)
            precision = torch.float32
            if device.type == "cuda":
                with torch.cuda.device(device):
                    if torch.cuda.is_bf16_supported(including_emulation=False):
                        precision = torch.bfloat16
        else:
            precision = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[dtype]
        # 固定版本的 AutoTokenizer 可能退回通用后端，设置 src_lang 时不会更新语言标记。
        self.tok = NllbTokenizer.from_pretrained(model, revision=revision)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model, revision=revision, dtype=precision).to(self.device).eval()
        self.model.generation_config.max_length = None
        limit = self.model.config.max_position_embeddings
        self.budget = min(budget, self.tok.model_max_length, limit)
        self.max_new_tokens = limit - 1  # 留出 decoder_start_token。
        for code in LANG_CODES.values():
            if self.tok.convert_tokens_to_ids(code) == self.tok.unk_token_id:
                raise ValueError(f"模型词表缺少 NLLB 语言代码 {code}")

    def __call__(self, text, source, target):
        import torch

        self.tok.src_lang = LANG_CODES[source]
        target_id = self.tok.convert_tokens_to_ids(LANG_CODES[target])
        eos_id = self.model.config.eos_token_id

        def count(value):
            return len(self.tok(value, truncation=False, verbose=False)["input_ids"])

        @torch.inference_mode()
        def generate_ids(value, **kwargs):
            inputs = self.tok(value, truncation=False, return_tensors="pt", **kwargs).to(self.device)
            return self.model.generate(**inputs, forced_bos_token_id=target_id, do_sample=False, num_beams=1,
                                       forced_eos_token_id=None, max_new_tokens=self.max_new_tokens)

        def generate(value):
            ids = generate_ids(value)[0]
            if ids[-1].item() != eos_id or len(ids) - 1 >= self.max_new_tokens:
                return None
            return self.tok.decode(ids, skip_special_tokens=True)

        def generate_batch(values):
            outputs = []
            for ids in generate_ids(values, padding=True).tolist():
                # 跳过 decoder_start_token，只接受解码上限之前的 EOS。
                try:
                    end = ids.index(eos_id, 1, self.max_new_tokens)
                except ValueError:
                    outputs.append(None)
                else:
                    outputs.append(self.tok.decode(ids[:end + 1], skip_special_tokens=True))
            return outputs

        return translate_document(text, self.budget, count, generate, batch_size=self.batch_size,
                                  generate_batch=generate_batch if self.batch_size > 1 else None)


def translation_metadata(row, target, engine):
    sha = hashlib.sha256(row["text"].encode("utf-8")).hexdigest()
    if "source_sha256" in row and row["source_sha256"] != sha:
        raise ValueError(f"{row['id']} 的 source_sha256 与源文不匹配")
    if (row["lang"] not in ("ar", "de", "en", "fr", "pt", "zh")
            or not isinstance(row.get("source_cluster_id"), str) or not row["source_cluster_id"].strip()):
        raise ValueError(f"{row['id']} 缺少有效的源语种或来源簇")
    return dict({k: v for k, v in row.items() if k != "text"}, source_lang=row["lang"], lang=target,
                target_lang=target, engine=engine, source_sha256=sha)


def translate_manifest(sources, target, engine, translate, output, resume=False):
    if target not in ("ru", "es"):
        raise ValueError("目标语种须为 ru 或 es")
    index_sources(sources, "validate-trans")
    metadata = [translation_metadata(row, target, engine) for row in sources]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        completed = []
        if output.exists():
            if not resume:
                raise ValueError(f"{output} 已存在，继续翻译请使用 --resume")
            completed = read(output)
            if not isinstance(completed, list) or len(completed) > len(sources):
                raise ValueError(f"{output} 断点长度无效")
            for i, row in enumerate(completed):
                if (not isinstance(row, dict) or type(row.get("label")) is not int
                        or not isinstance(row.get("text"), str) or not row["text"].strip()
                        or row != dict(metadata[i], text=row["text"])):
                    raise ValueError(f"{output} 断点第 {i + 1} 条与源文、顺序或引擎不匹配")
        report_path = output.with_name(output.stem + "_qc.json")
        if len(completed) < len(sources):
            report_path.unlink(missing_ok=True)
        for i in range(len(completed), len(sources)):
            source = sources[i]
            translated = translate(source["text"], source["lang"], target)
            completed.append(dict(metadata[i], text=translated))
            write(output, completed)
        report = validate("validate-trans", sources, completed, target)
        write(report_path, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True, help="完整三元组源文清单或单个分片")
    parser.add_argument("--target-lang", nargs="+", choices=("ru", "es"), required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("work/aug/generated"))
    parser.add_argument("--model", default=MODEL, help="支持 NLLB 语言代码的 Hugging Face 模型仓库")
    parser.add_argument("--revision", help="完整的模型提交 SHA；更换仓库时默认解析当前提交并固定")
    parser.add_argument("--max-source-tokens", type=int, default=512, help="每段的输入 token 上限，含语言标记和 EOS")
    parser.add_argument("--device", help="如 cpu、cuda 或 mps，默认优先 CUDA")
    parser.add_argument("--batch-size", type=int, default=1, help="单篇文档内每次生成的分块数，默认 1")
    parser.add_argument("--dtype", choices=("auto", "fp32", "bf16", "fp16"), default="auto",
                        help="模型精度，默认在原生支持 BF16 的 CUDA 设备上用 BF16，其余设备用 FP32")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.max_source_tokens < 3 or len(set(args.target_lang)) != len(args.target_lang):
        parser.error("输入预算至少为 3 token，目标语种不能重复")
    if args.batch_size < 1:
        parser.error("--batch-size 至少为 1")
    revision = args.revision
    if revision is None:
        if args.model == MODEL:
            revision = REVISION
        else:
            from huggingface_hub import model_info
            revision = model_info(args.model).sha
    if not revision or not re.fullmatch("[0-9a-f]{40}", revision):
        parser.error("--revision 需要完整的 40 位提交 SHA")

    @cache
    def translator():
        return NllbTranslator(args.model, revision, args.device, args.max_source_tokens,
                              batch_size=args.batch_size, dtype=args.dtype)

    engine = f"nllb:{args.model}@{revision}/src{args.max_source_tokens}"
    sources = read(args.sources)
    ok = True
    for target in args.target_lang:
        path = args.output_dir / f"{args.sources.stem}_{target}_nllb.json"
        report = translate_manifest(sources, target, engine, lambda *doc: translator()(*doc), path, args.resume)
        print(json.dumps(dict(output=str(path), **{k: report[k] for k in
                         ("target_lang", "ok", "expected", "passed", "failed", "error_counts")}), ensure_ascii=False))
        ok = ok and report["ok"]
    return int(not ok)


if __name__ == "__main__":
    raise SystemExit(main())

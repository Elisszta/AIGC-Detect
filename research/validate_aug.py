"""质检增强输出。输入为含 id、parent_group_id、text 的 JSON 数组，ID 与源文清单一致。"""
import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from research.prepare_aug_manifests import A1_BANDS
from track1.data import extent, normalize, read, write
from track1.evaluation import format_text

A1_LENGTH_RATIO = (.90, 1.10)
TRANS_LENGTH_RATIOS = {"zh": (1., 6.), "default": (.50, 2.50)}
SCRIPTS = {"ru": "CYRILLIC", "es": "LATIN"}
MIN_SCRIPT_RATIO = .85
CHAT_MARKER = re.compile(r"<\|[^>\n]+\|>|\[/?INST\]", re.IGNORECASE)
WRAPPER = re.compile(
    r'''\A\s*(?:```|~~~|\{\s*"(?:text|translation|output)"\s*:|'''
    r"</?(?:text|output|translation|assistant)\b|"
    r"(?:[#>*_\s]*)(?:translation|translated text|output|assistant|revised text|edited text|"
    r"polished text|corrected (?:text|version)|traducción|tradução|traduction|übersetzung|"
    r"перевод|(?:конечно[,!.]\s*)?вот\s+(?:ваш\s+)?перевод|"
    r"翻译|译文|润色后(?:的文本)?|以下是(?:翻译|译文|润色后的文本)|الترجمة|النص المنقح)\s*[*_]*[:：]|"
    r"(?:sure[,!.]\s*|of course[,!.]\s*)?here(?: is|['’]s) (?:the|your|a) "
    r"(?:translation|translated|revised|edited|polished|corrected)|"
    r"(?:¡?(?:claro|por supuesto)[,!.]\s*)?(?:aquí tienes|aquí está|voici|aqui está|hier ist) (?:la|le|a|die) "
    r"(?:traducción|traduction|tradução|übersetzung))",
    re.IGNORECASE,
)
REFUSAL = re.compile(
    r"\A\s*(?:(?:i(?:['’]m| am) sorry|sorry)[,.!]?\s*(?:but\s+)?|unfortunately,?\s*)?"
    r"(?:as an ai\b|i (?:cannot|can['’]t|am unable to|won['’]t) "
    r"(?:help|assist|comply|translate|edit|polish|provide|complete|fulfill|process)|"
    r"lo siento[,，]?\s*(?:pero\s*)?no puedo|no (?:puedo|me es posible) (?:traducir|ayudar)|"
    r"(?:извините|простите)[,.]?\s*(?:но\s*)?я не могу|я не могу (?:перевести|помочь)|"
    r"(?:抱歉|对不起)[，,。 ]*(?:但[，, ]*)?(?:我)?(?:无法|不能)|"
    r"je ne peux pas (?:traduire|aider)|ich kann (?:das nicht übersetzen|nicht helfen)|"
    r"não posso (?:traduzir|ajudar)|لا أستطيع (?:الترجمة|المساعدة))",
    re.IGNORECASE,
)
WRAPPER_FOOTER = re.compile(r"(?:\n\s*|\A)(?:let me know if (?:you|there)|hope this helps)[^\n]*\s*\Z",
                            re.IGNORECASE)


def formatting_key(text):
    # 先去掉不可见字符，避免它们阻断字母和重音的规范化组合。
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Cf" and ch not in "\u034f\u17b4\u17b5"
                   and "VARIATION SELECTOR" not in unicodedata.name(ch, ""))
    # 大小写、空白、列表标记、标点和排版符号的差异不计为正文修改。
    return "".join(ch for ch in normalize(format_text(text)) if unicodedata.category(ch)[0] in "LMN")


def index_sources(sources, mode):
    if not isinstance(sources, list) or not sources:
        raise ValueError("源文清单应为非空 JSON 数组")
    indexed, labels = {}, defaultdict(set)
    for row in sources:
        if not isinstance(row, dict):
            raise ValueError("源文清单中的记录应为 JSON 对象")
        gid, label, text = (row.get(key) for key in ("parent_group_id", "label", "text"))
        if (not isinstance(gid, str) or not gid or type(label) is not int or label not in (0, 1, 2)
                or row.get("id") != f"{gid}/{label}" or not isinstance(row.get("lang"), str)
                or not isinstance(text, str) or not text.strip()):
            raise ValueError("源文清单须含有效 id、parent_group_id、label、lang 和 text")
        if mode == "validate-a1" and (label != 0 or row.get("edit_band") not in tuple(A1_BANDS)):
            raise ValueError(f"A1 源文必须是带有效 edit_band 的 HWT：{row['id']}")
        if row["id"] in indexed:
            raise ValueError(f"源文 ID 重复：{row['id']}")
        indexed[row["id"]] = row
        labels[gid].add(label)
    if mode == "validate-trans" and any(values != {0, 1, 2} for values in labels.values()):
        raise ValueError("翻译源文清单须包含每个 parent_group_id 的完整三元组")
    return indexed


def check_text(text, source, source_forms, target_lang):
    original = source["text"]
    canonical = formatting_key(text)
    errors, metrics = [], {}
    if not canonical:
        errors.append("empty_text")
    if CHAT_MARKER.search(text) or WRAPPER.match(text) or WRAPPER_FOOTER.search(text):
        errors.append("prompt_wrapper")
    if REFUSAL.match(normalize(text)):
        errors.append("refusal")
    if text == original:
        errors.append("exact_copy")
    elif canonical and canonical == formatting_key(original):
        errors.append("format_only_copy")
    elif canonical and canonical in source_forms:
        errors.append("copy_of_other_source")
    ratio = len(text.strip()) / len(original.strip())
    metrics["length_ratio"] = ratio
    if target_lang is None:
        minimum, maximum = A1_LENGTH_RATIO
        band = source["edit_band"]
        low, high = A1_BANDS[band]
        distance = float(extent(normalize(original), normalize(text), target="ngram3"))
        metrics.update(edit_band=band, edit_distance=distance)
        if not low < distance <= high:
            errors.append("edit_distance_out_of_band")
    else:
        minimum, maximum = TRANS_LENGTH_RATIOS.get(source["lang"], TRANS_LENGTH_RATIOS["default"])
        letters = [ch for ch in unicodedata.normalize("NFKC", text) if ch.isalpha()]
        script = SCRIPTS[target_lang] + " "
        script_ratio = sum(unicodedata.name(ch, "").startswith(script) for ch in letters) / max(1, len(letters))
        metrics["target_script_ratio"] = script_ratio
        if script_ratio < MIN_SCRIPT_RATIO:
            errors.append("wrong_script")
    if not minimum <= ratio <= maximum:
        errors.append("length_ratio_out_of_band")
    return errors, metrics


def validate(mode, sources, generated, target_lang=None):
    expected = index_sources(sources, mode)
    if not isinstance(generated, list):
        raise ValueError("待质检输出应为 JSON 数组")
    source_forms = {formatting_key(row["text"]) for row in expected.values()}
    id_counts = Counter(row["id"] for row in generated if isinstance(row, dict) and isinstance(row.get("id"), str))
    rows = []
    for index, row in enumerate(generated):
        doc_id = row.get("id") if isinstance(row, dict) else None
        errors, metrics = [], {}
        if not isinstance(doc_id, str) or not doc_id:
            errors.append("invalid_id")
        elif doc_id not in expected:
            errors.append("unknown_id")
        else:
            source = expected[doc_id]
            if id_counts[doc_id] > 1:
                errors.append("duplicate_id")
            if row.get("parent_group_id") != source["parent_group_id"]:
                errors.append("parent_group_id_mismatch")
            if target_lang is not None and row.get("target_lang", target_lang) != target_lang:
                errors.append("target_lang_mismatch")
            if not isinstance(row.get("text"), str):
                errors.append("invalid_text")
            else:
                checks, metrics = check_text(row["text"], source, source_forms, target_lang)
                errors.extend(checks)
        rows.append(dict(index=index, id=doc_id if isinstance(doc_id, str) else None, errors=errors, metrics=metrics))
    missing = sorted(expected.keys() - id_counts.keys())
    error_counts = Counter(error for row in rows for error in row["errors"])
    if missing:
        error_counts["missing_id"] = len(missing)
    passed = sum(not row["errors"] for row in rows)
    return dict(version=1, mode=mode, target_lang=target_lang, ok=not error_counts, expected=len(expected),
                received=len(rows), passed=passed, failed=len(rows) - passed, missing_ids=missing,
                error_counts=dict(error_counts), rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="mode", required=True)
    for mode in ("validate-a1", "validate-trans"):
        sub = subcommands.add_parser(mode)
        sub.add_argument("--sources", type=Path, required=True, help="源文清单，可使用单个分片")
        sub.add_argument("--input", type=Path, required=True, help="待质检的生成结果")
        sub.add_argument("--report", type=Path, help="质检报告路径，省略时输出到标准输出")
        if mode == "validate-trans":
            sub.add_argument("--target-lang", choices=SCRIPTS, required=True, help="每次质检一种目标语和一个引擎")
    args = parser.parse_args()
    target_lang = getattr(args, "target_lang", None)
    try:
        report = validate(args.mode, read(args.sources), read(args.input), target_lang)
    except (OSError, ValueError) as exc:
        report = dict(version=1, mode=args.mode, target_lang=target_lang, ok=False, input_error=str(exc))
    if args.report:
        write(args.report, report)
    else:
        print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    return int(not report["ok"])


if __name__ == "__main__":
    raise SystemExit(main())

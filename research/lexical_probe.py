"""官方 v1 整篇词法探针。仅解码 manifest 允许的 train/dev 记录。"""
import argparse
import json
import mmap
import os
import re
import sys
import unicodedata
from collections import Counter
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack, vstack
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize as l2
from threadpoolctl import threadpool_limits

from track1.data import DIGEST, FIELDS, atomic, digest, read

SEED = 41
WINNER_WEIGHTS = {'logistic': 0.65, 'style': 0.35}
VALIDATED_SPLIT = "7c777eb6938483b8cd94d320384ced00057c0503591ef7b9ae63c044f3616934"
RAW_RECORD = re.compile(rb'(?m)^  \{"group_id"\s*:\s*"(train-\d+)"')
VECTORS = (
    HashingVectorizer(analyzer="char", ngram_range=(2, 6), n_features=2**22,
                      norm=None, alternate_sign=False, lowercase=False, dtype=np.float32),
    HashingVectorizer(analyzer="word", ngram_range=(1, 2), n_features=2**20,
                      norm=None, alternate_sign=False, lowercase=True, dtype=np.float32,
                      token_pattern=r"(?u)\b[^\W_]+\b"),
)
PUNCTUATION = "\n\r\t ,.;:!?-–—()[]{}\"'“”‘’，。！？、：；（）《》、…،؛؟#*_/|<>~"
MARKERS = {
    "blank_line": r"\r?\n[^\S\r\n]*\r?\n",
    "line_break": r"[\r\n]",
    "line_bullet": r"(?m)^[^\S\n]*(?:[-*+•◦▪]|\d+[.)])[^\S\n]+",
    "markdown_heading": r"(?m)^[^\S\n]*#{1,6}[^\S\n]+\S",
    "markdown_bold": r"\*\*[^*\r\n]+\*\*|(?<!\w)__[^_\r\n]+__(?!\w)",
    "markdown_fence": r"(?m)^[^\S\n]*```",
    "markdown_link": r"\[[^\]\r\n]+\]\([^\s)]+\)",
    "url": r"https?://[^\s]+",
    "long_spaces": r"[^\S\r\n]{2,}",
    "has_digit": r"\d",
    "em_dash": r"—",
    "ascii_colon": r":",
    "cjk_comma": r"，",
    "arabic_comma": r"،",
    "curly_quote": r"[“”‘’]",
    "exclamation": r"[!！]",
    "question": r"[?？؟]",
    "ellipsis": r"…|\.{3}",
    "fullwidth": r"[\uff01-\uff60\uffe0-\uffe6]",
}
MARKERS = {name: re.compile(pattern) for name, pattern in MARKERS.items()}
SCRIPTS = ("Latin", "Han", "Arabic", "Cyrillic", "Kana", "Hangul", "Other")
TOKEN = re.compile(r"[\u3400-\u9fff]|[^\W_]+")
SENTENCE = re.compile(r"[.!?。！？؟]+")
PUNCTUATION = "".join(dict.fromkeys(PUNCTUATION))


def guard(work):
    """拦截对 work 内所有非白名单文件的打开，包括导出路径重定向。"""
    work = Path(work).resolve()
    allowed = {work / "raw/train.json", work / "split.json"}
    if any(path.resolve() != path for path in allowed):
        raise ValueError("输入路径必须为白名单内的普通文件路径")

    def audit(event, args):
        if event != "open" or isinstance(args[0], int):
            return
        path, _, flags = args
        path = Path(os.fsdecode(path)).resolve()
        if path.is_relative_to(work):
            if path not in allowed or flags & (os.O_CREAT | os.O_WRONLY | os.O_RDWR | os.O_TRUNC):
                raise PermissionError(f"阻止打开 work 下的文件 {path}")
    sys.addaudithook(audit)


def load_folds(work, phases=("train", "dev")):
    if not phases or len(set(phases)) != len(phases) or set(phases) - {"train", "dev"}:
        raise ValueError("只允许 train / dev")
    source, manifest = work / "raw/train.json", work / "split.json"
    split_hash = digest(manifest)
    if split_hash != VALIDATED_SPLIT:
        raise ValueError("切分清单与已验证 v1 不一致")
    split = read(manifest)
    if split["split_version"] != 1 or split["source_sha256"] != DIGEST or digest(source) != DIGEST:
        raise ValueError("官方 v1 或 manifest 指纹校验失败")
    allowed = {gid: entry for gid, entry in split["groups"].items() if entry[0] in phases}
    rows = {phase: [] for phase in phases}
    owners, seen = {}, set()
    with source.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
        for match in RAW_RECORD.finditer(mapped):
            gid = match[1].decode("ascii")
            if gid not in allowed:
                continue
            if gid in seen:
                raise ValueError(f"重复的组 {gid}")
            seen.add(gid)
            end = mapped.find(b"\n", match.end())
            raw = json.loads(mapped[match.start():end].rstrip().removesuffix(b","))
            phase, lang, cluster = allowed[gid]
            if (raw["group_id"] != gid or not cluster or owners.setdefault(cluster, phase) != phase
                    or any(not isinstance(raw[key], str) or not raw[key].strip() for key in FIELDS)):
                raise ValueError(f"数据结构或簇归属有误 {gid}")
            for label, key in enumerate(FIELDS):
                rows[phase].append(dict(id=f"{gid}/{label}", group=gid, cluster=cluster, lang=lang,
                                        text=raw[key], original=raw[FIELDS[0]], label=label))
    if seen != allowed.keys() or any(not part for part in rows.values()):
        raise ValueError("解码的组与 train/dev 白名单不一致")
    return rows, split_hash


@lru_cache(maxsize=16384)
def char_kind(ch):
    kind = unicodedata.category(ch)
    if kind[0] != "L":
        return kind[0], None
    name = unicodedata.name(ch, "")
    if name.startswith(("CJK ", "IDEOGRAPHIC ")):
        script = "Han"
    elif name.startswith(("HIRAGANA ", "KATAKANA ")):
        script = "Kana"
    else:
        first = name.split(" ", 1)[0].title()
        script = first if first in SCRIPTS else "Other"
    return kind[0], script


def character_counts(counter):
    kinds, scripts = Counter(), Counter()
    for char, count in counter.items():
        kind, script = char_kind(char)
        kinds[kind] += count
        if script:
            scripts[script] += count
    return kinds, scripts


def lengths_stats(values):
    return (np.mean(values), np.std(values), np.max(values)) if len(values) else (0., 0., 0.)


def style(text):
    size = max(len(text), 1)
    chars = Counter(text)
    kinds, scripts = character_counts(chars)
    counts = np.array(list(chars.values()), dtype=float)
    probs = counts / size
    folded = text.casefold()
    words = TOKEN.findall(folded)
    word_counts = Counter(words)
    sentence_lengths = [len(part.strip()) for part in SENTENCE.split(text) if part.strip()]
    paragraph_lengths = [len(part.strip()) for part in MARKERS["blank_line"].split(text) if part.strip()]
    line_lengths = [len(part.strip()) for part in text.splitlines() if part.strip()]
    tail = text.rstrip()[-1:]
    features = [
        np.log1p(len(text)), np.log1p(len(words)), np.log1p(len(word_counts)),
        len(word_counts) / max(1, len(words)), len(chars) / size,
        -np.sum(probs * np.log2(probs)), -np.sum(probs * np.log2(probs)) / np.log2(max(2, len(chars))),
        sum(n == 1 for n in word_counts.values()) / max(1, len(word_counts)),
        max(word_counts.values(), default=0) / max(1, len(words)),
        sum(n for c, n in chars.items() if c.isupper()) / size,
        sum(n for c, n in chars.items() if c.isspace()) / size,
        sum(n for c, n in chars.items() if c.isascii()) / size,
        bool(tail and tail in ".!?。！？؟"), text != text.strip(),
        *lengths_stats([len(word) for word in words]),
    ]
    for values in (sentence_lengths, paragraph_lengths, line_lengths):
        features.extend((np.log1p(len(values)), *np.log1p(lengths_stats(values))))
    features.extend(kinds[kind] / size for kind in "LMNPSZC")
    features.extend(scripts[script] / size for script in SCRIPTS)
    features.extend(np.log1p(1000 * chars[c] / size) for c in PUNCTUATION)
    features.extend(np.log1p(1000 * len(pattern.findall(text)) / size) for pattern in MARKERS.values())
    return features


def count_blocks(texts, vector):
    for i in range(0, len(texts), 128):
        yield vector.transform(texts[i:i + 128])


def tfidf(matrix, columns, idf):
    matrix.data *= (columns[matrix.indices] >= 0)
    matrix.eliminate_zeros()
    matrix = csr_matrix((matrix.data, columns[matrix.indices], matrix.indptr),
                        shape=(matrix.shape[0], len(idf)))
    np.log(matrix.data, out=matrix.data)
    matrix.data += 1
    matrix.data *= idf[matrix.indices]
    return l2(matrix, copy=False)


def lexical_fit(texts, vector, keep):
    df = np.zeros(vector.n_features, dtype=np.int32)
    blocks = []
    for block in count_blocks(texts, vector):
        np.add.at(df, block.indices, 1)
        blocks.append(block)
    selected = df >= keep
    columns = np.full(vector.n_features, -1, dtype=np.int32)
    columns[selected] = np.arange(selected.sum(), dtype=np.int32)
    idf = (1 + np.log((1 + len(texts)) / (1 + df[selected]))).astype(np.float32)
    matrix = vstack([tfidf(block, columns, idf) for block in blocks], format="csr")
    return matrix, (columns, idf)


def lexical_transform(texts, vector, state):
    return vstack([tfidf(block, *state) for block in count_blocks(texts, vector)], format="csr")


def combine_features(char, word):
    word.data *= .7
    return l2(hstack((char, word), format="csr"), copy=False)

def fit(train):
    """用训练折拟合固定权重的词法和文体分量。"""
    texts = [row["text"] for row in train]
    labels = np.asarray([row["label"] for row in train])
    style_features = np.asarray([style(text) for text in texts], dtype=np.float32)
    style_model = HistGradientBoostingClassifier(
        learning_rate=.09, max_iter=240, max_leaf_nodes=31, l2_regularization=2.,
        early_stopping=False, random_state=SEED,
    ).fit(style_features, labels)
    char, char_state = lexical_fit(texts, VECTORS[0], keep=4)
    word, word_state = lexical_fit(texts, VECTORS[1], keep=3)
    matrix = combine_features(char, word)
    del char, word
    lexical_model = LogisticRegression(
        C=32, solver="saga", random_state=SEED, max_iter=160, tol=8e-4,
    ).fit(matrix, labels)
    return dict(char=char_state, word=word_state, logistic=lexical_model, style=style_model,
                weights=WINNER_WEIGHTS, split_sha256=VALIDATED_SPLIT)


def predict_texts(texts, model):
    """批量计算相互独立的单篇三类概率。"""
    if not texts:
        return np.empty((0, 3))
    features = np.asarray([style(text) for text in texts], dtype=np.float32)
    p_style = model["style"].predict_proba(features)
    char, word = (lexical_transform(texts, vector, model[name])
                  for vector, name in zip(VECTORS, ("char", "word")))
    p_lexical = model["logistic"].predict_proba(combine_features(char, word))
    return WINNER_WEIGHTS["logistic"] * p_lexical + WINNER_WEIGHTS["style"] * p_style


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    fitting = commands.add_parser("fit", help="用 v1 的训练折拟合固定配置")
    fitting.add_argument("--work", type=Path, default=Path("work"))
    fitting.add_argument("--checkpoint", type=Path, required=True)
    predict = commands.add_parser("predict", help="为一份 UTF-8 文档预测")
    predict.add_argument("--checkpoint", type=Path, required=True)
    predict.add_argument("--text-file", type=Path, required=True)
    args = cli.parse_args()
    if args.command == "fit":
        work = args.work.resolve()
        checkpoint = args.checkpoint.resolve()
        if checkpoint.is_relative_to(work):
            cli.error("检查点须保存到 work 之外")
        guard(work)
        folds, _ = load_folds(work, ("train",))
        with threadpool_limits(limits=4):
            model = fit(folds["train"])
        atomic(checkpoint, lambda tmp: joblib.dump(model, tmp))
        print(f"已训练 {len(folds['train'])} 篇，检查点 {checkpoint}")
    else:
        model = joblib.load(args.checkpoint)
        if model["split_sha256"] != VALIDATED_SPLIT or model["weights"] != WINNER_WEIGHTS:
            cli.error("检查点与通过验证的原型配置不一致")
        text = args.text_file.read_text(encoding="utf-8")
        probabilities = predict_texts([text], model)[0]
        print(json.dumps(dict(label=int(probabilities.argmax()), probabilities=probabilities.tolist())))


if __name__ == "__main__":
    main()

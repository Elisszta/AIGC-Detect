"""官方 train.json 上的 CPU 先导实验。依赖 Python 3 和 NumPy。"""

import argparse
import hashlib
import itertools
import json
import re
from pathlib import Path

import numpy as np


# 规划阶段已取得的 v1 字节分片内的完整记录；指定 ID 使全文件可以复现实验。
RANGES = [(1, 1261), (2515, 3769), (3771, 5029), (5031, 6279),
          (6281, 7521), (7523, 8746), (8748, 10006), (10008, 11290),
          (11292, 12567), (12569, 13795), (16297, 17551)]
FIELDS = ("human_written_text", "llm_generated_text", "llm_refined_text")
LATIN_WORDS = {
    "en": "the and that with for this from which are have was were their",
    "fr": "le la les des une du dans pour qui avec est sont cette aux",
    "de": "der die das und den dem des mit ist von für im zu auf",
    "es": "el la los las una en del para por que con su sus pero",
    "pt": "o a os as uma em no na do da dos das para por que não",
}
LATIN_WORDS = {lang: frozenset(words.split()) for lang, words in LATIN_WORDS.items()}
PERMUTATIONS = np.eye(3)[list(itertools.permutations(range(3)))].reshape(6, 9)


def language_bucket(text):
    """训练集对照用的语种代理，绝不作为模型输入。"""
    letters = text[:1600].lower()
    for name, pattern in [("zh", r"[\u3400-\u9fff]"), ("ar", r"[\u0600-\u06ff]"),
                          ("ru", r"[\u0400-\u04ff]")]:
        if len(re.findall(pattern, letters)) >= 30:
            return name
    words = re.findall(r"[^\W\d_]+", letters)
    scores = {k: sum(w in dictionary for w in words) for k, dictionary in LATIN_WORDS.items()}
    best = max(scores.values())
    winners = [k for k in scores if scores[k] == best]
    return winners[0] if best >= 3 and len(winners) == 1 else "unknown"


def features(text):
    size = max(1, len(text))
    words = re.findall(r"[^\W\d_]+", text.lower())
    sentences = [len(s.strip()) for s in re.split(r"[.!?。！？؟]+", text) if s.strip()]
    chunks = np.asarray(sentences or [0])
    punctuation = ["\n", "\t", " ", ",", ".", ";", ":", "!", "?", "-", "—", "(", ")", '"',
                   "“", "”", "，", "。", "、", "：", "،", "#", "*", "[", "]"]
    rates = [np.log1p(1000 * text.count(c) / size) for c in punctuation]
    extra = [np.log1p(size), np.log1p(len(words)), np.log1p(len(set(words))),
             np.log1p(len(chunks)), np.log1p(chunks.mean()), np.log1p(chunks.std()),
             np.log1p(1000 * sum(c.isdigit() for c in text) / size),
             np.log1p(1000 * sum(c.isupper() for c in text) / size)]
    return rates + extra


def load_rows(path):
    records = sorted(json.loads(path.read_text()), key=lambda r: r["group_id"])
    rows = []
    for r in records:
        number = int(r["group_id"].split("-")[-1])
        if any(lo <= number <= hi for lo, hi in RANGES):
            rows.append(r)
    assert len(rows) == len({r["group_id"] for r in rows}) == 13789
    hashes = {hashlib.sha256(r[k].encode()).digest() for r in rows for k in FIELDS}
    assert len(hashes) == 3 * len(rows), "存在完全相同的文本，请先按重复来源簇切分。"
    return rows


def softmax(a):
    exp = np.exp(a - a.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def fit(x, weight):
    """同一正则强度、优化器和计算步数；置换损失按每篇文本归一化。"""
    n, _, width = x.shape
    x_flat = x.reshape(-1, width)
    identity = np.eye(3)
    params = np.zeros((width, 3))
    first, second = np.zeros_like(params), np.zeros_like(params)
    for step in range(1, 181):
        logits = (x_flat @ params).reshape(n, 3, 3)
        residual = softmax(logits) - identity
        if weight:
            scores = logits.reshape(n, 9) @ PERMUTATIONS.T
            expected = (softmax(scores) @ PERMUTATIONS).reshape(n, 3, 3)
            residual = (residual + weight * (expected - identity)) / (1 + weight)
        grad = (x_flat.T @ residual.reshape(-1, 3)) / (3 * n)
        grad[:-1] += .005 * params[:-1]
        first = .9 * first + .1 * grad
        second = .999 * second + .001 * grad**2
        params -= .04 * (first / (1 - .9**step)) / (np.sqrt(second / (1 - .999**step)) + 1e-8)
    return params


def shuffled_groups(x, langs, lengths, seed):
    # 在推定语种和人工稿长度四分位内独立循环平移，每篇原样使用一次。
    rng = np.random.default_rng(seed)
    result = x.copy()
    for lang in sorted(set(langs)):
        pool = np.flatnonzero(langs == lang)
        for bucket in np.array_split(pool[np.argsort(lengths[pool], kind="stable")], 4):
            ids = rng.permutation(bucket)
            if len(ids) < 3:
                continue
            offsets = rng.choice(np.arange(1, len(ids)), 2, replace=False)
            for cls, shift in enumerate(offsets, 1):
                result[ids, cls] = x[np.roll(ids, shift), cls]
    return result


def f1(matrices):
    denom = matrices.sum(axis=-2) + matrices.sum(axis=-1)
    return 2 * matrices.diagonal(axis1=-2, axis2=-1) / np.maximum(denom, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_json", type=Path)
    args = parser.parse_args()
    rows = load_rows(args.train_json)
    x = np.array([[features(r[k]) for k in FIELDS] for r in rows])
    langs = np.array([language_bucket(r[FIELDS[0]]) for r in rows])
    lengths = np.array([len(r[FIELDS[0]]) for r in rows])
    print("语种代理计数", {k: int((langs == k).sum()) for k in sorted(set(langs))}, flush=True)
    for seed in (41, 73, 107):
        rng = np.random.default_rng(seed)
        dev = np.zeros(len(rows), dtype=bool)
        for lang in sorted(set(langs)):
            ids = rng.permutation(np.flatnonzero(langs == lang))
            dev[ids[:round(.2 * len(ids))]] = True
        flat = x[~dev].reshape(-1, x.shape[-1])
        scaled = (x - flat.mean(0)) / np.maximum(flat.std(0), 1e-5)
        scaled = np.concatenate([scaled, np.ones((*scaled.shape[:2], 1))], axis=-1)
        train = scaled[~dev]
        shuffled = shuffled_groups(train, langs[~dev], lengths[~dev], seed)
        cms = {}
        for name, xx, weight in [("CE", train, 0), ("random", shuffled, 1), ("real", train, 1)]:
            params = fit(xx, weight)
            # 每条的 argmax 仅依赖于自己的特征；保留组轴供之后的区间估计使用。
            pred = np.argmax(scaled[dev] @ params, axis=-1)
            cms[name] = np.eye(3, dtype=int)[pred]
            values = f1(cms[name].sum(0))
            print(seed, name, len(pred), "三类F1", values.round(5), "Macro", round(values.mean(), 5), flush=True)
        # 同时重抽每组的三篇、所有模型的预测，得到配对差；不把重复切分当成独立实验。
        draws = rng.multinomial(len(pred), np.full(len(pred), 1 / len(pred)), size=1500)
        def boot(name):
            return f1((draws @ cms[name].reshape(-1, 9)).reshape(-1, 3, 3)).mean(1)
        for ref in ("CE", "random"):
            ci = np.quantile(boot("real") - boot(ref), [.025, .975])
            print(seed, "real -", ref, "95%区间", ci.round(5), flush=True)


if __name__ == "__main__":
    main()

"""训练折固定的诊断切片，以及按来源簇配对的 Macro-F1 区间。"""
import re
import unicodedata

import numpy as np

from track1.data import extent, f1_metrics, metrics, normalize


def edit_distance(row):
    original, text = normalize(row["original"]), normalize(row["text"])
    if original == text:
        return 0.
    if not original or not text:
        return 1.
    return float(np.clip(extent(original, text), 0., 1.))


def format_text(text):
    text = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n")
    # 去掉行首列表标记，保留正文、大小写及词内连字符。
    text = re.sub(r"(?m)^[^\S\n]*(?:[-*+•◦▪]|\d+[.)])[^\S\n]+", "", text)
    return " ".join(text.split())


def format_probabilities(rows, probs, predict):
    normalized = [dict(r, text=format_text(r["text"])) for r in rows]
    if all(a["text"] == b["text"] for a, b in zip(rows, normalized)):
        return probs
    return predict(normalized)


def format_metrics(rows, probs, normalized):
    original_labels, labels = np.argmax(probs, axis=1), np.argmax(normalized, axis=1)
    result = f1_metrics([r["label"] for r in rows], labels)
    flips = int(np.count_nonzero(original_labels != labels))
    return dict(result, label_flips=flips, label_flip_rate=flips / len(rows) if rows else 0.)



def thresholds(train):
    return {"length_chars": np.quantile([len(r["text"]) for r in train], [.25, .75]).tolist(),
            "hlt_edit": np.quantile([edit_distance(r) for r in train if r["label"] == 2], [.25, .75]).tolist()}


def slice_masks(rows, cuts):
    lengths = np.array([len(r["text"]) for r in rows])
    edits = np.array([edit_distance(r) if r["label"] == 2 else np.nan for r in rows])
    return cuts, {"short": lengths <= cuts["length_chars"][0], "long": lengths >= cuts["length_chars"][1],
                  "light_hlt": edits <= cuts["hlt_edit"][0], "heavy_hlt": edits >= cuts["hlt_edit"][1]}


def bootstrap(rows, probs, seed=41):
    """同一 rows/seed 总是使用相同的簇抽样；先合并混淆计数，再求 Macro-F1。"""
    if not rows:
        raise ValueError("来源簇 bootstrap 需要评测样本")
    _, groups = np.unique([r["cluster"] for r in rows], return_inverse=True)
    tables = np.zeros((groups.max() + 1, 3, 3), dtype=int)
    np.add.at(tables, (groups, [r["label"] for r in rows], np.argmax(probs, axis=1)), 1)

    def macro(cm):
        return (2 * np.diag(cm) / np.maximum(cm.sum(0) + cm.sum(1), 1)).mean()

    rng = np.random.default_rng(seed)
    values = np.empty(1000)
    for i in range(len(values)):
        counts = np.bincount(rng.integers(len(tables), size=len(tables)), minlength=len(tables))
        values[i] = macro((counts @ tables.reshape(len(tables), 9)).reshape(3, 3))
    return float(macro(tables.sum(0))), values


def difference(left, right):
    return {"delta": left[0] - right[0], "ci95": np.quantile(left[1] - right[1], [.025, .975]).tolist()}


def paired(rows, left, right, seed=41):
    return difference(bootstrap(rows, left, seed), bootstrap(rows, right, seed))


def evaluate(rows, probs, slices=None, references=None, interval=False):
    result = metrics(rows, probs)
    if slices is not None:
        result["train_quartiles"], masks = slices
        y = np.asarray([r["label"] for r in rows])
        pred = np.argmax(probs, axis=1)
        result["slices"] = {k: f1_metrics(y[mask], pred[mask]) for k, mask in masks.items()}
    if references or interval:
        sample = bootstrap(rows, probs)
        if interval:
            result["macro_f1_ci95"] = np.quantile(sample[1], [.025, .975]).tolist()
        result["paired_by_cluster"] = {k: dict(run=run, **difference(sample, ref))
                                       for k, (run, ref) in (references or {}).items()}
    return result

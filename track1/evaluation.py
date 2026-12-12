"""训练折固定的诊断切片，以及按来源簇配对的 Macro-F1 区间。"""
import numpy as np

from track1.data import extent, f1_metrics, format_text, metrics, normalize

DEFAULT_BOOTSTRAP_DRAWS = 1000


def edit_distance(row):
    original, text = normalize(row["original"]), normalize(row["text"])
    if original == text:
        return 0.
    if not original or not text:
        return 1.
    return float(np.clip(extent(original, text), 0., 1.))


def format_probabilities(rows, probs, predict, *, reuse_unchanged=True):
    indices, changed = [], []
    for i, row in enumerate(rows):
        text = format_text(row["text"])
        if text != row["text"]:
            indices.append(i)
            changed.append(dict(row, text=text))
    if not indices:
        return probs
    if not reuse_unchanged:
        normalized = [dict(row) for row in rows]
        for i, row in zip(indices, changed):
            normalized[i] = row
        return predict(normalized)
    normalized = probs.copy()
    normalized[indices] = predict(changed)
    return normalized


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


def bootstrap(rows, probs, seed=41, draws=DEFAULT_BOOTSTRAP_DRAWS, *, clusters=None):
    """同一 rows/seed 总是使用相同的簇抽样；先合并混淆计数，再求 Macro-F1。"""
    clusters = [r["cluster"] for r in rows] if clusters is None else clusters
    if not rows or len(clusters) != len(rows):
        raise ValueError("来源簇 bootstrap 需要与评测样本逐篇对齐的簇")
    if type(draws) is not int or draws < 1:
        raise ValueError("bootstrap 抽样次数须为正整数")
    _, groups = np.unique(clusters, return_inverse=True)
    tables = np.zeros((groups.max() + 1, 3, 3), dtype=int)
    np.add.at(tables, (groups, [r["label"] for r in rows], np.argmax(probs, axis=1)), 1)

    def macro(cm):
        return (2 * np.diag(cm) / np.maximum(cm.sum(0) + cm.sum(1), 1)).mean()

    rng = np.random.default_rng(seed)
    values = np.empty(draws)
    flat = tables.reshape(len(tables), 9)
    for i in range(draws):
        counts = np.bincount(rng.integers(len(tables), size=len(tables)), minlength=len(tables))
        values[i] = macro((counts @ flat).reshape(3, 3))
    return float(macro(tables.sum(0))), values


def difference(left, right):
    if left[1].shape != right[1].shape:
        raise ValueError("配对 bootstrap 的抽样次数不一致")
    return {"delta": left[0] - right[0], "ci95": np.quantile(left[1] - right[1], [.025, .975]).tolist()}


def paired(rows, left, right, seed=41, draws=DEFAULT_BOOTSTRAP_DRAWS, *, clusters=None):
    return difference(bootstrap(rows, left, seed, draws, clusters=clusters),
                      bootstrap(rows, right, seed, draws, clusters=clusters))


def evaluate(rows, probs, slices=None, references=None, interval=False, *,
             draws=DEFAULT_BOOTSTRAP_DRAWS, clusters=None):
    result = metrics(rows, probs)
    if slices is not None:
        result["train_quartiles"], masks = slices
        y = np.asarray([r["label"] for r in rows])
        pred = np.argmax(probs, axis=1)
        result["slices"] = {k: f1_metrics(y[mask], pred[mask]) for k, mask in masks.items()}
    if references or interval:
        sample = bootstrap(rows, probs, draws=draws, clusters=clusters)
        if interval:
            result["macro_f1_ci95"] = np.quantile(sample[1], [.025, .975]).tolist()
        result["paired_by_cluster"] = {k: dict(run=run, **difference(sample, ref))
                                       for k, (run, ref) in (references or {}).items()}
    return result


def exposure_scenarios(native, ru, es, *, unequal_ru_share=.20):
    """将 HWT、LGT、HLT 顺序的混淆矩阵按总体份额混合。行是真值，列是预测。"""
    if not 0 < unequal_ru_share < .25 or unequal_ru_share == .125:
        raise ValueError("不均衡场景的俄语总体份额应在 (0, 0.25) 内且不能等于 0.125")
    populations = []
    for counts in (native, ru, es):
        cm = np.asarray(counts, dtype=float)
        total = cm.sum()
        if cm.shape != (3, 3) or not np.isfinite(total) or total <= 0 or (cm < 0).any():
            raise ValueError("各总体需要一张非负、总质量为正且有限的 3×3 混淆矩阵")
        populations.append(cm / total)
    result = {}
    for name, weights in (("0%", (1., 0., 0.)), ("10%", (.90, .05, .05)),
                          ("25%_equal", (.75, .125, .125)),
                          ("25%_unequal", (.75, unequal_ru_share, .25 - unequal_ru_share))):
        cm = sum(w * p for w, p in zip(weights, populations, strict=True))
        denom = cm.sum(0) + cm.sum(1)
        f1 = np.divide(2 * cm.diagonal(), denom, out=np.zeros(3), where=denom > 0)
        result[name] = dict(weights=dict(zip(("native", "ru", "es"), weights, strict=True)),
                            confusion=cm.tolist(), macro_f1=float(f1.mean()),
                            estimate="translation_sensitivity" if weights[1] else "native_only")
    return result

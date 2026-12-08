"""训练集内按来源簇产生折外预测，再按单篇文体上下文融合三个分类器。"""
import hashlib
import re
from collections import Counter

import numpy as np
from scipy.linalg import norm
from scipy.sparse import vstack
from scipy.special import expit
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.svm import LinearSVC

from track1 import lexical
from track1.data import normalize
from track1.evaluation import format_text

SENTENCE = re.compile(r"(?:[.!?…。！？؟۔।॥]+|[\r\n]{2,})")
KINDS = "LMNPSZC"
TRANSITIONS = ("LP", "PL", "PZ", "ZP", "PP", "PS", "SP")
STYLE_WIDTH = 253
STACK_WIDTH = 6 + 8 + 6 * 8
EXTRA_VECTORS = (clone(lexical.VECTORS[0]).set_params(ngram_range=(1, 1)),
                 clone(lexical.VECTORS[1]).set_params(ngram_range=(3, 3)))


def entropy(counts):
    counts = np.asarray(counts, dtype=float)
    probs = counts / max(1, counts.sum())
    p = probs[probs > 0]
    return float(-p @ np.log2(p))


def variation(sizes):
    if not len(sizes):
        return [0.] * 6
    sizes = np.asarray(sizes)
    mean, std = sizes.mean(), sizes.std()
    lo, hi = np.quantile(sizes, [.25, .75])
    return [np.log1p(len(sizes)), np.log1p(mean), np.log1p(std**2),
            std / max(1, mean), (hi - lo) / max(1, mean),
            np.abs(np.diff(sizes)).mean() / max(1, mean) if len(sizes) > 1 else 0.]


def transitions(text):
    kinds = [lexical.char_kind(ch)[0] if not ch.isspace() else "Z" for ch in text]
    pairs = Counter(map("".join, zip(kinds, kinds[1:])))
    return np.array([pairs[key] for key in TRANSITIONS], dtype=float) / max(1, len(text) - 1)


def segment_profile(text):
    counts = Counter(text)
    kinds, _ = lexical.character_counts(counts)
    tokens = lexical.TOKEN.findall(text.casefold())
    types = Counter(tokens)
    n = max(1, len(text))
    return np.r_[entropy(list(counts.values())), len(types) / max(1, len(tokens)),
                 sum(v == 1 for v in types.values()) / max(1, len(types)),
                 sum(c.isupper() * k for c, k in counts.items()) / n,
                 sum(c.isspace() * k for c, k in counts.items()) / n,
                 [kinds[k] / n for k in KINDS], transitions(text)]


def burstiness(text):
    """按单篇文本计算句段长度波动、标点转换与局部文体变化。"""
    sentence_lengths = [len(p.strip()) for p in SENTENCE.split(text) if p.strip()]
    paragraph_lengths = [len(p.strip()) for p in lexical.MARKERS["blank_line"].split(text) if p.strip()]
    punct_positions = [i for i, ch in enumerate(text) if lexical.char_kind(ch)[0] == "P"]
    segments = [text[len(text) * i // 3:len(text) * (i + 1) // 3] for i in range(3)]
    profile = np.stack([segment_profile(part) for part in segments])
    rates = []
    for i in range(12):
        part = text[len(text) * i // 12:len(text) * (i + 1) // 12]
        kinds, _ = lexical.character_counts(Counter(part))
        rates.append([kinds[k] / max(1, len(part)) for k in "LNPS"])
    return np.r_[variation(sentence_lengths), variation(paragraph_lengths),
                 variation(np.diff(punct_positions)), transitions(text),
                 profile.ravel(), np.diff(profile, axis=0).ravel(),
                 np.ptp(profile, axis=0), np.std(rates, axis=0)]


def style_matrix(texts):
    return np.asarray([np.r_[lexical.style(text), burstiness(text)] for text in texts], dtype=np.float32)


def train_groups(rows):
    parents = {r["cluster"]: r["cluster"] for r in rows}

    def root(group):
        while parents[group] != group:
            parents[group] = parents[parents[group]]
            group = parents[group]
        return group

    seen = {}
    for r in rows:
        text_hash = hashlib.sha256(normalize(format_text(r["text"])).encode()).digest()
        current = root(r["cluster"])
        previous = root(seen.setdefault(text_hash, current))
        parents[max(current, previous)] = min(current, previous)
    return np.array([root(r["cluster"]) for r in rows])


def folds(groups, seed):
    # 调参用过的 45% 来源簇始终留在基模型训练侧，剩余簇恰好折外预测一次。
    anchor, calibration = next(GroupShuffleSplit(n_splits=1, train_size=.45, random_state=seed)
                               .split(groups, groups=groups))
    splits = GroupKFold(n_splits=3, shuffle=True, random_state=seed)
    for train, hold in splits.split(calibration, groups=groups[calibration]):
        yield np.sort(np.r_[anchor, calibration[train]]), calibration[hold]


def counts(texts, channel):
    # 探针将额外阶数累加到原通道的同一哈希桶，再筛选 DF 和计算次线性 TF。
    return lexical.VECTORS[channel].transform(texts) + EXTRA_VECTORS[channel].transform(texts)


def fold_state(block, indices, minimum_df):
    df = np.zeros(block.shape[1], dtype=np.int32)
    for start in range(0, len(indices), 512):
        np.add.at(df, block[indices[start:start + 512]].indices, 1)
    return lexical.channel_state(df, len(indices), minimum_df)


def transform(blocks, model):
    return lexical.combine(lexical.tfidf(blocks[0], *model["char"]),
                           lexical.tfidf(blocks[1], *model["word"]))


def fold_matrix(blocks, indices, model):
    parts = []
    for start in range(0, len(indices), 512):
        ids = indices[start:start + 512]
        parts.append(transform([block[ids] for block in blocks], model))
    return vstack(parts, format="csr")


def fit_base(blocks, styles, labels, indices, seed):
    model = {name: fold_state(block, indices, floor)
             for block, name, floor in zip(blocks, ("char", "word"), (4, 3), strict=True)}
    matrix = fold_matrix(blocks, indices, model)
    y = labels[indices]
    model["logistic"] = LogisticRegression(C=64, solver="saga", random_state=seed,
                                            max_iter=160, tol=8e-4).fit(matrix, y)
    model["svc"] = LinearSVC(C=1., dual=True, random_state=seed, max_iter=3000, tol=1e-4).fit(matrix, y)
    del matrix
    if model["logistic"].n_iter_.max() == model["logistic"].max_iter or model["svc"].n_iter_ == model["svc"].max_iter:
        raise ValueError("词法基模型未收敛")
    model["style"] = HistGradientBoostingClassifier(
        learning_rate=.09, max_iter=lexical.STYLE_ITERATIONS, max_leaf_nodes=31,
        l2_regularization=2., early_stopping=False, random_state=seed,
    ).fit(styles[indices], y)
    return model


def svc_probabilities(margins, platt):
    scores = margins * platt[0] + platt[1]
    if not np.isfinite(scores).all():
        raise ValueError("SVC 校准得分溢出")
    p = expit(scores)
    totals = p.sum(axis=1, keepdims=True)
    if (totals == 0).any():
        raise ValueError("SVC 三类概率之和为零")
    return p / totals


def stack_features(lr, svc, style, features):
    logits = np.stack([np.log(np.maximum(p, 1e-8)) for p in (lr, svc, style)], axis=1)
    odds = (logits[:, :, :2] - logits[:, :, 2:]).reshape(len(features), 6)
    script_start = 17 + 3 * 4 + len(KINDS)
    scripts = features[:, script_start:script_start + len(lexical.SCRIPTS)]
    context = np.column_stack(((features[:, 0] - 7.7) / 2, scripts))
    interactions = (odds[:, :, None] * context[:, None, :]).reshape(len(features), -1)
    return np.column_stack((odds, context, interactions))


def fit_model(rows, cfg):
    seed = cfg["seed"]
    texts = [r["text"] for r in rows]
    labels = np.array([r["label"] for r in rows])
    styles = style_matrix(texts)
    # 只共享无状态的原始计数，词表、IDF 和三个分类器均在各自的训练折拟合。
    blocks = [vstack([counts(texts[i:i + lexical.BATCH_SIZE], channel)
                      for i in range(0, len(rows), lexical.BATCH_SIZE)], format="csr") for channel in (0, 1)]
    lr, margins, hgb = np.full((3, len(rows), 3), np.nan)
    held = []
    for train, hold in folds(train_groups(rows), seed):
        base = fit_base(blocks, styles, labels, train, seed)
        matrix = fold_matrix(blocks, hold, base)
        lr[hold] = base["logistic"].predict_proba(matrix)
        margins[hold] = base["svc"].decision_function(matrix)
        hgb[hold] = base["style"].predict_proba(styles[hold])
        held.append(hold)
        del base, matrix
    calibration = np.sort(np.concatenate(held))
    y = labels[calibration]
    margins = margins[calibration]
    platt = np.empty((2, 3))
    for label in range(3):
        sigmoid = LogisticRegression(C=100., solver="lbfgs", tol=1e-9).fit(margins[:, [label]], y == label)
        platt[:, label] = sigmoid.coef_[0, 0], sigmoid.intercept_[0]
    features = stack_features(lr[calibration], svc_probabilities(margins, platt), hgb[calibration], styles[calibration])
    stack = LogisticRegression(C=.1, solver="lbfgs", max_iter=500, tol=1e-6).fit(features, y)
    if stack.n_iter_.max() == stack.max_iter:
        raise ValueError("折外上下文分类器未收敛")
    base = fit_base(blocks, styles, labels, np.arange(len(rows)), seed)
    return dict(base, config=cfg, platt=platt, stack=stack)


def predict_batch(model, texts):
    # TF 和融合层的逐元素函数固定使用单篇形状；稀疏点积和树遍历仍可分批。
    matrix = vstack([transform([counts([text], i) for i in (0, 1)], model) for text in texts], format="csr")
    features = style_matrix(texts)
    lr = lexical.probabilities(model["logistic"].decision_function(matrix))
    margins = model["svc"].decision_function(matrix)
    hgb = lexical.probabilities(model["style"].decision_function(features))
    stack = model["stack"]
    scores = np.empty((len(texts), 3))
    for i in range(len(texts)):
        row = slice(i, i + 1)
        svc = svc_probabilities(margins[row], model["platt"])
        inputs = stack_features(lr[row], svc, hgb[row], features[row])
        scores[i] = (inputs * stack.coef_).sum(axis=1) + stack.intercept_
    return lexical.probabilities(scores)


def verify_model(model, width):
    if set(model) != {"config", "char", "word", "logistic", "svc", "style", "platt", "stack"}:
        raise ValueError("上下文模型的组件不完整")
    seed = model["config"]["seed"]
    lr, svc, style, stack = (model[k] for k in ("logistic", "svc", "style", "stack"))
    if (lr.C != 64 or lr.random_state != seed or lr.max_iter != 160 or lr.tol != 8e-4
            or lr.coef_.dtype != np.float32 or lr.intercept_.dtype != np.float32
            or not isinstance(svc, LinearSVC) or svc.C != 1. or svc.dual is not True
            or svc.random_state != seed or svc.max_iter != 3000 or svc.tol != 1e-4
            or not isinstance(stack, LogisticRegression) or stack.C != .1 or stack.solver != "lbfgs"
            or stack.max_iter != 500 or stack.tol != 1e-6):
        raise ValueError("上下文分类器参数与训练配置不符")
    for estimator, size in ((svc, width), (stack, STACK_WIDTH)):
        if (not np.array_equal(estimator.classes_, [0, 1, 2]) or estimator.n_features_in_ != size
                or estimator.coef_.shape != (3, size) or estimator.intercept_.shape != (3,)
                or any(a.dtype != np.float64 or not np.isfinite(a).all()
                       for a in (estimator.coef_, estimator.intercept_))):
            raise ValueError("上下文分类器权重无效")
    platt = model["platt"]
    if platt.shape != (2, 3) or platt.dtype != np.float64 or not np.isfinite(platt).all():
        raise ValueError("SVC 校准系数无效")
    limit = np.finfo(np.float64).max
    margins = np.array([norm(row) for row in svc.coef_]) + np.abs(svc.intercept_)
    # 对数优势截断在 ±log(1e8)，即使文本长度达到平台上限，交互项的绝对值也小于 400。
    stack_bounds = 400 * (np.abs(stack.coef_) / limit).sum(axis=1) + np.abs(stack.intercept_) / limit
    if (not np.isfinite(margins).all() or ((margins / limit) * np.abs(platt[0]) + np.abs(platt[1]) / limit > 1).any()
            or (stack_bounds > 1).any()):
        raise ValueError("上下文分类器系数可能导致得分溢出")
    lexical.verify_style(style, STYLE_WIDTH)
    if (style.learning_rate != .09 or style.l2_regularization != 2. or style.max_leaf_nodes != 31
            or style.early_stopping is not False or style.random_state != seed):
        raise ValueError("扩展文体分类器参数与训练配置不符")

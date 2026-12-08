"""整篇字符、词 TF-IDF 逻辑回归，以及固定比例的文体概率融合。"""
import pickle
import re
import unicodedata
from collections import Counter
from functools import lru_cache

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack, vstack
from scipy.special import softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.ensemble._hist_gradient_boosting.common import PREDICTOR_RECORD_DTYPE
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from track1.data import atomic

CANDIDATES = ("lexical", "lexical-style", "lexical-context")
BATCH_SIZE = 128
STYLE_WEIGHT = .35
STYLE_ITERATIONS = 240
VECTORS = (
    HashingVectorizer(analyzer="char", ngram_range=(2, 6), n_features=2**22,
                      norm=None, alternate_sign=False, lowercase=False, dtype=np.float32),
    HashingVectorizer(analyzer="word", ngram_range=(1, 2), n_features=2**20,
                      norm=None, alternate_sign=False, lowercase=True, dtype=np.float32,
                      token_pattern=r"(?u)\b[^\W_]+\b"),
)
PUNCTUATION = "\n\r\t ,.;:!?-–—()[]{}\"'“”‘’，。！？、：；（）《》…،؛؟#*_/|<>~"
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
    entropy = -np.sum(probs * np.log2(probs))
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
        entropy, entropy / np.log2(max(2, len(chars))),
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


def tfidf(counts, columns, idf):
    counts.data *= columns[counts.indices] >= 0
    counts.eliminate_zeros()
    matrix = csr_matrix((counts.data, columns[counts.indices], counts.indptr),
                        shape=(counts.shape[0], len(idf)))
    np.log(matrix.data, out=matrix.data)
    matrix.data += 1
    matrix.data *= idf[matrix.indices]
    return normalize(matrix, copy=False) if len(idf) else matrix


def channel_state(df, n_docs, minimum_df):
    selected = df >= minimum_df
    columns = np.full(len(df), -1, dtype=np.int32)
    columns[selected] = np.arange(selected.sum(), dtype=np.int32)
    idf = (1 + np.log((1 + n_docs) / (1 + df[selected]))).astype(np.float32)
    return columns, idf


def fit_channel(texts, vector, minimum_df):
    df = np.zeros(vector.n_features, dtype=np.int32)
    blocks = []
    for start in range(0, len(texts), BATCH_SIZE):
        counts = vector.transform(texts[start:start + BATCH_SIZE])
        np.add.at(df, counts.indices, 1)
        blocks.append(counts)
    columns, idf = channel_state(df, len(texts), minimum_df)
    for i, block in enumerate(blocks):
        blocks[i] = tfidf(block, columns, idf)
    return vstack(blocks, format="csr"), (columns, idf)


def combine(char, word):
    word.data *= .7
    return normalize(hstack((char, word), format="csr"), copy=False)


def fit(rows, path, cfg):
    if cfg["candidate"] == "lexical-context":
        from track1.context_stack import fit_model
        with threadpool_limits(limits=4):
            model = fit_model(rows, cfg)
        atomic(path, lambda tmp: joblib.dump(model, tmp))
        return
    texts = [r["text"] for r in rows]
    labels = np.asarray([r["label"] for r in rows])
    model = dict(config=cfg)
    with threadpool_limits(limits=4):
        char, model["char"] = fit_channel(texts, VECTORS[0], 4)
        word, model["word"] = fit_channel(texts, VECTORS[1], 3)
        matrix = combine(char, word)
        del char, word
        model["logistic"] = LogisticRegression(
            C=32, solver="saga", random_state=cfg["seed"], max_iter=160, tol=8e-4,
        ).fit(matrix, labels)
        del matrix
        if cfg["candidate"] == "lexical-style":
            features = np.asarray([style(text) for text in texts], dtype=np.float32)
            model["style"] = HistGradientBoostingClassifier(
                learning_rate=.09, max_iter=STYLE_ITERATIONS, max_leaf_nodes=31,
                l2_regularization=2., early_stopping=False, random_state=cfg["seed"],
            ).fit(features, labels)
    atomic(path, lambda tmp: joblib.dump(model, tmp))


def probabilities(scores):
    # 每次 softmax 都处理连续的三个分数，使单篇与不同批量走同一数值路径。
    if not np.isfinite(scores).all():
        raise ValueError("分类得分溢出，无法计算有限概率")
    return np.stack([softmax(row) for row in np.ascontiguousarray(scores)])


def load_weights(path):
    with open(path, "rb") as stream:
        # fit 写入单个未压缩对象，使对象末尾可直接对照文件末尾。
        if not stream.peek(1).startswith(pickle.PROTO):
            raise ValueError("词法权重须为未压缩的二进制 joblib")
        model = joblib.load(stream)
        if stream.read(1):
            raise ValueError("词法权重文件含尾随数据")
    return model


def predict_batch(model, texts):
    if model["config"]["candidate"] == "lexical-context":
        from track1.context_stack import predict_batch as predict_context
        return predict_context(model, texts)
    char, word = (tfidf(vector.transform(texts), *model[name])
                  for name, vector in zip(("char", "word"), VECTORS))
    probs = probabilities(model["logistic"].decision_function(combine(char, word)))
    if "style" in model:
        features = np.asarray([style(text) for text in texts], dtype=np.float32)
        style_probs = probabilities(model["style"].decision_function(features))
        probs = (1 - STYLE_WEIGHT) * probs + STYLE_WEIGHT * style_probs
    if (probs.shape != (len(texts), 3) or not np.isfinite(probs).all() or (probs < 0).any()
            or (probs > 1).any() or not np.allclose(probs.sum(axis=1), 1, rtol=0, atol=1e-6)):
        raise ValueError("词法模型输出的三类概率无效")
    return probs


def predict(rows, path):
    model = load_weights(path)
    parts = []
    with threadpool_limits(limits=4):
        for start in range(0, len(rows), BATCH_SIZE):
            texts = [r["text"] for r in rows[start:start + BATCH_SIZE]]
            parts.append(predict_batch(model, texts))
    return np.vstack(parts) if parts else np.empty((0, 3))


def verify(path, cfg):
    model = load_weights(path)
    if model["config"] != cfg or ("style" in model) != (cfg["candidate"] in ("lexical-style", "lexical-context")):
        raise ValueError("词法权重与候选配置不符")
    width = 0
    for name, vector in zip(("char", "word"), VECTORS):
        columns, idf = model[name]
        if (columns.shape != (vector.n_features,) or columns.dtype != np.int32
                or idf.ndim != 1 or idf.dtype != np.float32 or not np.isfinite(idf).all()
                or (idf < 1).any() or (columns < -1).any()
                or not np.array_equal(columns[columns >= 0], np.arange(len(idf), dtype=np.int32))):
            raise ValueError(f"{name} 的列映射或 IDF 无效")
        width += len(idf)
    logistic = model["logistic"]
    if (not isinstance(logistic, LogisticRegression) or logistic.solver != "saga" or not width
            or not np.array_equal(logistic.classes_, [0, 1, 2]) or logistic.n_features_in_ != width
            or logistic.coef_.shape != (3, width) or logistic.intercept_.shape != (3,)
            or not np.isfinite(logistic.coef_).all() or not np.isfinite(logistic.intercept_).all()):
        raise ValueError("整篇词法分类器权重无效")
    # 输入经 L2 归一化。按浮点上限缩放后检查点积上界，覆盖探针文本未命中的词项。
    limit = np.finfo(logistic.coef_.dtype).max
    for weights, bias in zip(logistic.coef_, logistic.intercept_):
        if np.linalg.norm(weights / limit) + abs(bias) / limit > 1:
            raise ValueError("词法分类器系数可能导致得分溢出")
    if cfg["candidate"] == "lexical-context":
        from track1.context_stack import verify_model
        verify_model(model, width)
    elif "style" in model:
        verify_style(model["style"], len(style("")))
    with threadpool_limits(limits=1):
        predict_batch(model, ["", "A short text.\n- 123 中文، نص"])


def verify_style(estimator, width):
    if (not isinstance(estimator, HistGradientBoostingClassifier)
            or estimator.n_features_in_ != width or not np.array_equal(estimator.classes_, [0, 1, 2])
            or estimator.n_iter_ != STYLE_ITERATIONS or estimator.n_trees_per_iteration_ != 3
            or estimator._baseline_prediction.shape != (1, 3) or not np.isfinite(estimator._baseline_prediction).all()):
        raise ValueError("文体分类器权重无效")
    limit = np.finfo(np.float64).max
    score_bounds = np.abs(estimator._baseline_prediction[0]) / limit
    for trees in estimator._predictors:
        if len(trees) != 3:
            raise ValueError("文体分类器缺少分类树")
        for label, tree in enumerate(trees):
            nodes = tree.nodes
            if nodes.ndim != 1 or nodes.dtype != PREDICTOR_RECORD_DTYPE or (nodes["is_leaf"] > 1).any():
                raise ValueError("文体分类树的节点类型无效")
            branch = np.flatnonzero(nodes["is_leaf"] == 0)
            if (not len(nodes) or not np.isfinite(nodes["value"]).all() or nodes["is_categorical"].any()
                    or not np.isfinite(nodes["num_threshold"][branch]).all()
                    or (nodes["feature_idx"][branch] < 0).any() or (nodes["feature_idx"][branch] >= width).any()
                    or any((nodes[side][branch] <= branch).any() for side in ("left", "right"))
                    or not np.array_equal(np.sort(np.r_[nodes["left"][branch], nodes["right"][branch]]),
                                          np.arange(1, len(nodes)))):
                raise ValueError("文体分类树的节点无效")
            score_bounds[label] += np.abs(nodes["value"][nodes["is_leaf"] == 1]).max() / limit
    if (score_bounds > 1).any():
        raise ValueError("文体分类树的累加得分可能溢出")

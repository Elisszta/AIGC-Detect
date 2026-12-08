"""分批拟合字符 TF-IDF，控制长篇多语数据的内存占用。"""
import random

import joblib
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import normalize

from track1.data import atomic

VECTORIZER = HashingVectorizer(analyzer="char", ngram_range=(3, 5), n_features=2**18,
                               lowercase=False, alternate_sign=False, norm=None, dtype=np.float32)


def chunks(items, size=32):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def counts(rows):
    return VECTORIZER.transform(r["text"] for r in rows)


def tfidf(matrix, idf):
    matrix.data *= idf[matrix.indices]
    return normalize(matrix, copy=False)


def fit(rows, path, seed):
    df = np.zeros(VECTORIZER.n_features, dtype=np.int64)
    for part in chunks(rows):
        np.add.at(df, counts(part).indices, 1)
    idf = (1 + np.log((1 + len(rows)) / (1 + df))).astype(np.float32)
    estimator = SGDClassifier(loss="log_loss", alpha=1e-5, random_state=seed, average=True)
    shuffled = list(rows)
    for epoch in range(3):
        random.Random(seed + epoch).shuffle(shuffled)
        for part in chunks(shuffled):
            estimator.partial_fit(tfidf(counts(part), idf), [r["label"] for r in part], classes=[0, 1, 2])
    atomic(path, lambda tmp: joblib.dump((idf, estimator), tmp))


def predict(rows, path, size=32):
    idf, estimator = joblib.load(path)
    return np.vstack([estimator.predict_proba(tfidf(counts(p), idf)) for p in chunks(rows, size)]) if rows else np.empty((0, 3))

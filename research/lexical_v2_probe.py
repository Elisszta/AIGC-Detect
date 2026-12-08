"""Train-only, full-document lexical experiment on official Track 1 v1."""
import argparse
import hashlib
import json
import mmap
import os
import pickle
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack, vstack
from scipy.optimize import minimize
from scipy.special import expit, softmax
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import normalize as l2
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from track1 import lexical
from track1.data import DIGEST, FIELDS, atomic, digest, normalize
from track1.evaluation import format_text

SEED = 41
SCRATCH = Path("/tmp/codex-lexical-v2")
WORK = Path("work").resolve()
SPLIT = "7c777eb6938483b8cd94d320384ced00057c0503591ef7b9ae63c044f3616934"
RECORD = re.compile(rb'(?m)^  \{"group_id"\s*:\s*"(train-\d+)"')
CHANNELS = {
    "char": lexical.VECTORS[0],
    "char1": clone(lexical.VECTORS[0]).set_params(ngram_range=(1, 1)),
    "word": lexical.VECTORS[1],
    "word3": clone(lexical.VECTORS[1]).set_params(ngram_range=(3, 3)),
}
SENTENCE = re.compile(r"(?:[.!?…。！？؟۔।॥]+|[\r\n]{2,})")
KINDS = "LMNPSZC"
TRANSITIONS = ("LP", "PL", "PZ", "ZP", "PP", "PS", "SP")


def log(*parts):
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def guard_work(extra=()):
    allowed = {WORK / "raw/train.json", WORK / "split.json", *extra}
    if any(path.resolve() != path for path in allowed):
        raise ValueError("work inputs must be real allowlisted paths")

    def read_only(event, args):
        if event == "open" and not isinstance(args[0], int):
            path = Path(os.fsdecode(args[0])).resolve()
            write = args[2] & (os.O_WRONLY | os.O_RDWR | os.O_TRUNC | os.O_CREAT | os.O_APPEND)
            if path.is_relative_to(WORK) and (write or path not in allowed):
                raise PermissionError(f"blocked work input: {path}")

    sys.addaudithook(read_only)


def load_rows(phase):
    """Decode only the requested phase's manifest tuples and raw records."""
    if phase not in ("train", "dev"):
        raise ValueError("expected train or dev")
    manifest, source = WORK / "split.json", WORK / "raw/train.json"
    if digest(manifest) != SPLIT or digest(source) != DIGEST:
        raise ValueError("official source or split fingerprint changed")
    pattern = re.compile(rb'"(train-\d+)":\s*\["' + phase.encode("ascii")
                         + rb'",\s*"([a-z]+)",\s*"(train-\d+)"\]')
    with manifest.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        allowed = {m[1]: (m[2].decode(), m[3].decode()) for m in pattern.finditer(buf)}
    assert len(allowed) == {"train": 15362, "dev": 1919}[phase]
    seen, rows = set(), []
    with source.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        for match in RECORD.finditer(buf):
            gid = match[1]
            if gid not in allowed:
                continue
            assert gid not in seen
            seen.add(gid)
            end = buf.find(b"\n", match.end())
            record = json.loads(buf[match.start():end].rstrip().removesuffix(b","))
            lang, cluster = allowed[gid]
            group = record["group_id"]
            assert group.encode() == gid
            for label, key in enumerate(FIELDS):
                text = record[key]
                assert isinstance(text, str) and text.strip()
                rows.append(dict(id=f"{group}/{label}", group=group, cluster=cluster, lang=lang,
                                 label=label, text=text, original=record[FIELDS[0]]))
    assert seen == allowed.keys()
    return rows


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
    """Within-document features. Every denominator and segment comes from this text."""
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


def raw_counts(texts, vector):
    return vstack([vector.transform(texts[i:i + 128]) for i in range(0, len(texts), 128)],
                  format="csr", dtype=np.float32)


def cache_counts(path, matrix):
    for key in ("data", "indices", "indptr"):
        np.save(path / f"{key}.npy", getattr(matrix, key))
    (path / "shape.json").write_text(json.dumps(list(matrix.shape)))


def cached_counts(path):
    shape = tuple(json.loads((path / "shape.json").read_text()))
    parts = tuple(np.load(path / f"{key}.npy", mmap_mode="r") for key in ("data", "indices", "indptr"))
    return csr_matrix(parts, shape=shape, copy=False)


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


def prepare(scratch):
    """Persist only cheap-to-verify inputs shared by the train-only fits."""
    rows = load_rows("train")
    texts = [r["text"] for r in rows]
    for name, vector in CHANNELS.items():
        path = scratch / ("counts_" + name)
        path.mkdir(exist_ok=True)
        if not (path / "shape.json").exists():
            started = time.monotonic()
            counts = raw_counts(texts, vector)
            cache_counts(path, counts)
            log("train counts", name, counts.shape, counts.nnz, f"{time.monotonic()-started:.1f}s")
            del counts
    if not (scratch / "styles.npy").exists():
        started = time.monotonic()
        np.save(scratch / "styles.npy", style_matrix(texts))
        log("train style features", f"{time.monotonic()-started:.1f}s")
    ids = [r["id"] for r in rows]
    labels = [r["label"] for r in rows]
    groups = train_groups(rows)
    np.savez(scratch / "train_keys.npz", ids=ids, y=labels, groups=groups, split=SPLIT, source=DIGEST)
    log("PREPARED", len(texts), "texts", len(set(groups)), "clusters")


# The C and TF grid is used only on the train-only tuning anchor.
GRID = [(16, True), (64, True), (16, False), (64, False)]
WITH_CHAR1 = (True, False, 32, True)
WITH_WORD3 = (True, True, 32, True)
STYLE_WIDTH = len(lexical.style(""))
META = {"oof_lr_hgb_plus": ("lr", "hgb_plus"),
        "oof_lr_svc_hgb": ("lr", "svc", "hgb"),
        "oof_lr_svc_hgb_plus": ("lr", "svc", "hgb_plus")}


def channels_for(config):
    use_char1, use_word3, _, _ = config
    return [("char", "char1") if use_char1 else ("char",),
            ("word", "word3") if use_word3 else ("word",)]


def selected_counts(blocks, channels, ids):
    counts = blocks[channels[0]][ids]
    if len(channels) == 2:
        counts += blocks[channels[1]][ids]
    return counts


def idf_state(blocks, names, take, minimum_df):
    width = blocks[names[0]].shape[1]
    df = np.zeros(width, dtype=np.int64)
    for start in range(0, len(take), 1024):
        counts = selected_counts(blocks, names, take[start:start + 1024])
        df += np.bincount(counts.indices, minlength=width)
    selected = df >= minimum_df
    columns = np.full(width, -1, dtype=np.int32)
    columns[selected] = np.arange(selected.sum(), dtype=np.int32)
    idf = (1 + np.log((1 + len(take)) / (1 + df[selected]))).astype(np.float32)
    return columns, idf


def vectorize(counts, state, sublinear):
    if sublinear:
        return lexical.tfidf(counts, *state)
    columns, idf = state
    counts.data *= columns[counts.indices] >= 0
    counts.eliminate_zeros()
    new_indices = columns[counts.indices]
    counts.data *= idf[new_indices]
    result = csr_matrix((counts.data, new_indices, counts.indptr), shape=(counts.shape[0], len(idf)))
    return l2(result, copy=False) if len(idf) else result


def fit_state_transform(blocks, take, config):
    names = channels_for(config)
    if isinstance(take, slice):
        take = np.arange(blocks["char"].shape[0])[take]
    states = [idf_state(blocks, channel, take, floor) for channel, floor in zip(names, (4, 3))]
    capacity = sum(int(np.diff(blocks[key].indptr)[take].sum()) for channel in names for key in channel)
    data = np.empty(capacity, dtype=np.float32)
    indices = np.empty(capacity, dtype=np.int32)
    indptr = np.empty(len(take) + 1, dtype=np.int32)
    cursor = 0
    for start in range(0, len(take), 512):
        batch = transform_blocks(blocks, take[start:start + 512], config, states)
        end = cursor + batch.nnz
        data[cursor:end], indices[cursor:end] = batch.data, batch.indices
        indptr[start:start + batch.shape[0] + 1] = batch.indptr + cursor
        cursor = end
    return csr_matrix((data[:cursor], indices[:cursor], indptr),
                      shape=(len(take), sum(len(state[1]) for state in states))), states


def transform_blocks(blocks, take, config, states):
    return lexical.combine(*(vectorize(selected_counts(blocks, names, take), state, config[3])
                             for names, state in zip(channels_for(config), states, strict=True)))


def fit_lr(matrix, y, c):
    started = time.monotonic()
    model = LogisticRegression(C=c, solver="saga", random_state=SEED,
                               max_iter=160, tol=8e-4).fit(matrix, y)
    log("LR", c, "iterations", int(model.n_iter_[0]), f"{time.monotonic()-started:.1f}s")
    if model.n_iter_[0] == model.max_iter:
        raise RuntimeError("multinomial LR did not converge")
    return model


def fit_svc(matrix, y):
    started = time.monotonic()
    model = LinearSVC(C=1., dual=True, random_state=SEED, max_iter=3000, tol=1e-4).fit(matrix, y)
    log("LinearSVC iterations", model.n_iter_, f"{time.monotonic()-started:.1f}s")
    if model.n_iter_ == model.max_iter:
        raise RuntimeError("LinearSVC did not converge")
    return model


def hgb(features, y):
    return HistGradientBoostingClassifier(learning_rate=.09, max_iter=240, max_leaf_nodes=31,
                                          l2_regularization=2., early_stopping=False,
                                          random_state=SEED).fit(features, y)


def save_pickle(path, model):
    def write(tmp):
        with tmp.open("wb") as handle:
            pickle.dump(model, handle, protocol=5)
    atomic(path, write)


def load_pickle(path):
    with path.open("rb") as handle:
        return pickle.load(handle)


def save_npz(path, **arrays):
    def write(temp):
        with temp.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
    atomic(path, write)


def train_inputs(scratch):
    keys = np.load(scratch / "train_keys.npz")
    assert keys["source"] == DIGEST and keys["split"] == SPLIT and len(keys["y"]) == 46086
    return keys["ids"], keys["y"], keys["groups"]


def partitions(y, groups):
    anchor, calibration = next(GroupShuffleSplit(n_splits=1, train_size=.45, random_state=SEED)
                               .split(y, groups=groups))
    train, val = next(GroupShuffleSplit(n_splits=1, train_size=.70, random_state=SEED + 1)
                      .split(y[anchor], groups=groups[anchor]))
    assert not np.intersect1d(groups[anchor], groups[calibration]).size
    assert not np.intersect1d(groups[anchor[train]], groups[anchor[val]]).size
    folds = []
    for train_, val_ in GroupKFold(n_splits=3, shuffle=True, random_state=SEED).split(
            y[calibration], groups=groups[calibration]):
        train_index = np.sort(np.r_[anchor, calibration[train_]])
        held_index = calibration[val_]
        assert not np.intersect1d(groups[train_index], groups[held_index]).size
        folds.append((train_index, held_index))
    assert np.array_equal(np.sort(np.concatenate([val for _, val in folds])), calibration)
    return anchor[train], anchor[val], calibration, folds


def nll(y, p):
    return float(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-15)).mean())


def tune(scratch, blocks, y, train, val):
    path = scratch / "tuning.json"
    if path.exists():
        records = json.loads(path.read_text())
    else:
        records = []
    for sublinear in (True, False):
        completed = {entry["c"] for entry in records if entry["sublinear"] == sublinear}
        grid = [c for c, sub in GRID if sub == sublinear and c not in completed]
        if not grid:
            continue
        config = (True, True, grid[0], sublinear)
        x, states = fit_state_transform(blocks, train, config)
        hold = transform_blocks(blocks, val, config, states)
        log("tuning matrix", x.shape, x.nnz, "sublinear", sublinear)
        for c in grid:
            model = fit_lr(x, y[train], c)
            p = model.predict_proba(hold)
            cm = np.bincount(3*y[val] + p.argmax(axis=1), minlength=9).reshape(3, 3)
            macro = (2 * cm.diagonal() / np.maximum(cm.sum(0) + cm.sum(1), 1)).mean()
            records.append(dict(c=c, sublinear=sublinear, macro_f1=float(macro), nll=nll(y[val], p)))
            log("tune result", records[-1])
            atomic(path, lambda tmp: tmp.write_text(json.dumps(records, indent=2)))
        del x, hold, states
    winner = min(records, key=lambda r: (-r["macro_f1"], r["nll"], r["c"], not r["sublinear"]))
    log("SELECTED", winner)
    return True, True, winner["c"], winner["sublinear"]


def stage_ablations(scratch):
    _, y, _ = train_inputs(scratch)
    blocks = {name: cached_counts(scratch / f"counts_{name}") for name in CHANNELS}
    for name, setting in (("lr_char1", WITH_CHAR1), ("lr_char1_word3", WITH_WORD3)):
        path = scratch / f"{name}.pkl"
        if path.exists():
            continue
        log("full ablation", name, setting)
        x, states = fit_state_transform(blocks, slice(None), setting)
        lr = fit_lr(x, y, setting[2])
        save_pickle(path, dict(lr=lr, config=setting, states=states))
        del x, lr, states
    log("ABLATIONS COMPLETE")


def stage_linear(scratch):
    ids, y, groups = train_inputs(scratch)
    blocks = {name: cached_counts(scratch / f"counts_{name}") for name in CHANNELS}
    train, val, calibration, folds = partitions(y, groups)
    log("tune split", len(train), len(val), "OOF calibration", len(calibration),
        "fold sizes", [(len(a), len(b)) for a, b in folds])
    config = tune(scratch, blocks, y, train, val)
    for i, (fit, hold) in enumerate(folds):
        path = scratch / f"linear_oof_{i}.npz"
        if path.exists():
            continue
        x, states = fit_state_transform(blocks, fit, config)
        held = transform_blocks(blocks, hold, config, states)
        log("linear OOF", i, x.shape, x.nnz)
        lr = fit_lr(x, y[fit], config[2]).predict_proba(held)
        svc = fit_svc(x, y[fit]).decision_function(held)
        save_npz(path, ids=ids[hold], idx=hold, lr=lr, svc=svc, config=config)
        del x, held, states
    for name, setting in (("lr", config), ("lr_char1", WITH_CHAR1), ("lr_char1_word3", WITH_WORD3)):
        path = scratch / f"{name}.pkl"
        if path.exists():
            continue
        log("full fit", name, setting)
        x, states = fit_state_transform(blocks, slice(None), setting)
        lr = fit_lr(x, y, setting[2])
        model = dict(lr=lr, config=setting, states=states)
        if name == "lr":
            model["svc"] = fit_svc(x, y)
        save_pickle(path, model)
        del x, model, lr, states
    log("LINEAR COMPLETE")


def stage_style(scratch):
    ids, y, groups = train_inputs(scratch)
    x = np.load(scratch / "styles.npy", mmap_mode="r")
    assert len(x) == len(ids) and np.isfinite(x).all()
    _, _, _, folds = partitions(y, groups)
    for i, (fit, hold) in enumerate(folds):
        path = scratch / f"style_oof_{i}.npz"
        if path.exists():
            continue
        log("style OOF", i, x.shape)
        old = hgb(x[fit, :STYLE_WIDTH], y[fit]).predict_proba(x[hold, :STYLE_WIDTH])
        new = hgb(x[fit], y[fit]).predict_proba(x[hold])
        save_npz(path, ids=ids[hold], idx=hold, hgb=old, hgb_plus=new)
    path = scratch / "style.pkl"
    if not path.exists():
        log("full HGB", x.shape)
        save_pickle(path, dict(hgb=hgb(x[:, :STYLE_WIDTH], y), hgb_plus=hgb(x, y)))
    log("STYLE COMPLETE")


def calibrate_svc(scores, y):
    a, b = [], []
    for label in range(3):
        model = LogisticRegression(C=100., solver="lbfgs", tol=1e-9)
        model.fit(scores[:, [label]], y == label)
        a.append(model.coef_[0, 0])
        b.append(model.intercept_[0])
    return np.array(a), np.array(b)


def svc_proba(scores, calibration):
    a, b = calibration
    p = expit(scores * a + b)
    return p / p.sum(axis=1, keepdims=True)


def tempered_blend(probs, params):
    weights, inverse_temp, bias = params
    adjusted = softmax(np.log(np.maximum(probs, 1e-15)) * np.asarray(inverse_temp)[:, None, None], axis=2)
    mixed = np.einsum("m,mnc->nc", weights, adjusted)
    return softmax(np.log(np.maximum(mixed, 1e-15)) + bias, axis=1)


def learn_blend(probs, y):
    n = len(probs)
    identity = np.r_[np.full(n, 1/n), np.ones(n), 0., 0.]

    def pack(params):
        return params[:n], params[n:2*n], np.r_[params[2*n:], 0.]

    result = minimize(lambda x: nll(y, tempered_blend(probs, pack(x))), identity,
                      method="SLSQP", bounds=[(0, 1)]*n + [(.25, 4)]*n + [(-2, 2)]*2,
                      constraints=[dict(type="eq", fun=lambda x: x[:n].sum() - 1)],
                      options=dict(ftol=1e-10, maxiter=200))
    if not result.success:
        raise RuntimeError(result.message)
    weights, temp, bias = pack(result.x)
    return weights / weights.sum(), temp, bias


def stack_features(values, styles):
    """Log-odds plus interactions with document length and script proportions."""
    keys = ("lr", "svc", "hgb_plus")
    logits = np.stack([np.log(np.maximum(values[name], 1e-8)) for name in keys], axis=1)
    odds = (logits[:, :, :2] - logits[:, :, 2:]).reshape(len(styles), -1)
    script_start = 17 + 3 * 4 + len(KINDS)
    script_rates = styles[:, script_start:script_start + len(lexical.SCRIPTS)]
    context = np.column_stack(((styles[:, 0] - 7.7) / 2, script_rates))
    interactions = (odds[:, :, None] * context[:, None, :]).reshape(len(styles), -1)
    return np.column_stack((odds, context, interactions))


def stage_calibrate(scratch):
    ids, y, groups = train_inputs(scratch)
    _, _, calibration, folds = partitions(y, groups)
    values = {n: np.full((len(y), 3), np.nan) for n in ("lr", "svc", "hgb", "hgb_plus")}
    for i, (_, hold) in enumerate(folds):
        for part, names in (("linear", ("lr", "svc")), ("style", ("hgb", "hgb_plus"))):
            with np.load(scratch / f"{part}_oof_{i}.npz") as source:
                np.testing.assert_array_equal(source["idx"], hold)
                np.testing.assert_array_equal(source["ids"], ids[hold])
                for key in names:
                    values[key][hold] = source[key]
    values = {k: v[calibration] for k, v in values.items()}
    assert all(np.isfinite(v).all() for v in values.values())
    cy = y[calibration]
    platt = calibrate_svc(values["svc"], cy)
    values["svc"] = svc_proba(values["svc"], platt)
    mixtures = {name: learn_blend(np.stack([values[k] for k in keys]), cy)
                for name, keys in META.items()}
    style = np.load(scratch / "styles.npy", mmap_mode="r")[calibration]
    stack = LogisticRegression(C=.1, solver="lbfgs", max_iter=500, tol=1e-6)
    stack.fit(stack_features(values, style), cy)
    if stack.n_iter_[0] == stack.max_iter:
        raise RuntimeError("OOF stack did not converge")
    save_pickle(scratch / "calibration.pkl", dict(platt=platt, mixtures=mixtures, stack=stack))
    for name, v in mixtures.items():
        log(name, [x.tolist() for x in v])
    log("CALIBRATED", len(calibration), "train OOF rows")


def base_probabilities(texts, blocks, bundle):
    linear = bundle["lr"]
    matrix = transform_blocks(blocks, slice(None), linear["config"], linear["states"])
    scores = linear["svc"].decision_function(matrix)
    values = {
        "lr": linear["lr"].predict_proba(matrix),
        "svc": svc_proba(scores, bundle["calibration"]["platt"]),
    }
    styles = style_matrix(texts)
    style = bundle["style"]
    values.update(hgb=style["hgb"].predict_proba(styles[:, :STYLE_WIDTH]),
                  hgb_plus=style["hgb_plus"].predict_proba(styles))
    return values, styles


def context_probabilities(values, styles, calibration):
    return calibration["stack"].predict_proba(stack_features(values, styles))


def candidate_probabilities(texts, bundle):
    blocks = {name: vector.transform(texts) for name, vector in CHANNELS.items()}
    values, styles = base_probabilities(texts, blocks, bundle)
    for name in ("lr_char1", "lr_char1_word3"):
        model = bundle[name]
        candidate_x = transform_blocks(blocks, slice(None), model["config"], model["states"])
        values[name] = model["lr"].predict_proba(candidate_x)
    values["fixed_lr_hgb"] = .65 * values["lr"] + .35 * values["hgb"]
    values["fixed_lr_hgb_plus"] = .65 * values["lr"] + .35 * values["hgb_plus"]
    for name, keys in META.items():
        values[name] = tempered_blend(np.stack([values[k] for k in keys]),
                                      bundle["calibration"]["mixtures"][name])
    values["oof_stack"] = context_probabilities(values, styles, bundle["calibration"])
    return values


def predict_one(text, scratch):
    bundle = {key: load_pickle(scratch / f"{key}.pkl") for key in ("lr", "style", "calibration")}
    texts = [text]
    channels = channels_for(bundle["lr"]["config"])
    blocks = {name: CHANNELS[name].transform(texts) for channel in channels for name in channel}
    values, styles = base_probabilities(texts, blocks, bundle)
    return context_probabilities(values, styles, bundle["calibration"])[0]


def load_bundle(scratch):
    return {key: load_pickle(scratch / f"{key}.pkl") for key in
            ("lr", "lr_char1", "lr_char1_word3", "style", "calibration")}


def stage_predict(scratch):
    bundle = load_bundle(scratch)
    rows = load_rows("dev")
    raw = [r["text"] for r in rows]
    normalized = [format_text(text) for text in raw]
    sample = [raw[0], "", raw[1], raw[2], "中文测试！\n\n Un texto: uno, dos。 نص؟"]
    full = candidate_probabilities(sample, bundle)
    for i, text in enumerate(sample):
        single = candidate_probabilities([text], bundle)
        for name, p in single.items():
            np.testing.assert_allclose(p[0], full[name][i], atol=1e-7, rtol=1e-7)
    sample_order = [4, 1, 3, 0, 2]
    shifted = candidate_probabilities([sample[i] for i in sample_order], bundle)
    for name, p in shifted.items():
        np.testing.assert_allclose(p, full[name][sample_order], atol=1e-7, rtol=1e-7)
    for kind, corpus in (("raw", raw), ("format", normalized)):
        started = time.monotonic()
        chunks = [candidate_probabilities(corpus[i:i+128], bundle) for i in range(0, len(corpus), 128)]
        probs = {key: np.vstack([batch[key] for batch in chunks]) for key in chunks[0]}
        assert all(np.isfinite(p).all() and (p >= 0).all() and np.allclose(p.sum(1), 1, atol=1e-6)
                   for p in probs.values())
        save_npz(scratch / f"dev_{kind}.npz", ids=[r["id"] for r in rows], **probs)
        log(kind, len(corpus), "predictions", len(probs), f"{time.monotonic()-started:.1f}s")
    log("PREDICTED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "linear", "ablations", "style", "calibrate", "predict", "predict-one"))
    parser.add_argument("--scratch", type=Path, default=SCRATCH)
    parser.add_argument("--text-file", type=Path)
    args = parser.parse_args()
    assert not args.scratch.resolve().is_relative_to(WORK)
    guard_work()
    args.scratch.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=4):
        if args.stage == "predict-one":
            if args.text_file is None:
                parser.error("predict-one requires --text-file")
            if args.text_file.resolve().is_relative_to(WORK):
                parser.error("single-text input must be outside work/")
            probs = predict_one(args.text_file.read_text(encoding="utf-8"), args.scratch)
            print(json.dumps(probs.tolist()))
            return
        {"prepare": prepare, "linear": stage_linear, "ablations": stage_ablations, "style": stage_style,
         "calibrate": stage_calibrate, "predict": stage_predict}[args.stage](args.scratch)


if __name__ == "__main__":
    main()

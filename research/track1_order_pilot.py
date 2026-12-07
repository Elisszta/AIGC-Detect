"""原稿顺序监督的探索实验；数据选择、单篇特征与第一个先导实验共用。"""

import argparse
import re
import unicodedata
from pathlib import Path

import numpy as np

from track1_triplet_pilot import FIELDS, features, f1, language_bucket, load_rows, softmax


def normalize(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def reference_index(text):
    index = {}
    for pos in range(len(text) - 8):
        key = text[pos:pos + 9]
        index[key] = pos if key not in index else -1
    return index


def compare(index, text):
    # 每 4 个字符取一个候选，只用在原稿中位置唯一的九字符片段。
    span = max(1, len(text) - 8)
    positions = range(0, span, 4)
    hits = [(i, pos) for i in positions if (pos := index.get(text[i:i + 9], -1)) >= 0]
    coverage = len(hits) / len(positions)
    if len(hits) < 8:
        return coverage, 0, False
    selected = np.asarray(hits)
    if len(hits) > 64:
        selected = selected[np.linspace(0, len(hits) - 1, 64).astype(int)]
    target, source = selected.T
    left, right = np.triu_indices(len(target), 1)
    valid = ((target[right] - target[left]) / span >= .1) & (source[right] != source[left])
    if not valid.any():
        return coverage, 0, False
    concordance = np.mean(source[right][valid] > source[left][valid])
    return coverage, concordance, True


def matched_order_diagnostic(targets, langs, rows):
    # 跨组匹配：语种代理、1 个百分点宽的覆盖率区间及约 25% 宽的长度区间相同。
    # 每个类别内每篇至多使用一次。额外观察覆盖率反而更低的润色稿。
    groups = {}
    for i, row in enumerate(rows):
        for cls in (1, 2):
            cov, _, valid = targets[i, cls]
            if valid and langs[i] != "unknown":
                length_bin = int(np.log(max(1, len(row[FIELDS[cls]]))) / np.log(1.25))
                key = (langs[i], int(cov * 100), length_bin)
                groups.setdefault(key, ([], []))[cls - 1].append(i)
    rng = np.random.default_rng(724)
    pairs = []
    for gs, rs in groups.values():
        pairs.extend((g, r) for g, r in zip(rng.permutation(gs), rng.permutation(rs)) if g != r)
    g, r = np.array(pairs).T
    for name, which in [("匹配对", np.ones(len(g), dtype=bool)),
                        ("润色覆盖更低", targets[r, 2, 0] < targets[g, 1, 0])]:
        diff = targets[r[which], 2, 1] - targets[g[which], 1, 1]
        print(name, len(diff), "顺序胜/平", (diff > 0).sum(), (diff == 0).sum(), flush=True)


def single_features(text, windows):
    out = features(text)
    if windows == 4:
        for i in range(4):
            out.extend(features(text[len(text) * i // 4:len(text) * (i + 1) // 4]))
    return out


def placebo(targets, langs, seed):
    # 保留类别、推定语种、覆盖率十分位和顺序标签缺失位置，只在训练集中交换顺序目标。
    result = targets.copy()
    rng = np.random.default_rng(seed)
    for cls in (1, 2):
        for lang in np.unique(langs):
            ids = np.flatnonzero((langs == lang) & (targets[:, cls, 2] > 0))
            ordered = ids[np.argsort(targets[ids, cls, 0], kind="stable")]
            for part in np.array_split(ordered, 10):
                result[part, cls, 1] = targets[rng.permutation(part), cls, 1]
    return result


def predict(train_x, targets, dev_x, seed, coverage, order):
    rng = np.random.default_rng(seed)
    n, _, dim = train_x.shape
    width = 48
    params = [rng.normal(0, 1 / np.sqrt(dim), (dim, width)), np.zeros(width),
              rng.normal(0, 1 / np.sqrt(width), (width, 5)), np.zeros(5)]
    moments = [np.zeros_like(p) for p in params]
    squares = [np.zeros_like(p) for p in params]
    step = 0
    for _ in range(20):
        for batch in np.array_split(rng.permutation(n), (n + 127) // 128):
            x = train_x[batch].reshape(-1, dim)
            labels = np.tile(np.eye(3), (len(batch), 1))
            t = targets[batch].reshape(-1, 3)
            h = np.tanh(x @ params[0] + params[1])
            out = h @ params[2] + params[3]
            d = np.zeros_like(out)
            d[:, :3] = (softmax(out[:, :3]) - labels) / len(x)
            for col, mask, active in [(0, labels[:, 0] == 0, coverage), (1, t[:, 2] > 0, order)]:
                if active and mask.any():
                    # 平方误差，损失权重为 0.5。人工原稿没有回归目标。
                    d[mask, col + 3] = (out[mask, col + 3] - t[mask, col]) / mask.sum()
            dh = (d @ params[2].T) * (1 - h**2)
            grads = [x.T @ dh, dh.sum(0), h.T @ d, d.sum(0)]
            step += 1
            for j, grad in enumerate(grads):
                moments[j] = .9 * moments[j] + .1 * grad
                squares[j] = .999 * squares[j] + .001 * grad**2
                params[j] -= .002 * (moments[j] / (1 - .9**step)) / (np.sqrt(squares[j] / (1 - .999**step)) + 1e-8)
    out = np.tanh(dev_x @ params[0] + params[1]) @ params[2] + params[3]
    return out[:, :, :3].argmax(-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_json", type=Path)
    parser.add_argument("--windows", default=1, type=int, choices=(1, 4))
    args = parser.parse_args()
    rows = load_rows(args.train_json)
    langs = np.array([language_bucket(r[FIELDS[0]]) for r in rows])
    x = np.array([[single_features(r[k], args.windows) for k in FIELDS] for r in rows])
    targets = np.zeros((len(rows), 3, 3))
    for i, row in enumerate(rows):
        index = reference_index(normalize(row[FIELDS[0]]))
        for label in (1, 2):
            targets[i, label] = compare(index, normalize(row[FIELDS[label]]))
    for cls in (1, 2):
        valid = targets[:, cls, 2] > 0
        print("类别", cls, "可计算顺序", int(valid.sum()), "顺序中位数", np.median(targets[valid, cls, 1]))
    g, r = targets[:, 1], targets[:, 2]
    for delta in (.03, .05):
        mask = (g[:, 2] > 0) & (r[:, 2] > 0) & (np.abs(g[:, 0] - r[:, 0]) <= delta)
        print("覆盖率差上限", delta, "组数", mask.sum(), "润色顺序更高、平局",
              (r[mask, 1] > g[mask, 1]).sum(), (r[mask, 1] == g[mask, 1]).sum(), flush=True)
    matched_order_diagnostic(targets, langs, rows)
    for seed in (41, 73, 107):
        rng = np.random.default_rng(seed)
        dev = np.zeros(len(rows), dtype=bool)
        for lang in np.unique(langs):
            ids = rng.permutation(np.flatnonzero(langs == lang))
            dev[ids[:round(.2 * len(ids))]] = True
        flat = x[~dev].reshape(-1, x.shape[-1])
        z = np.clip((x - flat.mean(0)) / np.maximum(flat.std(0), 1e-5), -8, 8)
        shuffled = placebo(targets[~dev], langs[~dev], seed)
        counts = {}
        for name, t, cov, order in [("CE", targets[~dev], False, False),
                                     ("coverage", targets[~dev], True, False),
                                     ("placebo", shuffled, True, True), ("order", targets[~dev], True, True)]:
            pred = predict(z[~dev], t, z[dev], seed, cov, order)
            counts[name] = np.eye(3, dtype=int)[pred]
            vals = f1(counts[name].sum(0))
            print(seed, name, "三类F1", vals.round(5), "Macro", round(vals.mean(), 5), flush=True)
        if args.windows == 4:
            dim = x.shape[-1] // 5
            # 等特征数和等参数的控制：每篇四段随机换位，再用训练集重新做标准化。
            window_rng = np.random.default_rng(seed + 400)
            perm = window_rng.random((*x.shape[:2], 4)).argsort(axis=-1)
            regional = x[:, :, dim:].reshape(*x.shape[:2], 4, dim)
            shuffled_regions = np.take_along_axis(regional, perm[..., None], axis=2)
            ctrl = np.concatenate([x[:, :, :dim], shuffled_regions.reshape(*x.shape[:2], -1)], axis=-1)
            train_ctrl = ctrl[~dev].reshape(-1, x.shape[-1])
            ctrl = np.clip((ctrl - train_ctrl.mean(0)) / np.maximum(train_ctrl.std(0), 1e-5), -8, 8)
            pred = predict(ctrl[~dev], targets[~dev], ctrl[dev], seed, False, False)
            counts["shuffled_windows"] = np.eye(3, dtype=int)[pred]
            print(seed, "乱序分窗 CE", f1(counts["shuffled_windows"].sum(0)).mean(), flush=True)
        size = int(dev.sum())
        draws = rng.multinomial(size, np.full(size, 1 / size), size=1500)
        sims = {k: f1((draws @ v.reshape(-1, 9)).reshape(-1, 3, 3)).mean(1) for k, v in counts.items()}
        for ref in ("CE", "coverage", "placebo"):
            print(seed, "顺序减", ref, "95%区间", np.quantile(sims["order"] - sims[ref], [.025, .975]).round(5), flush=True)
        if args.windows == 4:
            print(seed, "原序减乱序分窗 CE 95%区间",
                  np.quantile(sims["CE"] - sims["shuffled_windows"], [.025, .975]).round(5), flush=True)


if __name__ == "__main__":
    main()

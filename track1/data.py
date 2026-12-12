"""官方数据下载、来源簇划分和统一评测。"""
import hashlib
import http.client
import itertools
import json
import mmap
import os
import random
import re
import shutil
import tempfile
import unicodedata
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from research.track1_triplet_pilot import FIELDS, RANGES, language_bucket

DIGEST = "621a4648674b1674b5258fe1ec459aa7543291ed0150d6cb12051bcfefa5aa9b"
V1_SPLIT_SHA256 = "7c777eb6938483b8cd94d320384ced00057c0503591ef7b9ae63c044f3616934"
RELEASE = "https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/download/task1-training-v1/train.json"
ASSET = "https://api.github.com/repos/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/assets/818545469"
PAIRS = tuple(itertools.combinations(range(4), 2))
PARTITIONS = ("train", "dev", "blind")
JSON_STRING = rb'"[^"\\]*(?:\\.[^"\\]*)*"'
JSON_TOKEN = re.compile(JSON_STRING + rb'|[][{}:,]')
JSON_SPACE = re.compile(rb"[ \t\r\n]*")
GROUP_VALUE = re.compile(rb'\s*:\s*(' + JSON_STRING + rb')')


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=path.parent, suffix=".part")
    os.close(handle)
    try:
        writer(Path(name))
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def write(path, data):
    atomic(path, lambda tmp: tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8"))


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def official(path):
    path = Path(path)
    if path.exists():
        if digest(path) != DIGEST:
            raise ValueError(f"官方文件校验失败，请检查或移走 {path} 后重试")
        return path

    def fetch(tmp):
        failures = []
        try:
            req = urllib.request.Request(RELEASE, headers={"User-Agent": "aigc-track1"})
            with urllib.request.urlopen(req, timeout=45) as src, tmp.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            if digest(tmp) == DIGEST:
                return
            failures.append("整文件 SHA-256 不匹配")
        except (OSError, http.client.HTTPException) as exc:
            failures.append(str(exc))
        # 部分网络会中断较大的 Release 下载，小文件段从中断处重试。
        size, block = 183953491, 8_000_000
        parts = path.parent / "v1-parts"
        parts.mkdir(exist_ok=True)
        with tmp.open("wb") as dst:
            for start in range(0, size, block):
                end = min(start + block, size) - 1
                part = parts / str(start)
                if not part.exists() or part.stat().st_size != end - start + 1:
                    for attempt in range(3):
                        req = urllib.request.Request(f"{ASSET}?part={start}-{end}&try={attempt}", headers={
                            "Accept": "application/octet-stream", "Range": f"bytes={start}-{end}",
                            "User-Agent": "aigc-track1"})
                        try:
                            with urllib.request.urlopen(req, timeout=45) as src:
                                if src.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                                    raise ValueError("服务器未返回指定范围")
                                blob = src.read(end - start + 2)
                            if len(blob) != end - start + 1:
                                raise ValueError("训练文件片段不完整")
                            atomic(part, lambda t: t.write_bytes(blob))
                            break
                        except (OSError, ValueError, http.client.HTTPException) as exc:
                            failures.append(str(exc))
                    else:
                        break
                with part.open("rb") as src:
                    shutil.copyfileobj(src, dst)
            else:
                dst.flush()
                if digest(tmp) == DIGEST:
                    return
                failures.append(f"分段校验失败，请清理 {parts} 后重试")
        raise RuntimeError(f"官方文件下载失败，可手动放入 {path}。{failures}")
    atomic(path, fetch)
    return path


def normalize(s):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s).casefold()).strip()


def format_text(text):
    text = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n")
    # 去掉行首列表标记，保留正文、大小写及词内连字符。
    text = re.sub(r"(?m)^[^\S\n]*(?:[-*+•◦▪]|\d+[.)])[^\S\n]+", "", text)
    return " ".join(text.split())


def extent(h, x, target="ngram3"):
    # multiscale 按字符 n-gram 的阶数加权，短文本只在两侧都存在的阶数上归一化。
    orders = {"ngram3": range(1, 4), "multiscale": range(1, 8)}[target]
    values, weights = [], []
    for n in orders:
        a = Counter(h[i:i + n] for i in range(len(h) - n + 1))
        b = Counter(x[i:i + n] for i in range(len(x) - n + 1))
        denom = (sum(v*v for v in a.values()) * sum(v*v for v in b.values())) ** .5
        if denom:
            values.append(sum(v * b[k] for k, v in a.items()) / denom)
            weights.append(n)
    if not values:
        return -1.
    return 1 - (np.average(values, weights=weights) if target == "multiscale" else np.mean(values))


def pilot_group(gid):
    m = re.fullmatch(r"train-(\d+)", gid)
    return bool(m and any(a <= int(m[1]) <= b for a, b in RANGES))


def sketch(s):
    # 同一五字符片段始终产生相同指纹，取最小的 32 个以筛选候选。
    chars = np.frombuffer(s.encode("utf-32-le"), dtype="<u4").astype(np.uint64)
    size = len(chars) - 4
    if size < 32:
        return []
    h = chars[:size].copy()
    for j in range(1, 5):
        h = h * np.uint64(1000003) + chars[j:j + size]
    h ^= h >> np.uint64(30)
    h *= np.uint64(0xbf58476d1ce4e5b9)
    h ^= h >> np.uint64(27)
    h = np.unique(h)
    return h[:32].tolist()


def source_clusters(rows):
    parent = list(range(len(rows)))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def merge(i, j):
        a, b = root(i), root(j)
        parent[max(a, b)] = min(a, b)

    seen, postings, docs = {}, defaultdict(list), []
    matches, exact = [], 0
    for i, row in enumerate(rows):
        for key in FIELDS:
            s = normalize(row[key])
            if not s:
                continue
            fingerprint = hashlib.sha256(s.encode()).digest()
            if fingerprint in seen:
                merge(i, seen[fingerprint])
                exact += 1
                continue
            seen[fingerprint] = i
            signatures = sketch(s)
            candidates = Counter(j for signature in signatures for j in
                                 (postings[signature] if len(postings[signature]) <= 128 else ()))
            current = None
            for j, shared in candidates.items():
                group, old = docs[j]
                if shared < 12 or root(group) == root(i) or min(len(old), len(s)) < .8 * max(len(old), len(s)):
                    continue
                if current is None:
                    current = {s[k:k + 5] for k in range(len(s) - 4)}
                other = {old[k:k + 5] for k in range(len(old) - 4)}
                score = len(current & other) / len(current | other)
                if score >= .85:
                    merge(i, group)
                    matches.append([row["group_id"], rows[group]["group_id"], round(score, 4)])
            for signature in signatures:
                if len(postings[signature]) <= 128:
                    postings[signature].append(len(docs))
            docs.append((i, s))
    return [root(i) for i in range(len(rows))], exact, matches


def prepare(source, output, seed=20261207):
    rows = sorted(read(source), key=lambda r: r["group_id"])
    if not rows or any(not isinstance(r["group_id"], str) or not all(isinstance(r[k], str) for k in FIELDS) for r in rows):
        raise ValueError("需要含 group_id 和三类文本的官方训练结构")
    if len({r["group_id"] for r in rows}) != len(rows):
        raise ValueError("训练 group_id 重复")
    roots, exact, near = source_clusters(rows)
    members = defaultdict(list)
    langs = [language_bucket(r[FIELDS[0]]) for r in rows]
    for i, cluster in enumerate(roots):
        members[cluster].append(i)
    strata = defaultdict(list)
    for cluster, ids in members.items():
        lang = Counter(langs[i] for i in ids).most_common(1)[0][0]
        strata[lang].append(cluster)
    rng = random.Random(seed)
    tags = ["train"] * len(rows)
    for lang in sorted(strata):
        clusters = strata[lang]
        rng.shuffle(clusters)
        target = round(sum(len(members[c]) for c in clusters) * .1)
        used = set()
        for phase in ("blind", "dev"):
            count = 0
            for c in clusters:
                ids = members[c]
                if count >= target:
                    break
                if c in used or (phase == "blind" and any(pilot_group(rows[i]["group_id"]) for i in ids)):
                    continue
                used.add(c)
                for i in ids:
                    tags[i] = phase
                count += len(ids)
    if not all(p in tags for p in ("train", "dev")):
        raise ValueError("独立来源簇过少，无法构造训练及开发集")
    manifest = {r["group_id"]: [tags[i], langs[i], rows[roots[i]]["group_id"]] for i, r in enumerate(rows)}
    split = {"source_sha256": digest(source), "split_version": 1, "seed": seed, "groups": manifest,
             "languages_by_split": {p: dict(Counter(langs[i] for i in range(len(tags)) if tags[i] == p))
                                    for p in ("train", "dev", "blind")},
             "length_chars_p10_p50_p90": {k: np.quantile([len(r[k]) for r in rows], [.1, .5, .9]).tolist()
                                         for k in FIELDS},
             "groups_by_split": dict(Counter(tags)), "group_languages": dict(Counter(langs)),
             "empty_by_field": {k: sum(not r[k].strip() for r in rows) for k in FIELDS},
             "exact_repeats": exact, "near_matches": near}
    write(output, split)
    return split


def verified_split(split_path, source=None):
    split = read(split_path)
    owners = {}
    for gid, (phase, _, cluster) in split["groups"].items():
        if phase not in PARTITIONS or not isinstance(cluster, str) or not cluster:
            raise ValueError(f"切分记录无效：{gid}")
        if owners.setdefault(cluster, phase) != phase:
            raise ValueError(f"来源簇 {cluster} 跨越多个切分")
    if source is not None:
        verified_source_rows(source, split)
    return split


def _source_records(buf):
    """按字节定位顶层记录，仅解码字段名和 group_id 元数据。"""
    start = JSON_SPACE.match(buf).end()
    if buf[start:start + 1] != b"[":
        raise ValueError("原始文件应为 JSON 数组")
    start = JSON_SPACE.match(buf, start + 1).end()
    if buf[start:start + 1] != b"]":
        while True:
            if buf[start:start + 1] != b"{":
                raise ValueError("原始记录应为 JSON 对象")
            depth, previous, gid = 1, b"{", None
            for token in JSON_TOKEN.finditer(buf, start + 1):
                kind = buf[token.start():token.start() + 1]
                if depth == 1 and kind == b'"' and previous in (b"{", b","):
                    key = token[0]
                    if key == b'"group_id"' or (b"\\" in key and json.loads(key) == "group_id"):
                        value = GROUP_VALUE.match(buf, token.end())
                        if gid is not None or value is None:
                            raise ValueError("原始记录的 group_id 无效或重复")
                        gid = json.loads(value[1])
                elif kind in (b"{", b"["):
                    depth += 1
                elif kind in (b"}", b"]"):
                    depth -= 1
                    if depth == 0:
                        break
                previous = kind
            else:
                raise ValueError("原始记录没有结束")
            if gid is None or kind != b"}":
                raise ValueError("原始记录缺少 group_id 或对象结束符")
            yield gid, start, token.end()
            start = JSON_SPACE.match(buf, token.end()).end()
            if buf[start:start + 1] != b",":
                break
            start = JSON_SPACE.match(buf, start + 1).end()
    if buf[start:start + 1] != b"]" or JSON_SPACE.match(buf, start + 1).end() != len(buf):
        raise ValueError("原始 JSON 数组没有正确结束")


def verified_source_rows(source, split, phase=None):
    """校验原始文件和组索引。phase 为空时只校验元数据。"""
    if phase is not None and phase not in PARTITIONS:
        raise ValueError(f"未知切分：{phase}")
    groups = split["groups"]
    allowed = {gid for gid, (name, _, _) in groups.items() if name == phase}
    raw, seen = [], set()
    with Path(source).open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != split["source_sha256"]:
            raise ValueError("数据版本与切分指纹不一致")
        with mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as buf:
            for gid, start, end in _source_records(buf):
                if gid not in groups or gid in seen:
                    raise ValueError("原始组与切分清单不一致")
                seen.add(gid)
                if gid in allowed:
                    raw.append(json.loads(buf[start:end]))
    if seen != groups.keys():
        raise ValueError("原始组与切分清单不一致")
    return raw


def dataset(source, split_path, phase):
    if phase not in PARTITIONS:
        raise ValueError(f"未知切分：{phase}")
    split = verified_split(split_path)
    raw = verified_source_rows(source, split, phase)
    examples = []
    for row in raw:
        gid = row["group_id"]
        _, lang, cluster = split["groups"][gid]
        for label, key in enumerate(FIELDS):
            examples.append(dict(id=f"{gid}/{label}", group=gid, cluster=cluster, lang=lang,
                                 text=row[key], original=row[FIELDS[0]], label=label))
    return examples


def load_augmentation(paths, train, dev, *, source_sha256=None):
    """按已校验的官方父文和来源簇接入 A1/A2。文件顺序不影响采样。"""
    parents = {r["id"]: r for r in train}
    dev_groups = {r["group"] for r in dev}
    dev_clusters = {r["cluster"] for r in dev}
    dev_texts = {r["text"] for r in dev}
    normalized_dev_texts = {normalize(text) for text in dev_texts}
    formatted_dev_texts = {normalize(format_text(text)) for text in dev_texts}
    files, seen, engines = {}, set(), Counter()
    for path in paths:
        blob = Path(path).read_bytes()
        sha = hashlib.sha256(blob).hexdigest()
        if sha in (DIGEST, source_sha256):
            raise ValueError(f"{path} 与含盲折的官方原始文件 SHA-256 相同")
        records = json.loads(blob)
        if sha in files or not isinstance(records, list) or not records:
            raise ValueError(f"{path} 增强文件重复或不是非空 JSON 数组")
        rows = []
        for i, record in enumerate(records):
            where = f"{path} 第 {i + 1} 条"
            if not isinstance(record, dict) or not all(isinstance(record.get(k), str) and record[k].strip()
                    for k in ("id", "parent_group_id", "source_cluster_id", "text", "lang", "engine")):
                raise ValueError(f"{where} 缺少有效的增强文本或来源字段")
            gid, cluster = record["parent_group_id"], record["source_cluster_id"]
            parent = parents.get(record["id"])
            if gid in dev_groups or cluster in dev_clusters:
                raise ValueError(f"{where} 与 dev 重叠：{gid} / {cluster}")
            text = record["text"]
            if normalize(text) in normalized_dev_texts or normalize(format_text(text)) in formatted_dev_texts:
                raise ValueError(f"{where} 正文与官方 dev 文本重叠")
            if parent is None or (gid, cluster) != (parent["group"], parent["cluster"]):
                raise ValueError(f"{where} 无法匹配官方 train 父文与来源簇：{record['id']} / {gid} / {cluster}")
            label, lang = record.get("label"), record["lang"]
            if type(label) is not int:
                raise ValueError(f"{where} label 应为整数")
            if "edit_band" in record:
                kind = "a1"
                if (label != 2 or parent["label"] != 0 or parent["lang"] != lang
                        or record.get("source_lang", lang) != lang or record.get("target_lang", lang) != lang
                        or record["edit_band"] not in ("ultra_light", "light")):
                    raise ValueError(f"{where} A1 必须由同语种 HWT 父文生成 HLT")
            else:
                kind = "a2"
                if (lang not in ("ru", "es") or record.get("target_lang", lang) != lang
                        or record.get("source_lang") != parent["lang"] or lang == parent["lang"]
                        or label != parent["label"]):
                    raise ValueError(f"{where} A2 语种或标签与翻译父文不匹配")
            if "source_sha256" in record and record["source_sha256"] != hashlib.sha256(parent["text"].encode()).hexdigest():
                raise ValueError(f"{where} 父文 source_sha256 不匹配")
            key = (kind, record["id"], lang, record["engine"])
            if key in seen:
                raise ValueError(f"{where} 增强记录重复：{key}")
            seen.add(key)
            engines[record["engine"]] += 1
            rows.append(dict(parent, text=record["text"], label=label, lang=lang, aug_kind=kind))
        files[sha] = (str(path), rows)
    rows = [row for sha in sorted(files) for row in files[sha][1]]
    summary = dict(files=[dict(sha256=sha, path=files[sha][0], rows=len(files[sha][1])) for sha in sorted(files)],
                   rows=len(rows), by_kind=dict(Counter(r["aug_kind"] for r in rows)),
                   by_language=dict(Counter(r["lang"] for r in rows)),
                   by_label=dict(Counter(r["label"] for r in rows)), by_engine=dict(engines),
                   parent_groups=len({r["group"] for r in rows}), source_clusters=len({r["cluster"] for r in rows}),
                   partition="train", dev_group_overlap=0, dev_cluster_overlap=0, exact_dev_text_overlaps=0)
    return rows, summary


def substitute_augmentation(train, edits):
    """将已经过来源校验的 A1 文本写入同组 HLT 位置。"""
    slots = {r["group"]: i for i, r in enumerate(train) if r["label"] == 2}
    result, replaced = train.copy(), set()
    for edit in edits:
        group = edit["group"]
        if edit["aug_kind"] != "a1":
            raise ValueError("--aug-mode substitute 仅支持 A1 HLT 改写")
        if group not in slots:
            raise ValueError(f"官方 train 父组缺少 HLT 位置：{group}")
        if group in replaced:
            raise ValueError(f"A1 替换父组重复：{group}")
        i = slots[group]
        result[i] = dict(train[i], text=edit["text"], aug_kind="a1")
        replaced.add(group)
    return result


def f1_metrics(y, pred):
    cm = np.zeros((3, 3), dtype=int)
    np.add.at(cm, (np.asarray(y, int), np.asarray(pred, int)), 1)
    f1 = 2 * cm.diagonal() / np.maximum(cm.sum(0) + cm.sum(1), 1)
    errors = {"HWT->HLT": int(cm[0, 2]), "HLT->HWT": int(cm[2, 0]), "HLT->LGT": int(cm[2, 1])}
    return dict(n=len(y), hlt_n=int(cm[2].sum()), errors=errors, macro_f1=float(f1.mean()), class_f1=f1.tolist(), confusion=cm.tolist(),
                hlt_recall=float(cm[2, 2] / max(cm[2].sum(), 1)))


def metrics(rows, probs):
    y = np.array([r["label"] for r in rows])
    pred = np.argmax(probs, axis=1)
    targets = ("ar", "de", "en", "es", "fr", "pt", "ru", "zh", "unknown")
    lang = np.array([r["lang"] if r.get("lang") in targets else "unknown" for r in rows])
    report = f1_metrics(y, pred)
    report["by_language"] = {k: f1_metrics(y[lang == k], pred[lang == k]) for k in targets}
    return report


def test_rows(path):
    rows = read(path)
    if not isinstance(rows, list) or not all(isinstance(r, dict) and type(r.get("id")) in (str, int)
                                              and isinstance(r.get("text"), str) for r in rows):
        raise ValueError("测试输入应为含 id 和 text 的 JSON 数组")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("测试 ID 有重复")
    return rows

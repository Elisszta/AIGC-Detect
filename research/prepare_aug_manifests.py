"""用训练折生成增强源文和固定确认面板。运行 python -m research.prepare_aug_manifests。"""
import argparse
import random
import tempfile
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from track1.data import FIELDS, digest, read, verified_source_rows, verified_split, write

LANGUAGES = ("ar", "de", "en", "fr", "pt", "zh")
SEED = 41
GERMAN_MIN_CHARS = 3108
A1_BANDS = {"ultra_light": (0., .01), "light": (.01, .02447)}
FILES = {
    "a1": "a1_light_hlt_sources.json",
    "design": "ru_es_design_sources.json",
    "confirm": "ru_es_confirm_sources.json",
    "a2": "a2_ru_es_sources.json",
}


def prepare_manifests(source, split_path, output):
    split_hash = digest(split_path)
    split = verified_split(split_path)
    groups = split["groups"]
    candidates = defaultdict(list)
    rows = sorted(verified_source_rows(source, split, "train"), key=lambda row: row["group_id"])
    random.Random(SEED).shuffle(rows)
    for row in rows:
        _, lang, _ = groups[row["group_id"]]
        candidates[lang].append(row)
    used = set()

    def select(lang, count, a1=False):
        selected = []
        fields = FIELDS[:1] if a1 else FIELDS
        for row in candidates[lang]:
            gid = row["group_id"]
            cluster = groups[gid][2]
            if cluster in used or any(not row[field].strip() for field in fields):
                continue
            if a1 and lang == "de" and len(row[FIELDS[0]]) < GERMAN_MIN_CHARS:
                continue
            used.add(cluster)
            selected.append([dict(id=f"{gid}/{label}", parent_group_id=gid, source_cluster_id=cluster,
                                  lang=lang, label=label, text=row[field]) for label, field in enumerate(fields)])
            if len(selected) == count:
                return selected
        raise ValueError(f"{lang} 可用独立来源簇不足：需要 {count}，选出 {len(selected)}")

    a1 = {lang: select(lang, 80 if lang == "de" else 32, a1=True) for lang in LANGUAGES}
    bands = tuple(A1_BANDS)
    for selection in a1.values():
        for i, (doc,) in enumerate(selection):
            doc["edit_band"] = bands[i % len(bands)]
    selections = {"a1": []}
    for shard in range(8):
        for lang in LANGUAGES:
            size = len(a1[lang]) // 8
            selections["a1"].extend(a1[lang][shard * size:(shard + 1) * size])

    # 优先锁定确认组，确认组不进入调参或增强清单。
    for name, count in (("confirm", 20), ("design", 20), ("a2", 40)):
        by_language = [select(lang, count) for lang in LANGUAGES]
        selections[name] = [triplet for block in zip(*by_language, strict=True) for triplet in block]

    clusters = {phase: {cluster for name, _, cluster in groups.values() if name == phase}
                for phase in ("dev", "blind")}
    for name, selection in selections.items():
        clusters[name] = {block[0]["source_cluster_id"] for block in selection}
        if len(clusters[name]) != len(selection):
            raise ValueError(f"{name} 存在重复来源簇")
    overlaps = {f"{left}/{right}": len(clusters[left] & clusters[right])
                for left, right in combinations(clusters, 2)}
    if any(overlaps.values()) or digest(split_path) != split_hash:
        raise ValueError("来源簇有重叠或切分清单在生成期间发生变化")

    documents = {name: [doc for block in selection for doc in block] for name, selection in selections.items()}
    confirm_path = output / FILES["confirm"]
    if not confirm_path.exists():
        output.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output) as tmp:
            staged = Path(tmp) / confirm_path.name
            write(staged, documents["confirm"])
            try:
                confirm_path.hardlink_to(staged)
            except FileExistsError:
                pass  # 并发生成时，沿用先锁定的清单并核对内容。
    if read(confirm_path) != documents["confirm"]:
        raise ValueError(f"已锁定的确认清单与本次选择不同：{confirm_path}")

    manifests = {}
    for name, filename in FILES.items():
        path = output / filename
        docs = documents[name]
        if name != "confirm":
            write(path, docs)
        manifests[name] = dict(file=filename, sha256=digest(path), groups=len(selections[name]), docs=len(docs),
                               groups_by_language=dict(Counter(block[0]["lang"] for block in selections[name])))
    manifests["confirm"].update(locked=True, purpose="2026-12-15 final confirmation")

    for name, shard_docs in (("a1", 30), ("design", 60), ("a2", 60)):
        docs = documents[name]
        shards = {}
        for start in range(0, len(docs), shard_docs):
            filename = f"shards/{name}_shard_{start // shard_docs}.json"
            path = output / filename
            write(path, docs[start:start + shard_docs])
            shards[filename] = digest(path)
        manifests[name]["shards"] = shards

    summary = dict(source_sha256=split["source_sha256"], split_sha256=split_hash, seed=SEED, partition="train",
                   cluster_counts={name: len(ids) for name, ids in clusters.items()}, cluster_overlap=overlaps,
                   a1_german_min_chars=GERMAN_MIN_CHARS, a1_edit_bands=A1_BANDS, manifests=manifests)
    write(output / "manifest_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("work/raw/train.json"))
    parser.add_argument("--split", type=Path, default=Path("work/split.json"))
    parser.add_argument("--output", type=Path, default=Path("work/aug"))
    args = parser.parse_args()
    prepare_manifests(args.source, args.split, args.output)
    print(args.output / "manifest_summary.json")


if __name__ == "__main__":
    main()

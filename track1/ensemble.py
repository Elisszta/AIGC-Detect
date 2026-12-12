"""从已保存的开发概率做按来源簇折外校准；正式推理只读冻结参数。"""
import os
from functools import partial

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.model_selection import GroupKFold

from track1.data import dataset, digest, write
from track1.evaluation import (DEFAULT_BOOTSTRAP_DRAWS, bootstrap, evaluate, format_metrics, format_probabilities,
                               slice_masks, thresholds)
from track1.runs import catalog, completed, order_evidence, references, require_submission_model, run_path, samples, weight_file
from track1.train import predict_rows

AUDITED_BOOTSTRAP_DRAWS = 10_000
ROUTE_LANGUAGES = frozenset(("ar", "de", "en", "es", "fr", "pt", "ru", "zh"))
ROUTE_NORMALIZATION = "strip_casefold_v1"
ROUTE_FALLBACK = "G"


def validate_mix(weights, temperatures, size, bias=(0., 0., 0.)):
    w, t = np.asarray(weights, dtype=float), np.asarray(temperatures, dtype=float)
    if (w.shape != (size,) or t.shape != (size,) or not np.isfinite(w).all() or not np.isfinite(t).all()
            or (t < 1e-6).any() or (t > 1e6).any() or (w < 0).any()
            or not np.isclose(w.sum(), 1, atol=1e-8, rtol=0)):
        raise ValueError("融合权重或温度无效")
    b = np.asarray(bias)
    if b.shape != (3,) or b.dtype.kind not in "fiu" or not np.isfinite(b).all() or b[2] != 0:
        raise ValueError("融合偏置须为三个有限数，且 HLT 偏置为零")


def apply_bias(mixture, bias):
    return softmax(np.log(np.maximum(mixture, 1e-15)) + bias, axis=1)


def mix(probabilities, weights, temperatures, bias=None):
    # 始终在单篇的三类上归一化；按冻结的成员顺序逐项累加。
    result = np.zeros_like(probabilities[0], dtype=float)
    for p, w, t in zip(probabilities, weights, temperatures, strict=True):
        if w == 0.:
            continue
        # 词法模型输出 float32，线上混合与读取开发 JSON 的校准均使用 float64。
        p = np.asarray(p, dtype=float)
        if t != 1.:
            logits = np.log(np.maximum(p, 1e-15)) / t
            exp = np.exp(logits - logits.max(axis=1, keepdims=True))
            p = exp / exp.sum(axis=1, keepdims=True)
        result += w * p
    if bias is not None and np.any(bias):
        result = apply_bias(result, bias)
    if not np.isfinite(result).all():
        raise ValueError("融合概率须为有限数")
    return result


def calibrate(probs, labels, calibrate_bias=False):
    n = len(probs)
    initial = np.r_[np.full(n, 1/n), np.ones(n)]
    bounds = [(0, 1)]*n + [(.25, 4)]*n

    def loss(params):
        p = mix(probs, params[:n], params[n:2*n])
        if len(params) > 2*n:
            # 优化器会在单纯形外估算梯度，零偏置起点也需逐行归一化。
            p = apply_bias(p, np.r_[params[2*n:], 0.])
        return -np.log(np.maximum(p[np.arange(len(labels)), labels], 1e-15)).mean()

    def optimize(start, bounds, ftol):
        return minimize(loss, start, method="SLSQP", bounds=bounds,
                        constraints=[{"type": "eq", "fun": lambda x: x[:n].sum() - 1}],
                        options={"maxiter": 250, "ftol": ftol})

    starts = [initial]
    if calibrate_bias:
        if n > 1:
            warm = optimize(initial, bounds, 1e-9)
            if warm.success:
                starts.insert(0, warm.x)
        starts = [np.r_[start, 0., 0.] for start in starts]
        bounds += [(-4, 4)] * 2
    fits = [optimize(start, bounds, 1e-10 if calibrate_bias else 1e-9) for start in starts]
    converged = [fit for fit in fits if fit.success]
    if not converged:
        raise ValueError(f"融合校准未收敛：{fits[0].message}")
    fit = min(converged, key=lambda candidate: candidate.fun)
    weights = fit.x[:n].clip(0, 1)
    params = (weights / weights.sum()).tolist(), fit.x[n:2*n].tolist()
    return (*params, [*fit.x[2*n:].tolist(), 0.]) if calibrate_bias else params


def audited_groups(rows, pairs):
    """由审计确认的 dev 文档 ID 对合并来源簇，取最小簇 ID 作为连通分量代表。"""
    by_id = {r["id"]: r["cluster"] for r in rows}
    parent = {cluster: cluster for cluster in by_id.values()}

    def root(cluster):
        while parent[cluster] != cluster:
            parent[cluster] = parent[parent[cluster]]
            cluster = parent[cluster]
        return cluster

    for pair in pairs:
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2
                or any(not isinstance(doc, str) or doc not in by_id for doc in pair)):
            raise ValueError(f"近重复连接须使用两个开发集文档 ID：{pair!r}")
        left, right = sorted(root(by_id[doc]) for doc in pair)
        parent[right] = left
    return np.array([root(r["cluster"]) for r in rows])


def ensemble_folds(rows, folds, fold_map):
    """接受 near_duplicate_pairs 和可选的完整 fold_by_cluster，返回分组及每篇留出折。"""
    original = np.array([r["cluster"] for r in rows])
    groups = original
    if fold_map is not None:
        if (not isinstance(fold_map, dict) or not isinstance(fold_map.get("near_duplicate_pairs"), list)
                or fold_map.keys() - {"near_duplicate_pairs", "fold_by_cluster"}):
            raise ValueError("审计折叠映射须含 near_duplicate_pairs，可指定 fold_by_cluster")
        groups = audited_groups(rows, fold_map["near_duplicate_pairs"])
        if "fold_by_cluster" in fold_map:
            assignment = fold_map["fold_by_cluster"]
            if (not isinstance(assignment, dict) or assignment.keys() != set(original)
                    or any(type(k) is not int or k < 0 for k in assignment.values())):
                raise ValueError("fold_by_cluster 须给出所有原始开发来源簇的非负整数折号")
            fold_ids = set(assignment.values())
            if len(fold_ids) < 2 or fold_ids != set(range(len(fold_ids))):
                raise ValueError("审计折号须从 0 连续编号并至少包含两折")
            row_folds = np.array([assignment[c] for c in original])
            if len(set(zip(groups, row_folds))) != len(set(groups)):
                raise ValueError("审计折叠映射把合并后的近重复簇分到了不同折")
            return original, groups, row_folds
    k = min(folds, len(set(groups)))
    if k < 2:
        raise ValueError("折外校准至少需要两个折和两个独立来源簇")
    row_folds = np.empty(len(rows), dtype=int)
    for fold, (_, held_out) in enumerate(GroupKFold(n_splits=k, shuffle=True, random_state=41).split(groups, groups=groups)):
        row_folds[held_out] = fold
    return original, groups, row_folds


def build_ensemble(work, source, split, run_dirs, output, folds=5, calibrate_bias=False, *,
                   fold_map=None, bootstrap_draws=None, eval_batch=1):
    """通过 completed 校验各成员的 run 目录，支持 qwen3-A/B 与 lexical-style 联合校准。"""
    rows = dataset(source, split, "dev")
    original, groups, row_folds = ensemble_folds(rows, folds, fold_map)
    draws = bootstrap_draws if bootstrap_draws is not None else (
        AUDITED_BOOTSTRAP_DRAWS if fold_map is not None else DEFAULT_BOOTSTRAP_DRAWS)
    split_hash = digest(split)
    pool = catalog(work, rows, split_hash)
    members = []
    for value in run_dirs:
        path = run_path(work, value)
        name = os.path.relpath(path, work.resolve())
        run = pool.get(name) or completed(work, path, rows, split_hash)
        pool[run.name] = run
        members.append(run)
    if len(members) < (1 if calibrate_bias else 2) or len({m.name for m in members}) != len(members):
        raise ValueError("偏置校准需要一个或多个不同的完整 run" if calibrate_bias else "融合需要至少两个不同的完整 run")
    evidence = order_evidence(pool.values())
    for run in members:
        require_submission_model(run, evidence)
    probs = np.stack([m.probs for m in members])
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    format_members = []
    for run in members:
        transformed = run.normalized
        if transformed is None:
            transformed = format_probabilities(rows, run.probs, lambda items: predict_rows(
                work / run.name, items, device, local_files_only=True, eval_batch=eval_batch))
        format_members.append(transformed)
    normalized = np.stack(format_members)
    labels = np.array([r["label"] for r in rows])
    equal = [1 / len(members)] * len(members), [1.] * len(members)
    fields = ("weights", "temperatures")
    if calibrate_bias:
        equal += ([0., 0., 0.],)
        fields += ("bias",)
    oof = np.empty_like(probs[0])
    normalized_oof = np.empty_like(oof)
    fold_records = []
    for fold in range(int(row_folds.max()) + 1):
        held_out = row_folds == fold
        params = calibrate(probs[:, ~held_out], labels[~held_out], calibrate_bias=calibrate_bias)
        oof[held_out] = mix(probs[:, held_out], *params)
        normalized_oof[held_out] = mix(normalized[:, held_out], *params)
        fold_record = dict(held_out_clusters=np.unique(original[held_out]).tolist())
        fold_record.update(zip(fields, params, strict=True))
        fold_records.append(fold_record)
    refs = references(list(pool.values()))
    refs["strongest_member"] = max(members, key=lambda m: m.sample[0])
    if fold_map is not None or draws != DEFAULT_BOOTSTRAP_DRAWS:
        by_run = {run.name: run for run in refs.values()}
        ref_samples = {name: bootstrap(rows, run.probs, draws=draws, clusters=groups) for name, run in by_run.items()}
        refs = {key: (run.name, ref_samples[run.name]) for key, run in refs.items()}
    else:
        refs = samples(refs)
    slices = slice_masks(rows, thresholds(dataset(source, split, "train")))
    average = mix(probs, *equal)
    normalized_average = mix(normalized, *equal)
    reports = {"equal": evaluate(rows, average, slices, refs, draws=draws, clusters=groups),
               "calibrated_oof": evaluate(rows, oof, slices, refs, draws=draws, clusters=groups)}
    reports["equal"]["slices"]["format_normalized"] = format_metrics(rows, average, normalized_average)
    reports["calibrated_oof"]["slices"]["format_normalized"] = format_metrics(rows, oof, normalized_oof)
    method = max(reports, key=lambda key: reports[key]["macro_f1"])
    params = calibrate(probs, labels, calibrate_bias=calibrate_bias) if method == "calibrated_oof" else equal
    manifest = []
    for run in members:
        folder = work / run.name
        manifest.append(dict(run=run.name, weights_sha256=digest(weight_file(folder, run.cfg)),
                             config_sha256=digest(folder / "config.json"), dev_sha256=digest(folder / "dev_predictions.json")))
    spec = dict(version=1, split_sha256=split_hash, members=manifest, method=method)
    spec.update(zip(fields, params, strict=True))
    predictions = [dict(id=r["id"], equal=a.tolist(), calibrated_oof=b.tolist())
                   for r, a, b in zip(rows, average, oof, strict=True)]
    format_predictions = [dict(id=r["id"], equal=a.tolist(), calibrated_oof=b.tolist())
                          for r, a, b in zip(rows, normalized_average, normalized_oof, strict=True)]
    result = dict(ensemble=spec, metrics=reports, folds=fold_records, dev_predictions=predictions,
                  dev_format_predictions=format_predictions, bootstrap_draws=draws)
    if fold_map is not None:
        result["audited_fold_map"] = dict(near_duplicate_pairs=fold_map["near_duplicate_pairs"],
                                          fold_by_cluster=dict(zip(original.tolist(), row_folds.tolist(), strict=True)))
    write(output, result)
    return result


def validate_routing(spec):
    """版本 2 沿用顶层全局参数，语种覆盖只替换按成员顺序排列的权重。"""
    routing = spec.get("routing")
    if (not isinstance(routing, dict) or routing.keys() != {"tag_normalization", "fallback", "routes"}
            or routing["tag_normalization"] != ROUTE_NORMALIZATION or routing["fallback"] != ROUTE_FALLBACK
            or not isinstance(routing["routes"], dict)):
        raise ValueError("版本 2 路由须声明 tag_normalization、fallback 和 routes")
    for key in ("weights", "temperatures"):
        if not isinstance(spec[key], list) or any(type(v) not in (int, float) for v in spec[key]):
            raise ValueError(f"全局融合参数 {key} 须为数字数组")
    for lang, route in routing["routes"].items():
        if lang not in ROUTE_LANGUAGES or not isinstance(route, dict) or route.keys() != {"weights"}:
            raise ValueError(f"无效的语种路由：{lang!r}")
        weights = route["weights"]
        if not isinstance(weights, list) or any(type(w) not in (int, float) for w in weights):
            raise ValueError(f"语种路由 {lang!r} 的权重须为数字数组")
        validate_mix(weights, spec["temperatures"], len(spec["members"]))


def language_route(routes, lang):
    tag = lang.strip().casefold() if isinstance(lang, str) else ""
    return routes.get(tag) if tag in ROUTE_LANGUAGES else None


def predict_ensemble(work, spec, rows, device, *, eval_batch=1):
    predict = predict_rows if eval_batch == 1 else partial(predict_rows, eval_batch=eval_batch)
    global_weights = spec["weights"]
    routes = spec["routing"]["routes"] if spec.get("version") == 2 else None
    if routes is None:
        row_weights = [global_weights] * len(rows)
        probabilities = [predict(work / m["run"], rows, device, single=True) if w != 0. else np.zeros((len(rows), 3))
                         for m, w in zip(spec["members"], global_weights, strict=True)]
    else:
        selected = [language_route(routes, row.get("lang")) for row in rows]
        row_weights = [global_weights if route is None else route["weights"] for route in selected]
        texts = [dict(text=row["text"]) for row in rows]
        probabilities = []
        for j, member in enumerate(spec["members"]):
            # 按各篇实际使用的权重选择需要该成员前向的输入。
            indices = [i for i, weights in enumerate(row_weights) if weights[j] != 0.]
            scores = np.zeros((len(rows), 3))
            if indices:
                scores[indices] = predict(work / member["run"], [texts[i] for i in indices], device, single=True)
            probabilities.append(scores)
    # 与单篇调用使用相同形状，包括温度缩放和最终三类归一化。
    result = np.empty((len(rows), 3))
    for i, weights in enumerate(row_weights):
        result[i:i+1] = mix([p[i:i+1] for p in probabilities], weights, spec["temperatures"], spec.get("bias"))
    return result

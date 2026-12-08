"""从已保存的开发概率做按来源簇折外校准；正式推理只读冻结参数。"""
import os

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.model_selection import GroupKFold

from track1.data import dataset, digest, write
from track1.evaluation import evaluate, format_metrics, format_probabilities, slice_masks, thresholds
from track1.runs import catalog, completed, order_evidence, references, require_submission_model, run_path, samples, weight_file
from track1.train import predict_rows


def validate_mix(weights, temperatures, size, bias=(0., 0., 0.)):
    w, t = np.asarray(weights, dtype=float), np.asarray(temperatures, dtype=float)
    if (w.shape != (size,) or t.shape != (size,) or not np.isfinite(w).all() or not np.isfinite(t).all()
            or (t <= 0).any() or (w < 0).any() or not np.isclose(w.sum(), 1, atol=1e-8, rtol=0)):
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
        # 词法模型输出 float32，线上混合与读取开发 JSON 的校准均使用 float64。
        p = np.asarray(p, dtype=float)
        if t != 1.:
            logits = np.log(np.maximum(p, 1e-15)) / t
            exp = np.exp(logits - logits.max(axis=1, keepdims=True))
            p = exp / exp.sum(axis=1, keepdims=True)
        result += w * p
    return apply_bias(result, bias) if bias is not None and np.any(bias) else result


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


def build_ensemble(work, source, split, run_dirs, output, folds=5, calibrate_bias=False):
    """通过 completed 校验各成员的 run 目录，支持 qwen3-A/B 与 lexical-style 联合校准。"""
    rows = dataset(source, split, "dev")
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
    groups = np.array([r["cluster"] for r in rows])
    k = min(folds, len(set(groups)))
    if k < 2:
        raise ValueError("折外校准至少需要两个折和两个独立来源簇")
    probs = np.stack([m.probs for m in members])
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    format_members = []
    for run in members:
        transformed = run.normalized
        if transformed is None:
            transformed = format_probabilities(rows, run.probs, lambda items: predict_rows(
                work / run.name, items, device, local_files_only=True))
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
    for train_idx, test_idx in GroupKFold(n_splits=k, shuffle=True, random_state=41).split(labels, groups=groups):
        params = calibrate(probs[:, train_idx], labels[train_idx], calibrate_bias=calibrate_bias)
        oof[test_idx] = mix(probs[:, test_idx], *params)
        normalized_oof[test_idx] = mix(normalized[:, test_idx], *params)
        fold_record = dict(held_out_clusters=np.unique(groups[test_idx]).tolist())
        fold_record.update(zip(fields, params, strict=True))
        fold_records.append(fold_record)
    refs = references(list(pool.values()))
    refs["strongest_member"] = max(members, key=lambda m: m.sample[0])
    refs = samples(refs)
    slices = slice_masks(rows, thresholds(dataset(source, split, "train")))
    average = mix(probs, *equal)
    reports = {"equal": evaluate(rows, average, slices, refs),
               "calibrated_oof": evaluate(rows, oof, slices, refs)}
    reports["equal"]["slices"]["format_normalized"] = format_metrics(rows, average, mix(normalized, *equal))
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
    result = dict(ensemble=spec, metrics=reports, folds=fold_records, dev_predictions=predictions)
    write(output, result)
    return result


def predict_ensemble(work, spec, rows, device):
    probabilities = [predict_rows(work / m["run"], rows, device, single=True) for m in spec["members"]]
    # 与单篇调用使用相同形状，包括温度缩放和最终三类归一化。
    result = np.empty((len(rows), 3))
    for i in range(len(rows)):
        result[i:i+1] = mix([p[i:i+1] for p in probabilities], spec["weights"], spec["temperatures"], spec.get("bias"))
    return result

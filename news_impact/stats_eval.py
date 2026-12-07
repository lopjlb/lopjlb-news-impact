"""Proper scoring rules, cluster-block bootstrap CIs, and purged-CV tabular baselines."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Callable

import numpy as np

from news_impact.baselines import (
    BUCKET_ORDINAL,
    MOVE_BUCKETS,
    VOL_BUCKETS,
    cluster_weights,
    direction_accuracy_non_flat,
    evaluate_predictions,
    macro_f1,
    spearman_rank_corr,
    targets_for,
)
from news_impact.features import classify_event_family
from news_impact.labels import move_bucket, normalize_event_name

EVENT_FAMILIES = ("headline", "inflation", "labor", "fed", "growth_activity")


def _norm_weights(n: int, weights: list[float] | None) -> list[float]:
    if weights is None:
        return [1.0] * n
    return [float(w) for w in weights]


def multiclass_log_loss(
    y_true: list[str],
    probs_list: list[dict[str, float]],
    labels: tuple[str, ...],
    weights: list[float] | None = None,
    eps: float = 1e-12,
) -> float | None:
    if not y_true:
        return None
    wts = _norm_weights(len(y_true), weights)
    total_w = sum(wts)
    if total_w <= 0.0:
        return None
    total = 0.0
    for yt, probs, w in zip(y_true, probs_list, wts):
        p = min(max(float(probs.get(yt, 0.0)), eps), 1.0)
        total -= w * math.log(p)
    return total / total_w


def multiclass_brier(
    y_true: list[str],
    probs_list: list[dict[str, float]],
    labels: tuple[str, ...],
    weights: list[float] | None = None,
) -> float | None:
    if not y_true:
        return None
    wts = _norm_weights(len(y_true), weights)
    total_w = sum(wts)
    if total_w <= 0.0:
        return None
    total = 0.0
    for yt, probs, w in zip(y_true, probs_list, wts):
        row_b = sum((float(probs.get(k, 0.0)) - (1.0 if yt == k else 0.0)) ** 2 for k in labels)
        total += w * row_b
    return total / total_w


def ranked_probability_score(
    y_true: list[str],
    probs_list: list[dict[str, float]],
    ordered_labels: tuple[str, ...],
    weights: list[float] | None = None,
) -> float | None:
    """Epstein (1969) ordinal Ranked Probability Score in [0, 1] (lower is better)."""
    k = len(ordered_labels)
    if not y_true or k < 2:
        return None
    wts = _norm_weights(len(y_true), weights)
    total_w = sum(wts)
    if total_w <= 0.0:
        return None
    idx_map = {label: idx for idx, label in enumerate(ordered_labels)}
    total = 0.0
    for yt, probs, w in zip(y_true, probs_list, wts):
        t_idx = idx_map[yt]
        cdf_p = 0.0
        cdf_y = 0.0
        row_rps = 0.0
        for j in range(k - 1):
            cdf_p += float(probs.get(ordered_labels[j], 0.0))
            if j >= t_idx:
                cdf_y = 1.0
            row_rps += (cdf_p - cdf_y) ** 2
        total += w * (row_rps / (k - 1))
    return total / total_w


def fit_bucket_centroids(
    train_rows: list[dict],
    bucket_key: str,
    excess_key: str,
) -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in train_rows:
        if bucket_key in row and excess_key in row:
            grouped[row[bucket_key]].append(float(row[excess_key]))
    all_vals = [abs(float(r[excess_key])) for r in train_rows if excess_key in r]
    fallback_scale = (sum(all_vals) / len(all_vals)) if all_vals else 0.001
    centroids: dict[str, float] = {}
    for bucket in MOVE_BUCKETS:
        vals = grouped.get(bucket)
        if vals:
            centroids[bucket] = sum(vals) / len(vals)
        else:
            centroids[bucket] = BUCKET_ORDINAL[bucket] * fallback_scale
    return centroids


def expected_from_probs(probs: dict[str, float], centroids: dict[str, float]) -> float:
    return sum(float(probs.get(b, 0.0)) * float(centroids[b]) for b in MOVE_BUCKETS)


def softmax_from_logprobs(
    logprobs: dict[str, float],
    labels: tuple[str, ...],
    temperature: float = 1.0,
) -> dict[str, float]:
    t = max(float(temperature), 1e-6)
    vals = [float(logprobs[k]) / t for k in labels]
    m = max(vals)
    exps = [math.exp(v - m) for v in vals]
    denom = sum(exps)
    return {k: e / denom for k, e in zip(labels, exps)}


def fit_temperature(
    logprobs_list: list[dict[str, float]],
    y_true: list[str],
    labels: tuple[str, ...],
    weights: list[float] | None = None,
) -> float:
    """Minimize weighted multiclass log-loss over temperature T in [0.25, 4.0]."""
    if not y_true:
        return 1.0

    def loss_at(temp: float) -> float:
        probs = [softmax_from_logprobs(lp, labels, temp) for lp in logprobs_list]
        val = multiclass_log_loss(y_true, probs, labels, weights)
        return float("inf") if val is None else val

    grid = np.linspace(0.25, 4.0, 76)
    best_idx = int(np.argmin([loss_at(float(t)) for t in grid]))
    lo = float(grid[max(0, best_idx - 1)])
    hi = float(grid[min(len(grid) - 1, best_idx + 1)])
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc, fd = loss_at(c), loss_at(d)
    for _ in range(25):
        if fc < fd:
            hi = d
            d = c
            fd = fc
            c = hi - phi * (hi - lo)
            fc = loss_at(c)
        else:
            lo = c
            c = d
            fc = fd
            d = lo + phi * (hi - lo)
            fd = loss_at(d)
    return 0.5 * (lo + hi)


def _cluster_index_groups(rows: list[dict]) -> list[list[int]]:
    groups: dict[object, list[int]] = defaultdict(list)
    for idx, row in enumerate(rows):
        cid = row.get("cluster_id", f"singleton:{idx}")
        groups[cid].append(idx)
    return list(groups.values())


def cluster_bootstrap_ci(
    rows: list[dict],
    metric_fn: Callable[[list[int]], float | None],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """Cluster-block bootstrap 95% CI respecting simultaneous-release dependence."""
    all_idx = list(range(len(rows)))
    point = metric_fn(all_idx)
    groups = _cluster_index_groups(rows)
    n_clusters = len(groups)
    if n_clusters < 2 or point is None:
        return {
            "point": point,
            "ci_low": point,
            "ci_high": point,
            "n_clusters": n_clusters,
            "n_valid_boot": 0,
        }

    rng = np.random.default_rng(seed)
    vals: list[float] = []
    for _ in range(n_boot):
        picked = rng.integers(0, n_clusters, size=n_clusters)
        idx_sample: list[int] = []
        for g_idx in picked:
            idx_sample.extend(groups[int(g_idx)])
        v = metric_fn(idx_sample)
        if v is not None and not math.isnan(v):
            vals.append(float(v))

    if not vals:
        return {
            "point": point,
            "ci_low": None,
            "ci_high": None,
            "n_clusters": n_clusters,
            "n_valid_boot": 0,
        }
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "point": float(point),
        "ci_low": float(np.percentile(arr, 2.5)),
        "ci_high": float(np.percentile(arr, 97.5)),
        "n_clusters": n_clusters,
        "n_valid_boot": len(vals),
    }


def paired_cluster_bootstrap_delta(
    rows: list[dict],
    metric_fn_a: Callable[[list[int]], float | None],
    metric_fn_b: Callable[[list[int]], float | None],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """Paired two-sided cluster bootstrap delta (A - B) and p-value."""
    all_idx = list(range(len(rows)))
    pa = metric_fn_a(all_idx)
    pb = metric_fn_b(all_idx)
    point_delta = (pa - pb) if (pa is not None and pb is not None) else None
    groups = _cluster_index_groups(rows)
    n_clusters = len(groups)
    if n_clusters < 2 or point_delta is None:
        return {
            "delta": point_delta,
            "ci_low": point_delta,
            "ci_high": point_delta,
            "p_two_sided": None,
            "n_clusters": n_clusters,
            "n_valid_boot": 0,
        }

    rng = np.random.default_rng(seed)
    deltas: list[float] = []
    for _ in range(n_boot):
        picked = rng.integers(0, n_clusters, size=n_clusters)
        idx_sample: list[int] = []
        for g_idx in picked:
            idx_sample.extend(groups[int(g_idx)])
        va = metric_fn_a(idx_sample)
        vb = metric_fn_b(idx_sample)
        if va is not None and vb is not None and not (math.isnan(va) or math.isnan(vb)):
            deltas.append(float(va - vb))

    if not deltas:
        return {
            "delta": float(point_delta),
            "ci_low": None,
            "ci_high": None,
            "p_two_sided": None,
            "n_clusters": n_clusters,
            "n_valid_boot": 0,
        }
    arr = np.asarray(deltas, dtype=np.float64)
    p_le = (float(np.sum(arr <= 0.0)) + 1.0) / (len(arr) + 1.0)
    p_ge = (float(np.sum(arr >= 0.0)) + 1.0) / (len(arr) + 1.0)
    p_two = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "delta": float(point_delta),
        "ci_low": float(np.percentile(arr, 2.5)),
        "ci_high": float(np.percentile(arr, 97.5)),
        "p_two_sided": float(p_two),
        "n_clusters": n_clusters,
        "n_valid_boot": len(deltas),
    }


def _purged_temporal_folds(rows: list[dict], n_folds: int = 4, purge_sessions: int = 1) -> list[tuple[list[int], list[int]]]:
    """Chronological CV folds inside train with 1-session purge buffer on each fold edge."""
    sessions = sorted({row.get("session", "") for row in rows})
    if len(sessions) < n_folds * 2:
        n_folds = max(2, min(n_folds, len(sessions)))
    sess_to_fold: dict[str, int] = {}
    for pos, sess in enumerate(sessions):
        sess_to_fold[sess] = min(n_folds - 1, (pos * n_folds) // len(sessions))

    sess_pos = {sess: idx for idx, sess in enumerate(sessions)}
    fold_bounds: list[tuple[int, int]] = []
    for f in range(n_folds):
        f_positions = [sess_pos[s] for s, fid in sess_to_fold.items() if fid == f]
        fold_bounds.append((min(f_positions), max(f_positions)))

    folds: list[tuple[list[int], list[int]]] = []
    for f in range(n_folds):
        lo, hi = fold_bounds[f]
        tr_idx: list[int] = []
        va_idx: list[int] = []
        for i, row in enumerate(rows):
            pos = sess_pos[row.get("session", "")]
            if lo <= pos <= hi:
                va_idx.append(i)
            elif pos < lo - purge_sessions or pos > hi + purge_sessions:
                tr_idx.append(i)
        if tr_idx and va_idx:
            folds.append((tr_idx, va_idx))
    return folds


def _impute_and_scale(
    x_train: np.ndarray,
    x_eval: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Impute NaNs with train column medians and standardize non-intercept cols on train."""
    x_tr = x_train.copy()
    x_ev = x_eval.copy()
    medians = np.zeros(x_tr.shape[1], dtype=np.float64)
    for j in range(x_tr.shape[1]):
        col = x_tr[:, j]
        finite = col[np.isfinite(col)]
        med = float(np.median(finite)) if finite.size > 0 else 0.0
        medians[j] = med
        x_tr[~np.isfinite(x_tr[:, j]), j] = med
        x_ev[~np.isfinite(x_ev[:, j]), j] = med

    for j in range(1, x_tr.shape[1]):  # Leave col 0 (intercept=1.0) unscaled.
        mu = float(np.mean(x_tr[:, j]))
        sd = float(np.std(x_tr[:, j]))
        if sd > 1e-12:
            x_tr[:, j] = (x_tr[:, j] - mu) / sd
            x_ev[:, j] = (x_ev[:, j] - mu) / sd
        else:
            x_tr[:, j] = 0.0
            x_ev[:, j] = 0.0
    return x_tr, x_ev


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _gaussian_bucket_probs(
    y_hat: float,
    sigma: float,
    thresholds: dict[str, float],
) -> dict[str, float]:
    s = max(float(sigma), 1e-6)
    flat_t = float(thresholds["flat"])
    big_t = float(thresholds["big"])
    edges = (-big_t, -flat_t, flat_t, big_t)
    cdfs = [0.0, *(_normal_cdf((e - y_hat) / s) for e in edges), 1.0]
    probs = {}
    for idx, bucket in enumerate(MOVE_BUCKETS):
        probs[bucket] = max(1e-9, cdfs[idx + 1] - cdfs[idx])
    total = sum(probs.values())
    return {k: v / total for k, v in probs.items()}


def _fit_ridge(x: np.ndarray, y: np.ndarray, w: np.ndarray, lam: float) -> np.ndarray:
    d = x.shape[1]
    xw = x * w[:, None]
    gram = xw.T @ x
    reg = np.eye(d, dtype=np.float64) * lam
    reg[0, 0] = 0.0  # Unpenalized intercept.
    rhs = xw.T @ y
    return np.linalg.solve(gram + reg + 1e-9 * np.eye(d), rhs)


def _fit_multinomial_logreg(
    x: np.ndarray,
    y_idx: np.ndarray,
    w: np.ndarray,
    alpha: float,
    n_classes: int = 3,
    max_iter: int = 160,
) -> np.ndarray:
    """Cluster-weighted L2 multinomial logistic regression via damped gradient steps."""
    n, d = x.shape
    w_mat = np.zeros((n_classes, d), dtype=np.float64)
    w_norm = w / max(float(np.sum(w)), 1e-12)
    y_onehot = np.eye(n_classes, dtype=np.float64)[y_idx]
    pen = np.ones(d, dtype=np.float64)
    pen[0] = 0.0

    def obj_and_grad(mat: np.ndarray) -> tuple[float, np.ndarray]:
        logits = x @ mat.T
        logits -= np.max(logits, axis=1, keepdims=True)
        exps = np.exp(logits)
        probs = exps / np.sum(exps, axis=1, keepdims=True)
        nll = -float(np.sum(w_norm * np.log(np.clip(probs[np.arange(n), y_idx], 1e-12, 1.0))))
        reg_loss = 0.5 * alpha * float(np.sum((mat * pen[None, :]) ** 2))
        diff = (probs - y_onehot) * w_norm[:, None]
        grad = diff.T @ x + alpha * (mat * pen[None, :])
        return nll + reg_loss, grad

    lr = 0.5
    loss, grad = obj_and_grad(w_mat)
    for _ in range(max_iter):
        if float(np.linalg.norm(grad)) < 1e-7:
            break
        step_lr = lr
        accepted = False
        for _bt in range(12):
            cand = w_mat - step_lr * grad
            cand_loss, cand_grad = obj_and_grad(cand)
            if cand_loss <= loss - 1e-4 * step_lr * float(np.sum(grad * grad)):
                w_mat, loss, grad = cand, cand_loss, cand_grad
                lr = min(2.0, step_lr * 1.25)
                accepted = True
                break
            step_lr *= 0.5
        if not accepted:
            break
    return w_mat


def _predict_multinomial_probs(x: np.ndarray, w_mat: np.ndarray) -> list[dict[str, float]]:
    logits = x @ w_mat.T
    logits -= np.max(logits, axis=1, keepdims=True)
    exps = np.exp(logits)
    probs = exps / np.sum(exps, axis=1, keepdims=True)
    return [
        {bucket: float(probs[i, j]) for j, bucket in enumerate(VOL_BUCKETS)}
        for i in range(x.shape[0])
    ]


def _get_feat(row: dict, key: str, default: float = float("nan")) -> float:
    feats = row.get("features") or {}
    val = feats.get(key, row.get(key))
    if val is None:
        return default
    return float(val)


def _move_feature_matrix(rows: list[dict], event_vocab: list[str], label_kind: str) -> np.ndarray:
    cols = 6 + len(event_vocab) + (1 if label_kind == "rth" else 0)
    mat = np.full((len(rows), cols), np.nan, dtype=np.float64)
    ev_pos = {e: 6 + idx for idx, e in enumerate(event_vocab)}
    for i, row in enumerate(rows):
        mat[i, 0] = 1.0
        sched = bool(row.get("scheduled"))
        z = float(row["surprise_z"]) if (sched and row.get("surprise_z") is not None) else 0.0
        mat[i, 1] = z
        mat[i, 2] = _get_feat(row, "inflation_bundle_z", 0.0)
        mat[i, 3] = _get_feat(row, "labor_bundle_z", 0.0)
        mat[i, 4] = _get_feat(row, "growth_bundle_z", 0.0)
        mat[i, 5] = _get_feat(row, "prior_day_return")
        # Zero out event interactions when not scheduled or unseen.
        for j in range(6, 6 + len(event_vocab)):
            mat[i, j] = 0.0
        if sched:
            ek = row.get("event_key") or normalize_event_name(str(row.get("event") or ""))
            if ek in ev_pos:
                mat[i, ev_pos[ek]] = z
        if label_kind == "rth":
            mat[i, 6 + len(event_vocab)] = _get_feat(row, "prior_30m_return")
    return mat


def _vol_feature_matrix(rows: list[dict], label_kind: str) -> np.ndarray:
    # Intercept + 3 HAR-RV logs + rv_ratio + scheduled + |z| + max_abs_bundle + |1d_ret| + |prior_gap| + family(5) [+ trailing_rv]
    base_cols = 15
    cols = base_cols + (1 if label_kind == "rth" else 0)
    mat = np.full((len(rows), cols), np.nan, dtype=np.float64)
    fam_idx = {f: 10 + idx for idx, f in enumerate(EVENT_FAMILIES)}
    for i, row in enumerate(rows):
        mat[i, 0] = 1.0
        for col_idx, key in (
            (1, "prior_open_rv_1d"),
            (2, "prior_open_rv_5d"),
            (3, "prior_open_rv_20d"),
        ):
            rv = _get_feat(row, key)
            mat[i, col_idx] = math.log1p(max(0.0, rv) * 1000.0) if math.isfinite(rv) else float("nan")
        mat[i, 4] = _get_feat(row, "rv_ratio_1_20")
        sched = bool(row.get("scheduled"))
        mat[i, 5] = 1.0 if sched else 0.0
        z = float(row["surprise_z"]) if (sched and row.get("surprise_z") is not None) else 0.0
        mat[i, 6] = abs(z)
        mat[i, 7] = _get_feat(row, "max_abs_bundle_z", 0.0)
        p1 = _get_feat(row, "prior_day_return")
        pg = _get_feat(row, "prior_open_gap")
        mat[i, 8] = abs(p1) if math.isfinite(p1) else float("nan")
        mat[i, 9] = abs(pg) if math.isfinite(pg) else float("nan")
        for f_col in range(10, 15):
            mat[i, f_col] = 0.0
        feats = row.get("features") or {}
        ek = row.get("event_key") or (normalize_event_name(str(row["event"])) if row.get("event") else None)
        fam = feats.get("event_family") or classify_event_family(ek, sched)
        if fam in fam_idx:
            mat[i, fam_idx[fam]] = 1.0
        if label_kind == "rth":
            trv = _get_feat(row, "trailing_30m_rv")
            mat[i, 15] = math.log1p(max(0.0, trv) * 1000.0) if math.isfinite(trv) else float("nan")
    return mat


class EconTabularBaseline:
    """Purged-CV Ridge moves + HAR-RV multinomial logistic regression volatility baseline."""

    def __init__(
        self,
        ridge_grid: tuple[float, ...] = (0.5, 2.0, 10.0, 50.0, 200.0),
        vol_alpha_grid: tuple[float, ...] = (0.01, 0.05, 0.25, 1.0, 5.0),
    ) -> None:
        self.ridge_grid = ridge_grid
        self.vol_alpha_grid = vol_alpha_grid

    def fit(
        self,
        train_rows: list[dict],
        label_kind: str,
        thresholds: dict[str, dict[str, float]],
    ) -> EconTabularBaseline:
        self.label_kind = label_kind
        self.thresholds = thresholds
        self.targets = targets_for(label_kind)

        ev_counts: dict[str, int] = defaultdict(int)
        for row in train_rows:
            if row.get("scheduled") and row.get("surprise_z") is not None:
                ek = row.get("event_key") or normalize_event_name(str(row.get("event") or ""))
                if ek:
                    ev_counts[ek] += 1
        self.event_vocab = sorted(ek for ek, cnt in ev_counts.items() if cnt >= 3)

        cweights = np.asarray(cluster_weights(train_rows), dtype=np.float64)
        folds = _purged_temporal_folds(train_rows, n_folds=4, purge_sessions=1)

        raw_x_move = _move_feature_matrix(train_rows, self.event_vocab, label_kind)
        self.raw_x_move_train = raw_x_move
        self.move_models: dict[str, tuple[np.ndarray, float, float]] = {}

        for target_name, _, excess_key in self.targets:
            y = np.asarray([float(r[excess_key]) for r in train_rows], dtype=np.float64)
            best_lam = self.ridge_grid[-1]
            best_mse = float("inf")
            oof_res = np.zeros_like(y)
            oof_has = np.zeros(len(y), dtype=bool)
            if folds:
                for lam in self.ridge_grid:
                    se_sum = 0.0
                    w_sum = 0.0
                    cur_res = np.zeros_like(y)
                    cur_has = np.zeros(len(y), dtype=bool)
                    for tr_idx, va_idx in folds:
                        x_tr, x_va = _impute_and_scale(raw_x_move[tr_idx], raw_x_move[va_idx])
                        beta = _fit_ridge(x_tr, y[tr_idx], cweights[tr_idx], lam)
                        pred = x_va @ beta
                        err = y[va_idx] - pred
                        se_sum += float(np.sum(cweights[va_idx] * (err ** 2)))
                        w_sum += float(np.sum(cweights[va_idx]))
                        cur_res[va_idx] = err
                        cur_has[va_idx] = True
                    mse = se_sum / max(w_sum, 1e-12)
                    if mse < best_mse:
                        best_mse = mse
                        best_lam = lam
                        oof_res = cur_res
                        oof_has = cur_has

            x_full, _ = _impute_and_scale(raw_x_move, raw_x_move)
            beta_full = _fit_ridge(x_full, y, cweights, best_lam)
            if np.any(oof_has):
                w_oof = cweights[oof_has]
                sigma = math.sqrt(float(np.sum(w_oof * (oof_res[oof_has] ** 2)) / max(float(np.sum(w_oof)), 1e-12)))
            else:
                res_full = y - (x_full @ beta_full)
                sigma = math.sqrt(float(np.sum(cweights * (res_full ** 2)) / max(float(np.sum(cweights)), 1e-12)))
            self.move_models[target_name] = (beta_full, max(sigma, 1e-5), best_lam)

        # Fit HAR-RV multinomial logistic regression for vol_30.
        raw_x_vol = _vol_feature_matrix(train_rows, label_kind)
        self.raw_x_vol_train = raw_x_vol
        vol_idx_map = {b: j for j, b in enumerate(VOL_BUCKETS)}
        y_vol = np.asarray([vol_idx_map[r["vol_bucket"]] for r in train_rows], dtype=np.int64)
        y_vol_str = [r["vol_bucket"] for r in train_rows]

        best_alpha = self.vol_alpha_grid[-1]
        best_nll = float("inf")
        if folds:
            for alpha in self.vol_alpha_grid:
                oof_probs: list[dict[str, float]] = [{} for _ in range(len(train_rows))]
                oof_mask = np.zeros(len(train_rows), dtype=bool)
                for tr_idx, va_idx in folds:
                    x_tr, x_va = _impute_and_scale(raw_x_vol[tr_idx], raw_x_vol[va_idx])
                    w_mat = _fit_multinomial_logreg(x_tr, y_vol[tr_idx], cweights[tr_idx], alpha)
                    p_va = _predict_multinomial_probs(x_va, w_mat)
                    for pos, row_i in enumerate(va_idx):
                        oof_probs[row_i] = p_va[pos]
                        oof_mask[row_i] = True
                idx_used = [i for i in range(len(train_rows)) if oof_mask[i]]
                if idx_used:
                    nll = multiclass_log_loss(
                        [y_vol_str[i] for i in idx_used],
                        [oof_probs[i] for i in idx_used],
                        VOL_BUCKETS,
                        [float(cweights[i]) for i in idx_used],
                    )
                    if nll is not None and nll < best_nll:
                        best_nll = nll
                        best_alpha = alpha

        x_vol_full, _ = _impute_and_scale(raw_x_vol, raw_x_vol)
        self.vol_weights_mat = _fit_multinomial_logreg(x_vol_full, y_vol, cweights, best_alpha)
        self.best_vol_alpha = best_alpha
        return self

    def predict(self, rows: list[dict]) -> tuple[list[dict], dict]:
        raw_x_move_ev = _move_feature_matrix(rows, self.event_vocab, self.label_kind)
        _, x_move_ev = _impute_and_scale(self.raw_x_move_train, raw_x_move_ev)

        raw_x_vol_ev = _vol_feature_matrix(rows, self.label_kind)
        _, x_vol_ev = _impute_and_scale(self.raw_x_vol_train, raw_x_vol_ev)
        vol_probs_list = _predict_multinomial_probs(x_vol_ev, self.vol_weights_mat)

        preds: list[dict] = []
        target_yhats: dict[str, np.ndarray] = {}
        for target_name, _, _ in self.targets:
            beta, _, _ = self.move_models[target_name]
            target_yhats[target_name] = x_move_ev @ beta

        for i in range(len(rows)):
            vprobs = vol_probs_list[i]
            vbucket = max(VOL_BUCKETS, key=lambda b: vprobs[b])
            item: dict = {"vol_bucket": vbucket, "vol_probs": vprobs}
            for target_name, bucket_key, excess_key in self.targets:
                y_hat = float(target_yhats[target_name][i])
                _, sigma, _ = self.move_models[target_name]
                item[excess_key] = y_hat
                item[bucket_key] = move_bucket(y_hat, self.thresholds[target_name])
                item[f"probs_{target_name}"] = _gaussian_bucket_probs(y_hat, sigma, self.thresholds[target_name])
            preds.append(item)

        meta = {
            "status": "ok",
            "events_vocab": len(self.event_vocab),
            "ridge_lam": {t: self.move_models[t][2] for t, _, _ in self.targets},
            "vol_alpha": self.best_vol_alpha,
        }
        return preds, meta


def score_probabilistic(
    rows: list[dict],
    preds: list[dict],
    label_kind: str,
    train_centroids: dict[str, dict[str, float]] | None = None,
    n_boot: int = 2000,
) -> dict:
    """Compute base metrics, probabilistic proper scores (NLL/Brier/RPS), and cluster-bootstrap 95% CIs."""
    base = evaluate_predictions(rows, preds, label_kind)
    cweights = cluster_weights(rows)
    targets = targets_for(label_kind)

    for target_name, bucket_key, excess_key in targets:
        probs_key = f"probs_{target_name}"
        if all(probs_key in p for p in preds):
            y_true = [r[bucket_key] for r in rows]
            probs_list = [p[probs_key] for p in preds]
            realized = [float(r[excess_key]) for r in rows]
            if train_centroids and target_name in train_centroids:
                scores = [expected_from_probs(p[probs_key], train_centroids[target_name]) for p in preds]
            else:
                scores = [float(p[excess_key]) for p in preds]
            base["horizons"][target_name]["prob"] = {
                "nll": multiclass_log_loss(y_true, probs_list, MOVE_BUCKETS),
                "brier": multiclass_brier(y_true, probs_list, MOVE_BUCKETS),
                "rps": ranked_probability_score(y_true, probs_list, MOVE_BUCKETS),
                "cl_nll": multiclass_log_loss(y_true, probs_list, MOVE_BUCKETS, cweights),
                "cl_brier": multiclass_brier(y_true, probs_list, MOVE_BUCKETS, cweights),
                "cl_rps": ranked_probability_score(y_true, probs_list, MOVE_BUCKETS, cweights),
                "spearman_expected": spearman_rank_corr(scores, realized),
            }

    y_true_vol = [r["vol_bucket"] for r in rows]
    vol_probs_list = [
        p.get("vol_probs") or {b: (1.0 if b == p["vol_bucket"] else 0.0) for b in VOL_BUCKETS}
        for p in preds
    ]
    base["vol_30"]["prob"] = {
        "nll": multiclass_log_loss(y_true_vol, vol_probs_list, VOL_BUCKETS),
        "rps": ranked_probability_score(y_true_vol, vol_probs_list, VOL_BUCKETS),
        "cl_nll": multiclass_log_loss(y_true_vol, vol_probs_list, VOL_BUCKETS, cweights),
        "cl_rps": ranked_probability_score(y_true_vol, vol_probs_list, VOL_BUCKETS, cweights),
    }

    primary_target = "gap" if label_kind == "next_open" else "30"
    p_bkey = "gap_bucket" if primary_target == "gap" else "bucket_30"
    p_ekey = "gap_excess" if primary_target == "gap" else "excess_30"
    p_pkey = f"probs_{primary_target}"

    def _sub_dir(idxs: list[int]) -> float | None:
        return direction_accuracy_non_flat(
            [rows[i][p_bkey] for i in idxs],
            [preds[i][p_bkey] for i in idxs],
        )["accuracy"]

    def _sub_cl_dir(idxs: list[int]) -> float | None:
        return direction_accuracy_non_flat(
            [rows[i][p_bkey] for i in idxs],
            [preds[i][p_bkey] for i in idxs],
            [cweights[i] for i in idxs],
        )["accuracy"]

    def _sub_mf1(idxs: list[int]) -> float | None:
        return macro_f1(
            [rows[i][p_bkey] for i in idxs],
            [preds[i][p_bkey] for i in idxs],
            MOVE_BUCKETS,
        )

    def _sub_spear(idxs: list[int]) -> float | None:
        if all(p_pkey in preds[i] for i in idxs) and train_centroids and primary_target in train_centroids:
            sc = [expected_from_probs(preds[i][p_pkey], train_centroids[primary_target]) for i in idxs]
        else:
            sc = [float(preds[i][p_ekey]) for i in idxs]
        return spearman_rank_corr(sc, [float(rows[i][p_ekey]) for i in idxs])

    def _sub_rps(idxs: list[int]) -> float | None:
        if not all(p_pkey in preds[i] for i in idxs):
            return None
        return ranked_probability_score(
            [rows[i][p_bkey] for i in idxs],
            [preds[i][p_pkey] for i in idxs],
            MOVE_BUCKETS,
        )

    def _sub_vol_rps(idxs: list[int]) -> float | None:
        return ranked_probability_score(
            [rows[i]["vol_bucket"] for i in idxs],
            [vol_probs_list[i] for i in idxs],
            VOL_BUCKETS,
        )

    def _sub_vol_brier(idxs: list[int]) -> float | None:
        return multiclass_brier(
            [rows[i]["vol_bucket"] for i in idxs],
            [vol_probs_list[i] for i in idxs],
            VOL_BUCKETS,
        )

    base["bootstrap_ci"] = {
        "primary_target": primary_target,
        "dir_nf": cluster_bootstrap_ci(rows, _sub_dir, n_boot=n_boot),
        "cl_dir": cluster_bootstrap_ci(rows, _sub_cl_dir, n_boot=n_boot),
        "macro_f1": cluster_bootstrap_ci(rows, _sub_mf1, n_boot=n_boot),
        "spearman": cluster_bootstrap_ci(rows, _sub_spear, n_boot=n_boot),
        "rps": cluster_bootstrap_ci(rows, _sub_rps, n_boot=n_boot),
        "vol_rps": cluster_bootstrap_ci(rows, _sub_vol_rps, n_boot=n_boot),
        "vol_brier": cluster_bootstrap_ci(rows, _sub_vol_brier, n_boot=n_boot),
    }
    return base

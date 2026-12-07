"""Proper scoring rules, exact Student-t CDF, rank correlation, and econometric tests."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Sequence

import numpy as np

from news_impact.dataset import BUCKET_ORDINAL, MOVE_BUCKETS, direction_from_bucket

_GL_X64, _GL_W64 = np.polynomial.legendre.leggauss(64)


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(float(x) / math.sqrt(2.0)))


def student_t_logpdf(x: float, df: float, loc: float = 0.0, scale: float = 1.0) -> float:
    s, nu = max(float(scale), 1e-12), max(float(df), 1e-3)
    z = (float(x) - float(loc)) / s
    log_c = math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu) - 0.5 * math.log(nu * math.pi) - math.log(s)
    return log_c - 0.5 * (nu + 1.0) * math.log1p((z * z) / nu)


def student_t_cdf(x: float, df: float, loc: float = 0.0, scale: float = 1.0) -> float:
    """64-point Gauss-Legendre Student-t CDF using w = 1/u tail substitution for |z| > 12."""
    nu, s = max(float(df), 1e-3), max(float(scale), 1e-12)
    z = (float(x) - float(loc)) / s
    if z == 0.0:
        return 0.5
    if nu > 1e5:
        return norm_cdf(z)
    az = abs(z)
    log_c = math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu) - 0.5 * math.log(nu * math.pi)
    if az <= 12.0:
        u = 0.5 * az * (_GL_X64 + 1.0)
        integrand = np.exp(log_c - 0.5 * (nu + 1.0) * np.log1p((u * u) / nu))
        integral = float(0.5 * az * np.sum(_GL_W64 * integrand))
        p = 0.5 + integral if z > 0 else 0.5 - integral
    else:
        b = 1.0 / az
        w = 0.5 * b * (_GL_X64 + 1.0)
        tail = float(0.5 * b * np.sum(_GL_W64 * np.exp(log_c + (nu - 1.0) * np.log(w) - 0.5 * (nu + 1.0) * np.log(w * w + 1.0 / nu))))
        p = 1.0 - tail if z > 0 else tail
    return min(1.0, max(0.0, p))


def multiclass_log_loss(y_true: Sequence[str], probs_list: Sequence[dict[str, float]], eps: float = 1e-12) -> float | None:
    if not y_true:
        return None
    return sum(-math.log(min(max(float(p.get(yt, 0.0)), eps), 1.0)) for yt, p in zip(y_true, probs_list)) / len(y_true)


def multiclass_brier(y_true: Sequence[str], probs_list: Sequence[dict[str, float]], labels: tuple[str, ...]) -> float | None:
    if not y_true:
        return None
    return sum(sum((float(p.get(k, 0.0)) - (1.0 if yt == k else 0.0)) ** 2 for k in labels) for yt, p in zip(y_true, probs_list)) / len(y_true)


def ranked_probability_score(y_true: Sequence[str], probs_list: Sequence[dict[str, float]], ordered_labels: tuple[str, ...]) -> float | None:
    """Epstein (1969) ordinal Ranked Probability Score in [0, 1]."""
    k = len(ordered_labels)
    if not y_true or k < 2:
        return None
    idx_map = {lab: i for i, lab in enumerate(ordered_labels)}
    total = 0.0
    for yt, probs in zip(y_true, probs_list):
        t_idx, cdf_p, cdf_y, row_rps = idx_map[yt], 0.0, 0.0, 0.0
        for j in range(k - 1):
            cdf_p += float(probs.get(ordered_labels[j], 0.0))
            if j >= t_idx:
                cdf_y = 1.0
            row_rps += (cdf_p - cdf_y) ** 2
        total += row_rps / (k - 1)
    return total / len(y_true)


def fit_bucket_centroids(train_rows: list[dict], bucket_key: str, excess_key: str) -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for r in train_rows:
        if bucket_key in r and excess_key in r:
            grouped[r[bucket_key]].append(float(r[excess_key]))
    vals = [abs(float(r[excess_key])) for r in train_rows if excess_key in r]
    fb = (sum(vals) / len(vals)) if vals else 0.001
    return {b: (sum(grouped[b]) / len(grouped[b]) if grouped.get(b) else BUCKET_ORDINAL[b] * fb) for b in MOVE_BUCKETS}


def expected_from_probs(probs: dict[str, float], centroids: dict[str, float]) -> float:
    return sum(float(probs.get(b, 0.0)) * float(centroids[b]) for b in MOVE_BUCKETS)


def _avg_ranks(values: Sequence[float]) -> list[float]:
    n, ordered = len(values), sorted(enumerate(values), key=lambda x: x[1])
    ranks, i = [0.0] * n, 0
    while i < n:
        j = i + 1
        while j < n and ordered[j][1] == ordered[i][1]:
            j += 1
        avg = 0.5 * (i + 1 + j)
        for idx, _ in ordered[i:j]:
            ranks[idx] = avg
        i = j
    return ranks


def spearman_rank_corr(predicted: Sequence[float], realized: Sequence[float]) -> float | None:
    if len(predicted) != len(realized) or len(predicted) < 2:
        return None
    rx, ry = np.asarray(_avg_ranks(predicted)), np.asarray(_avg_ranks(realized))
    dx, dy = rx - np.mean(rx), ry - np.mean(ry)
    den = math.sqrt(float(np.sum(dx * dx) * np.sum(dy * dy)))
    return float(np.sum(dx * dy) / den) if den > 0.0 else None


def direction_accuracy_non_flat(y_true_buckets: Sequence[str], y_pred_buckets: Sequence[str]) -> dict:
    n_nf = corr = n_cal = cal_corr = 0
    for yt, yp in zip(y_true_buckets, y_pred_buckets):
        if yt == "flat":
            continue
        n_nf += 1
        ok = direction_from_bucket(yp) == direction_from_bucket(yt)
        corr += int(ok)
        if yp != "flat":
            n_cal += 1
            cal_corr += int(ok)
    return {
        "accuracy": (corr / n_nf) if n_nf else None,
        "n_non_flat": n_nf,
        "n_pred_non_flat": n_cal,
        "accuracy_when_called": (cal_corr / n_cal) if n_cal else None,
    }


def campbell_thompson_r2(y_true: Sequence[float], y_pred: Sequence[float], y_bench: Sequence[float]) -> float:
    yt, yp, yb = np.asarray(y_true, dtype=np.float64), np.asarray(y_pred, dtype=np.float64), np.asarray(y_bench, dtype=np.float64)
    den = float(np.sum((yt - yb) ** 2))
    return float(1.0 - np.sum((yt - yp) ** 2) / den) if den > 1e-18 else 0.0


def clark_west_test(y_true: Sequence[float], y_pred_large: Sequence[float], y_pred_null: Sequence[float]) -> dict:
    """Clark & West (2007) nested MSPE-adjusted one-sided test (positive favors large)."""
    yt, y1, y0 = np.asarray(y_true, dtype=np.float64), np.asarray(y_pred_large, dtype=np.float64), np.asarray(y_pred_null, dtype=np.float64)
    n = len(yt)
    if n < 3:
        return {"n": n, "mean_f": 0.0, "t_stat": 0.0, "p_one_sided": 1.0}
    f = (yt - y0) ** 2 - ((yt - y1) ** 2 - (y0 - y1) ** 2)
    mean_f, sd_f = float(np.mean(f)), float(np.std(f, ddof=1))
    t_stat = (0.0 if abs(mean_f) <= 1e-18 else (10.0 if mean_f > 0 else -10.0)) if sd_f <= 1e-18 else mean_f / (sd_f / math.sqrt(n))
    return {"n": n, "mean_f": mean_f, "t_stat": float(t_stat), "p_one_sided": float(1.0 - student_t_cdf(t_stat, df=float(n - 1)))}


def diebold_mariano_test(loss_a: Sequence[float], loss_b: Sequence[float], max_lag: int = 4) -> dict:
    """Two-sided Diebold-Mariano Newey-West HAC test on loss_a - loss_b (negative favors A)."""
    d = np.asarray(loss_a, dtype=np.float64) - np.asarray(loss_b, dtype=np.float64)
    n = len(d)
    if n < 3:
        return {"n": n, "mean_diff": 0.0, "dm_stat": 0.0, "p_two_sided": 1.0}
    mean_d, dc, lag_cap = float(np.mean(d)), d - float(np.mean(d)), min(max_lag, max(0, n // 4))
    gamma0 = float(np.dot(dc, dc) / n)
    var_lr = gamma0 + sum(2.0 * (1.0 - k / (lag_cap + 1.0)) * float(np.dot(dc[k:], dc[:-k]) / n) for k in range(1, lag_cap + 1))
    dm_stat = mean_d / math.sqrt(max(var_lr, gamma0, 1e-18) / n)
    cdf = student_t_cdf(dm_stat, df=float(n - 1))
    return {"n": n, "mean_diff": mean_d, "dm_stat": float(dm_stat), "p_two_sided": float(min(1.0, max(0.0, 2.0 * min(cdf, 1.0 - cdf))))}


def paired_session_bootstrap(sessions: Sequence[str], loss_a: Sequence[float], loss_b: Sequence[float], n_boot: int = 2000, seed: int = 42) -> dict:
    """Session-block paired bootstrap on loss_a - loss_b (negative favors A)."""
    by_s: dict[str, list[float]] = defaultdict(list)
    for s, la, lb in zip(sessions, loss_a, loss_b):
        by_s[str(s)].append(float(la) - float(lb))
    diffs = np.asarray([sum(v) / len(v) for v in by_s.values()], dtype=np.float64)
    m = len(diffs)
    if m == 0:
        return {"n_sessions": 0, "mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_two_sided": 1.0, "prob_a_better": 0.5}
    rng = np.random.default_rng(seed)
    draws = diffs[rng.integers(0, m, size=(n_boot, m))].mean(axis=1)
    p_le, p_ge = float(np.mean(draws <= 0.0)), float(np.mean(draws >= 0.0))
    return {
        "n_sessions": m, "mean_diff": float(np.mean(diffs)),
        "ci_low": float(np.percentile(draws, 2.5)), "ci_high": float(np.percentile(draws, 97.5)),
        "p_two_sided": min(1.0, 2.0 * min(p_le, p_ge)), "prob_a_better": p_le,
    }


def mde_power_table(ns: Sequence[int] = (31, 50, 76, 142, 629), alpha: float = 0.05, power: float = 0.80) -> list[dict]:
    """Closed-form two-sided alpha=0.05, power=0.80 MDE for Spearman rho and binary direction accuracy."""
    if abs(alpha - 0.05) > 1e-9 or abs(power - 0.80) > 1e-9:
        raise ValueError("mde_power_table supports only alpha=0.05 and power=0.80")
    crit = 1.959963984540054 + 0.8416212335729143
    return [{"n": int(n), "spearman_mde": math.tanh(crit / math.sqrt(max(n - 3, 1))), "direction_acc_mde": 0.5 + 0.5 * crit / math.sqrt(max(n, 1))} for n in ns]

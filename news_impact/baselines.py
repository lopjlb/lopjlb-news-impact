"""Deterministic baselines, evaluation metrics, response parsing, and token cost math."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from news_impact.labels import (
    HORIZONS,
    direction_from_bucket,
    fit_move_thresholds,
    fit_vol_thresholds,
    move_bucket,
    normalize_event_name,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LABELS_DIR = ROOT / "data" / "labels"
DEFAULT_EVALS_DIR = ROOT / "data" / "evals"
DEFAULT_MODEL_ID = "thinkingmachines/Inkling-2-Mini:peft:65536:free"

MOVE_BUCKETS = ("down_big", "down", "flat", "up", "up_big")
VOL_BUCKETS = ("low", "mid", "high")
DIRECTIONS = ("down", "flat", "up")
BUCKET_ORDINAL = {
    "down_big": -2.0,
    "down": -1.0,
    "flat": 0.0,
    "up": 1.0,
    "up_big": 2.0,
}

POS_WORDS: frozenset[str] = frozenset(
    {
        "beat",
        "beats",
        "boom",
        "bull",
        "bullish",
        "cool",
        "cooling",
        "cools",
        "dovish",
        "easing",
        "expand",
        "expansion",
        "gain",
        "gained",
        "gains",
        "growth",
        "jump",
        "jumped",
        "jumps",
        "optimism",
        "profit",
        "profits",
        "rallied",
        "rallies",
        "rally",
        "rebound",
        "rebounded",
        "rebounds",
        "record",
        "recover",
        "recovers",
        "recovery",
        "rise",
        "rises",
        "rose",
        "soar",
        "soared",
        "soars",
        "strong",
        "stronger",
        "surge",
        "surged",
        "surges",
        "upgrade",
        "upgraded",
        "upside",
    }
)
NEG_WORDS: frozenset[str] = frozenset(
    {
        "bear",
        "bearish",
        "crash",
        "crashes",
        "default",
        "deficit",
        "downgrade",
        "downgraded",
        "drop",
        "dropped",
        "drops",
        "fall",
        "falls",
        "fear",
        "fears",
        "fell",
        "hawkish",
        "hike",
        "hiked",
        "hikes",
        "hot",
        "hotter",
        "inflation",
        "layoffs",
        "loss",
        "losses",
        "miss",
        "missed",
        "misses",
        "plunge",
        "plunged",
        "plunges",
        "recession",
        "risk",
        "risks",
        "selloff",
        "shock",
        "sink",
        "sank",
        "sinks",
        "slide",
        "slid",
        "slides",
        "slump",
        "slumped",
        "slumps",
        "spike",
        "spiked",
        "spikes",
        "tariff",
        "tariffs",
        "tumble",
        "tumbled",
        "tumbles",
        "warn",
        "warning",
        "warns",
        "weak",
        "weaker",
    }
)
TOKEN_RE = re.compile(r"[a-z]+")
KV_LINE_RE = re.compile(r"^\s*([a-z0-9_]+)\s*:\s*([a-z0-9_]+)\s*$", re.IGNORECASE)

MODEL_RATES_PER_M: dict[str, tuple[float, float]] = {
    "thinkingmachines/Inkling-2-Mini:peft:65536:free": (0.0, 0.0),
    "thinkingmachines/Inkling-2-Mini": (0.15, 0.50),
    "Qwen/Qwen3.5-9B": (0.30, 0.807),
}


def cluster_weights(rows: list[dict]) -> list[float]:
    """Assign each row weight 1 / cluster_size_in_split so multi-row events count once."""
    keys = [row.get("cluster_id", f"singleton:{idx}") for idx, row in enumerate(rows)]
    counts = Counter(keys)
    return [1.0 / counts[key] for key in keys]


def average_ranks(values: list[float]) -> list[float]:
    """Compute exact 1-based tie-averaged ranks."""
    n = len(values)
    ranks = [0.0] * n
    ordered = sorted(enumerate(values), key=lambda item: item[1])
    i = 0
    while i < n:
        j = i + 1
        while j < n and ordered[j][1] == ordered[i][1]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for idx, _ in ordered[i:j]:
            ranks[idx] = avg_rank
        i = j
    return ranks


def spearman_rank_corr(predicted: list[float], realized: list[float]) -> float | None:
    """Spearman rank correlation between predicted and realized numeric values."""
    if len(predicted) != len(realized) or len(predicted) < 2:
        return None
    rx = average_ranks(predicted)
    ry = average_ranks(realized)
    n = len(rx)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = sum((a - mx) ** 2 for a in rx)
    dy = sum((b - my) ** 2 for b in ry)
    if dx == 0.0 or dy == 0.0:
        return None
    return num / math.sqrt(dx * dy)


def macro_f1(
    y_true: list[str],
    y_pred: list[str],
    labels: tuple[str, ...],
    weights: list[float] | None = None,
) -> float:
    """Unweighted mean of per-class (optionally sample-weighted) F1 across labels."""
    if not labels or not y_true:
        return 0.0
    wts = weights if weights is not None else [1.0] * len(y_true)
    scores: list[float] = []
    for label in labels:
        tp = 0.0
        fp = 0.0
        fn = 0.0
        for yt, yp, w in zip(y_true, y_pred, wts):
            if yt == label and yp == label:
                tp += w
            elif yt != label and yp == label:
                fp += w
            elif yt == label and yp != label:
                fn += w
        denom = 2.0 * tp + fp + fn
        scores.append((2.0 * tp / denom) if denom > 0.0 else 0.0)
    return sum(scores) / len(scores)


def direction_accuracy_non_flat(
    y_true_buckets: list[str],
    y_pred_buckets: list[str],
    weights: list[float] | None = None,
) -> dict:
    """Direction accuracy restricted to rows where realized excess move is non-flat."""
    wts = weights if weights is not None else [1.0] * len(y_true_buckets)
    n_non_flat = 0
    total_w = 0.0
    correct_w = 0.0
    n_pred_non_flat = 0
    called_w = 0.0
    called_correct_w = 0.0
    for yt, yp, w in zip(y_true_buckets, y_pred_buckets, wts):
        if yt == "flat":
            continue
        n_non_flat += 1
        total_w += w
        match = direction_from_bucket(yp) == direction_from_bucket(yt)
        if match:
            correct_w += w
        if yp != "flat":
            n_pred_non_flat += 1
            called_w += w
            if match:
                called_correct_w += w
    return {
        "accuracy": (correct_w / total_w) if total_w > 0.0 else None,
        "n_non_flat": n_non_flat,
        "n_pred_non_flat": n_pred_non_flat,
        "accuracy_when_called": (called_correct_w / called_w) if called_w > 0.0 else None,
    }


def volatility_calibration(
    y_true_vol: list[str],
    y_pred_vol: list[str],
    rv_30: list[float],
    vol_probs: list[dict[str, float]] | None = None,
    weights: list[float] | None = None,
) -> dict:
    """Accuracy, macro-F1, multi-class Brier score, and predicted-bucket rv_30 monotonicity."""
    wts = weights if weights is not None else [1.0] * len(y_true_vol)
    total_w = sum(wts)
    if total_w <= 0.0:
        return {
            "accuracy": None,
            "macro_f1": 0.0,
            "brier": None,
            "mean_rv_by_pred": {b: None for b in VOL_BUCKETS},
            "count_by_pred": {b: 0 for b in VOL_BUCKETS},
            "monotone": None,
        }
    acc = sum(w for yt, yp, w in zip(y_true_vol, y_pred_vol, wts) if yt == yp) / total_w
    f1 = macro_f1(y_true_vol, y_pred_vol, VOL_BUCKETS, wts)

    brier_sum = 0.0
    for idx, (yt, yp, w) in enumerate(zip(y_true_vol, y_pred_vol, wts)):
        probs = (
            vol_probs[idx]
            if vol_probs is not None
            else {b: (1.0 if b == yp else 0.0) for b in VOL_BUCKETS}
        )
        row_brier = sum((probs.get(b, 0.0) - (1.0 if yt == b else 0.0)) ** 2 for b in VOL_BUCKETS)
        brier_sum += w * row_brier
    brier = brier_sum / total_w

    mean_rv_by_pred: dict[str, float | None] = {}
    count_by_pred: dict[str, int] = {}
    for bucket in VOL_BUCKETS:
        bucket_w = 0.0
        rv_sum = 0.0
        cnt = 0
        for yp, rv, w in zip(y_pred_vol, rv_30, wts):
            if yp == bucket:
                cnt += 1
                bucket_w += w
                rv_sum += w * rv
        count_by_pred[bucket] = cnt
        mean_rv_by_pred[bucket] = (rv_sum / bucket_w) if bucket_w > 0.0 else None

    populated = [mean_rv_by_pred[b] for b in VOL_BUCKETS if mean_rv_by_pred[b] is not None]
    monotone: bool | None
    if len(populated) < 2:
        monotone = None
    else:
        monotone = all(populated[i] <= populated[i + 1] for i in range(len(populated) - 1))

    return {
        "accuracy": acc,
        "macro_f1": f1,
        "brier": brier,
        "mean_rv_by_pred": mean_rv_by_pred,
        "count_by_pred": count_by_pred,
        "monotone": monotone,
    }


def score_horizon(rows: list[dict], preds: list[dict], bucket_key: str, excess_key: str) -> dict:
    """Compute row-level and cluster-weighted metrics for one target horizon."""
    y_true = [row[bucket_key] for row in rows]
    y_pred = [pred[bucket_key] for pred in preds]
    realized = [float(row[excess_key]) for row in rows]
    pred_scores = [float(pred[excess_key]) for pred in preds]
    cweights = cluster_weights(rows)
    n_clusters = len({row.get("cluster_id", f"singleton:{idx}") for idx, row in enumerate(rows)})
    return {
        "row": {
            "n": len(rows),
            "direction_non_flat": direction_accuracy_non_flat(y_true, y_pred),
            "macro_f1": macro_f1(y_true, y_pred, MOVE_BUCKETS),
            "spearman": spearman_rank_corr(pred_scores, realized),
            "bucket_pred_counts": dict(Counter(y_pred)),
        },
        "cluster_weighted": {
            "n_clusters": n_clusters,
            "direction_non_flat": direction_accuracy_non_flat(y_true, y_pred, cweights),
            "macro_f1": macro_f1(y_true, y_pred, MOVE_BUCKETS, cweights),
        },
    }


def targets_for(label_kind: str) -> list[tuple[str, str, str]]:
    base = [(str(m), f"bucket_{m}", f"excess_{m}") for m in HORIZONS]
    if label_kind == "next_open":
        return [("gap", "gap_bucket", "gap_excess"), *base]
    return base


def evaluate_predictions(rows: list[dict], preds: list[dict], label_kind: str) -> dict:
    """Evaluate predictions across all horizons and volatility for one dataset split."""
    targets = targets_for(label_kind)
    horizons_out: dict[str, dict] = {}
    for target_name, bucket_key, excess_key in targets:
        horizons_out[target_name] = score_horizon(rows, preds, bucket_key, excess_key)

    y_true_vol = [row["vol_bucket"] for row in rows]
    y_pred_vol = [pred["vol_bucket"] for pred in preds]
    rv_values = [float(row["rv_30"]) for row in rows]
    vol_probs = [pred.get("vol_probs") for pred in preds]
    probs_arg = vol_probs if all(p is not None for p in vol_probs) else None
    cweights = cluster_weights(rows)

    return {
        "horizons": horizons_out,
        "vol_30": {
            "row": volatility_calibration(y_true_vol, y_pred_vol, rv_values, probs_arg),
            "cluster_weighted": volatility_calibration(
                y_true_vol, y_pred_vol, rv_values, probs_arg, cweights
            ),
        },
    }


def _fit_vol_table(
    train_rows: list[dict],
    bin_fn,
) -> dict[str, tuple[str, dict[str, float]]]:
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for row in train_rows:
        counts[bin_fn(row)][row["vol_bucket"]] += 1
    table: dict[str, tuple[str, dict[str, float]]] = {}
    tie_order = ("mid", "low", "high")
    for bin_name, counter in counts.items():
        total = sum(counter[b] + 1.0 for b in VOL_BUCKETS)
        probs = {b: (counter[b] + 1.0) / total for b in VOL_BUCKETS}
        best = max(tie_order, key=lambda b: probs[b])
        table[bin_name] = (best, probs)
    overall = Counter(row["vol_bucket"] for row in train_rows)
    total_all = sum(overall[b] + 1.0 for b in VOL_BUCKETS)
    default_probs = {b: (overall[b] + 1.0) / total_all for b in VOL_BUCKETS}
    default_best = max(tie_order, key=lambda b: default_probs[b])
    table["__default__"] = (default_best, default_probs)
    return table


def headline_sentiment(title: str) -> float:
    tokens = TOKEN_RE.findall(title.lower())
    pos = sum(1 for tok in tokens if tok in POS_WORDS)
    neg = sum(1 for tok in tokens if tok in NEG_WORDS)
    total = pos + neg
    if total == 0:
        return 0.0
    return (pos - neg) / total


def sentiment_bucket(score: float) -> str:
    if score == 0.0:
        return "flat"
    name = "up" if score > 0 else "down"
    if abs(score) >= 0.5:
        return f"{name}_big"
    return name


def _sentiment_bin(row: dict) -> str:
    score = headline_sentiment(row.get("title") or "")
    if score == 0.0:
        return "neutral"
    if abs(score) >= 0.5:
        return "strong"
    return "mild"


def _surprise_bin(row: dict) -> str:
    z = row.get("surprise_z")
    if z is None:
        return "missing"
    mag = abs(float(z))
    if mag < 0.5:
        return "small"
    if mag < 1.5:
        return "medium"
    return "large"


class NoMoveBaseline:
    """Always predict flat moves and mid volatility."""

    def fit(self, train_rows: list[dict], label_kind: str) -> NoMoveBaseline:
        self.label_kind = label_kind
        return self

    def predict(self, rows: list[dict]) -> tuple[list[dict], dict]:
        targets = targets_for(self.label_kind)
        uniform_vol = {b: 1.0 / len(VOL_BUCKETS) for b in VOL_BUCKETS}
        preds: list[dict] = []
        for _ in rows:
            item: dict = {"vol_bucket": "mid", "vol_probs": dict(uniform_vol)}
            for _, bucket_key, excess_key in targets:
                item[bucket_key] = "flat"
                item[excess_key] = 0.0
            preds.append(item)
        return preds, {"status": "ok"}


class SentimentBaseline:
    """Lexicon polarity baseline with train-fit empirical volatility calibration."""

    def fit(self, train_rows: list[dict], label_kind: str) -> SentimentBaseline:
        self.label_kind = label_kind
        self.vol_table = _fit_vol_table(train_rows, _sentiment_bin)
        return self

    def predict(self, rows: list[dict]) -> tuple[list[dict], dict]:
        targets = targets_for(self.label_kind)
        preds: list[dict] = []
        non_neutral = 0
        for row in rows:
            score = headline_sentiment(row.get("title") or "")
            if score != 0.0:
                non_neutral += 1
            bucket = sentiment_bucket(score)
            vbin = _sentiment_bin(row)
            vbucket, vprobs = self.vol_table.get(vbin, self.vol_table["__default__"])
            item: dict = {"vol_bucket": vbucket, "vol_probs": dict(vprobs)}
            for _, bucket_key, excess_key in targets:
                item[bucket_key] = bucket
                item[excess_key] = score
            preds.append(item)
        coverage = (non_neutral / len(rows)) if rows else 0.0
        return preds, {"status": "ok", "non_neutral_coverage": coverage}


class SurpriseOnlyBaseline:
    """Per-event through-origin OLS on train surprise_z for scheduled releases."""

    def fit(
        self,
        train_rows: list[dict],
        label_kind: str,
        thresholds: dict[str, dict[str, float]],
    ) -> SurpriseOnlyBaseline:
        self.label_kind = label_kind
        self.thresholds = thresholds
        self.targets = targets_for(label_kind)
        self.betas: dict[str, dict[str, float]] = {}

        for target_name, _, excess_key in self.targets:
            grouped: dict[str, list[tuple[float, float]]] = defaultdict(list)
            for row in train_rows:
                if not row.get("scheduled") or row.get("surprise_z") is None:
                    continue
                event_key = row.get("event_key") or normalize_event_name(str(row.get("event") or ""))
                if not event_key:
                    continue
                grouped[event_key].append((float(row["surprise_z"]), float(row[excess_key])))
            target_betas: dict[str, float] = {}
            for event_key, pairs in grouped.items():
                if len(pairs) < 3:
                    continue
                denom = sum(z * z for z, _ in pairs)
                if denom <= 0.0:
                    continue
                numer = sum(z * y for z, y in pairs)
                target_betas[event_key] = numer / denom
            self.betas[target_name] = target_betas

        self.vol_table = _fit_vol_table(train_rows, _surprise_bin)
        return self

    def predict(self, rows: list[dict]) -> tuple[list[dict], dict]:
        preds: list[dict] = []
        scored_with_surprise = 0
        for row in rows:
            z = row.get("surprise_z")
            event_key = row.get("event_key") or normalize_event_name(str(row.get("event") or ""))
            vbucket, vprobs = self.vol_table.get(_surprise_bin(row), self.vol_table["__default__"])
            item: dict = {"vol_bucket": vbucket, "vol_probs": dict(vprobs)}
            row_scored = False
            for target_name, bucket_key, excess_key in self.targets:
                beta = self.betas[target_name].get(event_key) if z is not None else None
                if row.get("scheduled") and z is not None and beta is not None:
                    score = beta * float(z)
                    bucket = move_bucket(score, self.thresholds[target_name])
                    row_scored = True
                else:
                    score = 0.0
                    bucket = "flat"
                item[bucket_key] = bucket
                item[excess_key] = score
            if row_scored:
                scored_with_surprise += 1
            preds.append(item)

        coverage = (scored_with_surprise / len(rows)) if rows else 0.0
        meta = {
            "status": "no_surprise_data" if scored_with_surprise == 0 else "ok",
            "coverage": coverage,
            "scored_with_surprise": scored_with_surprise,
            "events_fit": {t: len(self.betas[t]) for t, _, _ in self.targets},
        }
        return preds, meta


def parse_model_response(text: str, label_kind: str = "rth") -> dict | None:
    """Parse key: value lines from model output after stripping thinking traces."""
    cleaned = re.sub(
        r"<\|content_thinking\|>.*?(?:<\|/content_thinking\|>|<\|end_message\|>)",
        "",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<\|content_thinking\|>.*$", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<\|[^|>]+\|>", "", cleaned)
    cleaned = cleaned.replace("```", "")

    parsed: dict[str, str] = {}
    for line in cleaned.splitlines():
        match = KV_LINE_RE.match(line)
        if not match:
            continue
        parsed[match.group(1).lower()] = match.group(2).lower()

    required_moves = ("move_5", "move_30", "move_60")
    if parsed.get("direction") not in DIRECTIONS:
        return None
    for key in required_moves:
        if parsed.get(key) not in MOVE_BUCKETS:
            return None
    if parsed.get("vol_30") not in VOL_BUCKETS:
        return None

    vol_b = parsed["vol_30"]
    out: dict = {
        "direction": parsed["direction"],
        "bucket_5": parsed["move_5"],
        "bucket_30": parsed["move_30"],
        "bucket_60": parsed["move_60"],
        "excess_5": BUCKET_ORDINAL[parsed["move_5"]],
        "excess_30": BUCKET_ORDINAL[parsed["move_30"]],
        "excess_60": BUCKET_ORDINAL[parsed["move_60"]],
        "vol_bucket": vol_b,
        "vol_probs": {b: (1.0 if b == vol_b else 0.0) for b in VOL_BUCKETS},
    }
    if label_kind == "next_open":
        if parsed.get("gap_direction") not in DIRECTIONS:
            return None
        if parsed.get("gap") not in MOVE_BUCKETS:
            return None
        out["gap_direction"] = parsed["gap_direction"]
        out["gap_bucket"] = parsed["gap"]
        out["gap_excess"] = BUCKET_ORDINAL[parsed["gap"]]
    return out


def estimate_eval_tokens(
    rows: list[dict],
    max_completion_tokens: int = 256,
    expected_completion_tokens: int = 120,
) -> dict:
    """Zero-network token and USD cost estimate for sampling a dataset split on Tinker."""
    prefill_tokens = sum(
        math.ceil(len(row["messages"][0]["content"]) / 4) + 24
        for row in rows
    )
    expected_completion = len(rows) * expected_completion_tokens
    max_completion = len(rows) * max_completion_tokens
    costs: dict[str, dict[str, float]] = {}
    for model_id, (prefill_rate, sample_rate) in MODEL_RATES_PER_M.items():
        prefill_usd = (prefill_tokens / 1_000_000.0) * prefill_rate
        exp_sample_usd = (expected_completion / 1_000_000.0) * sample_rate
        max_sample_usd = (max_completion / 1_000_000.0) * sample_rate
        costs[model_id] = {
            "expected_usd": round(prefill_usd + exp_sample_usd, 6),
            "max_usd": round(prefill_usd + max_sample_usd, 6),
        }
    return {
        "rows": len(rows),
        "estimated_prefill_tokens": prefill_tokens,
        "expected_completion_tokens": expected_completion,
        "max_completion_tokens": max_completion,
        "costs_usd": costs,
    }


def prompt_cache_key(model_id: str, prompt: str) -> str:
    return hashlib.sha256(f"{model_id}\n{prompt}".encode("utf-8")).hexdigest()


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _thresholds_for(
    labels_dir: Path,
    dataset: str,
    train_rows: list[dict],
) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    report_path = labels_dir / "report.json"
    if report_path.exists():
        report = json.loads(report_path.read_text())
        if dataset == "next_open":
            no = report.get("next_open", {})
            if no.get("gap_thresholds") and no.get("move_thresholds") and no.get("vol_thresholds"):
                move_t = {"gap": no["gap_thresholds"], **no["move_thresholds"]}
                return move_t, no["vol_thresholds"]
        else:
            if report.get("move_thresholds") and report.get("vol_thresholds"):
                return dict(report["move_thresholds"]), report["vol_thresholds"]

    move_t = {
        str(m): fit_move_thresholds([float(row[f"excess_{m}"]) for row in train_rows])
        for m in HORIZONS
    }
    if dataset == "next_open":
        move_t["gap"] = fit_move_thresholds([float(row["gap_excess"]) for row in train_rows])
    vol_t = fit_vol_thresholds([float(row["rv_30"]) for row in train_rows])
    return move_t, vol_t


def _fallback_pred(label_kind: str) -> dict:
    uniform_vol = {b: 1.0 / len(VOL_BUCKETS) for b in VOL_BUCKETS}
    pred: dict = {"vol_bucket": "mid", "vol_probs": uniform_vol}
    for _, bucket_key, excess_key in targets_for(label_kind):
        pred[bucket_key] = "flat"
        pred[excess_key] = 0.0
    if label_kind == "next_open":
        pred["gap_direction"] = "flat"
    pred["direction"] = "flat"
    return pred


def evaluate_dataset(
    labels_dir: Path,
    dataset: str,
    split: str,
    include_tinker: bool = False,
    model_id: str = DEFAULT_MODEL_ID,
    max_tokens: int = 512,
    concurrency: int = 8,
    cache_dir: Path = DEFAULT_EVALS_DIR / "tinker_cache",
) -> dict:
    prefix = "next_open_" if dataset == "next_open" else ""
    train_rows = _load_jsonl(labels_dir / f"{prefix}train.jsonl")
    eval_rows = _load_jsonl(labels_dir / f"{prefix}{split}.jsonl")
    move_thresholds, _ = _thresholds_for(labels_dir, dataset, train_rows)

    models_out: dict[str, dict] = {}
    for name, model in (
        ("no_move", NoMoveBaseline().fit(train_rows, dataset)),
        ("sentiment", SentimentBaseline().fit(train_rows, dataset)),
        ("surprise_only", SurpriseOnlyBaseline().fit(train_rows, dataset, move_thresholds)),
    ):
        preds, meta = model.predict(eval_rows)
        models_out[name] = {
            **meta,
            **evaluate_predictions(eval_rows, preds, dataset),
        }

    if include_tinker:
        from news_impact.tinker_eval import evaluate_tinker_zero_shot

        tinker_res = asyncio.run(
            evaluate_tinker_zero_shot(
                rows=eval_rows,
                dataset=dataset,
                split=split,
                model_id=model_id,
                max_tokens=max_tokens,
                concurrency=concurrency,
                cache_dir=cache_dir,
            )
        )
        preds = [
            pred if pred is not None else _fallback_pred(dataset)
            for pred in tinker_res["predictions"]
        ]
        models_out["inkling_zero_shot"] = {
            "status": "ok",
            "model": model_id,
            "parse_ok": tinker_res["parse_ok"],
            "parse_failed": tinker_res["parse_failed"],
            "parse_fail_rate": tinker_res["parse_fail_rate"],
            "cache_hits": tinker_res["cache_hits"],
            "sampled_live": tinker_res["sampled_live"],
            "stop_reasons": tinker_res["stop_reasons"],
            "prompt_tokens": tinker_res["prompt_tokens"],
            "completion_tokens": tinker_res["completion_tokens"],
            "wall_seconds": tinker_res["wall_seconds"],
            **evaluate_predictions(eval_rows, preds, dataset),
        }

    return {
        "dataset": dataset,
        "split": split,
        "train_n": len(train_rows),
        "eval_n": len(eval_rows),
        "n_clusters": len({row.get("cluster_id", idx) for idx, row in enumerate(eval_rows)}),
        "tinker_token_estimate": estimate_eval_tokens(eval_rows, max_completion_tokens=max_tokens),
        "models": models_out,
    }


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "   n/a"
    return f"{value * 100:5.1f}%"


def _fmt_num(value: float | None) -> str:
    if value is None:
        return "   n/a"
    return f"{value:6.3f}"


def print_summary(report: dict) -> None:
    print(f"Baselines report — split={report['split']}")
    for ds_name, ds in report["datasets"].items():
        primary = "gap" if ds_name == "next_open" else "30"
        print(
            f"\n[{ds_name}] eval_n={ds['eval_n']} clusters={ds['n_clusters']} "
            f"(primary target={primary}, secondary=30)"
        )
        header = (
            f"{'model':<18} {'dir_nf':>7} {'cl_dir':>7} {'mF1':>6} "
            f"{'spear':>6} {'30_dir':>7} {'30_mF1':>6} {'vol_acc':>7} {'brier':>6} {'mono':>5}  note"
        )
        print(header)
        for model_name, m in ds["models"].items():
            hp = m["horizons"][primary]
            h30 = m["horizons"]["30"]
            vc = m["vol_30"]["row"]
            note = m.get("status", "ok")
            if "coverage" in m:
                note = f"{note} cov={m['coverage'] * 100:.0f}%"
            elif "non_neutral_coverage" in m:
                note = f"lex_cov={m['non_neutral_coverage'] * 100:.0f}%"
            elif "parse_fail_rate" in m:
                note = f"parse_fail={m['parse_fail_rate'] * 100:.1f}%"
            mono_s = "  yes" if vc["monotone"] is True else ("   no" if vc["monotone"] is False else "  n/a")
            print(
                f"{model_name:<18} "
                f"{_fmt_pct(hp['row']['direction_non_flat']['accuracy']):>7} "
                f"{_fmt_pct(hp['cluster_weighted']['direction_non_flat']['accuracy']):>7} "
                f"{_fmt_num(hp['row']['macro_f1']):>6} "
                f"{_fmt_num(hp['row']['spearman']):>6} "
                f"{_fmt_pct(h30['row']['direction_non_flat']['accuracy']):>7} "
                f"{_fmt_num(h30['row']['macro_f1']):>6} "
                f"{_fmt_pct(vc['accuracy']):>7} "
                f"{_fmt_num(vc['brier']):>6} "
                f"{mono_s:>5}  {note}"
            )
        est = ds["tinker_token_estimate"]
        free_c = est["costs_usd"]["thinkingmachines/Inkling-2-Mini:peft:65536:free"]["max_usd"]
        paid_c = est["costs_usd"]["thinkingmachines/Inkling-2-Mini"]["expected_usd"]
        qwen_c = est["costs_usd"]["Qwen/Qwen3.5-9B"]["expected_usd"]
        print(
            f"  Tinker estimate ({est['rows']} rows): "
            f"prefill~{est['estimated_prefill_tokens']:,} tok, "
            f"sample~{est['expected_completion_tokens']:,} (max {est['max_completion_tokens']:,}) tok | "
            f"free=${free_c:.2f}, Mini-paid=${paid_c:.4f}, Qwen-9B=${qwen_c:.4f}"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score news-impact baselines.")
    parser.add_argument("--labels-dir", type=Path, default=DEFAULT_LABELS_DIR)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--datasets", choices=("rth", "next_open", "both"), default="both")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--include-tinker", action="store_true")
    parser.add_argument("--confirm-vendor-terms", action="store_true")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_EVALS_DIR / "tinker_cache")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.include_tinker and not args.confirm_vendor_terms:
        raise SystemExit(
            "Refusing to send prompts to Tinker without --confirm-vendor-terms. "
            "FMP individual-plan AI Use Policy prohibits using FMP data to evaluate or train a model."
        )

    selected = ("next_open", "rth") if args.datasets == "both" else (args.datasets,)
    datasets_out: dict[str, dict] = {}
    for ds in selected:
        datasets_out[ds] = evaluate_dataset(
            labels_dir=args.labels_dir,
            dataset=ds,
            split=args.split,
            include_tinker=args.include_tinker,
            model_id=args.model,
            max_tokens=args.max_tokens,
            concurrency=args.concurrency,
            cache_dir=args.cache_dir,
        )

    report = {"split": args.split, "datasets": datasets_out}
    out_path = args.out or (DEFAULT_EVALS_DIR / f"baselines_{args.split}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print_summary(report)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()

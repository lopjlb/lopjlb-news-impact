"""Multi-task prefix-free SFT trainer and evaluator for macro_v3 on Tinker (test sealed)."""

from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path

from news_impact.baselines import (
    DEFAULT_MODEL_ID,
    DIRECTIONS,
    MOVE_BUCKETS,
    VOL_BUCKETS,
    direction_accuracy_non_flat,
    macro_f1,
    spearman_rank_corr,
)
from news_impact.bayes_macro import BayesianHarVixVolModel, BayesianMacroModel
from news_impact.labels import (
    direction_from_bucket,
    fit_move_thresholds,
    fit_vol_thresholds,
    move_bucket,
    vol_bucket,
)
from news_impact.macro_v3 import macro_v3_assistant_text
from news_impact.stats_eval import (
    expected_from_probs,
    fit_bucket_centroids,
    multiclass_brier,
    multiclass_log_loss,
    ranked_probability_score,
    softmax_from_logprobs,
)
from news_impact.train_sft import (
    _compute_field_nll,
    _eval_val_nll,
    _retry_rpc,
    cosine_lr,
    file_sha256,
    label_token_mask,
)

ROOT = Path(__file__).resolve().parents[1]
V3_DIR = ROOT / "data" / "labels_macro_v3"
RUNS_DIR = ROOT / "data" / "evals" / "macro_v3_runs"
CACHE_DIR = ROOT / "data" / "evals" / "macro_v3_cache"

MACRO_V3_N_FIELDS = 5
HARD_RUN_CAP_USD = 10.0

# Verified Tinker pricing ($ per 1M tokens: prefill, sample, train).
MODEL_PRICING_PER_M: dict[str, tuple[float, float, float]] = {
    "thinkingmachines/Inkling-2-Mini:peft:65536:free": (0.0, 0.0, 0.0),
    "thinkingmachines/Inkling-2-Mini": (0.15, 0.50, 0.75),
    "thinkingmachines/Inkling-2-Small": (0.30, 1.00, 1.50),
    "Qwen/Qwen3.5-9B": (0.30, 0.807, 1.463),
}

ZERO_SHOT_SUFFIX = (
    "\nReply with exactly five lines and nothing else:\n"
    "gap_direction: down|flat|up\n"
    "gap: down_big|down|flat|up|up_big\n"
    "tlt_direction: down|flat|up\n"
    "tlt_gap: down_big|down|flat|up|up_big\n"
    "day_vol: low|mid|high"
)

THINKING_BLOCK_RE = re.compile(r"<\|content_thinking\|>.*?(?:<\|/content_thinking\|>|<\|end_message\|>)", re.DOTALL)
UNCLOSED_THINKING_RE = re.compile(r"(?:<\|content_thinking\|>|<think>).*$", re.DOTALL)
QWEN_THINKING_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
KV_LINE_RE = re.compile(r"^\s*([a-zA-Z0-9_]+)\s*[:=]\s*([a-zA-Z_]+)")


def estimate_and_check_cost(
    model_id: str,
    prefill_toks: int,
    sample_toks: int,
    train_toks: int,
    allow_paid: bool,
    max_cost_usd: float,
) -> float:
    """Enforce paid opt-in and worst-case uncached USD cost caps before RPC calls."""
    if model_id not in MODEL_PRICING_PER_M:
        raise SystemExit(f"Unknown model pricing for {model_id}; refusing unbudgeted run.")
    p_rate, s_rate, t_rate = MODEL_PRICING_PER_M[model_id]
    is_free = ":free" in model_id or (p_rate == 0.0 and s_rate == 0.0 and t_rate == 0.0)
    if not is_free and not allow_paid:
        raise SystemExit(f"Paid model {model_id} blocked without --allow-paid.")

    cost = (prefill_toks / 1e6) * p_rate + (sample_toks / 1e6) * s_rate + (train_toks / 1e6) * t_rate
    eff_cap = min(float(max_cost_usd), HARD_RUN_CAP_USD)
    print(
        f"[cost-check] model={model_id} prefill={prefill_toks:,d} sample={sample_toks:,d} "
        f"train={train_toks:,d} est_uncached_usd=${cost:.4f} (cap=${eff_cap:.2f})",
        flush=True,
    )
    if cost > eff_cap + 1e-9:
        raise SystemExit(f"Estimated worst-case uncached cost ${cost:.4f} exceeds cap ${eff_cap:.2f}.")
    return round(cost, 4)


def parse_macro_v3_response(text: str) -> dict[str, str] | None:
    """Parse 5-line SPY gap + TLT gap + day_vol output after stripping closed and unclosed thinking blocks."""
    cleaned = THINKING_BLOCK_RE.sub("", text or "")
    cleaned = QWEN_THINKING_RE.sub("", cleaned)
    cleaned = UNCLOSED_THINKING_RE.sub("", cleaned)
    cleaned = re.sub(r"<\|[^|>]+?\|>", "\n", cleaned)
    found: dict[str, str] = {}
    for line in cleaned.splitlines():
        s = line.strip().strip("`*-• ")
        if not s:
            continue
        m = KV_LINE_RE.match(s)
        if not m:
            continue
        k = m.group(1).lower()
        v = m.group(2).lower()
        found[k] = v

    gd = found.get("gap_direction")
    gb = found.get("gap")
    td = found.get("tlt_direction")
    tb = found.get("tlt_gap")
    dv = found.get("day_vol")
    if gd not in DIRECTIONS or gb not in MOVE_BUCKETS or td not in DIRECTIONS or tb not in MOVE_BUCKETS or dv not in VOL_BUCKETS:
        return None
    if direction_from_bucket(gb) != gd:
        gd = direction_from_bucket(gb)
    if direction_from_bucket(tb) != td:
        td = direction_from_bucket(tb)
    return {
        "gap_direction": gd,
        "gap": gb,
        "tlt_direction": td,
        "tlt_gap": tb,
        "day_vol": dv,
    }


def _retag_rows_with_thresholds(
    rows: list[dict],
    spy_thresh: dict[str, float],
    tlt_thresh: dict[str, float],
    vol_thresh: dict[str, float],
) -> None:
    for r in rows:
        gb = move_bucket(float(r["spy_gap_excess"]), spy_thresh)
        tb = move_bucket(float(r["tlt_gap_excess"]), tlt_thresh)
        vb = vol_bucket(float(r["spy_day_gk_rv"]), vol_thresh)
        r["spy_gap_bucket"] = gb
        r["spy_gap_direction"] = direction_from_bucket(gb)
        r["tlt_gap_bucket"] = tb
        r["tlt_gap_direction"] = direction_from_bucket(tb)
        r["spy_day_vol_bucket"] = vb
        r["messages"] = [
            {"role": "user", "content": r["messages"][0]["content"]},
            {"role": "assistant", "content": macro_v3_assistant_text(r)},
        ]


def apply_causal_bayes_prompts(
    all_rows_ordered: list[dict],
    base_spy_thresh: dict[str, float],
    base_tlt_thresh: dict[str, float],
    base_vol_thresh: dict[str, float],
    base_cutoff_session: str = "2023-01-01",
) -> None:
    """Append strictly causal annual expanding-window Bayesian priors before the final Predict line."""
    years = sorted({int(r["session"][:4]) for r in all_rows_ordered})
    by_year: dict[int, list[dict]] = {y: [r for r in all_rows_ordered if r["session"].startswith(f"{y}-")] for y in years}

    for yr in years:
        past = [r for r in all_rows_ordered if not r.get("burn_in") and r["session"] < f"{yr}-01-01"]
        targets = by_year[yr]
        if len(past) < 80:
            extra_lines = ["Causal Bayesian econ prior: na (early warmup)"]
            for r in targets:
                _inject_bayes_lines(r, extra_lines)
            continue

        # Years >= 2023 are evaluated on fixed train_inner thresholds (< 2023-01-01, strictly causal);
        # earlier training years use strictly past < yr-01-01 thresholds so zero future variance leaks.
        if f"{yr}-01-01" >= base_cutoff_session:
            s_th, t_th, v_th = base_spy_thresh, base_tlt_thresh, base_vol_thresh
        else:
            s_th = fit_move_thresholds([float(r["spy_gap_excess"]) for r in past])
            t_th = fit_move_thresholds([float(r["tlt_gap_excess"]) for r in past])
            v_th = fit_vol_thresholds([float(r["spy_day_gk_rv"]) for r in past])

        m_spy = BayesianMacroModel(mode="hier", heteroskedastic=True).fit(
            past, target_key="spy_gap_excess", scale_key="vix_daily_sigma"
        )
        m_tlt = BayesianMacroModel(mode="hier", heteroskedastic=True).fit(
            past, target_key="tlt_gap_excess", scale_key="tlt_rv_20d"
        )
        m_vol = BayesianHarVixVolModel(mode="har_vix", horizon="day").fit(past, target_rv_key="spy_day_gk_rv")

        spy_dists = m_spy.predict_dist(targets)
        spy_probs, _ = m_spy.predict_buckets(targets, s_th)
        tlt_dists = m_tlt.predict_dist(targets)
        tlt_probs, _ = m_tlt.predict_buckets(targets, t_th)
        vol_probs = m_vol.predict(targets, v_th, "spy_day_gk_rv", "spy_day_vol_bucket")["probs"]

        for r, sd, sp, td, tp, vp in zip(targets, spy_dists, spy_probs, tlt_dists, tlt_probs, vol_probs):
            extra = [
                (
                    f"Causal Bayesian econ prior (SPY gap): loc={sd[1]:+0.5f}, scale={sd[2]:0.5f}, "
                    f"P(db/d/f/u/ub)={sp['down_big']:.2f}/{sp['down']:.2f}/{sp['flat']:.2f}/{sp['up']:.2f}/{sp['up_big']:.2f}"
                ),
                (
                    f"Causal Bayesian econ prior (TLT gap): loc={td[1]:+0.5f}, scale={td[2]:0.5f}, "
                    f"P(db/d/f/u/ub)={tp['down_big']:.2f}/{tp['down']:.2f}/{tp['flat']:.2f}/{tp['up']:.2f}/{tp['up_big']:.2f}"
                ),
                f"Causal Bayesian HAR-VIX prior (day vol): P(low/mid/high)={vp['low']:.2f}/{vp['mid']:.2f}/{vp['high']:.2f}",
            ]
            _inject_bayes_lines(r, extra)


def _inject_bayes_lines(row: dict, extra_lines: list[str]) -> None:
    prompt = row["messages"][0]["content"]
    lines = prompt.splitlines()
    if lines and lines[-1].startswith("Predict the "):
        new_prompt = "\n".join(lines[:-1] + extra_lines + [lines[-1]])
    else:
        new_prompt = "\n".join(lines + extra_lines)
    row["messages"] = [{"role": "user", "content": new_prompt}, row["messages"][1]]


def load_macro_v3_split(
    split_scheme: str = "dev_2024_2025",
    prompt_mode: str = "v3",
    also_eval_val2026: bool = False,
    v3_dir: Path = V3_DIR,
) -> dict:
    """Load strictly non-test macro_v3 splits with train-only thresholds and causal prompts."""
    train_path = v3_dir / "train.jsonl"
    val_path = v3_dir / "val.jsonl"
    lineage = {"train_jsonl": file_sha256(train_path)}

    tr_all = [json.loads(line) for line in train_path.read_text().splitlines() if line.strip()]
    tr_non_burn = [copy.deepcopy(r) for r in tr_all if not r.get("burn_in")]

    if split_scheme == "dev_2024_2025":
        base_cutoff = "2023-01-01"
        train_rows = [r for r in tr_non_burn if r["session"] < base_cutoff]
        es_rows = [r for r in tr_non_burn if base_cutoff <= r["session"] < "2024-01-01"]
        dev_rows = [r for r in tr_non_burn if r["session"] >= "2024-01-01"]
        eval_sets: dict[str, list[dict]] = {"dev_2024_2025": dev_rows}
        if also_eval_val2026:
            lineage["val_jsonl"] = file_sha256(val_path)
            val_rows = [copy.deepcopy(json.loads(l)) for l in val_path.read_text().splitlines() if l.strip()]
            eval_sets["val_2026"] = [r for r in val_rows if r.get("has_surprise")]
    elif split_scheme == "full_2026_val":
        base_cutoff = "2025-01-01"
        train_rows = [r for r in tr_non_burn if r["session"] < base_cutoff]
        es_rows = [r for r in tr_non_burn if r["session"] >= base_cutoff]
        lineage["val_jsonl"] = file_sha256(val_path)
        val_rows = [copy.deepcopy(json.loads(l)) for l in val_path.read_text().splitlines() if l.strip()]
        eval_sets = {"val_2026": [r for r in val_rows if r.get("has_surprise")]}
    else:
        raise ValueError(f"Unsupported split_scheme: {split_scheme}")

    spy_thresh = fit_move_thresholds([float(r["spy_gap_excess"]) for r in train_rows])
    tlt_thresh = fit_move_thresholds([float(r["tlt_gap_excess"]) for r in train_rows])
    vol_thresh = fit_vol_thresholds([float(r["spy_day_gk_rv"]) for r in train_rows])

    all_active = train_rows + es_rows + [r for rs in eval_sets.values() for r in rs]
    _retag_rows_with_thresholds(all_active, spy_thresh, tlt_thresh, vol_thresh)

    if prompt_mode == "v3_bayes":
        apply_causal_bayes_prompts(all_active, spy_thresh, tlt_thresh, vol_thresh, base_cutoff_session=base_cutoff)
    elif prompt_mode != "v3":
        raise ValueError(f"Unsupported prompt_mode: {prompt_mode}")

    centroids = {
        "spy_gap": fit_bucket_centroids(train_rows, "spy_gap_bucket", "spy_gap_excess"),
        "tlt_gap": fit_bucket_centroids(train_rows, "tlt_gap_bucket", "tlt_gap_excess"),
    }
    return {
        "train_rows": train_rows,
        "es_rows": es_rows,
        "eval_sets": eval_sets,
        "thresholds": {"spy_gap": spy_thresh, "tlt_gap": tlt_thresh, "day_vol": vol_thresh},
        "centroids": centroids,
        "lineage_sha256": lineage,
    }


def _train_priors(train_rows: list[dict], key: str) -> tuple[dict[str, float], dict[str, float]]:
    cnt = Counter(r[key] for r in train_rows)
    tot = max(1, sum(cnt.values()))
    p_tr = {b: max(cnt.get(b, 0) / tot, 1e-6) for b in MOVE_BUCKETS}
    p_big = 0.5 * (p_tr["up_big"] + p_tr["down_big"])
    p_sm = 0.5 * (p_tr["up"] + p_tr["down"])
    p_sym = {"down_big": p_big, "down": p_sm, "flat": p_tr["flat"], "up": p_sm, "up_big": p_big}
    return p_tr, p_sym


def _prob_to_call_bucket(probs: dict[str, float]) -> str:
    pup = probs["up"] + probs["up_big"]
    pdn = probs["down"] + probs["down_big"]
    pf = probs["flat"]
    d3 = max([("up", pup), ("down", pdn), ("flat", pf)], key=lambda x: x[1])[0]
    if d3 == "flat":
        return "flat"
    return d3 if probs[d3] >= probs[f"{d3}_big"] else f"{d3}_big"


def score_macro_v3_predictions(
    rows: list[dict],
    entries: list[dict],
    train_rows: list[dict],
    centroids: dict[str, dict[str, float]],
    is_zero_shot: bool = False,
) -> dict:
    """Compute SPY/TLT/day_vol metrics (raw + train-only sym_prior for logprobs)."""
    y_spy_b = [r["spy_gap_bucket"] for r in rows]
    y_spy_x = [float(r["spy_gap_excess"]) for r in rows]
    y_tlt_b = [r["tlt_gap_bucket"] for r in rows]
    y_tlt_x = [float(r["tlt_gap_excess"]) for r in rows]
    y_vol_b = [r["spy_day_vol_bucket"] for r in rows]
    y_vol_x = [float(r["spy_day_gk_rv"]) for r in rows]

    p_tr_spy, p_sym_spy = _train_priors(train_rows, "spy_gap_bucket")
    p_tr_tlt, p_sym_tlt = _train_priors(train_rows, "tlt_gap_bucket")

    def _eval_move_mode(target: str, adjust_sym: bool) -> dict:
        y_b = y_spy_b if target == "spy_gap" else y_tlt_b
        y_x = y_spy_x if target == "spy_gap" else y_tlt_x
        b_field = "gap" if target == "spy_gap" else "tlt_gap"
        lp_field = "lp_spy_gap" if target == "spy_gap" else "lp_tlt_gap"
        p_tr = p_tr_spy if target == "spy_gap" else p_tr_tlt
        p_sym = p_sym_spy if target == "spy_gap" else p_sym_tlt

        probs_list: list[dict[str, float]] = []
        calls_greedy: list[str] = []
        calls_prob3: list[str] = []
        exp_vals: list[float] = []
        for e in entries:
            g_b = e["greedy"][b_field]
            calls_greedy.append(g_b)
            if is_zero_shot or not e.get(lp_field):
                pr = {b: (1.0 if b == g_b else 0.0) for b in MOVE_BUCKETS}
                calls_prob3.append(g_b)
            else:
                lp = dict(e[lp_field])
                if adjust_sym:
                    lp = {b: lp[b] - math.log(p_tr[b]) + math.log(p_sym[b]) for b in MOVE_BUCKETS}
                pr = softmax_from_logprobs(lp, MOVE_BUCKETS)
                calls_prob3.append(_prob_to_call_bucket(pr))
            probs_list.append(pr)
            exp_vals.append(expected_from_probs(pr, centroids[target]))

        calls_active = calls_prob3 if adjust_sym else calls_greedy
        da_active = direction_accuracy_non_flat(y_b, calls_active)
        da_greedy = direction_accuracy_non_flat(y_b, calls_greedy)
        da_prob3 = direction_accuracy_non_flat(y_b, calls_prob3)
        mean_p = {b: round(sum(p[b] for p in probs_list) / len(probs_list), 4) for b in MOVE_BUCKETS}
        return {
            "dir_nf": da_active,
            "dir_nf_greedy": da_greedy,
            "dir_nf_prob3": da_prob3,
            "macro_f1": macro_f1(y_b, calls_active, MOVE_BUCKETS),
            "macro_f1_greedy": macro_f1(y_b, calls_greedy, MOVE_BUCKETS),
            "macro_f1_prob3": macro_f1(y_b, calls_prob3, MOVE_BUCKETS),
            "spearman": spearman_rank_corr(exp_vals, y_x),
            "nll": multiclass_log_loss(y_b, probs_list, MOVE_BUCKETS),
            "brier": multiclass_brier(y_b, probs_list, MOVE_BUCKETS),
            "rps": ranked_probability_score(y_b, probs_list, MOVE_BUCKETS),
            "mean_probs": mean_p,
            "pred_counts_greedy": dict(Counter(calls_greedy)),
            "pred_counts_prob3": dict(Counter(calls_prob3)),
        }

    spy_raw = _eval_move_mode("spy_gap", adjust_sym=False)
    spy_sym = _eval_move_mode("spy_gap", adjust_sym=True) if not is_zero_shot else None
    tlt_raw = _eval_move_mode("tlt_gap", adjust_sym=False)
    tlt_sym = _eval_move_mode("tlt_gap", adjust_sym=True) if not is_zero_shot else None

    vol_probs: list[dict[str, float]] = []
    vol_calls: list[str] = []
    for e in entries:
        gv = e["greedy"]["day_vol"]
        if is_zero_shot or not e.get("lp_day_vol"):
            vp = {k: (1.0 if k == gv else 0.0) for k in VOL_BUCKETS}
            vol_calls.append(gv)
        else:
            vp = softmax_from_logprobs(e["lp_day_vol"], VOL_BUCKETS)
            vol_calls.append(max(VOL_BUCKETS, key=lambda k: vp[k]))
        vol_probs.append(vp)

    vol_acc = sum(1 for a, b in zip(y_vol_b, vol_calls) if a == b) / len(y_vol_b)
    mean_rv = {}
    for vb in VOL_BUCKETS:
        vals = [y_vol_x[i] for i, p in enumerate(vol_calls) if p == vb]
        mean_rv[vb] = (sum(vals) / len(vals)) if vals else None
    vol_mono = (
        None
        if any(mean_rv[vb] is None for vb in VOL_BUCKETS)
        else bool(mean_rv["low"] < mean_rv["mid"] < mean_rv["high"])
    )
    vol_out = {
        "accuracy": vol_acc,
        "macro_f1": macro_f1(y_vol_b, vol_calls, VOL_BUCKETS),
        "nll": multiclass_log_loss(y_vol_b, vol_probs, VOL_BUCKETS),
        "brier": multiclass_brier(y_vol_b, vol_probs, VOL_BUCKETS),
        "rps": ranked_probability_score(y_vol_b, vol_probs, VOL_BUCKETS),
        "monotone": vol_mono,
        "mean_rv_by_pred": mean_rv,
        "count_by_pred": dict(Counter(vol_calls)),
    }

    # Subgroups on SPY gap (raw probabilities -> Spearman)
    sub_masks = {
        "inflation": [r["primary_family"] == "inflation" for r in rows],
        "labor": [r["primary_family"] == "labor" for r in rows],
        "growth_activity": [r["primary_family"] == "growth_activity" for r in rows],
        "prior_CPI>=3.0%": [(r["features"].get("prior_cpi_yoy") or 0.0) >= 3.0 for r in rows],
        "prior_CPI<3.0%": [(r["features"].get("prior_cpi_yoy") or 0.0) < 3.0 for r in rows],
        "corr_60d>0": [(r["features"].get("spy_tlt_corr_60d") or 0.0) > 0.0 for r in rows],
        "corr_60d<=0": [(r["features"].get("spy_tlt_corr_60d") or 0.0) <= 0.0 for r in rows],
    }
    by_sub: dict[str, dict] = {}
    for sname, mask in sub_masks.items():
        idxs = [i for i, keep in enumerate(mask) if keep]
        if len(idxs) < 4:
            continue
        sub_y_b = [y_spy_b[i] for i in idxs]
        sub_y_x = [y_spy_x[i] for i in idxs]
        if is_zero_shot or not entries[idxs[0]].get("lp_spy_gap"):
            sub_probs = [{b: (1.0 if b == entries[i]["greedy"]["gap"] else 0.0) for b in MOVE_BUCKETS} for i in idxs]
            sub_calls = [entries[i]["greedy"]["gap"] for i in idxs]
        else:
            sub_probs = [softmax_from_logprobs(entries[i]["lp_spy_gap"], MOVE_BUCKETS) for i in idxs]
            sub_calls = [_prob_to_call_bucket(p) for p in sub_probs]
        sub_ev = [expected_from_probs(p, centroids["spy_gap"]) for p in sub_probs]
        by_sub[sname] = {
            "n": len(idxs),
            "spearman": spearman_rank_corr(sub_ev, sub_y_x),
            "rps": ranked_probability_score(sub_y_b, sub_probs, MOVE_BUCKETS),
            "dir_nf": direction_accuracy_non_flat(sub_y_b, sub_calls)["accuracy"],
        }

    parse_ok = sum(1 for e in entries if e.get("parsed_ok"))
    return {
        "n": len(rows),
        "parse_ok": parse_ok,
        "parse_fail_rate": (len(rows) - parse_ok) / len(rows) if rows else 0.0,
        "stop_reasons": dict(Counter(str(e.get("stop_reason", "unknown")) for e in entries)),
        "prompt_tokens": sum(int(e.get("prompt_tokens", 0)) for e in entries),
        "completion_tokens": sum(int(e.get("completion_tokens", 0)) for e in entries),
        "spy_gap": spy_raw,
        "spy_gap_sym": spy_sym,
        "tlt_gap": tlt_raw,
        "tlt_gap_sym": tlt_sym,
        "day_vol": vol_out,
        "spy_subgroups": by_sub,
    }


def macro_v3_nominal_denom(renderer, format_weight: float) -> float:
    """Label-independent weight denominator over 5-field macro_v3 template."""
    from tml_renderers import chat, tinker as tml_tinker

    template = "gap_direction: flat\ngap: flat\ntlt_direction: flat\ntlt_gap: flat\nday_vol: mid"
    msgs = [
        chat.OpenAIMessage.from_openai_chat_dict({"role": "user", "content": "x"}),
        chat.OpenAIMessage.from_openai_chat_dict({"role": "assistant", "content": template}),
    ]
    ex = renderer.render_for_sft(msgs)[0]
    mi, raw_weights = tml_tinker.training_example_to_tinker_model_input_and_weights(ex)
    tokens = mi.to_ints()
    base_weights = [float(w) for w in raw_weights]
    lmask = label_token_mask(tokens, base_weights, renderer.tokenizer)
    total = sum(1.0 if lm > 0.0 else float(format_weight) for bw, lm in zip(base_weights, lmask) if bw > 0.0)
    return max(1.0, total)


def build_macro_v3_datum(row: dict, renderer, format_weight: float = 0.25, norm_denom: float | None = None):
    """Render one macro_v3 chat row into a Tinker Datum with prefix-free constant normalization."""
    import torch
    from tinker_cookbook.supervised.common import datum_from_model_input_weights
    from tml_renderers import chat, tinker as tml_tinker

    denom = float(norm_denom) if norm_denom is not None else macro_v3_nominal_denom(renderer, format_weight)
    msgs = [chat.OpenAIMessage.from_openai_chat_dict(m) for m in row["messages"]]
    ex = renderer.render_for_sft(msgs)[0]
    mi, raw_weights = tml_tinker.training_example_to_tinker_model_input_and_weights(ex)
    tokens = mi.to_ints()
    base_weights = [float(w) for w in raw_weights]
    lmask = label_token_mask(tokens, base_weights, renderer.tokenizer)

    scale = 1.0 / denom
    combined = [
        0.0 if bw <= 0.0 else (scale if lm > 0.0 else float(format_weight) * scale)
        for bw, lm in zip(base_weights, lmask)
    ]
    datum = datum_from_model_input_weights(mi, torch.tensor(combined, dtype=torch.float32), reduction="none")
    n_targets = len(datum.loss_fn_inputs["target_tokens"].data)
    return (
        datum,
        list(lmask[1 : n_targets + 1]),
        list(base_weights[1 : n_targets + 1]),
        mi.length,
        float(MACRO_V3_N_FIELDS),
    )


async def _evaluate_split(
    model_or_path: str,
    rows: list[dict],
    run_name: str,
    split_tag: str,
    is_zero_shot: bool,
    concurrency: int = 16,
    max_tokens_zs: int = 1024,
) -> tuple[list[dict], float]:
    """Run greedy sampling (+ prefix-free logprobs for SFT) with persistent SHA-256 caching."""
    import tinker
    from tml_renderers import chat
    from tml_renderers.renderers import Inkling2
    from tml_renderers.tinker import token_spans_to_tinker_model_input

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{run_name}_{split_tag}.jsonl"
    cached: dict[str, dict] = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            if line.strip():
                obj = json.loads(line)
                if "key" in obj:
                    cached[obj["key"]] = obj

    renderer = Inkling2(effort=0)
    tok = renderer.tokenizer
    stop = renderer.stop()
    stop_list = stop if isinstance(stop, list) else None

    row_keys: list[str] = []
    uncached: list[tuple[str, dict]] = []
    for row in rows:
        prompt = row["messages"][0]["content"] + (ZERO_SHOT_SUFFIX if is_zero_shot else "")
        key = hashlib.sha256(f"{model_or_path}\n{split_tag}\n{prompt}".encode("utf-8")).hexdigest()
        row_keys.append(key)
        if key not in cached and key not in dict(uncached):
            uncached.append((key, row))

    started = time.monotonic()
    if uncached:
        sc = tinker.ServiceClient(display_name=f"lopjlb-v3-eval-{run_name}-{split_tag}")
        if model_or_path.startswith("tinker://"):
            sampler = await sc.create_sampling_client(model_path=model_or_path)
        else:
            sampler = await sc.create_sampling_client(base_model=model_or_path)
        sem = asyncio.Semaphore(max(1, concurrency))
        write_lock = asyncio.Lock()

        async def _score_cand(prefix_ids: list[int], cand_ids: list[int]) -> float:
            full_input = tinker.ModelInput.from_ints(prefix_ids + cand_ids)
            async with sem:
                lps = await _retry_rpc(
                    lambda: sampler.compute_logprobs(full_input, prompt_logprobs_last_n=len(cand_ids))
                )
            tail = lps[-len(cand_ids) :]
            if len(tail) != len(cand_ids) or any(x is None for x in tail):
                raise RuntimeError(f"Unexpected None in compute_logprobs tail: {tail}")
            return sum(float(x) for x in tail)

        with cache_path.open("a") as cache_handle:

            async def _eval_one(key: str, row: dict) -> None:
                prompt = row["messages"][0]["content"] + (ZERO_SHOT_SUFFIX if is_zero_shot else "")
                spans, parser = renderer.render_for_completion(
                    [chat.OpenAIMessage.from_openai_chat_dict({"role": "user", "content": prompt})]
                )
                model_input = token_spans_to_tinker_model_input(spans)
                tok_budgets = (max_tokens_zs,) if is_zero_shot else (64, 512)

                parsed = None
                greedy_text = ""
                greedy_stop = "unknown"
                comp_tokens = 0
                for mt in tok_budgets:
                    async with sem:
                        res = await _retry_rpc(
                            lambda m=mt: sampler.sample(
                                prompt=model_input,
                                num_samples=1,
                                sampling_params=tinker.types.SamplingParams(max_tokens=m, temperature=0, stop=stop_list),
                            )
                        )
                    seq = res.sequences[0]
                    greedy_stop = str(seq.stop_reason)
                    comp_tokens = len(seq.tokens)
                    try:
                        pr = parser.parse_tokens(seq.tokens)
                        parts = [
                            m.content.text
                            for m in getattr(pr, "messages", [])
                            if type(m.content).__name__ == "Text" and hasattr(m.content, "text")
                        ]
                        greedy_text = "\n".join(parts)
                    except Exception:  # noqa: BLE001
                        greedy_text = ""
                    if not greedy_text:
                        greedy_text = tok.decode(seq.tokens)
                    parsed = parse_macro_v3_response(greedy_text)
                    if parsed is not None:
                        break

                parsed_ok = parsed is not None
                if parsed is None:
                    parsed = {
                        "gap_direction": "flat",
                        "gap": "flat",
                        "tlt_direction": "flat",
                        "tlt_gap": "flat",
                        "day_vol": "mid",
                    }

                lp_spy = lp_tlt = lp_vol = None
                if not is_zero_shot:
                    base_ids = model_input.to_ints() + [
                        tok.encode_special("message_model"),
                        tok.encode_special("content_text"),
                    ]
                    spy_coros = {
                        b: _score_cand(
                            base_ids,
                            tok.encode_ordinary(f"gap_direction: {direction_from_bucket(b)}\ngap: {b}\n"),
                        )
                        for b in MOVE_BUCKETS
                    }
                    spy_vals = await asyncio.gather(*spy_coros.values())
                    lp_spy = dict(zip(spy_coros.keys(), spy_vals))

                    tlt_prefix = base_ids + tok.encode_ordinary(
                        f"gap_direction: {parsed['gap_direction']}\ngap: {parsed['gap']}\n"
                    )
                    tlt_coros = {
                        b: _score_cand(
                            tlt_prefix,
                            tok.encode_ordinary(f"tlt_direction: {direction_from_bucket(b)}\ntlt_gap: {b}\n"),
                        )
                        for b in MOVE_BUCKETS
                    }
                    tlt_vals = await asyncio.gather(*tlt_coros.values())
                    lp_tlt = dict(zip(tlt_coros.keys(), tlt_vals))

                    vol_prefix = tlt_prefix + tok.encode_ordinary(
                        f"tlt_direction: {parsed['tlt_direction']}\ntlt_gap: {parsed['tlt_gap']}\nday_vol:"
                    )
                    end_id = tok.encode_special("end_message")
                    vol_coros = {
                        vb: _score_cand(vol_prefix, tok.encode_ordinary(f" {vb}") + [end_id])
                        for vb in VOL_BUCKETS
                    }
                    vol_vals = await asyncio.gather(*vol_coros.values())
                    lp_vol = dict(zip(vol_coros.keys(), vol_vals))

                entry = {
                    "key": key,
                    "prompt_tokens": model_input.length,
                    "completion_tokens": comp_tokens,
                    "stop_reason": greedy_stop,
                    "parsed_ok": parsed_ok,
                    "greedy": parsed,
                    "lp_spy_gap": lp_spy,
                    "lp_tlt_gap": lp_tlt,
                    "lp_day_vol": lp_vol,
                }
                async with write_lock:
                    cache_handle.write(json.dumps(entry) + "\n")
                    cache_handle.flush()
                    cached[key] = entry

            await asyncio.gather(*(_eval_one(k, r) for k, r in uncached))

    wall = round(time.monotonic() - started, 3)
    return [cached[k] for k in row_keys], wall


async def run_zero_shot(args: argparse.Namespace) -> dict:
    from tml_renderers import chat
    from tml_renderers.tinker import token_spans_to_tinker_model_input

    from news_impact.audit_v3 import evaluate_split_with_logprobs, load_extended_macro_v3_split, make_renderer

    bundle = load_extended_macro_v3_split(
        split_scheme=args.split_scheme,
        prompt_mode=args.prompt_mode,
        also_eval_val2026=args.also_eval_val2026,
        v3_dir=args.v3_dir,
    )
    renderer, family = make_renderer(args.model, effort=0)
    prefill_toks = 0
    total_rows = 0
    for rows in bundle["eval_sets"].values():
        total_rows += len(rows)
        for r in rows:
            spans, _ = renderer.render_for_completion(
                [chat.OpenAIMessage.from_openai_chat_dict({"role": "user", "content": r["messages"][0]["content"] + ZERO_SHOT_SUFFIX})]
            )
            prefill_toks += token_spans_to_tinker_model_input(spans).length

    est_cost = estimate_and_check_cost(
        args.model,
        prefill_toks=prefill_toks,
        sample_toks=total_rows * args.max_tokens,
        train_toks=0,
        allow_paid=args.allow_paid,
        max_cost_usd=args.max_cost_usd,
    )

    evals: dict[str, dict] = {}
    for split_tag, rows in bundle["eval_sets"].items():
        if family != "inkling2":
            entries, wall = await evaluate_split_with_logprobs(
                args.model,
                args.model,
                rows,
                run_name=args.run_name,
                split_tag=split_tag,
                append_zs_suffix=True,
                compute_lp=False,
                sample_greedy=True,
                max_tokens=args.max_tokens,
                concurrency=args.concurrency,
            )
        else:
            entries, wall = await _evaluate_split(
                args.model,
                rows,
                run_name=args.run_name,
                split_tag=split_tag,
                is_zero_shot=True,
                concurrency=args.concurrency,
                max_tokens_zs=args.max_tokens,
            )
        scored = score_macro_v3_predictions(
            rows, entries, bundle["train_rows"], bundle["centroids"], is_zero_shot=True
        )
        scored["eval_wall_seconds"] = wall
        evals[split_tag] = scored

    run_dir = RUNS_DIR / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "run_name": args.run_name,
        "mode": "zero_shot",
        "model_id": args.model,
        "split_scheme": args.split_scheme,
        "prompt_mode": args.prompt_mode,
        "lineage_sha256": bundle["lineage_sha256"],
        "thresholds": bundle["thresholds"],
        "estimated_cost_usd_uncached": est_cost,
        "evals": evals,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


async def run_sft(args: argparse.Namespace) -> dict:
    import tinker
    from tml_renderers.renderers import Inkling2

    bundle = load_macro_v3_split(
        split_scheme=args.split_scheme,
        prompt_mode=args.prompt_mode,
        also_eval_val2026=args.also_eval_val2026,
        v3_dir=args.v3_dir,
    ) if args.prompt_mode in ("v3", "v3_bayes") else __import__(
        "news_impact.audit_v3", fromlist=["load_extended_macro_v3_split"]
    ).load_extended_macro_v3_split(
        split_scheme=args.split_scheme,
        prompt_mode=args.prompt_mode,
        also_eval_val2026=args.also_eval_val2026,
        v3_dir=args.v3_dir,
    )
    train_rows = bundle["train_rows"]
    es_rows = bundle["es_rows"]
    eval_sets = bundle["eval_sets"]

    from news_impact.audit_v3 import evaluate_split_with_logprobs, fit_es_temperatures, make_renderer
    renderer, family = make_renderer(args.model, effort=0)
    denom = macro_v3_nominal_denom(renderer, args.format_weight)
    train_items = [build_macro_v3_datum(r, renderer, args.format_weight, denom) for r in train_rows]
    es_items = [build_macro_v3_datum(r, renderer, args.format_weight, denom) for r in es_rows]

    train_tok_ep = sum(it[3] for it in train_items)
    es_tok_total = sum(it[3] for it in es_items)
    steps_per_ep = math.ceil(len(train_rows) / args.batch_size)
    total_steps = steps_per_ep * args.epochs
    n_es_evals = 1 + len([s for s in range(1, total_steps + 1) if s % args.eval_every == 0 or s == total_steps])

    include_es_sample = bool(getattr(args, "save_es_eval", False) or family != "inkling2")
    n_eval_rows = sum(len(rs) for rs in eval_sets.values()) + (len(es_rows) if include_es_sample else 0)
    avg_prompt = int(train_tok_ep / max(1, len(train_rows)))
    # Tinker bills TrainingClient.forward() at the full `training` token rate (no prefix-cache discount).
    est_prefill = n_eval_rows * (avg_prompt + 13 * (avg_prompt + 30))
    est_sample = n_eval_rows * 64
    est_train = train_tok_ep * args.epochs + es_tok_total * n_es_evals

    est_cost = estimate_and_check_cost(
        args.model,
        prefill_toks=est_prefill,
        sample_toks=est_sample,
        train_toks=est_train,
        allow_paid=args.allow_paid,
        max_cost_usd=args.max_cost_usd,
    )

    sc = tinker.ServiceClient(display_name=f"lopjlb-v3-sft-{args.run_name}")
    tc = await sc.create_lora_training_client(
        base_model=args.model,
        rank=args.rank,
        seed=args.seed,
        train_mlp=True,
        train_attn=True,
        train_unembed=True,
        user_metadata={"run_name": args.run_name, "prompt_mode": args.prompt_mode, "split_scheme": args.split_scheme},
    )
    rest = tinker.RestClient()

    started = time.monotonic()
    history: list[dict] = []
    best_score = float("inf")
    best_step = 0
    best_path: str | None = None
    no_improve = 0
    patience = int(getattr(args, "patience", 0) or 0)

    async def _eval_es(step_num: int, train_nll: float | None = None) -> bool:
        nonlocal best_score, best_step, best_path, no_improve
        es_res = await _eval_val_nll(tc, es_items)
        sel = float(es_res["val_label_nll"])
        rec = {
            "step": step_num,
            "train_label_nll": round(train_nll, 5) if train_nll is not None else None,
            "val_label_nll": round(sel, 5),
            "val_label_nll_tok": round(float(es_res["val_label_nll_tok"]), 5),
            "val_all_nll": round(float(es_res["val_all_nll"]), 5),
        }
        if step_num > 0 and sel < best_score - 1e-6:
            save_res = await _retry_rpc(lambda: tc.save_weights_for_sampler(name=f"{args.run_name}-step{step_num}"))
            new_path = save_res.path
            if best_path is not None:
                prev_path = best_path
                await _retry_rpc(lambda: rest.delete_checkpoint_from_tinker_path(prev_path))
            best_score = sel
            best_step = step_num
            best_path = new_path
            no_improve = 0
            rec["saved_best"] = new_path
        elif step_num > 0:
            no_improve += 1
        history.append(rec)
        print(f"[{args.run_name}] step={step_num}/{total_steps} no_imp={no_improve} {json.dumps(rec)}", flush=True)
        return patience > 0 and best_path is not None and no_improve >= patience

    await _eval_es(0)

    global_step = 0
    stopped_early = False
    for ep in range(args.epochs):
        indices = list(range(len(train_items)))
        random.Random(args.seed * 1009 + ep).shuffle(indices)
        for i in range(0, len(indices), args.batch_size):
            batch_idx = indices[i : i + args.batch_size]
            lr_now = cosine_lr(global_step, total_steps, args.lr, warmup_frac=0.1, min_ratio=0.1)
            batch_datums = [train_items[j][0] for j in batch_idx]
            batch_lbl_wts = [train_items[j][1] for j in batch_idx]
            batch_field_wts = [train_items[j][4] for j in batch_idx]

            async def _step():
                fwd_f = tc.forward_backward(batch_datums, loss_fn="cross_entropy")
                opt_f = tc.optim_step(
                    tinker.types.AdamParams(
                        learning_rate=lr_now,
                        beta1=0.9,
                        beta2=0.95,
                        eps=1e-12,
                        weight_decay=0.05,
                        grad_clip_norm=1.0,
                    )
                )
                fout = await fwd_f
                await opt_f
                return fout

            fout = await _retry_rpc(_step)
            tr_nll = _compute_field_nll(fout.loss_fn_outputs, batch_lbl_wts, batch_field_wts)
            global_step += 1
            if global_step % args.eval_every == 0 or global_step == total_steps:
                if await _eval_es(global_step, tr_nll):
                    stopped_early = True
                    break
        if stopped_early:
            break

    if best_path is None:
        if global_step == 0:
            raise RuntimeError("No training steps executed; cannot save SFT checkpoint.")
        save_res = await _retry_rpc(lambda: tc.save_weights_for_sampler(name=f"{args.run_name}-step{global_step}"))
        best_path = save_res.path
        best_step = global_step

    train_wall = round(time.monotonic() - started, 3)

    evals: dict[str, dict] = {}
    if getattr(args, "save_es_eval", False) or family != "inkling2":
        es_entries, es_wall = await evaluate_split_with_logprobs(
            best_path,
            args.model,
            es_rows,
            run_name=args.run_name,
            split_tag="es_2023",
            append_zs_suffix=False,
            compute_lp=True,
            sample_greedy=True,
            max_tokens=96,
            concurrency=args.concurrency,
        )
        es_scored = score_macro_v3_predictions(es_rows, es_entries, train_rows, bundle["centroids"], is_zero_shot=False)
        es_scored["eval_wall_seconds"] = es_wall
        evals["es_2023"] = es_scored
        es_temps = fit_es_temperatures(es_rows, es_entries)
    else:
        es_temps = None

    for split_tag, rows in eval_sets.items():
        if family != "inkling2":
            entries, eval_wall = await evaluate_split_with_logprobs(
                best_path,
                args.model,
                rows,
                run_name=args.run_name,
                split_tag=split_tag,
                append_zs_suffix=False,
                compute_lp=True,
                sample_greedy=True,
                max_tokens=96,
                concurrency=args.concurrency,
            )
        else:
            entries, eval_wall = await _evaluate_split(
                best_path,
                rows,
                run_name=args.run_name,
                split_tag=split_tag,
                is_zero_shot=False,
                concurrency=args.concurrency,
            )
        scored = score_macro_v3_predictions(rows, entries, train_rows, bundle["centroids"], is_zero_shot=False)
        scored["eval_wall_seconds"] = eval_wall
        evals[split_tag] = scored

    run_dir = RUNS_DIR / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "run_name": args.run_name,
        "mode": "sft",
        "model_id": args.model,
        "split_scheme": args.split_scheme,
        "prompt_mode": args.prompt_mode,
        "lineage_sha256": bundle["lineage_sha256"],
        "thresholds": bundle["thresholds"],
        "hyperparams": {
            "rank": args.rank,
            "peak_lr": args.lr,
            "format_weight": args.format_weight,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "total_steps": total_steps,
            "steps_run": global_step,
            "eval_every": args.eval_every,
            "patience": patience,
            "stopped_early": stopped_early,
            "seed": args.seed,
            "norm_denom": round(denom, 4),
            "loss_weighting": "prefix_free_constant_denom",
        },
        "es_temps": es_temps,
        "tokens": {
            "train_tokens_per_epoch": train_tok_ep,
            "total_train_tokens": train_tok_ep * args.epochs,
            "es_tokens_per_eval": es_tok_total,
            "total_billed_train_tokens_est": est_train,
        },
        "estimated_cost_usd_uncached": est_cost,
        "best_step": best_step,
        "best_select_nll": round(best_score, 5),
        "best_tinker_path": best_path,
        "train_wall_seconds": train_wall,
        "history": history,
        "evals": evals,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-task macro_v3 SFT & zero-shot on Tinker.")
    p.add_argument("--confirm-vendor-terms", action="store_true")
    p.add_argument("--allow-paid", action="store_true")
    p.add_argument("--max-cost-usd", type=float, default=5.0)
    p.add_argument("--zero-shot", action="store_true")
    p.add_argument("--run-name", required=True)
    p.add_argument("--model", default=DEFAULT_MODEL_ID)
    p.add_argument("--split-scheme", choices=("dev_2024_2025", "full_2026_val"), default="dev_2024_2025")
    p.add_argument(
        "--prompt-mode",
        choices=("v3", "v3_bayes", "v3_nodate", "v3_bayes_nodate", "v3_zonly", "v3_bayes_zonly"),
        default="v3",
    )
    p.add_argument("--also-eval-val2026", action="store_true")
    p.add_argument("--save-es-eval", action="store_true")
    p.add_argument("--v3-dir", type=Path, default=V3_DIR)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lr", type=float, default=3.0e-4)
    p.add_argument("--format-weight", type=float, default=0.25)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--eval-every", type=int, default=15)
    p.add_argument("--patience", type=int, default=0, help="Early-stop after N evals without improvement (0=off).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--max-tokens", type=int, default=1024)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if not args.confirm_vendor_terms:
        raise SystemExit("Refusing to upload prompts/tokens to Tinker without --confirm-vendor-terms.")
    summary = asyncio.run(run_zero_shot(args) if args.zero_shot else run_sft(args))
    compact = {
        "run_name": summary["run_name"],
        "mode": summary["mode"],
        "model_id": summary["model_id"],
        "estimated_cost_usd_uncached": summary["estimated_cost_usd_uncached"],
        "best_step": summary.get("best_step"),
        "best_select_nll": summary.get("best_select_nll"),
        "best_tinker_path": summary.get("best_tinker_path"),
        "train_wall_seconds": summary.get("train_wall_seconds"),
        "evals": {
            st: {
                "n": ev["n"],
                "parse_fail_rate": round(ev["parse_fail_rate"], 4),
                "eval_wall_seconds": ev["eval_wall_seconds"],
                "prompt_tokens": ev["prompt_tokens"],
                "completion_tokens": ev["completion_tokens"],
                "spy_raw": {
                    k: ev["spy_gap"][k]
                    for k in ("spearman", "nll", "brier", "rps", "macro_f1", "mean_probs")
                }
                | {"dir_nf": ev["spy_gap"]["dir_nf"]["accuracy"], "acc_called": ev["spy_gap"]["dir_nf"]["accuracy_when_called"]},
                "spy_sym": (
                    {
                        k: ev["spy_gap_sym"][k]
                        for k in ("spearman", "nll", "brier", "rps", "macro_f1")
                    }
                    | {"dir_nf": ev["spy_gap_sym"]["dir_nf"]["accuracy"], "acc_called": ev["spy_gap_sym"]["dir_nf"]["accuracy_when_called"]}
                )
                if ev["spy_gap_sym"]
                else None,
                "tlt_raw": {k: ev["tlt_gap"][k] for k in ("spearman", "nll", "rps", "macro_f1")}
                | {"dir_nf": ev["tlt_gap"]["dir_nf"]["accuracy"]},
                "day_vol": {k: ev["day_vol"][k] for k in ("accuracy", "macro_f1", "nll", "rps", "monotone")},
            }
            for st, ev in summary["evals"].items()
        },
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()

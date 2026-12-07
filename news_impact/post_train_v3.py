"""Diverse Tinker post-training recipes for macro_v3 (strictly non-test; test.jsonl sealed).

Recipes implemented:
  1. `rps_kl`     - Exact differentiable ordinal Ranked Probability Score (RPS) + reverse-KL
                    anchor to the frozen base model + format logsumexp mass anchor via
                    Tinker `forward_backward_custom` over prefix-free bucket candidates.
  2. `distill_kl` - Cross-model / Bayesian knowledge distillation (exact KL(p_target || p_theta)
                    combining calibrated teacher logprobs, causal Bayesian Student-t priors,
                    and realized outcomes) via `forward_backward_custom`.
  3. `dpo`        - Ordinal Direct Preference Optimization via `forward_backward_custom`
                    with frozen reference logprobs and `tinker_cookbook` `compute_dpo_loss`.
  4. `star_cot`   - STaR / Teacher rejection-sampled reasoning CoT SFT keeping
                    `<|content_thinking|>` with separate thinking weight and strictly
                    prefix-free label masking after `<|content_text|>`.
  5. `rl_grpo`    - On-policy proper-scoring GRPO / CISPO RLVR using Tinker native RL
                    `loss_fn` (`cispo` or `importance_sampling`), ephemeral sampler snapshots,
                    verifiable ordinal `-RPS` rewards, and group-centered advantages
                    (supporting both 5-line discrete rollouts and explicit probability mode).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from news_impact.audit_v3 import (
    SUPPORTED_PROMPT_MODES,
    assistant_text_prefix_ids,
    encode_text_tokens,
    end_of_message_token_id,
    evaluate_split_with_logprobs,
    fit_es_temperatures,
    load_extended_macro_v3_split,
    make_renderer,
    score_entries_calibrated,
)
from news_impact.baselines import MOVE_BUCKETS, VOL_BUCKETS
from news_impact.bayes_macro import BayesianHarVixVolModel, BayesianMacroModel
from news_impact.labels import direction_from_bucket, fit_move_thresholds, fit_vol_thresholds
from news_impact.macro_v3 import macro_v3_assistant_text
from news_impact.stats_eval import ranked_probability_score, softmax_from_logprobs
from news_impact.train_macro_v3 import (
    CACHE_DIR,
    HARD_RUN_CAP_USD,
    MODEL_PRICING_PER_M,
    RUNS_DIR,
    V3_DIR,
    ZERO_SHOT_SUFFIX,
    estimate_and_check_cost,
    parse_macro_v3_response,
)
from news_impact.train_sft import _retry_rpc, cosine_lr, label_token_mask

MOVE_IDX = {b: i for i, b in enumerate(MOVE_BUCKETS)}
VOL_IDX = {b: i for i, b in enumerate(VOL_BUCKETS)}

TEACHER_COT_PROMPT = (
    "\nThink briefly in 2-3 concise sentences about the macro surprises (actual vs estimate, z-scores) "
    "and prior market regime (VIX, TNX, SPY/TLT correlation, prior CPI), then reply with exactly five lines:\n"
    "gap_direction: down|flat|up\n"
    "gap: down_big|down|flat|up|up_big\n"
    "tlt_direction: down|flat|up\n"
    "tlt_gap: down_big|down|flat|up|up_big\n"
    "day_vol: low|mid|high"
)

PROB_RL_SUFFIX = (
    "\nReply with exactly three lines of calibrated probabilities summing to 1.00 (no extra text):\n"
    "spy_probs: p_down_big,p_down,p_flat,p_up,p_up_big\n"
    "tlt_probs: p_down_big,p_down,p_flat,p_up,p_up_big\n"
    "vol_probs: p_low,p_mid,p_high"
)

PROB_KEY_PREFIX_RE = re.compile(r"^\s*(spy_probs|tlt_probs|vol_probs)\s*[:=]", re.IGNORECASE)
PROB_LINE_RE = re.compile(r"^\s*(spy_probs|tlt_probs|vol_probs)\s*[:=]\s*([0-9.,\s]+?)\s*$", re.IGNORECASE)


def ordinal_cdf_target(true_idx: int, n_classes: int) -> torch.Tensor:
    """Return length (n_classes - 1) indicator CDF tensor 1[j >= true_idx]."""
    if not (0 <= true_idx < n_classes):
        raise ValueError(f"true_idx={true_idx} out of range for n_classes={n_classes}")
    return torch.tensor([1.0 if j >= true_idx else 0.0 for j in range(n_classes - 1)], dtype=torch.float32)


def differentiable_rps(logits: torch.Tensor, true_idx: int) -> torch.Tensor:
    """Exact differentiable Epstein (1969) Ranked Probability Score for a 1D logit vector."""
    probs = F.softmax(logits, dim=-1)
    cdf_p = torch.cumsum(probs, dim=-1)[:-1]
    cdf_y = ordinal_cdf_target(true_idx, logits.shape[-1]).to(device=logits.device, dtype=logits.dtype)
    return torch.mean((cdf_p - cdf_y) ** 2)


def reverse_kl_from_logits(logits: torch.Tensor, ref_probs: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Reverse KL(p_theta || p_ref) over discrete buckets."""
    log_p = F.log_softmax(logits, dim=-1)
    p = torch.exp(log_p)
    log_ref = torch.log(torch.clamp(ref_probs.to(device=logits.device, dtype=logits.dtype), min=eps))
    return torch.sum(p * (log_p - log_ref))


def forward_kl_ce_from_logits(logits: torch.Tensor, target_probs: torch.Tensor) -> torch.Tensor:
    """Cross-entropy H(target_probs, p_theta) over discrete buckets (same gradient as KL(target || p_theta))."""
    log_p = F.log_softmax(logits, dim=-1)
    tp = target_probs.to(device=logits.device, dtype=logits.dtype)
    tp = tp / torch.clamp(torch.sum(tp), min=1e-12)
    return -torch.sum(tp * log_p)


def ordinal_gaussian_target(true_idx: int, n_classes: int, sigma: float = 0.75) -> list[float]:
    """Smooth ordinal distribution centered at true_idx with standard deviation sigma."""
    if sigma <= 1e-6:
        return [1.0 if j == true_idx else 0.0 for j in range(n_classes)]
    raw = [math.exp(-0.5 * ((j - true_idx) / sigma) ** 2) for j in range(n_classes)]
    s = sum(raw)
    return [v / s for v in raw]


def compute_causal_bayes_targets(
    all_rows_ordered: list[dict],
    base_spy_thresh: dict[str, float],
    base_tlt_thresh: dict[str, float],
    base_vol_thresh: dict[str, float],
    base_cutoff_session: str = "2023-01-01",
) -> dict[str, dict[str, dict[str, float]]]:
    """Return strictly causal annual expanding-window Bayesian bucket probs keyed by session."""
    years = sorted({int(r["session"][:4]) for r in all_rows_ordered})
    out: dict[str, dict[str, dict[str, float]]] = {}
    uniform_move = {b: 1.0 / len(MOVE_BUCKETS) for b in MOVE_BUCKETS}
    uniform_vol = {v: 1.0 / len(VOL_BUCKETS) for v in VOL_BUCKETS}
    for yr in years:
        targets = [r for r in all_rows_ordered if r["session"].startswith(f"{yr}-")]
        past = [r for r in all_rows_ordered if not r.get("burn_in") and r["session"] < f"{yr}-01-01"]
        if len(past) < 80:
            for r in targets:
                out[r["session"]] = {"spy": dict(uniform_move), "tlt": dict(uniform_move), "vol": dict(uniform_vol)}
            continue
        if f"{yr}-01-01" >= base_cutoff_session:
            s_th, t_th, v_th = base_spy_thresh, base_tlt_thresh, base_vol_thresh
        else:
            s_th = fit_move_thresholds([float(r["spy_gap_excess"]) for r in past])
            t_th = fit_move_thresholds([float(r["tlt_gap_excess"]) for r in past])
            v_th = fit_vol_thresholds([float(r["spy_day_gk_rv"]) for r in past])
        m_spy = BayesianMacroModel(mode="hier", heteroskedastic=True).fit(past, "spy_gap_excess", "vix_daily_sigma")
        m_tlt = BayesianMacroModel(mode="hier", heteroskedastic=True).fit(past, "tlt_gap_excess", "tlt_rv_20d")
        m_vol = BayesianHarVixVolModel(mode="har_vix", horizon="day").fit(past, "spy_day_gk_rv")
        sp_l, _ = m_spy.predict_buckets(targets, s_th)
        tp_l, _ = m_tlt.predict_buckets(targets, t_th)
        vp_l = m_vol.predict(targets, v_th, "spy_day_gk_rv", "spy_day_vol_bucket")["probs"]
        for r, sp, tp, vp in zip(targets, sp_l, tp_l, vp_l):
            out[r["session"]] = {"spy": sp, "tlt": tp, "vol": vp}
    return out


def cot_token_masks(
    tokens: list[int],
    base_weights: list[float],
    tokenizer: Any,
    *,
    family: str = "inkling2",
) -> tuple[list[float], list[float], list[float]]:
    """Split assistant tokens into (think_body_mask, think_close_mask, prefix_free_label_mask).

    Tracks `<think>`/`</think>` even on prompt-masked (`bw <= 0`) tokens (required by Qwen3.5,
    where `render_for_sft` puts `bw=0` on `<think>`), ignores `:` inside thinking blocks, and
    separates the thinking-closing delimiter (`<|end_message|>` / `</think>`) so its stop
    gradient is never diluted by `1 / n_think`.
    """
    n = len(tokens)
    think_body = [0.0] * n
    think_close = [0.0] * n
    text_base = [0.0] * n
    if family == "inkling2":
        id_think = int(tokenizer.encode_special("content_thinking"))
        id_text = int(tokenizer.encode_special("content_text"))
        id_end = int(tokenizer.encode_special("end_message"))
        state = "none"
        for i, (tid, bw) in enumerate(zip(tokens, base_weights)):
            if tid == id_think:
                state = "think"
                if bw > 0.0:
                    think_body[i] = 1.0
                continue
            if tid == id_text:
                state = "text"
                continue
            if bw <= 0.0:
                if tid == id_end:
                    state = "none"
                continue
            if state == "think":
                if tid == id_end:
                    think_close[i] = 1.0
                    state = "none"
                else:
                    think_body[i] = 1.0
            elif state == "text":
                text_base[i] = bw
    else:
        in_think = False
        for i, (tid, bw) in enumerate(zip(tokens, base_weights)):
            piece = tokenizer.decode([tid])
            if "<think>" in piece:
                in_think = True
                if bw > 0.0:
                    think_body[i] = 1.0
                continue
            if "</think>" in piece:
                if bw > 0.0:
                    think_close[i] = 1.0
                in_think = False
                continue
            if bw <= 0.0:
                continue
            if in_think:
                think_body[i] = 1.0
            else:
                text_base[i] = bw

    lmask = label_token_mask(tokens, text_base, tokenizer)
    return think_body, think_close, lmask


def cot_label_and_thinking_masks(
    tokens: list[int],
    base_weights: list[float],
    tokenizer: Any,
    *,
    family: str = "inkling2",
) -> tuple[list[float], list[float]]:
    """Split assistant tokens into (thinking_mask, prefix_free_label_mask), ignoring ':' inside thinking."""
    tbody, tclose, lmask = cot_token_masks(tokens, base_weights, tokenizer, family=family)
    think_mask = [1.0 if (a > 0.0 or b > 0.0) else 0.0 for a, b in zip(tbody, tclose)]
    return think_mask, lmask


def build_cot_sft_datum(
    prompt_text: str,
    thinking_text: str,
    assistant_text: str,
    renderer: Any,
    family: str,
    *,
    format_weight: float = 0.25,
    think_weight_total: float = 1.0,
    think_close_weight: float = 1.0,
    think_min_tok_weight: float = 0.15,
    norm_denom: float = 15.75,
) -> tuple[Any, list[float], int, float]:
    """Build prefix-free CoT SFT datum preserving thinking with un-diluted closing delimiter weight."""
    from tinker_cookbook.supervised.common import datum_from_model_input_weights
    from tml_renderers import chat, tinker as tml_tinker

    asst_dict: dict[str, Any] = {"role": "assistant", "content": assistant_text}
    if thinking_text.strip():
        asst_dict["reasoning_content"] = thinking_text.strip()
    msgs = [
        chat.OpenAIMessage.from_openai_chat_dict({"role": "user", "content": prompt_text}),
        chat.OpenAIMessage.from_openai_chat_dict(asst_dict),
    ]
    ex = renderer.render_for_sft(msgs)[0]
    mi, raw_weights = tml_tinker.training_example_to_tinker_model_input_and_weights(ex)
    tokens = mi.to_ints()
    base_weights = [float(w) for w in raw_weights]
    think_body, think_close, lmask = cot_token_masks(tokens, base_weights, renderer.tokenizer, family=family)

    n_think = sum(1.0 for x in think_body if x > 0.0)
    scale = 1.0 / float(norm_denom)
    raw_think_w = max(float(think_min_tok_weight), float(think_weight_total) / max(1.0, n_think)) if n_think > 0 else 0.0
    per_think_w = raw_think_w * scale
    close_w = float(think_close_weight) * scale

    combined = []
    for bw, tb, tc_w, lm in zip(base_weights, think_body, think_close, lmask):
        if bw <= 0.0:
            combined.append(0.0)
        elif lm > 0.0:
            combined.append(scale)
        elif tc_w > 0.0:
            combined.append(close_w)
        elif tb > 0.0:
            combined.append(per_think_w)
        else:
            combined.append(float(format_weight) * scale)

    datum = datum_from_model_input_weights(mi, torch.tensor(combined, dtype=torch.float32), reduction="none")
    n_targets = len(datum.loss_fn_inputs["target_tokens"].data)
    return datum, list(lmask[1 : n_targets + 1]), mi.length, 5.0


def parse_prob_rl_response(text: str) -> dict[str, dict[str, float]] | None:
    """Parse explicit 3-line probability vector output (strictly positive & renormalized if sum in [0.90, 1.10])."""
    cleaned = re.sub(r"<\|content_thinking\|>.*?(?:<\|/content_thinking\|>|<\|end_message\|>)", "", text or "", flags=re.DOTALL)
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL)
    # Strip unclosed truncated thinking traces so draft numbers inside thinking never parse as answers.
    cleaned = re.sub(r"(?:<\|content_thinking\|>|<think>).*$", "", cleaned, flags=re.DOTALL)
    cleaned = re.sub(r"<\|[^|>]+?\|>", "\n", cleaned)
    found: dict[str, list[float]] = {}
    for line in cleaned.splitlines():
        s_line = line.strip().strip("`*-• ")
        if not PROB_KEY_PREFIX_RE.match(s_line):
            continue
        m = PROB_LINE_RE.match(s_line)
        if not m:
            return None
        k = m.group(1).lower()
        parts = [p.strip() for p in m.group(2).split(",") if p.strip()]
        try:
            vals = [float(p) for p in parts]
        except ValueError:
            return None
        if any(not math.isfinite(v) or v < 0.0 or v > 1.0 for v in vals):
            return None
        found[k] = vals

    if len(found.get("spy_probs", [])) != 5 or len(found.get("tlt_probs", [])) != 5 or len(found.get("vol_probs", [])) != 3:
        return None
    out: dict[str, dict[str, float]] = {}
    for key, labels, out_key in (
        ("spy_probs", MOVE_BUCKETS, "spy"),
        ("tlt_probs", MOVE_BUCKETS, "tlt"),
        ("vol_probs", VOL_BUCKETS, "vol"),
    ):
        vals = found[key]
        s = sum(vals)
        if not (0.90 <= s <= 1.10):
            return None
        out[out_key] = {lab: max(1e-6, v / s) for lab, v in zip(labels, vals)}
        s2 = sum(out[out_key].values())
        out[out_key] = {lab: out[out_key][lab] / s2 for lab in labels}
    return out


def discrete_ordinal_reward(parsed: dict[str, str] | None, row: dict) -> float:
    """Verifiable composite negative ordinal RPS reward in [-0.5, 1.0] for 5-line discrete output."""
    if parsed is None:
        return -0.5
    p_spy = {b: (1.0 if b == parsed["gap"] else 0.0) for b in MOVE_BUCKETS}
    p_tlt = {b: (1.0 if b == parsed["tlt_gap"] else 0.0) for b in MOVE_BUCKETS}
    p_vol = {v: (1.0 if v == parsed["day_vol"] else 0.0) for v in VOL_BUCKETS}
    r_spy = float(ranked_probability_score([row["spy_gap_bucket"]], [p_spy], MOVE_BUCKETS))
    r_tlt = float(ranked_probability_score([row["tlt_gap_bucket"]], [p_tlt], MOVE_BUCKETS))
    r_vol = float(ranked_probability_score([row["spy_day_vol_bucket"]], [p_vol], VOL_BUCKETS))
    loss = (r_spy + r_tlt + 0.5 * r_vol) / 2.5
    return 1.0 - loss


def explicit_prob_rps_reward(parsed: dict[str, dict[str, float]] | None, row: dict) -> float:
    """Strictly proper negative composite RPS reward in [-0.5, 1.0] for explicit probability vectors."""
    if parsed is None:
        return -0.5
    r_spy = float(ranked_probability_score([row["spy_gap_bucket"]], [parsed["spy"]], MOVE_BUCKETS))
    r_tlt = float(ranked_probability_score([row["tlt_gap_bucket"]], [parsed["tlt"]], MOVE_BUCKETS))
    r_vol = float(ranked_probability_score([row["spy_day_vol_bucket"]], [parsed["vol"]], VOL_BUCKETS))
    loss = (r_spy + r_tlt + 0.5 * r_vol) / 2.5
    return 1.0 - loss


def make_candidate_datum(prefix_ids: list[int], cand_ids: list[int]):
    """Build a right-shifted Tinker Datum with weight 1.0 strictly on cand_ids target tokens."""
    import tinker
    from tinker_cookbook.supervised.common import datum_from_model_input_weights

    full = prefix_ids + cand_ids
    weights = [0.0] * len(prefix_ids) + [1.0] * len(cand_ids)
    mi = tinker.ModelInput.from_ints(full)
    return datum_from_model_input_weights(mi, torch.tensor(weights, dtype=torch.float32), reduction="none")


def build_13_candidate_group(
    row: dict,
    renderer: Any,
    family: str,
    *,
    append_zs_suffix: bool = True,
    cond_spy_bucket: str | None = None,
    cond_tlt_bucket: str | None = None,
) -> tuple[list[Any], int]:
    """Return 13 prefix-free candidate datums (5 SPY + 5 TLT + 3 vol) and total token count."""
    from tml_renderers import chat, tinker as tml_tinker

    prompt = row["messages"][0]["content"] + (ZERO_SHOT_SUFFIX if append_zs_suffix else "")
    spans, _ = renderer.render_for_completion(
        [chat.OpenAIMessage.from_openai_chat_dict({"role": "user", "content": prompt})]
    )
    pids = tml_tinker.token_spans_to_tinker_model_input(spans).to_ints()
    base_ids = assistant_text_prefix_ids(renderer, family, pids)
    end_id = end_of_message_token_id(renderer, family)

    spy_cond = cond_spy_bucket or "flat"
    tlt_cond = cond_tlt_bucket or "flat"

    datums: list[Any] = []
    tot_toks = 0
    for b in MOVE_BUCKETS:
        c = encode_text_tokens(renderer, family, f"gap_direction: {direction_from_bucket(b)}\ngap: {b}\n")
        datums.append(make_candidate_datum(base_ids, c))
        tot_toks += len(base_ids) + len(c)

    tlt_prefix = base_ids + encode_text_tokens(
        renderer, family, f"gap_direction: {direction_from_bucket(spy_cond)}\ngap: {spy_cond}\n"
    )
    for b in MOVE_BUCKETS:
        c = encode_text_tokens(renderer, family, f"tlt_direction: {direction_from_bucket(b)}\ntlt_gap: {b}\n")
        datums.append(make_candidate_datum(tlt_prefix, c))
        tot_toks += len(tlt_prefix) + len(c)

    vol_prefix = tlt_prefix + encode_text_tokens(
        renderer, family, f"tlt_direction: {direction_from_bucket(tlt_cond)}\ntlt_gap: {tlt_cond}\nday_vol:"
    )
    for vb in VOL_BUCKETS:
        c = encode_text_tokens(renderer, family, f" {vb}") + [end_id]
        datums.append(make_candidate_datum(vol_prefix, c))
        tot_toks += len(vol_prefix) + len(c)

    return datums, tot_toks


def _seq_logprob_from_datum(datum: Any, lp_tensor: torch.Tensor) -> torch.Tensor:
    w = torch.tensor(datum.loss_fn_inputs["weights"].data, dtype=torch.float32, device=lp_tensor.device)
    return torch.dot(lp_tensor.float(), w)


def compute_rps_kl_batch_loss(
    data: list[Any],
    logprobs_list: list[torch.Tensor],
    batch_meta: list[dict[str, Any]],
    *,
    w_rps: float = 1.0,
    w_nll: float = 0.0,
    w_kl_ref: float = 0.05,
    w_distill: float = 0.0,
    w_fmt: float = 0.02,
    w_vol: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Differentiable composite RPS + optional NLL + KL-to-ref + distillation + format mass loss."""
    n_rows = len(batch_meta)
    assert len(data) == 13 * n_rows and len(logprobs_list) == 13 * n_rows

    total_loss = torch.zeros((), dtype=torch.float32, device=logprobs_list[0].device)
    acc_rps_s = acc_rps_t = acc_rps_v = acc_nll_s = acc_kl = acc_dist = acc_fmt = 0.0

    for i, meta in enumerate(batch_meta):
        off = 13 * i
        lp_s = torch.stack([_seq_logprob_from_datum(data[off + k], logprobs_list[off + k]) for k in range(5)])
        lp_t = torch.stack([_seq_logprob_from_datum(data[off + 5 + k], logprobs_list[off + 5 + k]) for k in range(5)])
        lp_v = torch.stack([_seq_logprob_from_datum(data[off + 10 + k], logprobs_list[off + 10 + k]) for k in range(3)])

        yi_s, yi_t, yi_v = int(meta["y_spy"]), int(meta["y_tlt"]), int(meta["y_vol"])
        rs = differentiable_rps(lp_s, yi_s)
        rt = differentiable_rps(lp_t, yi_t)
        rv = differentiable_rps(lp_v, yi_v)
        ns = -F.log_softmax(lp_s, dim=-1)[yi_s]
        nt = -F.log_softmax(lp_t, dim=-1)[yi_t]
        nv = -F.log_softmax(lp_v, dim=-1)[yi_v]

        row_loss = w_rps * (rs + rt + w_vol * rv)
        if w_nll > 0.0:
            row_loss = row_loss + w_nll * (ns + nt + w_vol * nv)

        if w_kl_ref > 0.0 and "ref_spy" in meta:
            kl_s = reverse_kl_from_logits(lp_s, meta["ref_spy"])
            kl_t = reverse_kl_from_logits(lp_t, meta["ref_tlt"])
            kl_v = reverse_kl_from_logits(lp_v, meta["ref_vol"])
            kl_tot = kl_s + kl_t + w_vol * kl_v
            row_loss = row_loss + w_kl_ref * kl_tot
            acc_kl += float(kl_tot.detach().item())

        if w_distill > 0.0 and "tgt_spy" in meta:
            ds = forward_kl_ce_from_logits(lp_s, meta["tgt_spy"])
            dt = forward_kl_ce_from_logits(lp_t, meta["tgt_tlt"])
            dv = forward_kl_ce_from_logits(lp_v, meta["tgt_vol"])
            d_tot = ds + dt + w_vol * dv
            row_loss = row_loss + w_distill * d_tot
            acc_dist += float(d_tot.detach().item())

        if w_fmt > 0.0:
            # Shift-invariant probability mass anchor pulling sum_b P(b | x) toward 1 without distorting odds.
            fmt_pen = -(torch.logsumexp(lp_s, dim=-1) + torch.logsumexp(lp_t, dim=-1) + torch.logsumexp(lp_v, dim=-1))
            row_loss = row_loss + w_fmt * fmt_pen
            acc_fmt += float(fmt_pen.detach().item())

        total_loss = total_loss + row_loss
        acc_rps_s += float(rs.detach().item())
        acc_rps_t += float(rt.detach().item())
        acc_rps_v += float(rv.detach().item())
        acc_nll_s += float(ns.detach().item())

    inv = 1.0 / max(1, n_rows)
    mean_loss = total_loss * inv
    return mean_loss, {
        "loss": float(mean_loss.detach().item()),
        "rps_spy": acc_rps_s * inv,
        "rps_tlt": acc_rps_t * inv,
        "rps_vol": acc_rps_v * inv,
        "nll_spy": acc_nll_s * inv,
        "kl_ref": acc_kl * inv,
        "distill_ce": acc_dist * inv,
        "fmt_pen": acc_fmt * inv,
    }


async def _eval_es_exact_rps(
    tc: Any,
    es_groups: list[list[Any]],
    es_rows: list[dict],
    chunk_rows: int = 8,
) -> dict[str, float]:
    """Evaluate exact prefix-free RPS and NLL on es_val via tc.forward (billed at training rate)."""
    flat_lps: list[float] = []
    for i in range(0, len(es_groups), chunk_rows):
        sub_groups = es_groups[i : i + chunk_rows]
        sub_datums = [d for g in sub_groups for d in g]
        res = await _retry_rpc(lambda b=sub_datums: tc.forward(b, loss_fn="cross_entropy"))
        for d, out in zip(sub_datums, res.loss_fn_outputs):
            lp_seq = out["logprobs"].tolist() if hasattr(out["logprobs"], "tolist") else list(out["logprobs"].data)
            wt_seq = d.loss_fn_inputs["weights"].data
            flat_lps.append(sum(float(a) * float(b) for a, b in zip(lp_seq, wt_seq) if float(b) > 0.0))

    spy_p, tlt_p, vol_p = [], [], []
    for i in range(len(es_rows)):
        off = 13 * i
        ls = {b: flat_lps[off + k] for k, b in enumerate(MOVE_BUCKETS)}
        lt = {b: flat_lps[off + 5 + k] for k, b in enumerate(MOVE_BUCKETS)}
        lv = {v: flat_lps[off + 10 + k] for k, v in enumerate(VOL_BUCKETS)}
        spy_p.append(softmax_from_logprobs(ls, MOVE_BUCKETS))
        tlt_p.append(softmax_from_logprobs(lt, MOVE_BUCKETS))
        vol_p.append(softmax_from_logprobs(lv, VOL_BUCKETS))

    ys = [r["spy_gap_bucket"] for r in es_rows]
    yt = [r["tlt_gap_bucket"] for r in es_rows]
    yv = [r["spy_day_vol_bucket"] for r in es_rows]
    rs = float(ranked_probability_score(ys, spy_p, MOVE_BUCKETS))
    rt = float(ranked_probability_score(yt, tlt_p, MOVE_BUCKETS))
    rv = float(ranked_probability_score(yv, vol_p, VOL_BUCKETS))
    ns = -sum(math.log(max(p[y], 1e-12)) for p, y in zip(spy_p, ys)) / len(ys)
    nt = -sum(math.log(max(p[y], 1e-12)) for p, y in zip(tlt_p, yt)) / len(yt)
    nv = -sum(math.log(max(p[y], 1e-12)) for p, y in zip(vol_p, yv)) / len(yv)
    return {
        "es_rps_comp": round(rs + rt + 0.5 * rv, 5),
        "es_rps_spy": round(rs, 5),
        "es_rps_tlt": round(rt, 5),
        "es_rps_vol": round(rv, 5),
        "es_nll_comp": round(ns + nt + 0.5 * nv, 5),
        "es_nll_spy": round(ns, 5),
        "es_nll_tlt": round(nt, 5),
    }


def _choose_rejected_bucket(true_bucket: str, ref_probs: dict[str, float] | None = None) -> str:
    """Pick an informative wrong-direction / high-ordinal-distance rejected bucket for DPO."""
    ti = MOVE_IDX[true_bucket]
    if ref_probs:
        # Pick highest-probability bucket with ordinal distance >= 2 (or >= 1 if none).
        cands = [b for b in MOVE_BUCKETS if abs(MOVE_IDX[b] - ti) >= 2]
        if cands:
            return max(cands, key=lambda b: float(ref_probs.get(b, 0.0)))
    opposite = {"down_big": "up_big", "down": "up", "flat": "up_big", "up": "down", "up_big": "down_big"}
    return opposite[true_bucket]


def _choose_rejected_vol(true_vol: str, ref_probs: dict[str, float] | None = None) -> str:
    others = [v for v in VOL_BUCKETS if v != true_vol]
    if ref_probs:
        return max(others, key=lambda v: float(ref_probs.get(v, 0.0)))
    return "high" if true_vol == "low" else "low"


async def _save_and_finalize(
    run_name: str,
    recipe: str,
    args: argparse.Namespace,
    bundle: dict,
    best_path: str,
    best_step: int,
    best_score: float,
    est_cost: float,
    train_wall: float,
    history: list[dict],
    extra: dict[str, Any] | None = None,
    *,
    append_zs_suffix: bool = True,
    sample_greedy: bool = True,
    max_tokens_eval: int = 96,
    eval_compute_lp: bool = True,
    prefill_text: bool = False,
) -> dict:
    """Evaluate best checkpoint on es_2023 + dev_2024_2025 (+ val_2026) and persist summary.json."""
    es_entries, es_wall = await evaluate_split_with_logprobs(
        best_path,
        args.model,
        bundle["es_rows"],
        run_name=run_name,
        split_tag="es_2023",
        append_zs_suffix=append_zs_suffix,
        compute_lp=eval_compute_lp,
        sample_greedy=sample_greedy,
        max_tokens=max_tokens_eval,
        concurrency=args.concurrency,
        prefill_text=prefill_text,
    )
    temps = fit_es_temperatures(bundle["es_rows"], es_entries) if eval_compute_lp else {"spy_gap": 1.0, "tlt_gap": 1.0, "day_vol": 1.0}
    evals: dict[str, Any] = {}
    es_sc = score_entries_calibrated(bundle["es_rows"], es_entries, bundle["train_rows"], bundle["centroids"], temps)
    es_sc["wall_s"] = es_wall
    evals["es_2023"] = es_sc

    for st, rows in bundle["eval_sets"].items():
        entries, wall = await evaluate_split_with_logprobs(
            best_path,
            args.model,
            rows,
            run_name=run_name,
            split_tag=st,
            append_zs_suffix=append_zs_suffix,
            compute_lp=eval_compute_lp,
            sample_greedy=sample_greedy,
            max_tokens=max_tokens_eval,
            concurrency=args.concurrency,
            prefill_text=prefill_text,
        )
        sc = score_entries_calibrated(rows, entries, bundle["train_rows"], bundle["centroids"], temps)
        sc["wall_s"] = wall
        evals[st] = sc

    run_dir = RUNS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "run_name": run_name,
        "mode": recipe,
        "model_id": args.model,
        "split_scheme": args.split_scheme,
        "prompt_mode": args.prompt_mode,
        "append_zs_suffix": append_zs_suffix,
        "lineage_sha256": bundle["lineage_sha256"],
        "thresholds": bundle["thresholds"],
        "hyperparams": {
            "rank": args.rank,
            "peak_lr": args.lr,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "eval_every": args.eval_every,
            "patience": args.patience,
            "seed": args.seed,
            **(extra or {}),
        },
        "es_temps": temps,
        "estimated_cost_usd_uncached": est_cost,
        "best_step": best_step,
        "best_select_metric": round(float(best_score), 5),
        "best_tinker_path": best_path,
        "train_wall_seconds": round(float(train_wall), 3),
        "history": history,
        "evals": evals,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    dev = evals.get("dev_2024_2025")
    if dev:
        sk = "spy_tcal" if dev.get("spy_tcal") else "spy_raw"
        tk = "tlt_tcal" if dev.get("tlt_tcal") else "tlt_raw"
        vk = "vol_tcal" if dev.get("vol_tcal") else "vol_raw"
        print(
            f"[DONE:{run_name}] best_step={best_step} temps={temps} | "
            f"dev SPY spear={dev[sk]['spearman']:+.3f} RPS_raw={dev['spy_raw']['rps']:.4f} RPS_cal={dev[sk]['rps']:.4f} NLL_cal={dev[sk]['nll']:.3f} | "
            f"TLT spear={dev[tk]['spearman']:+.3f} RPS_cal={dev[tk]['rps']:.4f} | "
            f"vol acc={dev[vk]['accuracy']*100:.1f}% RPS={dev[vk]['rps']:.4f} fail={dev['parse_fail_rate']*100:.1f}%",
            flush=True,
        )
    return summary


async def run_rps_or_distill(args: argparse.Namespace) -> dict:
    """Train with exact differentiable RPS+KL (`rps_kl`) or Cross-Model/Bayes Distillation (`distill_kl`)."""
    import tinker

    bundle = load_extended_macro_v3_split(args.split_scheme, args.prompt_mode, also_eval_val2026=args.also_eval_val2026, v3_dir=args.v3_dir)
    train_rows = bundle["train_rows"]
    es_rows = bundle["es_rows"]
    all_rows = train_rows + es_rows + [r for rs in bundle["eval_sets"].values() for r in rs]
    renderer, family = make_renderer(args.model, effort=0)

    is_distill = args.recipe == "distill_kl"
    if is_distill and (args.w_teacher < 0.0 or args.w_bayes < 0.0 or args.w_teacher + args.w_bayes > 1.0 + 1e-9):
        raise SystemExit(f"distill_kl requires 0 <= w_teacher + w_bayes <= 1.0 (got {args.w_teacher} + {args.w_bayes}).")
    # Precompute frozen base reference logprobs on train_rows (cached locally on disk).
    base_tag = args.model.split("/")[-1].lower().replace(".", "").replace("-", "_").replace(":", "_")
    est_ref_prefill = len(train_rows) * 13 * 580
    teacher_model = args.teacher_model or "thinkingmachines/Inkling-2-Small"
    need_teacher = is_distill and args.w_teacher > 0.0
    est_steps = math.ceil(len(train_rows) / args.batch_size) * args.epochs
    n_es = 1 + len([s for s in range(1, est_steps + 1) if s % args.eval_every == 0 or s == est_steps])
    # Tinker bills tc.forward() ES checks at the full `training` rate (no prefix-cache discount).
    est_es_fwd_toks = len(es_rows) * n_es * 13 * 580
    est_train_toks = len(train_rows) * 13 * 580 * args.epochs + est_es_fwd_toks
    est_eval_toks = (len(es_rows) + sum(len(v) for v in bundle["eval_sets"].values())) * 14 * 580

    cost_student = estimate_and_check_cost(
        args.model,
        prefill_toks=est_ref_prefill + est_eval_toks,
        sample_toks=(len(es_rows) + sum(len(v) for v in bundle["eval_sets"].values())) * 64,
        train_toks=est_train_toks,
        allow_paid=args.allow_paid,
        max_cost_usd=args.max_cost_usd,
    )
    cost_teacher = 0.0
    if need_teacher:
        t_pref = (len(train_rows) + len(es_rows)) * 13 * 580
        cost_teacher = estimate_and_check_cost(
            teacher_model,
            prefill_toks=t_pref,
            sample_toks=0,
            train_toks=0,
            allow_paid=args.allow_paid,
            max_cost_usd=args.max_cost_usd,
        )
    tot_est = round(cost_student + cost_teacher, 4)
    if tot_est > min(args.max_cost_usd, HARD_RUN_CAP_USD) + 1e-9:
        raise SystemExit(f"Total estimated cost ${tot_est:.4f} exceeds cap ${args.max_cost_usd:.2f}")

    # Cached base model reference probabilities on train_rows (for KL anchor + ref conditioning).
    ref_entries, _ = await evaluate_split_with_logprobs(
        args.model,
        args.model,
        train_rows,
        run_name=f"ref_lp_{base_tag}_{args.prompt_mode}",
        split_tag=f"train_{args.split_scheme}",
        append_zs_suffix=True,
        compute_lp=True,
        sample_greedy=False,
        concurrency=args.concurrency,
    )

    teacher_probs_train: list[dict[str, dict[str, float]]] | None = None
    if need_teacher:
        t_tag = teacher_model.split("/")[-1].lower().replace(".", "").replace("-", "_").replace(":", "_")
        t_es, _ = await evaluate_split_with_logprobs(
            teacher_model,
            teacher_model,
            es_rows,
            run_name=f"zs_lp_{t_tag}_{args.prompt_mode}",
            split_tag="es_2023",
            append_zs_suffix=True,
            compute_lp=True,
            sample_greedy=False,
            concurrency=args.concurrency,
        )
        t_temps = fit_es_temperatures(es_rows, t_es) if args.teacher_temp <= 0 else {
            "spy_gap": args.teacher_temp, "tlt_gap": args.teacher_temp, "day_vol": args.teacher_temp
        }
        t_tr, _ = await evaluate_split_with_logprobs(
            teacher_model,
            teacher_model,
            train_rows,
            run_name=f"ref_lp_{t_tag}_{args.prompt_mode}",
            split_tag=f"train_{args.split_scheme}",
            append_zs_suffix=True,
            compute_lp=True,
            sample_greedy=False,
            concurrency=args.concurrency,
        )
        teacher_probs_train = [
            {
                "spy": softmax_from_logprobs(e["lp_spy_gap"], MOVE_BUCKETS, t_temps["spy_gap"]),
                "tlt": softmax_from_logprobs(e["lp_tlt_gap"], MOVE_BUCKETS, t_temps["tlt_gap"]),
                "vol": softmax_from_logprobs(e["lp_day_vol"], VOL_BUCKETS, t_temps["day_vol"]),
            }
            for e in t_tr
        ]
        print(f"[{args.run_name}] teacher={teacher_model} temps={t_temps}", flush=True)

    bayes_map = None
    if is_distill and args.w_bayes > 0.0:
        th = bundle["thresholds"]
        cutoff = "2023-01-01" if args.split_scheme == "dev_2024_2025" else "2025-01-01"
        bayes_map = compute_causal_bayes_targets(all_rows, th["spy_gap"], th["tlt_gap"], th["day_vol"], cutoff)

    train_groups: list[list[Any]] = []
    train_meta: list[dict[str, Any]] = []
    for idx, (r, re_e) in enumerate(zip(train_rows, ref_entries)):
        rp_s = softmax_from_logprobs(re_e["lp_spy_gap"], MOVE_BUCKETS)
        rp_t = softmax_from_logprobs(re_e["lp_tlt_gap"], MOVE_BUCKETS)
        rp_v = softmax_from_logprobs(re_e["lp_day_vol"], VOL_BUCKETS)
        cond_s = max(MOVE_BUCKETS, key=lambda b: rp_s[b])
        cond_t = max(MOVE_BUCKETS, key=lambda b: rp_t[b])
        grp, _ = build_13_candidate_group(r, renderer, family, append_zs_suffix=True, cond_spy_bucket=cond_s, cond_tlt_bucket=cond_t)
        train_groups.append(grp)
        ys_i = MOVE_IDX[r["spy_gap_bucket"]]
        yt_i = MOVE_IDX[r["tlt_gap_bucket"]]
        yv_i = VOL_IDX[r["spy_day_vol_bucket"]]
        meta: dict[str, Any] = {
            "y_spy": ys_i,
            "y_tlt": yt_i,
            "y_vol": yv_i,
            "ref_spy": torch.tensor([rp_s[b] for b in MOVE_BUCKETS], dtype=torch.float32),
            "ref_tlt": torch.tensor([rp_t[b] for b in MOVE_BUCKETS], dtype=torch.float32),
            "ref_vol": torch.tensor([rp_v[v] for v in VOL_BUCKETS], dtype=torch.float32),
        }
        if is_distill:
            oh_s = ordinal_gaussian_target(ys_i, 5, args.label_smooth_sigma)
            oh_t = ordinal_gaussian_target(yt_i, 5, args.label_smooth_sigma)
            oh_v = ordinal_gaussian_target(yv_i, 3, args.label_smooth_sigma * 0.6)
            wt, wb, wy = args.w_teacher, args.w_bayes, max(0.0, 1.0 - args.w_teacher - args.w_bayes)
            ts = [wy * oh_s[k] for k in range(5)]
            tt = [wy * oh_t[k] for k in range(5)]
            tv = [wy * oh_v[k] for k in range(3)]
            if teacher_probs_train is not None and wt > 0.0:
                tp = teacher_probs_train[idx]
                ts = [ts[k] + wt * tp["spy"][MOVE_BUCKETS[k]] for k in range(5)]
                tt = [tt[k] + wt * tp["tlt"][MOVE_BUCKETS[k]] for k in range(5)]
                tv = [tv[k] + wt * tp["vol"][VOL_BUCKETS[k]] for k in range(3)]
            if bayes_map is not None and wb > 0.0:
                bp = bayes_map[r["session"]]
                ts = [ts[k] + wb * bp["spy"][MOVE_BUCKETS[k]] for k in range(5)]
                tt = [tt[k] + wb * bp["tlt"][MOVE_BUCKETS[k]] for k in range(5)]
                tv = [tv[k] + wb * bp["vol"][VOL_BUCKETS[k]] for k in range(3)]
            meta["tgt_spy"] = torch.tensor(ts, dtype=torch.float32)
            meta["tgt_tlt"] = torch.tensor(tt, dtype=torch.float32)
            meta["tgt_vol"] = torch.tensor(tv, dtype=torch.float32)
        train_meta.append(meta)

    es_ref_entries, _ = await evaluate_split_with_logprobs(
        args.model,
        args.model,
        es_rows,
        run_name=f"zs_lp_{base_tag}_{args.prompt_mode}",
        split_tag="es_2023",
        append_zs_suffix=True,
        compute_lp=True,
        sample_greedy=False,
        concurrency=args.concurrency,
    )
    es_groups = [
        build_13_candidate_group(
            r,
            renderer,
            family,
            append_zs_suffix=True,
            cond_spy_bucket=max(MOVE_BUCKETS, key=lambda b: e["lp_spy_gap"][b]),
            cond_tlt_bucket=max(MOVE_BUCKETS, key=lambda b: e["lp_tlt_gap"][b]),
        )[0]
        for r, e in zip(es_rows, es_ref_entries)
    ]

    sc = tinker.ServiceClient(display_name=f"lopjlb-{args.recipe}-{args.run_name}")
    tc = await sc.create_lora_training_client(
        base_model=args.model,
        rank=args.rank,
        seed=args.seed,
        train_mlp=True,
        train_attn=True,
        train_unembed=True,
        user_metadata={"run_name": args.run_name, "recipe": args.recipe, "prompt_mode": args.prompt_mode},
    )
    rest = tinker.RestClient()

    started = time.monotonic()
    history: list[dict] = []
    best_score = float("inf")
    best_step = 0
    best_path: str | None = None
    no_improve = 0
    steps_per_ep = math.ceil(len(train_rows) / args.batch_size)
    total_steps = steps_per_ep * args.epochs

    async def _eval_es(step_num: int, tr_metrics: dict[str, float] | None = None) -> bool:
        nonlocal best_score, best_step, best_path, no_improve
        es_m = await _eval_es_exact_rps(tc, es_groups, es_rows)
        sel = es_m["es_rps_comp"] if args.select_metric == "rps" else es_m["es_nll_comp"]
        rec: dict[str, Any] = {"step": step_num, **es_m}
        if tr_metrics:
            rec["train"] = {k: round(float(v), 5) for k, v in tr_metrics.items()}
        if step_num > 0 and sel < best_score - 1e-6:
            save_res = await _retry_rpc(lambda: tc.save_weights_for_sampler(name=f"{args.run_name}-step{step_num}"))
            new_path = save_res.path
            if best_path is not None:
                prev = best_path
                await _retry_rpc(lambda: rest.delete_checkpoint_from_tinker_path(prev))
            best_score = sel
            best_step = step_num
            best_path = new_path
            no_improve = 0
            rec["saved_best"] = new_path
        elif step_num == 0:
            best_score = sel
            no_improve = 0
        else:
            no_improve += 1
        history.append(rec)
        print(f"[{args.run_name}] step={step_num}/{total_steps} no_imp={no_improve} {json.dumps(rec)}", flush=True)
        return args.patience > 0 and no_improve >= args.patience

    await _eval_es(0)

    global_step = 0
    stop_early = False
    for ep in range(args.epochs):
        idxs = list(range(len(train_rows)))
        random.Random(args.seed * 1009 + ep).shuffle(idxs)
        for i in range(0, len(idxs), args.batch_size):
            b_idx = idxs[i : i + args.batch_size]
            lr_now = cosine_lr(global_step, total_steps, args.lr, warmup_frac=0.1, min_ratio=0.1)
            b_datums = [d for j in b_idx for d in train_groups[j]]
            b_meta = [train_meta[j] for j in b_idx]

            def _loss_fn(d_in, lp_in, bm=b_meta):
                return compute_rps_kl_batch_loss(
                    d_in,
                    lp_in,
                    bm,
                    w_rps=args.w_rps,
                    w_nll=args.w_nll,
                    w_kl_ref=args.w_kl_ref,
                    w_distill=(1.0 if is_distill else 0.0),
                    w_fmt=args.w_fmt,
                    w_vol=0.5,
                )

            async def _step():
                fb = tc.forward_backward_custom(b_datums, _loss_fn)
                op = tc.optim_step(
                    tinker.types.AdamParams(
                        learning_rate=lr_now,
                        beta1=0.9,
                        beta2=0.95,
                        eps=1e-12,
                        weight_decay=0.05,
                        grad_clip_norm=1.0,
                    )
                )
                fout = await fb
                await op
                return fout

            fout = await _retry_rpc(_step)
            global_step += 1
            if global_step % args.eval_every == 0 or global_step == total_steps:
                if await _eval_es(global_step, dict(fout.metrics or {})):
                    stop_early = True
                    break
        if stop_early:
            break

    if best_path is None:
        # Save final step if step 0 was strictly better on es_val, and record honestly.
        save_res = await _retry_rpc(lambda: tc.save_weights_for_sampler(name=f"{args.run_name}-step{global_step}"))
        best_path = save_res.path
        best_step = global_step

    train_wall = time.monotonic() - started
    extra = {
        "w_rps": args.w_rps,
        "w_nll": args.w_nll,
        "w_kl_ref": args.w_kl_ref,
        "w_fmt": args.w_fmt,
        "select_metric": args.select_metric,
        "stopped_early": stop_early,
        "steps_run": global_step,
    }
    if is_distill:
        extra.update(
            {
                "teacher_model": teacher_model,
                "w_teacher": args.w_teacher,
                "w_bayes": args.w_bayes,
                "label_smooth_sigma": args.label_smooth_sigma,
            }
        )
    return await _save_and_finalize(
        args.run_name,
        args.recipe,
        args,
        bundle,
        best_path,
        best_step,
        best_score,
        tot_est,
        train_wall,
        history,
        extra,
        append_zs_suffix=True,
        prefill_text=True,
    )


async def run_dpo(args: argparse.Namespace) -> dict:
    """Ordinal Direct Preference Optimization with frozen base reference logprobs."""
    import tinker
    from tinker_cookbook.preference.train_dpo import compute_dpo_loss
    from tml_renderers import chat, tinker as tml_tinker

    bundle = load_extended_macro_v3_split(args.split_scheme, args.prompt_mode, also_eval_val2026=args.also_eval_val2026, v3_dir=args.v3_dir)
    train_rows = bundle["train_rows"]
    es_rows = bundle["es_rows"]
    renderer, family = make_renderer(args.model, effort=0)
    end_id = end_of_message_token_id(renderer, family)

    est_steps = math.ceil(len(train_rows) / args.batch_size) * args.epochs
    n_es = 1 + len([s for s in range(1, est_steps + 1) if s % args.eval_every == 0 or s == est_steps])
    n_final_eval = len(es_rows) + sum(len(v) for v in bundle["eval_sets"].values())
    # Tinker bills tc.forward() ES checks at the full `training` rate.
    est_train_toks = (len(train_rows) * 2 * args.epochs + len(es_rows) * 13 * n_es) * 580
    est_prefill = (len(train_rows) * 15 + len(es_rows) * 13 + n_final_eval * 14) * 580
    est_cost = estimate_and_check_cost(args.model, est_prefill, n_final_eval * 64, est_train_toks, args.allow_paid, args.max_cost_usd)

    base_tag = args.model.split("/")[-1].lower().replace(".", "").replace("-", "_").replace(":", "_")
    ref_entries, _ = await evaluate_split_with_logprobs(
        args.model,
        args.model,
        train_rows,
        run_name=f"ref_lp_{base_tag}_{args.prompt_mode}",
        split_tag=f"train_{args.split_scheme}",
        append_zs_suffix=True,
        compute_lp=True,
        sample_greedy=False,
        concurrency=args.concurrency,
    )

    # Build (chosen, rejected) pairs with hard negative ordinal contrast from reference model.
    pairs: list[tuple[Any, Any, list[int], list[int], list[int]]] = []
    for r, re_e in zip(train_rows, ref_entries):
        rp_s = softmax_from_logprobs(re_e["lp_spy_gap"], MOVE_BUCKETS)
        rp_t = softmax_from_logprobs(re_e["lp_tlt_gap"], MOVE_BUCKETS)
        rp_v = softmax_from_logprobs(re_e["lp_day_vol"], VOL_BUCKETS)
        rej_s = _choose_rejected_bucket(r["spy_gap_bucket"], rp_s)
        rej_t = _choose_rejected_bucket(r["tlt_gap_bucket"], rp_t)
        rej_v = _choose_rejected_vol(r["spy_day_vol_bucket"], rp_v)

        prompt = r["messages"][0]["content"] + ZERO_SHOT_SUFFIX
        spans, _ = renderer.render_for_completion(
            [chat.OpenAIMessage.from_openai_chat_dict({"role": "user", "content": prompt})]
        )
        base_ids = assistant_text_prefix_ids(renderer, family, tml_tinker.token_spans_to_tinker_model_input(spans).to_ints())
        ch_txt = macro_v3_assistant_text(r)
        rj_txt = "\n".join(
            [
                f"gap_direction: {direction_from_bucket(rej_s)}",
                f"gap: {rej_s}",
                f"tlt_direction: {direction_from_bucket(rej_t)}",
                f"tlt_gap: {rej_t}",
                f"day_vol: {rej_v}",
            ]
        )
        ch_ids = encode_text_tokens(renderer, family, ch_txt) + [end_id]
        rj_ids = encode_text_tokens(renderer, family, rj_txt) + [end_id]
        pairs.append((make_candidate_datum(base_ids, ch_ids), make_candidate_datum(base_ids, rj_ids), base_ids, ch_ids, rj_ids))

    # Precompute exact scalar sequence reference logprobs once using a frozen SamplingClient.
    sc = tinker.ServiceClient(display_name=f"lopjlb-dpo-{args.run_name}")
    ref_sampler = await sc.create_sampling_client(base_model=args.model)
    sem = asyncio.Semaphore(max(1, args.concurrency))

    async def _ref_sum(base_ids: list[int], cand_ids: list[int]) -> float:
        mi = tinker.ModelInput.from_ints(base_ids + cand_ids)
        async with sem:
            lps = await _retry_rpc(lambda: ref_sampler.compute_logprobs(mi, prompt_logprobs_last_n=len(cand_ids)))
        return sum(float(x) for x in lps[-len(cand_ids) :])

    ref_ch = await asyncio.gather(*(_ref_sum(p[2], p[3]) for p in pairs))
    ref_rj = await asyncio.gather(*(_ref_sum(p[2], p[4]) for p in pairs))

    es_ref, _ = await evaluate_split_with_logprobs(
        args.model,
        args.model,
        es_rows,
        run_name=f"zs_lp_{base_tag}_{args.prompt_mode}",
        split_tag="es_2023",
        append_zs_suffix=True,
        compute_lp=True,
        sample_greedy=False,
        concurrency=args.concurrency,
    )
    es_groups = [
        build_13_candidate_group(
            r,
            renderer,
            family,
            append_zs_suffix=True,
            cond_spy_bucket=max(MOVE_BUCKETS, key=lambda b: e["lp_spy_gap"][b]),
            cond_tlt_bucket=max(MOVE_BUCKETS, key=lambda b: e["lp_tlt_gap"][b]),
        )[0]
        for r, e in zip(es_rows, es_ref)
    ]

    tc = await sc.create_lora_training_client(
        base_model=args.model,
        rank=args.rank,
        seed=args.seed,
        train_mlp=True,
        train_attn=True,
        train_unembed=True,
        user_metadata={"run_name": args.run_name, "recipe": "dpo", "prompt_mode": args.prompt_mode},
    )
    rest = tinker.RestClient()

    started = time.monotonic()
    history: list[dict] = []
    best_score = float("inf")
    best_step = 0
    best_path: str | None = None
    no_improve = 0
    steps_per_ep = math.ceil(len(pairs) / args.batch_size)
    total_steps = steps_per_ep * args.epochs

    async def _eval_es(step_num: int, tr_m: dict[str, float] | None = None) -> bool:
        nonlocal best_score, best_step, best_path, no_improve
        es_m = await _eval_es_exact_rps(tc, es_groups, es_rows)
        sel = es_m["es_rps_comp"] if args.select_metric == "rps" else es_m["es_nll_comp"]
        rec: dict[str, Any] = {"step": step_num, **es_m}
        if tr_m:
            rec["train"] = {k: round(float(v), 5) for k, v in tr_m.items()}
        if step_num > 0 and sel < best_score - 1e-6:
            sr = await _retry_rpc(lambda: tc.save_weights_for_sampler(name=f"{args.run_name}-step{step_num}"))
            if best_path is not None:
                prev = best_path
                await _retry_rpc(lambda: rest.delete_checkpoint_from_tinker_path(prev))
            best_path = sr.path
            best_step = step_num
            best_score = sel
            no_improve = 0
            rec["saved_best"] = best_path
        elif step_num == 0:
            best_score = sel
        else:
            no_improve += 1
        history.append(rec)
        print(f"[{args.run_name}] step={step_num}/{total_steps} no_imp={no_improve} {json.dumps(rec)}", flush=True)
        return args.patience > 0 and no_improve >= args.patience

    await _eval_es(0)
    global_step = 0
    stop_early = False
    for ep in range(args.epochs):
        idxs = list(range(len(pairs)))
        random.Random(args.seed * 1009 + ep).shuffle(idxs)
        for i in range(0, len(idxs), args.batch_size):
            b_idx = idxs[i : i + args.batch_size]
            lr_now = cosine_lr(global_step, total_steps, args.lr, warmup_frac=0.1, min_ratio=0.1)
            b_datums = []
            b_rc, b_rr = [], []
            for j in b_idx:
                b_datums.append(pairs[j][0])
                b_datums.append(pairs[j][1])
                b_rc.append(torch.tensor(ref_ch[j], dtype=torch.float32))
                b_rr.append(torch.tensor(ref_rj[j], dtype=torch.float32))

            def _dpo_fn(d_in, lp_in, rc=b_rc, rr=b_rr):
                ch_lp = [_seq_logprob_from_datum(d_in[2 * k], lp_in[2 * k]) for k in range(len(rc))]
                rj_lp = [_seq_logprob_from_datum(d_in[2 * k + 1], lp_in[2 * k + 1]) for k in range(len(rr))]
                loss, m = compute_dpo_loss(ch_lp, rj_lp, rc, rr, dpo_beta=args.dpo_beta)
                if args.w_nll > 0.0:
                    # Mild chosen-NLL regularizer (RPO / DPO+NLL) prevents both logprobs drifting down.
                    nll_reg = -torch.mean(torch.stack(ch_lp)) / 30.0
                    loss = loss + args.w_nll * nll_reg
                    m["nll_reg"] = float(nll_reg.detach().item())
                return loss, {k: float(v) for k, v in m.items()}

            async def _step():
                fb = tc.forward_backward_custom(b_datums, _dpo_fn)
                op = tc.optim_step(
                    tinker.types.AdamParams(
                        learning_rate=lr_now, beta1=0.9, beta2=0.95, eps=1e-12, weight_decay=0.05, grad_clip_norm=1.0
                    )
                )
                fout = await fb
                await op
                return fout

            fout = await _retry_rpc(_step)
            global_step += 1
            if global_step % args.eval_every == 0 or global_step == total_steps:
                if await _eval_es(global_step, dict(fout.metrics or {})):
                    stop_early = True
                    break
        if stop_early:
            break

    if best_path is None:
        sr = await _retry_rpc(lambda: tc.save_weights_for_sampler(name=f"{args.run_name}-step{global_step}"))
        best_path = sr.path
        best_step = global_step

    return await _save_and_finalize(
        args.run_name,
        "dpo",
        args,
        bundle,
        best_path,
        best_step,
        best_score,
        est_cost,
        time.monotonic() - started,
        history,
        {"dpo_beta": args.dpo_beta, "w_nll": args.w_nll, "stopped_early": stop_early, "steps_run": global_step},
        append_zs_suffix=True,
        prefill_text=True,
    )


async def run_star_cot(args: argparse.Namespace) -> dict:
    """STaR / Teacher rejection-sampled reasoning CoT SFT preserving <|content_thinking|>."""
    import tinker
    from tml_renderers import chat, tinker as tml_tinker

    bundle = load_extended_macro_v3_split(args.split_scheme, args.prompt_mode, also_eval_val2026=args.also_eval_val2026, v3_dir=args.v3_dir)
    train_rows = bundle["train_rows"]
    es_rows = bundle["es_rows"]
    teacher_model = args.teacher_model or "thinkingmachines/Inkling-2-Small"
    t_renderer, t_family = make_renderer(teacher_model, effort=args.teacher_effort, disable_thinking_qwen=False)
    s_renderer, s_family = make_renderer(args.model, effort=0, disable_thinking_qwen=False)

    k_samples = args.star_k
    est_t_pref = len(train_rows) * 600
    est_t_samp = len(train_rows) * k_samples * args.star_max_tokens
    c_teacher = estimate_and_check_cost(teacher_model, est_t_pref, est_t_samp, 0, args.allow_paid, args.max_cost_usd)
    est_steps = math.ceil(len(train_rows) / args.batch_size) * args.epochs
    n_es = 1 + len([s for s in range(1, est_steps + 1) if s % args.eval_every == 0 or s == est_steps])
    n_final_eval = len(es_rows) + sum(len(v) for v in bundle["eval_sets"].values())
    # Tinker bills tc.forward() ES checks at the full `training` rate.
    est_s_train = len(train_rows) * (600 + 220) * args.epochs + len(es_rows) * 13 * n_es * 600
    est_s_eval = (len(es_rows) * 13 + n_final_eval * 14) * 600
    c_student = estimate_and_check_cost(args.model, est_s_eval, n_final_eval * args.star_eval_max_tokens, est_s_train, args.allow_paid, args.max_cost_usd)
    tot_est = round(c_teacher + c_student, 4)
    if tot_est > min(args.max_cost_usd, HARD_RUN_CAP_USD) + 1e-9:
        raise SystemExit(f"STaR estimated cost ${tot_est:.4f} exceeds cap ${args.max_cost_usd:.2f}")

    # Step 1: Sample K teacher reasoning traces per train row (cached locally, never printed).
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    t_tag = teacher_model.split("/")[-1].lower().replace(".", "").replace("-", "_").replace(":", "_")
    trace_cache = CACHE_DIR / f"star_traces_{t_tag}_{args.prompt_mode}_k{k_samples}_ef{args.teacher_effort}.jsonl"
    cached_traces: dict[str, dict] = {}
    if trace_cache.exists():
        for ln in trace_cache.read_text().splitlines():
            if ln.strip():
                obj = json.loads(ln)
                if "key" in obj:
                    cached_traces[obj["key"]] = obj

    sc = tinker.ServiceClient(display_name=f"lopjlb-star-{args.run_name}")
    uncached = []
    keys = []
    for r in train_rows:
        prompt = r["messages"][0]["content"] + TEACHER_COT_PROMPT
        k = hashlib.sha256(f"{teacher_model}\n{k_samples}\n{args.teacher_effort}\n{prompt}".encode()).hexdigest()
        keys.append(k)
        if k not in cached_traces:
            uncached.append((k, r, prompt))

    if uncached:
        t_sampler = await sc.create_sampling_client(base_model=teacher_model)
        sem = asyncio.Semaphore(max(1, args.concurrency))
        wlock = asyncio.Lock()
        stop = t_renderer.stop()
        stop_list = stop if isinstance(stop, list) else None
        tok = t_renderer.tokenizer

        with trace_cache.open("a") as fh:

            async def _gen_one(key: str, row: dict, prompt: str) -> None:
                spans, parser = t_renderer.render_for_completion(
                    [chat.OpenAIMessage.from_openai_chat_dict({"role": "user", "content": prompt})]
                )
                mi = tml_tinker.token_spans_to_tinker_model_input(spans)
                async with sem:
                    res = await _retry_rpc(
                        lambda: t_sampler.sample(
                            prompt=mi,
                            num_samples=k_samples,
                            sampling_params=tinker.types.SamplingParams(
                                max_tokens=args.star_max_tokens,
                                temperature=0.7,
                                top_p=0.95,
                                stop=stop_list,
                            ),
                        )
                    )
                best_rec = None
                for seq in res.sequences:
                    thk, txt = "", ""
                    try:
                        pr = parser.parse_tokens(seq.tokens)
                        thk = "\n".join(
                            m.content.text for m in getattr(pr, "messages", [])
                            if type(m.content).__name__ == "Thinking" and hasattr(m.content, "text")
                        )
                        txt = "\n".join(
                            m.content.text for m in getattr(pr, "messages", [])
                            if type(m.content).__name__ == "Text" and hasattr(m.content, "text")
                        )
                    except Exception:  # noqa: BLE001
                        raw = tok.decode(seq.tokens)
                        txt = raw
                    parsed = parse_macro_v3_response(txt)
                    if not thk and parsed is not None:
                        # Extract any concise pre-label reasoning lines if teacher reasoned in visible text.
                        pre = []
                        for ln in txt.splitlines():
                            if ln.strip().lower().startswith("gap_direction"):
                                break
                            if ln.strip():
                                pre.append(ln.strip())
                        thk = " ".join(pre)
                    rew = discrete_ordinal_reward(parsed, row)
                    cand = {
                        "reward": round(float(rew), 5),
                        "parsed_ok": parsed is not None,
                        "parsed": parsed,
                        "thinking": thk.strip()[:1200],
                        "n_tokens": len(seq.tokens),
                    }
                    if best_rec is None or cand["reward"] > best_rec["reward"]:
                        best_rec = cand
                rec = {"key": key, "best": best_rec}
                async with wlock:
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
                    cached_traces[key] = rec

            await asyncio.gather(*(_gen_one(k, r, p) for k, r, p in uncached))

    # Step 2: Rejection-filter strictly by ground-truth reward threshold (and pair with realized ground-truth 5-line label).
    kept_datums = []
    n_with_think = 0
    rewards_all = []
    for r, k in zip(train_rows, keys):
        b = cached_traces[k]["best"]
        if not b or not b["parsed_ok"]:
            continue
        rewards_all.append(float(b["reward"]))
        if float(b["reward"]) < args.star_min_reward:
            continue
        thk = re.sub(r"<\|[^|>]+?\|>", " ", str(b.get("thinking") or ""))
        thk = re.sub(r"\s+", " ", thk).strip()
        if thk:
            n_with_think += 1
        # Keep teacher trace if SPY & TLT direction match realized outcome, OR target true label for calibration.
        asst_txt = macro_v3_assistant_text(r)
        if args.star_match_teacher_answer and b["parsed"] is not None:
            p = b["parsed"]
            asst_txt = "\n".join(
                [
                    f"gap_direction: {p['gap_direction']}",
                    f"gap: {p['gap']}",
                    f"tlt_direction: {p['tlt_direction']}",
                    f"tlt_gap: {p['tlt_gap']}",
                    f"day_vol: {p['day_vol']}",
                ]
            )
        prompt_student = r["messages"][0]["content"] + ZERO_SHOT_SUFFIX
        d, lm, seq_len, fw = build_cot_sft_datum(
            prompt_student,
            thk,
            asst_txt,
            s_renderer,
            s_family,
            format_weight=0.25,
            think_weight_total=args.think_weight_total,
            think_close_weight=args.think_close_weight,
            think_min_tok_weight=args.think_min_tok_weight,
        )
        kept_datums.append((d, lm, seq_len, fw))

    print(
        f"[{args.run_name}] STaR traces: total={len(train_rows)} parsed={len(rewards_all)} "
        f"kept={len(kept_datums)} with_thinking={n_with_think} "
        f"mean_best_rew={sum(rewards_all)/max(1,len(rewards_all)):.4f}",
        flush=True,
    )
    if len(kept_datums) < 20:
        raise RuntimeError(f"Too few STaR traces kept ({len(kept_datums)}); lower --star-min-reward.")

    # Step 3: Train student with prefix-free CoT SFT & early stopping on es_val exact RPS (direct) + label NLL.
    s_tag = args.model.split("/")[-1].lower().replace(".", "").replace("-", "_").replace(":", "_")
    es_ref, _ = await evaluate_split_with_logprobs(
        args.model,
        args.model,
        es_rows,
        run_name=f"zs_lp_{s_tag}_{args.prompt_mode}",
        split_tag="es_2023",
        append_zs_suffix=True,
        compute_lp=True,
        sample_greedy=False,
        concurrency=args.concurrency,
    )
    es_groups = [
        build_13_candidate_group(
            r,
            s_renderer,
            s_family,
            append_zs_suffix=True,
            cond_spy_bucket=max(MOVE_BUCKETS, key=lambda b: e["lp_spy_gap"][b]),
            cond_tlt_bucket=max(MOVE_BUCKETS, key=lambda b: e["lp_tlt_gap"][b]),
        )[0]
        for r, e in zip(es_rows, es_ref)
    ]

    tc = await sc.create_lora_training_client(
        base_model=args.model,
        rank=args.rank,
        seed=args.seed,
        train_mlp=True,
        train_attn=True,
        train_unembed=True,
        user_metadata={"run_name": args.run_name, "recipe": "star_cot", "prompt_mode": args.prompt_mode},
    )
    rest = tinker.RestClient()
    started = time.monotonic()
    history: list[dict] = []
    best_score = float("inf")
    best_step = 0
    best_path: str | None = None
    no_improve = 0
    steps_per_ep = math.ceil(len(kept_datums) / args.batch_size)
    total_steps = steps_per_ep * args.epochs

    async def _eval_es(step_num: int) -> bool:
        nonlocal best_score, best_step, best_path, no_improve
        es_m = await _eval_es_exact_rps(tc, es_groups, es_rows)
        sel = es_m["es_rps_comp"]
        rec: dict[str, Any] = {"step": step_num, **es_m}
        if step_num > 0 and sel < best_score - 1e-6:
            sr = await _retry_rpc(lambda: tc.save_weights_for_sampler(name=f"{args.run_name}-step{step_num}"))
            if best_path is not None:
                prev = best_path
                await _retry_rpc(lambda: rest.delete_checkpoint_from_tinker_path(prev))
            best_path = sr.path
            best_step = step_num
            best_score = sel
            no_improve = 0
            rec["saved_best"] = best_path
        elif step_num == 0:
            best_score = sel
        else:
            no_improve += 1
        history.append(rec)
        print(f"[{args.run_name}] step={step_num}/{total_steps} no_imp={no_improve} {json.dumps(rec)}", flush=True)
        return args.patience > 0 and no_improve >= args.patience

    await _eval_es(0)
    global_step = 0
    stop_early = False
    for ep in range(args.epochs):
        idxs = list(range(len(kept_datums)))
        random.Random(args.seed * 1009 + ep).shuffle(idxs)
        for i in range(0, len(idxs), args.batch_size):
            b_idx = idxs[i : i + args.batch_size]
            lr_now = cosine_lr(global_step, total_steps, args.lr, warmup_frac=0.1, min_ratio=0.1)
            b_datums = [kept_datums[j][0] for j in b_idx]

            async def _step():
                fb = tc.forward_backward(b_datums, loss_fn="cross_entropy")
                op = tc.optim_step(
                    tinker.types.AdamParams(
                        learning_rate=lr_now, beta1=0.9, beta2=0.95, eps=1e-12, weight_decay=0.05, grad_clip_norm=1.0
                    )
                )
                await fb
                await op

            await _retry_rpc(_step)
            global_step += 1
            if global_step % args.eval_every == 0 or global_step == total_steps:
                if await _eval_es(global_step):
                    stop_early = True
                    break
        if stop_early:
            break

    if best_path is None:
        sr = await _retry_rpc(lambda: tc.save_weights_for_sampler(name=f"{args.run_name}-step{global_step}"))
        best_path = sr.path
        best_step = global_step

    return await _save_and_finalize(
        args.run_name,
        "star_cot",
        args,
        bundle,
        best_path,
        best_step,
        best_score,
        tot_est,
        time.monotonic() - started,
        history,
        {
            "teacher_model": teacher_model,
            "teacher_effort": args.teacher_effort,
            "star_k": k_samples,
            "star_min_reward": args.star_min_reward,
            "star_kept": len(kept_datums),
            "star_with_thinking": n_with_think,
            "think_weight_total": args.think_weight_total,
            "think_close_weight": args.think_close_weight,
            "think_min_tok_weight": args.think_min_tok_weight,
            "stopped_early": stop_early,
            "steps_run": global_step,
        },
        append_zs_suffix=True,
        sample_greedy=True,
        max_tokens_eval=args.star_eval_max_tokens,
        eval_compute_lp=True,
    )


async def run_rl_grpo(args: argparse.Namespace) -> dict:
    """On-policy proper-scoring GRPO / CISPO RLVR using Tinker native RL loss_fn."""
    import tinker
    from tinker.types import TensorData
    from tml_renderers import chat, tinker as tml_tinker

    bundle = load_extended_macro_v3_split(args.split_scheme, args.prompt_mode, also_eval_val2026=args.also_eval_val2026, v3_dir=args.v3_dir)
    train_rows = bundle["train_rows"]
    es_rows = bundle["es_rows"]
    renderer, family = make_renderer(args.model, effort=0)
    stop = renderer.stop()
    stop_list = stop if isinstance(stop, list) else None
    tok = renderer.tokenizer

    prob_mode = args.rl_output_mode == "probs"
    suffix = PROB_RL_SUFFIX if prob_mode else ZERO_SHOT_SUFFIX
    g_size = args.group_size
    n_steps = args.rl_steps
    gpb = args.groups_per_batch

    n_es = 1 + len([s for s in range(1, n_steps + 1) if s % args.eval_every == 0 or s == n_steps])
    n_final_eval = len(es_rows) + sum(len(v) for v in bundle["eval_sets"].values())
    ref_kl_prefill = (
        n_steps * gpb * g_size * (600 + args.rl_max_tokens) if args.rl_kl_coef > 0.0 else 0
    )
    if prob_mode:
        es_prefill = len(es_rows) * n_es * 600
        es_sample = len(es_rows) * n_es * args.rl_max_tokens
        es_train = 0
        final_prefill = n_final_eval * 600
    else:
        # Discrete ES uses tc.forward() which Tinker bills at full `training` rate.
        es_prefill = len(es_rows) * 13 * 600
        es_sample = 0
        es_train = len(es_rows) * 13 * n_es * 600
        final_prefill = n_final_eval * 14 * 600
    est_prefill = n_steps * gpb * 600 + ref_kl_prefill + es_prefill + final_prefill
    est_sample = n_steps * gpb * g_size * args.rl_max_tokens + es_sample + n_final_eval * args.rl_max_tokens
    est_train = n_steps * gpb * g_size * (600 + args.rl_max_tokens) + es_train
    est_cost = estimate_and_check_cost(args.model, est_prefill, est_sample, est_train, args.allow_paid, args.max_cost_usd)

    sc = tinker.ServiceClient(display_name=f"lopjlb-rl-{args.run_name}")
    tc = await sc.create_lora_training_client(
        base_model=args.model,
        rank=args.rank,
        seed=args.seed,
        train_mlp=True,
        train_attn=True,
        train_unembed=True,
        user_metadata={"run_name": args.run_name, "recipe": "rl_grpo", "rl_loss": args.rl_loss, "rl_output_mode": args.rl_output_mode},
    )
    rest = tinker.RestClient()
    ref_sampler = await sc.create_sampling_client(base_model=args.model) if args.rl_kl_coef > 0 else None

    es_groups = None
    if not prob_mode:
        s_tag = args.model.split("/")[-1].lower().replace(".", "").replace("-", "_").replace(":", "_")
        es_ref, _ = await evaluate_split_with_logprobs(
            args.model,
            args.model,
            es_rows,
            run_name=f"zs_lp_{s_tag}_{args.prompt_mode}",
            split_tag="es_2023",
            append_zs_suffix=True,
            compute_lp=True,
            sample_greedy=False,
            concurrency=args.concurrency,
        )
        es_groups = [
            build_13_candidate_group(
                r,
                renderer,
                family,
                append_zs_suffix=True,
                cond_spy_bucket=max(MOVE_BUCKETS, key=lambda b: e["lp_spy_gap"][b]),
                cond_tlt_bucket=max(MOVE_BUCKETS, key=lambda b: e["lp_tlt_gap"][b]),
            )[0]
            for r, e in zip(es_rows, es_ref)
        ]

    rng = random.Random(args.seed)
    started = time.monotonic()
    history: list[dict] = []
    best_score = float("inf")
    best_step = 0
    best_path: str | None = None
    no_improve = 0
    sem = asyncio.Semaphore(max(1, args.concurrency))

    async def _eval_prob_split(sampler_client: Any, rows: list[dict]) -> dict[str, Any]:
        async def _one(r: dict):
            prompt = r["messages"][0]["content"] + PROB_RL_SUFFIX
            spans, parser = renderer.render_for_completion(
                [chat.OpenAIMessage.from_openai_chat_dict({"role": "user", "content": prompt})]
            )
            pids = tml_tinker.token_spans_to_tinker_model_input(spans).to_ints()
            s_in = tinker.ModelInput.from_ints(assistant_text_prefix_ids(renderer, family, pids)) if args.rl_prefill_text else tinker.ModelInput.from_ints(pids)
            async with sem:
                res = await _retry_rpc(
                    lambda: sampler_client.sample(
                        prompt=s_in,
                        num_samples=1,
                        sampling_params=tinker.types.SamplingParams(max_tokens=args.rl_max_tokens, temperature=0, stop=stop_list),
                    )
                )
            seq = res.sequences[0]
            txt = ""
            if family == "inkling2" and not args.rl_prefill_text:
                try:
                    pr = parser.parse_tokens(seq.tokens)
                    txt = "\n".join(m.content.text for m in getattr(pr, "messages", []) if type(m.content).__name__ == "Text")
                except Exception:  # noqa: BLE001
                    txt = ""
            if not txt:
                txt = tok.decode(seq.tokens)
            return parse_prob_rl_response(txt), len(seq.tokens)

        outs = await asyncio.gather(*(_one(r) for r in rows))
        unif_m = {b: 0.2 for b in MOVE_BUCKETS}
        unif_v = {v: 1.0 / 3.0 for v in VOL_BUCKETS}
        sp, tp, vp = [], [], []
        ok = 0
        ctoks = 0
        for p, nt in outs:
            ctoks += nt
            if p is not None:
                ok += 1
                sp.append(p["spy"])
                tp.append(p["tlt"])
                vp.append(p["vol"])
            else:
                sp.append(unif_m)
                tp.append(unif_m)
                vp.append(unif_v)
        ys = [r["spy_gap_bucket"] for r in rows]
        yt = [r["tlt_gap_bucket"] for r in rows]
        yv = [r["spy_day_vol_bucket"] for r in rows]
        from news_impact.baselines import spearman_rank_corr
        from news_impact.stats_eval import expected_from_probs, multiclass_brier, multiclass_log_loss
        ev_s = [expected_from_probs(p, bundle["centroids"]["spy_gap"]) for p in sp]
        ev_t = [expected_from_probs(p, bundle["centroids"]["tlt_gap"]) for p in tp]
        rs = float(ranked_probability_score(ys, sp, MOVE_BUCKETS))
        rt = float(ranked_probability_score(yt, tp, MOVE_BUCKETS))
        rv = float(ranked_probability_score(yv, vp, VOL_BUCKETS))
        v_calls = [max(VOL_BUCKETS, key=lambda k: p[k]) for p in vp]
        return {
            "n": len(rows),
            "parse_fail_rate": round((len(rows) - ok) / len(rows), 4),
            "completion_tokens": ctoks,
            "es_rps_comp": round(rs + rt + 0.5 * rv, 5),
            "spy_raw": {
                "spearman": spearman_rank_corr(ev_s, [float(r["spy_gap_excess"]) for r in rows]),
                "rps": rs,
                "nll": multiclass_log_loss(ys, sp, MOVE_BUCKETS),
                "brier": multiclass_brier(ys, sp, MOVE_BUCKETS),
                "mean_probs": {b: round(sum(p[b] for p in sp) / len(sp), 4) for b in MOVE_BUCKETS},
            },
            "tlt_raw": {
                "spearman": spearman_rank_corr(ev_t, [float(r["tlt_gap_excess"]) for r in rows]),
                "rps": rt,
                "nll": multiclass_log_loss(yt, tp, MOVE_BUCKETS),
                "brier": multiclass_brier(yt, tp, MOVE_BUCKETS),
            },
            "vol_raw": {
                "accuracy": sum(1 for a, b in zip(yv, v_calls) if a == b) / len(yv),
                "rps": rv,
                "nll": multiclass_log_loss(yv, vp, VOL_BUCKETS),
            },
            "probs_spy": sp,
            "probs_tlt": tp,
            "probs_vol": vp,
        }

    async def _eval_es_rl(step_num: int, sampler_client: Any, tr_info: dict | None = None) -> bool:
        nonlocal best_score, best_step, best_path, no_improve
        if prob_mode:
            ev = await _eval_prob_split(sampler_client, es_rows)
            sel = float(ev["es_rps_comp"]) + 0.25 * float(ev["parse_fail_rate"])
            rec = {
                "step": step_num,
                "es_rps_comp": ev["es_rps_comp"],
                "es_rps_spy": round(ev["spy_raw"]["rps"], 5),
                "es_rps_tlt": round(ev["tlt_raw"]["rps"], 5),
                "es_spear_spy": round(ev["spy_raw"]["spearman"] or 0.0, 4),
                "es_fail": ev["parse_fail_rate"],
            }
        else:
            assert es_groups is not None
            ev = await _eval_es_exact_rps(tc, es_groups, es_rows)
            sel = float(ev["es_rps_comp"])
            rec = {"step": step_num, **ev}
        if tr_info:
            rec.update(tr_info)
        if step_num > 0 and sel < best_score - 1e-6:
            sr = await _retry_rpc(lambda: tc.save_weights_for_sampler(name=f"{args.run_name}-step{step_num}"))
            if best_path is not None:
                prev = best_path
                await _retry_rpc(lambda: rest.delete_checkpoint_from_tinker_path(prev))
            best_path = sr.path
            best_step = step_num
            best_score = sel
            no_improve = 0
            rec["saved_best"] = best_path
        elif step_num == 0:
            best_score = sel
        else:
            no_improve += 1
        history.append(rec)
        print(f"[{args.run_name}] step={step_num}/{n_steps} no_imp={no_improve} {json.dumps(rec)}", flush=True)
        return args.patience > 0 and no_improve >= args.patience

    init_sampler = await _retry_rpc(lambda: tc.save_weights_and_get_sampling_client())
    await _eval_es_rl(0, init_sampler)

    pool = list(range(len(train_rows)))
    rng.shuffle(pool)
    cursor = 0
    stop_early = False
    cur_sampler = init_sampler
    step = 0

    for step in range(1, n_steps + 1):
        if cursor + gpb > len(pool):
            rng.shuffle(pool)
            cursor = 0
        batch_rows = [train_rows[pool[cursor + k]] for k in range(gpb)]
        cursor += gpb

        async def _rollout_group(row: dict):
            prompt = row["messages"][0]["content"] + suffix
            spans, parser = renderer.render_for_completion(
                [chat.OpenAIMessage.from_openai_chat_dict({"role": "user", "content": prompt})]
            )
            pids = tml_tinker.token_spans_to_tinker_model_input(spans).to_ints()
            ob_ids = assistant_text_prefix_ids(renderer, family, pids) if args.rl_prefill_text else pids
            ob_mi = tinker.ModelInput.from_ints(ob_ids)
            async with sem:
                res = await _retry_rpc(
                    lambda: cur_sampler.sample(
                        prompt=ob_mi,
                        num_samples=g_size,
                        sampling_params=tinker.types.SamplingParams(
                            max_tokens=args.rl_max_tokens,
                            temperature=args.rl_temperature,
                            top_p=0.95,
                            stop=stop_list,
                        ),
                    )
                )
            seqs = res.sequences
            rewards = []
            parsed_ok_cnt = 0
            for seq in seqs:
                txt = ""
                if family == "inkling2" and not args.rl_prefill_text:
                    try:
                        pr = parser.parse_tokens(seq.tokens)
                        txt = "\n".join(m.content.text for m in getattr(pr, "messages", []) if type(m.content).__name__ == "Text")
                    except Exception:  # noqa: BLE001
                        txt = ""
                if not txt:
                    txt = tok.decode(seq.tokens)
                if prob_mode:
                    p = parse_prob_rl_response(txt)
                    rew = explicit_prob_rps_reward(p, row)
                else:
                    p = parse_macro_v3_response(txt)
                    rew = discrete_ordinal_reward(p, row)
                if p is not None:
                    parsed_ok_cnt += 1
                rewards.append(rew)
            return ob_ids, seqs, rewards, parsed_ok_cnt

        groups = await asyncio.gather(*(_rollout_group(r) for r in batch_rows))
        rl_datums = []
        all_rew = []
        ok_tot = 0
        kept_groups = 0
        kl_vals = []

        pending_items: list[tuple[list[int], list[int], list[float], float]] = []
        for ob_ids, seqs, rewards, ok_cnt in groups:
            all_rew.extend(rewards)
            ok_tot += ok_cnt
            mu = sum(rewards) / len(rewards)
            var = sum((x - mu) ** 2 for x in rewards) / len(rewards)
            sd = math.sqrt(var)
            if sd < 1e-6:
                continue
            kept_groups += 1
            for seq, r_val in zip(seqs, rewards):
                ac_toks = [int(t) for t in seq.tokens]
                raw_lps = seq.logprobs
                if not ac_toks or raw_lps is None or len(raw_lps) != len(ac_toks) or any(x is None for x in raw_lps):
                    continue
                ac_lps = [float(x) for x in raw_lps]
                adv_scalar = (r_val - mu) / max(sd, 0.05)
                pending_items.append((ob_ids, ac_toks, ac_lps, adv_scalar))

        ref_tails: list[list[float] | None] = [None] * len(pending_items)
        if ref_sampler is not None and args.rl_kl_coef > 0.0 and pending_items:
            async def _fetch_ref(ob: list[int], ac: list[int]) -> list[float]:
                full_mi = tinker.ModelInput.from_ints(ob + ac)
                async with sem:
                    rlps = await _retry_rpc(
                        lambda m=full_mi, n=len(ac): ref_sampler.compute_logprobs(m, prompt_logprobs_last_n=n)
                    )
                tail = rlps[-len(ac) :]
                if len(tail) != len(ac) or any(x is None for x in tail):
                    raise RuntimeError(f"Unexpected None in ref compute_logprobs tail (len={len(tail)}/{len(ac)}).")
                return [float(x) for x in tail]

            ref_tails = list(await asyncio.gather(*(_fetch_ref(ob, ac) for ob, ac, _, _ in pending_items)))

        for (ob_ids, ac_toks, ac_lps, adv_scalar), ref_tail in zip(pending_items, ref_tails):
            per_tok_adv = [adv_scalar] * len(ac_toks)
            if ref_tail is not None:
                for t_i in range(len(ac_toks)):
                    kl_i = ac_lps[t_i] - ref_tail[t_i]
                    kl_vals.append(kl_i)
                    per_tok_adv[t_i] -= args.rl_kl_coef * kl_i

            full_seq = ob_ids + ac_toks
            inp_ids = full_seq[:-1]
            tgt_ids = full_seq[1:]
            n_ob_pad = len(ob_ids) - 1
            lp_vec = [0.0] * n_ob_pad + ac_lps
            adv_vec = [0.0] * n_ob_pad + per_tok_adv
            # Tinker native RL loss_fn ('cispo', 'importance_sampling', 'ppo', 'gspo') expects
            # exactly ['target_tokens', 'logprobs', 'advantages']; prompt tokens are masked via adv=0.
            rl_datums.append(
                tinker.Datum(
                    model_input=tinker.ModelInput.from_ints(inp_ids),
                    loss_fn_inputs={
                        "target_tokens": TensorData.from_torch(torch.tensor(tgt_ids, dtype=torch.int64)),
                        "logprobs": TensorData.from_torch(torch.tensor(lp_vec, dtype=torch.float32)),
                        "advantages": TensorData.from_torch(torch.tensor(adv_vec, dtype=torch.float32)),
                    },
                )
            )

        if rl_datums:
            lr_now = cosine_lr(step - 1, n_steps, args.lr, warmup_frac=0.1, min_ratio=0.1)

            async def _rl_step():
                fb = tc.forward_backward(rl_datums, loss_fn=args.rl_loss)
                op = tc.optim_step(
                    tinker.types.AdamParams(
                        learning_rate=lr_now, beta1=0.9, beta2=0.95, eps=1e-12, weight_decay=0.01, grad_clip_norm=1.0
                    )
                )
                await fb
                await op

            await _retry_rpc(_rl_step)
            cur_sampler = await _retry_rpc(lambda: tc.save_weights_and_get_sampling_client())

        tr_info = {
            "mean_rew": round(sum(all_rew) / max(1, len(all_rew)), 4),
            "parse_ok_rate": round(ok_tot / max(1, len(all_rew)), 4),
            "kept_groups": kept_groups,
            "n_datums": len(rl_datums),
            "mean_kl": round(sum(kl_vals) / max(1, len(kl_vals)), 4) if kl_vals else 0.0,
        }
        if step % args.eval_every == 0 or step == n_steps:
            if await _eval_es_rl(step, cur_sampler, tr_info):
                stop_early = True
                break
        else:
            print(f"[{args.run_name}] step={step}/{n_steps} {json.dumps(tr_info)}", flush=True)

    if best_path is None:
        sr = await _retry_rpc(lambda: tc.save_weights_for_sampler(name=f"{args.run_name}-step{step}"))
        best_path = sr.path
        best_step = step

    train_wall = time.monotonic() - started
    if prob_mode:
        best_sampler = await sc.create_sampling_client(model_path=best_path)
        ev_map = {}
        for st, rs in [("es_2023", es_rows), *bundle["eval_sets"].items()]:
            e_out = await _eval_prob_split(best_sampler, rs)
            # Persist per-row probs in cache for stacking/bootstrap without raw prompt text.
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            cp = CACHE_DIR / f"{args.run_name}_{st}_probs.json"
            cp.write_text(
                json.dumps(
                    {
                        "sessions": [r["session"] for r in rs],
                        "probs_spy": e_out.pop("probs_spy"),
                        "probs_tlt": e_out.pop("probs_tlt"),
                        "probs_vol": e_out.pop("probs_vol"),
                    }
                )
                + "\n"
            )
            ev_map[st] = e_out
        run_dir = RUNS_DIR / args.run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        summary = {
            "run_name": args.run_name,
            "mode": "rl_grpo_probs",
            "model_id": args.model,
            "split_scheme": args.split_scheme,
            "prompt_mode": args.prompt_mode,
            "lineage_sha256": bundle["lineage_sha256"],
            "thresholds": bundle["thresholds"],
            "hyperparams": {
                "rank": args.rank,
                "peak_lr": args.lr,
                "rl_loss": args.rl_loss,
                "rl_output_mode": args.rl_output_mode,
                "group_size": g_size,
                "groups_per_batch": gpb,
                "rl_steps": n_steps,
                "rl_kl_coef": args.rl_kl_coef,
                "rl_prefill_text": args.rl_prefill_text,
                "stopped_early": stop_early,
            },
            "estimated_cost_usd_uncached": est_cost,
            "best_step": best_step,
            "best_select_metric": round(float(best_score), 5),
            "best_tinker_path": best_path,
            "train_wall_seconds": round(float(train_wall), 3),
            "history": history,
            "evals": ev_map,
        }
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        d = ev_map.get("dev_2024_2025", {})
        if d:
            print(
                f"[DONE:{args.run_name}] best_step={best_step} | dev SPY spear={d['spy_raw']['spearman']:+.3f} "
                f"RPS={d['spy_raw']['rps']:.4f} NLL={d['spy_raw']['nll']:.3f} | "
                f"TLT spear={d['tlt_raw']['spearman']:+.3f} RPS={d['tlt_raw']['rps']:.4f} | "
                f"vol acc={d['vol_raw']['accuracy']*100:.1f}% RPS={d['vol_raw']['rps']:.4f} fail={d['parse_fail_rate']*100:.1f}%",
                flush=True,
            )
        return summary

    return await _save_and_finalize(
        args.run_name,
        "rl_grpo",
        args,
        bundle,
        best_path,
        best_step,
        best_score,
        est_cost,
        train_wall,
        history,
        {
            "rl_loss": args.rl_loss,
            "rl_output_mode": args.rl_output_mode,
            "group_size": g_size,
            "groups_per_batch": gpb,
            "rl_steps": n_steps,
            "rl_kl_coef": args.rl_kl_coef,
            "rl_prefill_text": args.rl_prefill_text,
            "stopped_early": stop_early,
        },
        append_zs_suffix=True,
        sample_greedy=True,
        max_tokens_eval=args.rl_max_tokens,
        prefill_text=args.rl_prefill_text,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-recipe Tinker post-training suite for macro_v3.")
    p.add_argument("--confirm-vendor-terms", action="store_true")
    p.add_argument("--allow-paid", action="store_true")
    p.add_argument("--max-cost-usd", type=float, default=5.0)
    p.add_argument("--recipe", choices=("rps_kl", "distill_kl", "dpo", "star_cot", "rl_grpo"), required=True)
    p.add_argument("--run-name", required=True)
    p.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    p.add_argument("--split-scheme", choices=("dev_2024_2025", "full_2026_val"), default="dev_2024_2025")
    p.add_argument("--prompt-mode", choices=SUPPORTED_PROMPT_MODES, default="v3_nodate")
    p.add_argument("--also-eval-val2026", action="store_true")
    p.add_argument("--v3-dir", type=Path, default=V3_DIR)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--lr", type=float, default=5.0e-5)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--eval-every", type=int, default=8)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--select-metric", choices=("rps", "nll"), default="rps")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--concurrency", type=int, default=24)

    # rps_kl & distill_kl
    p.add_argument("--w-rps", type=float, default=1.0)
    p.add_argument("--w-nll", type=float, default=0.05)
    p.add_argument("--w-kl-ref", type=float, default=0.05)
    p.add_argument("--w-fmt", type=float, default=0.02)
    p.add_argument("--teacher-model", default="thinkingmachines/Inkling-2-Small")
    p.add_argument("--teacher-temp", type=float, default=0.0, help="<=0 fits temperature on es_2023")
    p.add_argument("--w-teacher", type=float, default=0.5)
    p.add_argument("--w-bayes", type=float, default=0.35)
    p.add_argument("--label-smooth-sigma", type=float, default=0.0)

    # dpo
    p.add_argument("--dpo-beta", type=float, default=0.1)

    # star_cot
    p.add_argument("--teacher-effort", type=int, default=1)
    p.add_argument("--star-k", type=int, default=3)
    p.add_argument("--star-max-tokens", type=int, default=256)
    p.add_argument("--star-eval-max-tokens", type=int, default=384)
    p.add_argument("--star-min-reward", type=float, default=0.72)
    p.add_argument("--star-match-teacher-answer", action="store_true")
    p.add_argument("--think-weight-total", type=float, default=1.0)
    p.add_argument("--think-close-weight", type=float, default=1.0)
    p.add_argument("--think-min-tok-weight", type=float, default=0.15)

    # rl_grpo
    p.add_argument("--rl-loss", choices=("cispo", "importance_sampling", "ppo", "gspo"), default="cispo")
    p.add_argument("--rl-output-mode", choices=("discrete", "probs"), default="probs")
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--groups-per-batch", type=int, default=16)
    p.add_argument("--rl-steps", type=int, default=30)
    p.add_argument("--rl-max-tokens", type=int, default=96)
    p.add_argument("--rl-temperature", type=float, default=0.9)
    p.add_argument("--rl-kl-coef", type=float, default=0.02)
    p.add_argument("--rl-prefill-text", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if not args.confirm_vendor_terms:
        raise SystemExit("Refusing to upload prompts/tokens to Tinker without --confirm-vendor-terms.")
    if args.recipe in ("rps_kl", "distill_kl"):
        asyncio.run(run_rps_or_distill(args))
    elif args.recipe == "dpo":
        asyncio.run(run_dpo(args))
    elif args.recipe == "star_cot":
        asyncio.run(run_star_cot(args))
    elif args.recipe == "rl_grpo":
        asyncio.run(run_rl_grpo(args))
    else:
        raise ValueError(f"Unknown recipe: {args.recipe}")


if __name__ == "__main__":
    main()

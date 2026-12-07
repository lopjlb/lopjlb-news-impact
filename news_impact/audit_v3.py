"""Prompt masking, renderer helpers, exact logprobs eval, and contamination audit for macro_v3."""

from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import json
import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

from news_impact.baselines import (
    MOVE_BUCKETS,
    VOL_BUCKETS,
    direction_accuracy_non_flat,
    macro_f1,
    spearman_rank_corr,
)
from news_impact.labels import direction_from_bucket, normalize_event_name
from news_impact.stats_eval import (
    expected_from_probs,
    multiclass_brier,
    multiclass_log_loss,
    ranked_probability_score,
    softmax_from_logprobs,
)
from news_impact.train_macro_v3 import (
    CACHE_DIR,
    MODEL_PRICING_PER_M,
    RUNS_DIR,
    V3_DIR,
    ZERO_SHOT_SUFFIX,
    _prob_to_call_bucket,
    _train_priors,
    apply_causal_bayes_prompts,
    estimate_and_check_cost,
    load_macro_v3_split,
    parse_macro_v3_response,
)
from news_impact.train_sft import _retry_rpc

DATE_LINE_RE = re.compile(r"^Available at \(UTC\): \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \(([^)]+)\)$")
SUPPORTED_PROMPT_MODES = ("v3", "v3_bayes", "v3_nodate", "v3_bayes_nodate", "v3_zonly", "v3_bayes_zonly")


def _fmt_opt(val: float | None, digits: int = 2, signed: bool = False) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "na"
    fmt = f"{{:{'+' if signed else ''}.{digits}f}}"
    return fmt.format(val)


def _round_step(val: float | None, step: float) -> float | None:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    return round(float(val) / step) * step


def _fmt_print_val(val: float | None, unit: str | None) -> str:
    if val is None:
        return "na"
    txt = f"{val:.4g}"
    if unit:
        return f"{txt}{unit}" if unit == "%" else f"{txt} {unit}"
    return txt


def format_nodate_user_text(row: dict, *, z_only: bool = False) -> str:
    """Render macro_v3 user prompt with exact dates and period suffixes stripped (and optional level masking)."""
    f = row["features"]
    et_clock = f.get("et_clock", "08:30")
    weekday = f.get("weekday", "Weekday")
    lines = [
        "Research signal only. Not a trade and not investment advice.",
        f"Release slot: {et_clock} ET, {weekday} (date masked)",
        "Window: next regular-hours open (09:30 ET)",
        f"Primary family: {row['primary_family']} ({len(row['items'])} concurrent prints)",
        "Scheduled macro bundle:",
    ]
    for it in row["items"]:
        ek = it.get("event_key") or normalize_event_name(str(it.get("event") or ""))
        if z_only:
            z_val = _round_step(it.get("surprise_z"), 0.1)
            z_str = _fmt_opt(z_val, 1, signed=True)
            lines.append(f"- [{it['impact']}/{it['family']}] {ek}: surprise_z={z_str}")
        else:
            z_str = _fmt_opt(it.get("surprise_z"), 3, signed=True)
            act = _fmt_print_val(it.get("actual"), it.get("unit"))
            est = _fmt_print_val(it.get("estimate"), it.get("unit"))
            prev = _fmt_print_val(it.get("previous"), it.get("unit"))
            lines.append(
                f"- [{it['impact']}/{it['family']}] {ek}: "
                f"actual={act}, estimate={est}, prev={prev}, z={z_str}"
            )

    if z_only:
        lines.append(
            "Causal bundle signed z: "
            f"inf={_fmt_opt(_round_step(f.get('inf_z'), 0.1), 1, signed=True)}, "
            f"lab={_fmt_opt(_round_step(f.get('lab_z'), 0.1), 1, signed=True)}, "
            f"gro={_fmt_opt(_round_step(f.get('gro_z'), 0.1), 1, signed=True)}, "
            f"hou={_fmt_opt(_round_step(f.get('hou_z'), 0.1), 1, signed=True)}"
        )
        lines.append(
            "Prior market/macro regime (t-1, rounded): "
            f"VIX~{_fmt_opt(_round_step(f.get('vix_close'), 2.0), 0)} "
            f"(pct252~{_fmt_opt(_round_step(f.get('vix_pctile_252d'), 0.1), 1)}), "
            f"TNX~{_fmt_opt(_round_step(f.get('tnx_close'), 0.5), 1)} "
            f"(20d_bps~{_fmt_opt(_round_step(f.get('tnx_chg_20d_bps'), 10.0), 0, signed=True)}), "
            f"SPY_TLT_corr60d~{_fmt_opt(_round_step(f.get('spy_tlt_corr_60d'), 0.1), 1, signed=True)}, "
            f"prior_CPI_YoY~{_fmt_opt(_round_step(f.get('prior_cpi_yoy'), 0.5), 1)}"
        )
        lines.append(
            "SPY prior state (rounded): "
            f"1d~{_fmt_opt(_round_step(f.get('spy_ret_1d'), 0.002), 3, signed=True)}, "
            f"20d~{_fmt_opt(_round_step(f.get('spy_ret_20d'), 0.01), 2, signed=True)}, "
            f"gk_rv5d~{_fmt_opt(_round_step(f.get('spy_gk_rv_5d'), 0.001), 3)}, "
            f"gk_rv20d~{_fmt_opt(_round_step(f.get('spy_gk_rv_20d'), 0.001), 3)}"
        )
    else:
        lines.append(
            "Causal bundle signed z: "
            f"inf={_fmt_opt(f.get('inf_z'), 3, signed=True)}, "
            f"lab={_fmt_opt(f.get('lab_z'), 3, signed=True)}, "
            f"gro={_fmt_opt(f.get('gro_z'), 3, signed=True)}, "
            f"hou={_fmt_opt(f.get('hou_z'), 3, signed=True)}"
        )
        lines.append(
            "Prior market/macro regime (t-1): "
            f"VIX={_fmt_opt(f.get('vix_close'), 2)} (pct252={_fmt_opt(f.get('vix_pctile_252d'), 2)}), "
            f"TNX={_fmt_opt(f.get('tnx_close'), 2)} (20d_bps={_fmt_opt(f.get('tnx_chg_20d_bps'), 1, signed=True)}), "
            f"SPY_TLT_corr60d={_fmt_opt(f.get('spy_tlt_corr_60d'), 3, signed=True)}, "
            f"prior_CPI_YoY={_fmt_opt(f.get('prior_cpi_yoy'), 2)}"
        )
        lines.append(
            "SPY prior state: "
            f"1d={_fmt_opt(f.get('spy_ret_1d'), 4, signed=True)}, "
            f"20d={_fmt_opt(f.get('spy_ret_20d'), 4, signed=True)}, "
            f"gk_rv5d={_fmt_opt(f.get('spy_gk_rv_5d'), 5)}, "
            f"gk_rv20d={_fmt_opt(f.get('spy_gk_rv_20d'), 5)}"
        )
    lines.append("Predict the SPY and TLT excess open-gap buckets and the SPY daily Garman-Klass volatility bucket.")
    return "\n".join(lines)


def flip_row_surprises(row: dict) -> dict:
    """Create a counterfactual copy with every macro surprise negated (actual' = est - (act - est))."""
    out = copy.deepcopy(row)
    for it in out["items"]:
        act, est = it.get("actual"), it.get("estimate")
        if act is not None and est is not None:
            it["actual"] = round(float(est) - (float(act) - float(est)), 6)
        if it.get("surprise") is not None:
            it["surprise"] = -float(it["surprise"])
        if it.get("surprise_z") is not None:
            it["surprise_z"] = -float(it["surprise_z"])
        if it.get("surprise_z_raw") is not None:
            it["surprise_z_raw"] = -float(it["surprise_z_raw"])
    f = out["features"]
    for k in ("inf_z", "lab_z", "gro_z", "hou_z"):
        if f.get(k) is not None:
            f[k] = -float(f[k])
    return out


def load_extended_macro_v3_split(
    split_scheme: str = "dev_2024_2025",
    prompt_mode: str = "v3_nodate",
    also_eval_val2026: bool = False,
    v3_dir: Path = V3_DIR,
) -> dict:
    """Load strictly non-test macro_v3 splits supporting date-masked and z-only prompt modes."""
    if prompt_mode in ("v3", "v3_bayes"):
        return load_macro_v3_split(
            split_scheme=split_scheme,
            prompt_mode=prompt_mode,
            also_eval_val2026=also_eval_val2026,
            v3_dir=v3_dir,
        )
    if prompt_mode not in SUPPORTED_PROMPT_MODES:
        raise ValueError(f"Unsupported prompt_mode: {prompt_mode}")

    bundle = load_macro_v3_split(
        split_scheme=split_scheme,
        prompt_mode="v3",
        also_eval_val2026=also_eval_val2026,
        v3_dir=v3_dir,
    )
    all_active = bundle["train_rows"] + bundle["es_rows"] + [r for rs in bundle["eval_sets"].values() for r in rs]
    z_only = prompt_mode in ("v3_zonly", "v3_bayes_zonly")
    for r in all_active:
        r["messages"] = [
            {"role": "user", "content": format_nodate_user_text(r, z_only=z_only)},
            r["messages"][1],
        ]
    if prompt_mode in ("v3_bayes_nodate", "v3_bayes_zonly"):
        base_cutoff = "2023-01-01" if split_scheme == "dev_2024_2025" else "2025-01-01"
        th = bundle["thresholds"]
        apply_causal_bayes_prompts(
            all_active,
            th["spy_gap"],
            th["tlt_gap"],
            th["day_vol"],
            base_cutoff_session=base_cutoff,
        )
    return bundle


def make_renderer(model_id: str, *, effort: int = 0, disable_thinking_qwen: bool = True) -> tuple[Any, str]:
    """Create the matching tml_renderers renderer and family tag ('inkling2' | 'qwen35')."""
    from tml_renderers.renderers import Inkling2, Qwen35

    low = model_id.lower()
    if "qwen3.5" in low or "qwen35" in low:
        r = Qwen35()
        if disable_thinking_qwen:
            ret = r.disable_thinking()
            if ret is not None:
                r = ret
        return r, "qwen35"
    return Inkling2(effort=effort), "inkling2"


def assistant_text_prefix_ids(renderer: Any, family: str, prompt_input_ids: list[int]) -> list[int]:
    """Return token ids ending right at the start of the assistant visible Text content."""
    tok = renderer.tokenizer
    if family == "inkling2":
        return prompt_input_ids + [
            tok.encode_special("message_model"),
            tok.encode_special("content_text"),
        ]
    if family == "qwen35":
        # Thinking-enabled Qwen35.render_for_completion ends with '<|im_start|>assistant\n<think>\n'
        # (disable_thinking() returns a new renderer that already appends '\n</think>\n\n').
        tail = tok.decode(prompt_input_ids[-8:])
        if "</think>" in tail:
            return list(prompt_input_ids)
        return prompt_input_ids + tok.encode("\n</think>\n\n", allowed_special="all")
    raise ValueError(f"Unsupported renderer family: {family}")


def end_of_message_token_id(renderer: Any, family: str) -> int:
    """Return the terminating token id for the final assistant field."""
    tok = renderer.tokenizer
    if family == "inkling2":
        return int(tok.encode_special("end_message"))
    if family == "qwen35":
        stop = renderer.stop()
        if isinstance(stop, list) and stop:
            return int(stop[0])
        return int(tok.encode_special("im_end"))
    raise ValueError(f"Unsupported renderer family: {family}")


def encode_text_tokens(renderer: Any, family: str, text: str) -> list[int]:
    tok = renderer.tokenizer
    if hasattr(tok, "encode_ordinary"):
        return [int(x) for x in tok.encode_ordinary(text)]
    return [int(x) for x in tok.encode(text)]


async def evaluate_split_with_logprobs(
    model_or_path: str,
    base_model_id: str,
    rows: list[dict],
    run_name: str,
    split_tag: str,
    *,
    append_zs_suffix: bool = False,
    compute_lp: bool = True,
    sample_greedy: bool = True,
    max_tokens: int = 128,
    concurrency: int = 16,
    effort: int = 0,
    cache_dir: Path = CACHE_DIR,
    save_thinking: bool = False,
    prefill_text: bool = False,
) -> tuple[list[dict], float]:
    """Evaluate any Inkling2 or Qwen3.5 model/checkpoint with greedy sampling + exact prefix-free logprobs."""
    import tinker
    from tml_renderers import chat
    from tml_renderers.tinker import token_spans_to_tinker_model_input

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{run_name}_{split_tag}.jsonl"
    cached: dict[str, dict] = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            if line.strip():
                obj = json.loads(line)
                if "key" in obj:
                    cached[obj["key"]] = obj

    renderer, family = make_renderer(base_model_id, effort=effort)
    tok = renderer.tokenizer
    stop = renderer.stop()
    stop_list = stop if isinstance(stop, list) else None
    end_id = end_of_message_token_id(renderer, family)

    row_keys: list[str] = []
    uncached: list[tuple[str, dict]] = []
    seen_uncached: set[str] = set()
    mode_sig = f"zs={int(append_zs_suffix)}:lp={int(compute_lp)}:gr={int(sample_greedy)}:mt={max_tokens}:ef={effort}"
    if prefill_text:
        mode_sig += ":pf=1"
    for row in rows:
        prompt = row["messages"][0]["content"] + (ZERO_SHOT_SUFFIX if append_zs_suffix else "")
        key = hashlib.sha256(f"{model_or_path}\n{split_tag}\n{mode_sig}\n{prompt}".encode("utf-8")).hexdigest()
        row_keys.append(key)
        if key not in cached and key not in seen_uncached:
            uncached.append((key, row))
            seen_uncached.add(key)

    started = time.monotonic()
    if uncached:
        sc = tinker.ServiceClient(display_name=f"lopjlb-eval-{run_name}-{split_tag}")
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
                prompt = row["messages"][0]["content"] + (ZERO_SHOT_SUFFIX if append_zs_suffix else "")
                spans, parser = renderer.render_for_completion(
                    [chat.OpenAIMessage.from_openai_chat_dict({"role": "user", "content": prompt})]
                )
                model_input = token_spans_to_tinker_model_input(spans)
                prompt_ids = model_input.to_ints()

                parsed = None
                greedy_stop = "skipped"
                comp_tokens = 0
                thinking_tokens = 0
                thinking_text = ""

                if sample_greedy:
                    # Prefill assistant visible text prefix for Qwen35 (empty think close) or prefill-trained adapters.
                    sample_input = (
                        tinker.ModelInput.from_ints(assistant_text_prefix_ids(renderer, family, prompt_ids))
                        if (family == "qwen35" or prefill_text)
                        else model_input
                    )
                    async with sem:
                        res = await _retry_rpc(
                            lambda: sampler.sample(
                                prompt=sample_input,
                                num_samples=1,
                                sampling_params=tinker.types.SamplingParams(
                                    max_tokens=max_tokens,
                                    temperature=0,
                                    stop=stop_list,
                                ),
                            )
                        )
                    seq = res.sequences[0]
                    greedy_stop = str(seq.stop_reason)
                    comp_tokens = len(seq.tokens)
                    greedy_text = ""
                    if family == "inkling2" and not prefill_text:
                        try:
                            pr = parser.parse_tokens(seq.tokens)
                            txt_parts = []
                            thk_parts = []
                            for m in getattr(pr, "messages", []):
                                cname = type(m.content).__name__
                                if cname == "Text" and hasattr(m.content, "text"):
                                    txt_parts.append(m.content.text)
                                elif cname == "Thinking" and hasattr(m.content, "text"):
                                    thk_parts.append(m.content.text)
                            greedy_text = "\n".join(txt_parts)
                            thinking_text = "\n".join(thk_parts)
                            thinking_tokens = len(encode_text_tokens(renderer, family, thinking_text)) if thinking_text else 0
                        except Exception:  # noqa: BLE001
                            greedy_text = ""
                    if not greedy_text:
                        greedy_text = tok.decode(seq.tokens)
                    parsed = parse_macro_v3_response(greedy_text)

                parsed_ok = parsed is not None
                lp_spy = lp_tlt = lp_vol = None
                if compute_lp:
                    base_ids = assistant_text_prefix_ids(renderer, family, prompt_ids)
                    spy_coros = {
                        b: _score_cand(
                            base_ids,
                            encode_text_tokens(
                                renderer, family, f"gap_direction: {direction_from_bucket(b)}\ngap: {b}\n"
                            ),
                        )
                        for b in MOVE_BUCKETS
                    }
                    spy_vals = await asyncio.gather(*spy_coros.values())
                    lp_spy = dict(zip(spy_coros.keys(), spy_vals))

                    if parsed is not None:
                        spy_pick = parsed["gap"]
                    else:
                        spy_pick = max(MOVE_BUCKETS, key=lambda b: lp_spy[b])
                    tlt_prefix = base_ids + encode_text_tokens(
                        renderer, family, f"gap_direction: {direction_from_bucket(spy_pick)}\ngap: {spy_pick}\n"
                    )
                    tlt_coros = {
                        b: _score_cand(
                            tlt_prefix,
                            encode_text_tokens(
                                renderer, family, f"tlt_direction: {direction_from_bucket(b)}\ntlt_gap: {b}\n"
                            ),
                        )
                        for b in MOVE_BUCKETS
                    }
                    tlt_vals = await asyncio.gather(*tlt_coros.values())
                    lp_tlt = dict(zip(tlt_coros.keys(), tlt_vals))

                    if parsed is not None:
                        tlt_pick = parsed["tlt_gap"]
                    else:
                        tlt_pick = max(MOVE_BUCKETS, key=lambda b: lp_tlt[b])
                    vol_prefix = tlt_prefix + encode_text_tokens(
                        renderer,
                        family,
                        f"tlt_direction: {direction_from_bucket(tlt_pick)}\ntlt_gap: {tlt_pick}\nday_vol:",
                    )
                    vol_coros = {
                        vb: _score_cand(vol_prefix, encode_text_tokens(renderer, family, f" {vb}") + [end_id])
                        for vb in VOL_BUCKETS
                    }
                    vol_vals = await asyncio.gather(*vol_coros.values())
                    lp_vol = dict(zip(vol_coros.keys(), vol_vals))

                    if not sample_greedy:
                        vol_pick = max(VOL_BUCKETS, key=lambda v: lp_vol[v])
                        parsed = {
                            "gap_direction": direction_from_bucket(spy_pick),
                            "gap": spy_pick,
                            "tlt_direction": direction_from_bucket(tlt_pick),
                            "tlt_gap": tlt_pick,
                            "day_vol": vol_pick,
                        }
                        parsed_ok = True

                if parsed is None:
                    parsed = {
                        "gap_direction": "flat",
                        "gap": "flat",
                        "tlt_direction": "flat",
                        "tlt_gap": "flat",
                        "day_vol": "mid",
                    }

                entry: dict[str, Any] = {
                    "key": key,
                    "prompt_tokens": model_input.length,
                    "completion_tokens": comp_tokens,
                    "thinking_tokens": thinking_tokens,
                    "stop_reason": greedy_stop,
                    "parsed_ok": parsed_ok,
                    "greedy": parsed,
                    "lp_spy_gap": lp_spy,
                    "lp_tlt_gap": lp_tlt,
                    "lp_day_vol": lp_vol,
                }
                if save_thinking and thinking_text:
                    entry["thinking_len_chars"] = len(thinking_text)
                async with write_lock:
                    cache_handle.write(json.dumps(entry) + "\n")
                    cache_handle.flush()
                    cached[key] = entry

            await asyncio.gather(*(_eval_one(k, r) for k, r in uncached))

    wall = round(time.monotonic() - started, 3)
    return [cached[k] for k in row_keys], wall


def fit_temperature_wide(
    logprobs_list: list[dict[str, float]],
    y_true: list[str],
    labels: tuple[str, ...],
    min_temp: float = 0.25,
    max_temp: float = 25.0,
) -> float:
    """Fit NLL-minimizing temperature over [min_temp, max_temp] via log-grid + golden-section."""
    if not y_true:
        return 1.0

    def _loss(t: float) -> float:
        probs = [softmax_from_logprobs(lp, labels, t) for lp in logprobs_list]
        v = multiclass_log_loss(y_true, probs, labels)
        return float("inf") if v is None else float(v)

    # Geometric grid handles both T < 1 and strongly overconfident zero-shot logits (T > 4).
    n_grid = 80
    log_lo, log_hi = math.log(min_temp), math.log(max_temp)
    grid = [math.exp(log_lo + (log_hi - log_lo) * i / (n_grid - 1)) for i in range(n_grid)]
    losses = [_loss(t) for t in grid]
    bi = min(range(n_grid), key=lambda i: losses[i])
    lo = grid[max(0, bi - 1)]
    hi = grid[min(n_grid - 1, bi + 1)]
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc, fd = _loss(c), _loss(d)
    for _ in range(28):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - phi * (hi - lo)
            fc = _loss(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + phi * (hi - lo)
            fd = _loss(d)
    return 0.5 * (lo + hi)


def fit_es_temperatures(es_rows: list[dict], es_entries: list[dict], max_temp: float = 25.0) -> dict[str, float]:
    """Fit causal temperature scaling strictly on es_val (2023) logprobs (supports T up to max_temp)."""
    t_spy = fit_temperature_wide(
        [e["lp_spy_gap"] for e in es_entries],
        [r["spy_gap_bucket"] for r in es_rows],
        MOVE_BUCKETS,
        max_temp=max_temp,
    )
    t_tlt = fit_temperature_wide(
        [e["lp_tlt_gap"] for e in es_entries],
        [r["tlt_gap_bucket"] for r in es_rows],
        MOVE_BUCKETS,
        max_temp=max_temp,
    )
    t_vol = fit_temperature_wide(
        [e["lp_day_vol"] for e in es_entries],
        [r["spy_day_vol_bucket"] for r in es_rows],
        VOL_BUCKETS,
        max_temp=max_temp,
    )
    return {"spy_gap": round(float(t_spy), 4), "tlt_gap": round(float(t_tlt), 4), "day_vol": round(float(t_vol), 4)}


def score_entries_calibrated(
    rows: list[dict],
    entries: list[dict],
    train_rows: list[dict],
    centroids: dict[str, dict[str, float]],
    temps: dict[str, float] | None = None,
) -> dict:
    """Score entries with raw (T=1), optional es_val temperature-scaled, and sym-prior probabilities."""
    temps = temps or {"spy_gap": 1.0, "tlt_gap": 1.0, "day_vol": 1.0}
    p_tr_spy, p_sym_spy = _train_priors(train_rows, "spy_gap_bucket")
    p_tr_tlt, p_sym_tlt = _train_priors(train_rows, "tlt_gap_bucket")

    def _score_move(target: str, temp: float, adjust_sym: bool) -> dict:
        b_key = "spy_gap_bucket" if target == "spy_gap" else "tlt_gap_bucket"
        x_key = "spy_gap_excess" if target == "spy_gap" else "tlt_gap_excess"
        g_key = "gap" if target == "spy_gap" else "tlt_gap"
        lp_key = "lp_spy_gap" if target == "spy_gap" else "lp_tlt_gap"
        p_tr = p_tr_spy if target == "spy_gap" else p_tr_tlt
        p_sym = p_sym_spy if target == "spy_gap" else p_sym_tlt

        yb = [r[b_key] for r in rows]
        yx = [float(r[x_key]) for r in rows]
        probs_list: list[dict[str, float]] = []
        calls_p3: list[str] = []
        calls_gr: list[str] = []
        evs: list[float] = []
        for e in entries:
            calls_gr.append(e["greedy"][g_key])
            lp = e.get(lp_key)
            if lp:
                if adjust_sym:
                    lp_use = {b: (lp[b] / temp) - math.log(p_tr[b]) + math.log(p_sym[b]) for b in MOVE_BUCKETS}
                    pr = softmax_from_logprobs(lp_use, MOVE_BUCKETS, 1.0)
                else:
                    pr = softmax_from_logprobs(lp, MOVE_BUCKETS, temp)
                calls_p3.append(_prob_to_call_bucket(pr))
            else:
                gb = e["greedy"][g_key]
                pr = {b: (1.0 if b == gb else 0.0) for b in MOVE_BUCKETS}
                calls_p3.append(gb)
            probs_list.append(pr)
            evs.append(expected_from_probs(pr, centroids[target]))

        da_p3 = direction_accuracy_non_flat(yb, calls_p3)
        da_gr = direction_accuracy_non_flat(yb, calls_gr)
        return {
            "temp": temp,
            "spearman": spearman_rank_corr(evs, yx),
            "nll": multiclass_log_loss(yb, probs_list, MOVE_BUCKETS),
            "brier": multiclass_brier(yb, probs_list, MOVE_BUCKETS),
            "rps": ranked_probability_score(yb, probs_list, MOVE_BUCKETS),
            "dir_nf_prob3": da_p3["accuracy"],
            "acc_called_prob3": da_p3["accuracy_when_called"],
            "n_called_prob3": da_p3["n_pred_non_flat"],
            "dir_nf_greedy": da_gr["accuracy"],
            "acc_called_greedy": da_gr["accuracy_when_called"],
            "n_called_greedy": da_gr["n_pred_non_flat"],
            "macro_f1_prob3": macro_f1(yb, calls_p3, MOVE_BUCKETS),
            "macro_f1_greedy": macro_f1(yb, calls_gr, MOVE_BUCKETS),
            "mean_probs": {b: round(sum(p[b] for p in probs_list) / len(probs_list), 4) for b in MOVE_BUCKETS},
        }

    yv = [r["spy_day_vol_bucket"] for r in rows]
    yrv = [float(r["spy_day_gk_rv"]) for r in rows]

    def _score_vol(temp: float) -> dict:
        vps, vcs = [], []
        for e in entries:
            lp = e.get("lp_day_vol")
            if lp:
                vp = softmax_from_logprobs(lp, VOL_BUCKETS, temp)
                vcs.append(max(VOL_BUCKETS, key=lambda k: vp[k]))
            else:
                gv = e["greedy"]["day_vol"]
                vp = {k: (1.0 if k == gv else 0.0) for k in VOL_BUCKETS}
                vcs.append(gv)
            vps.append(vp)
        mrv = {
            vb: (sum(yrv[i] for i, c in enumerate(vcs) if c == vb) / sum(1 for c in vcs if c == vb))
            if any(c == vb for c in vcs)
            else None
            for vb in VOL_BUCKETS
        }
        return {
            "temp": temp,
            "accuracy": sum(1 for a, b in zip(yv, vcs) if a == b) / len(yv),
            "macro_f1": macro_f1(yv, vcs, VOL_BUCKETS),
            "nll": multiclass_log_loss(yv, vps, VOL_BUCKETS),
            "brier": multiclass_brier(yv, vps, VOL_BUCKETS),
            "rps": ranked_probability_score(yv, vps, VOL_BUCKETS),
            "monotone": None if any(v is None for v in mrv.values()) else bool(mrv["low"] < mrv["mid"] < mrv["high"]),
            "count_by_pred": dict(Counter(vcs)),
        }

    parse_ok = sum(1 for e in entries if e.get("parsed_ok"))
    has_lp = bool(entries and entries[0].get("lp_spy_gap"))
    return {
        "n": len(rows),
        "parse_fail_rate": (len(rows) - parse_ok) / len(rows) if rows else 0.0,
        "stop_reasons": dict(Counter(str(e.get("stop_reason", "unknown")) for e in entries)),
        "prompt_tokens": sum(int(e.get("prompt_tokens", 0)) for e in entries),
        "completion_tokens": sum(int(e.get("completion_tokens", 0)) for e in entries),
        "thinking_tokens": sum(int(e.get("thinking_tokens", 0)) for e in entries),
        "has_logprobs": has_lp,
        "spy_raw": _score_move("spy_gap", 1.0, False),
        "spy_tcal": _score_move("spy_gap", temps["spy_gap"], False) if has_lp else None,
        "spy_tcal_sym": _score_move("spy_gap", temps["spy_gap"], True) if has_lp else None,
        "tlt_raw": _score_move("tlt_gap", 1.0, False),
        "tlt_tcal": _score_move("tlt_gap", temps["tlt_gap"], False) if has_lp else None,
        "tlt_tcal_sym": _score_move("tlt_gap", temps["tlt_gap"], True) if has_lp else None,
        "vol_raw": _score_vol(1.0),
        "vol_tcal": _score_vol(temps["day_vol"]) if has_lp else None,
    }


def summarize_counterfactual_flip(
    rows: list[dict],
    orig_entries: list[dict],
    flip_entries: list[dict],
    centroids: dict[str, dict[str, float]],
) -> dict:
    """Measure how much E[gap] changes and flips sign when macro surprises are negated."""
    results: dict[str, Any] = {"n": len(rows)}
    for target, lp_key in (("spy_gap", "lp_spy_gap"), ("tlt_gap", "lp_tlt_gap")):
        ev_orig, ev_flip, deltas, expected_dir_match = [], [], [], []
        sign_flips = 0
        nz_pairs = 0
        for r, eo, ef in zip(rows, orig_entries, flip_entries):
            po = softmax_from_logprobs(eo[lp_key], MOVE_BUCKETS)
            pf = softmax_from_logprobs(ef[lp_key], MOVE_BUCKETS)
            vo = expected_from_probs(po, centroids[target])
            vf = expected_from_probs(pf, centroids[target])
            ev_orig.append(vo)
            ev_flip.append(vf)
            deltas.append(vo - vf)
            if abs(vo) > 1e-6 and abs(vf) > 1e-6:
                nz_pairs += 1
                if (vo > 0) != (vf > 0):
                    sign_flips += 1
            # For TLT, hotter inflation/labor/growth (+signed z) lowers bond prices (negative TLT gap).
            f = r["features"]
            dom_z = float(f.get("inf_z") or 0.0) + float(f.get("lab_z") or 0.0) + float(f.get("gro_z") or 0.0)
            if target == "tlt_gap" and abs(dom_z) >= 0.5:
                expected_dir_match.append(1.0 if (vo - vf) * (-dom_z) > 0 else 0.0)
            elif target == "spy_gap" and abs(float(f.get("inf_z") or 0.0)) >= 0.5:
                expected_dir_match.append(1.0 if (vo - vf) * (-float(f["inf_z"])) > 0 else 0.0)

        corr_of = spearman_rank_corr(ev_orig, ev_flip)
        mean_abs_delta_bps = 1e4 * sum(abs(d) for d in deltas) / max(1, len(deltas))
        results[target] = {
            "spearman_orig_vs_flip": round(corr_of, 4) if corr_of is not None else None,
            "sign_flip_rate": round(sign_flips / max(1, nz_pairs), 4),
            "n_nonzero": nz_pairs,
            "mean_abs_delta_bps": round(mean_abs_delta_bps, 2),
            "macro_direction_consistency": (
                round(sum(expected_dir_match) / len(expected_dir_match), 4) if expected_dir_match else None
            ),
            "n_dir_checked": len(expected_dir_match),
        }
    return results


async def run_audit(args: argparse.Namespace) -> dict:
    """Run zero-shot exact logprobs evaluation across prompt masking tiers + sign-flip counterfactual."""
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    # Rough worst-case uncached cost guard before any RPC call.
    total_est = 0.0
    for mid in models:
        if mid not in MODEL_PRICING_PER_M:
            raise SystemExit(f"Unknown model: {mid}")
        n_rows_per_mode = 76 + 142 + (31 if args.also_val2026 else 0)
        n_total_rows = n_rows_per_mode * len(modes) + (args.counterfactual_n if args.run_counterfactual else 0)
        # 13 prefix-free logprobs calls (~550 prefill toks each) + optional greedy sample (~64 toks)
        est_prefill = n_total_rows * 14 * 580
        est_sample = (n_total_rows * args.max_tokens) if args.sample_greedy else 0
        c = estimate_and_check_cost(mid, est_prefill, est_sample, 0, args.allow_paid, args.max_cost_usd)
        total_est += c

    if total_est > min(args.max_cost_usd, 10.0) + 1e-9:
        raise SystemExit(f"Combined audit estimate ${total_est:.4f} exceeds cap ${args.max_cost_usd:.2f}")

    out: dict[str, Any] = {"models": {}, "counterfactuals": {}, "estimated_cost_usd_uncached": round(total_est, 4)}
    for mid in models:
        tag = mid.split("/")[-1].lower().replace(".", "").replace("-", "_").replace(":", "_")
        out["models"][mid] = {}
        for pm in modes:
            bundle = load_extended_macro_v3_split("dev_2024_2025", pm, also_eval_val2026=args.also_val2026)
            run_name = f"zs_lp_{tag}_{pm}"
            es_entries, es_wall = await evaluate_split_with_logprobs(
                mid,
                mid,
                bundle["es_rows"],
                run_name=run_name,
                split_tag="es_2023",
                append_zs_suffix=True,
                compute_lp=True,
                sample_greedy=args.sample_greedy,
                max_tokens=args.max_tokens,
                concurrency=args.concurrency,
            )
            temps = fit_es_temperatures(bundle["es_rows"], es_entries)
            es_sc = score_entries_calibrated(bundle["es_rows"], es_entries, bundle["train_rows"], bundle["centroids"], temps)
            es_sc["wall_s"] = es_wall

            dev_entries, dev_wall = await evaluate_split_with_logprobs(
                mid,
                mid,
                bundle["eval_sets"]["dev_2024_2025"],
                run_name=run_name,
                split_tag="dev_2024_2025",
                append_zs_suffix=True,
                compute_lp=True,
                sample_greedy=args.sample_greedy,
                max_tokens=args.max_tokens,
                concurrency=args.concurrency,
            )
            dev_sc = score_entries_calibrated(
                bundle["eval_sets"]["dev_2024_2025"], dev_entries, bundle["train_rows"], bundle["centroids"], temps
            )
            dev_sc["wall_s"] = dev_wall

            rec: dict[str, Any] = {"run_name": run_name, "es_temps": temps, "es_2023": es_sc, "dev_2024_2025": dev_sc}
            if args.also_val2026:
                v_entries, v_wall = await evaluate_split_with_logprobs(
                    mid,
                    mid,
                    bundle["eval_sets"]["val_2026"],
                    run_name=run_name,
                    split_tag="val_2026",
                    append_zs_suffix=True,
                    compute_lp=True,
                    sample_greedy=args.sample_greedy,
                    max_tokens=args.max_tokens,
                    concurrency=args.concurrency,
                )
                v_sc = score_entries_calibrated(
                    bundle["eval_sets"]["val_2026"], v_entries, bundle["train_rows"], bundle["centroids"], temps
                )
                v_sc["wall_s"] = v_wall
                rec["val_2026"] = v_sc

            out["models"][mid][pm] = rec
            print(
                f"[audit] {mid} {pm}: dev SPY spear={dev_sc['spy_tcal']['spearman']:+.3f} "
                f"RPS_raw={dev_sc['spy_raw']['rps']:.4f} RPS_cal={dev_sc['spy_tcal']['rps']:.4f} "
                f"T={temps['spy_gap']:.2f} | TLT spear={dev_sc['tlt_tcal']['spearman']:+.3f} "
                f"RPS_cal={dev_sc['tlt_tcal']['rps']:.4f} | vol_acc={dev_sc['vol_tcal']['accuracy']*100:.1f}% "
                f"vol_RPS={dev_sc['vol_tcal']['rps']:.4f}",
                flush=True,
            )

        if args.run_counterfactual:
            b_nd = load_extended_macro_v3_split("dev_2024_2025", "v3_nodate", also_eval_val2026=False)
            dev_rows = b_nd["eval_sets"]["dev_2024_2025"]
            ranked_idx = sorted(
                range(len(dev_rows)),
                key=lambda i: float(dev_rows[i]["features"].get("max_abs_z") or 0.0),
                reverse=True,
            )[: args.counterfactual_n]
            sub_orig = [dev_rows[i] for i in ranked_idx]
            sub_flip = []
            for r in sub_orig:
                fr = flip_row_surprises(r)
                fr["messages"] = [{"role": "user", "content": format_nodate_user_text(fr, z_only=False)}, fr["messages"][1]]
                sub_flip.append(fr)

            orig_e, _ = await evaluate_split_with_logprobs(
                mid,
                mid,
                sub_orig,
                run_name=f"zs_lp_{tag}_v3_nodate",
                split_tag="dev_2024_2025",
                append_zs_suffix=True,
                compute_lp=True,
                sample_greedy=False,
                max_tokens=args.max_tokens,
                concurrency=args.concurrency,
            )
            flip_e, _ = await evaluate_split_with_logprobs(
                mid,
                mid,
                sub_flip,
                run_name=f"zs_cf_{tag}_v3_nodate_flip",
                split_tag="dev_cf",
                append_zs_suffix=True,
                compute_lp=True,
                sample_greedy=False,
                concurrency=args.concurrency,
            )
            cf = summarize_counterfactual_flip(sub_orig, orig_e, flip_e, b_nd["centroids"])
            out["counterfactuals"][mid] = cf
            print(f"[counterfactual] {mid}: {json.dumps(cf)}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved contamination & zero-shot logprobs audit: {out_path}", flush=True)
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Zero-shot exact logprobs + pretraining contamination audit.")
    p.add_argument("--confirm-vendor-terms", action="store_true")
    p.add_argument("--allow-paid", action="store_true")
    p.add_argument("--max-cost-usd", type=float, default=2.5)
    p.add_argument(
        "--models",
        default="thinkingmachines/Inkling-2-Small,thinkingmachines/Inkling-2-Mini,Qwen/Qwen3.5-9B",
    )
    p.add_argument("--modes", default="v3,v3_nodate,v3_zonly")
    p.add_argument("--also-val2026", action="store_true")
    p.add_argument("--sample-greedy", action="store_true")
    p.add_argument("--max-tokens", type=int, default=96)
    p.add_argument("--concurrency", type=int, default=24)
    p.add_argument("--run-counterfactual", action="store_true")
    p.add_argument("--counterfactual-n", type=int, default=40)
    p.add_argument("--out", default=str(RUNS_DIR.parent / "contamination_audit_v3.json"))
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if not args.confirm_vendor_terms:
        raise SystemExit("Refusing to call Tinker without --confirm-vendor-terms.")
    asyncio.run(run_audit(args))


if __name__ == "__main__":
    main()

"""LoRA SFT trainer, class-token NLL early stopping, and exact logprobs evaluator on Tinker."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

from news_impact.baselines import (
    DEFAULT_MODEL_ID,
    MOVE_BUCKETS,
    VOL_BUCKETS,
    cluster_weights,
    parse_model_response,
)
from news_impact.labels import direction_from_bucket
from news_impact.stats_eval import (
    expected_from_probs,
    fit_bucket_centroids,
    score_probabilistic,
    softmax_from_logprobs,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SFT_RUNS_DIR = ROOT / "data" / "evals" / "sft_runs"
DEFAULT_SFT_CACHE_DIR = ROOT / "data" / "evals" / "sft_cache"
FIELDS_PER_DATASET: dict[str, int] = {"next_open": 7, "rth": 5}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            h.update(chunk)
    return h.hexdigest()


def cosine_lr(
    step: int,
    total_steps: int,
    peak_lr: float,
    warmup_frac: float = 0.1,
    min_ratio: float = 0.1,
) -> float:
    """Linear warmup followed by cosine decay to peak_lr * min_ratio."""
    if total_steps <= 1:
        return peak_lr
    warmup_steps = max(1, int(round(total_steps * warmup_frac)))
    if step < warmup_steps:
        return peak_lr * float(step + 1) / float(warmup_steps)
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(decay_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return peak_lr * (min_ratio + (1.0 - min_ratio) * cosine)


def label_token_mask(tokens: list[int], base_weights: list[float], tokenizer) -> list[float]:
    """Return 1.0 on prefix-free assistant value+terminator tokens, 0.0 on prompt/keys/framing."""
    mask = [0.0] * len(tokens)
    in_value = False
    saw_value_token = False
    for i, (tok_id, bw) in enumerate(zip(tokens, base_weights)):
        if bw <= 0.0:
            in_value = False
            saw_value_token = False
            continue
        if tokenizer.is_special_token(tok_id):
            if in_value and saw_value_token:
                mask[i] = 1.0
            in_value = False
            saw_value_token = False
            continue
        piece = tokenizer.decode([tok_id])
        if not in_value:
            if ":" in piece:
                after = piece.split(":", 1)[1]
                if after.strip() != "":
                    mask[i] = 1.0
                    saw_value_token = True
                if "\n" not in after:
                    in_value = True
                else:
                    saw_value_token = False
            continue
        if piece.strip() == "":
            if "\n" in piece:
                if saw_value_token:
                    mask[i] = 1.0
                in_value = False
                saw_value_token = False
            continue
        mask[i] = 1.0
        saw_value_token = True
        if "\n" in piece:
            in_value = False
            saw_value_token = False
    return mask


def nominal_weight_denom(label_kind: str, renderer, format_weight: float) -> float:
    """Compute a label-independent normalization constant for a dataset's SFT template."""
    from tml_renderers import chat, tinker as tml_tinker

    if label_kind == "next_open":
        template = (
            "gap_direction: flat\ngap: flat\ndirection: flat\n"
            "move_5: flat\nmove_30: flat\nmove_60: flat\nvol_30: mid"
        )
    else:
        template = "direction: flat\nmove_5: flat\nmove_30: flat\nmove_60: flat\nvol_30: mid"
    msgs = [
        chat.OpenAIMessage.from_openai_chat_dict({"role": "user", "content": "x"}),
        chat.OpenAIMessage.from_openai_chat_dict({"role": "assistant", "content": template}),
    ]
    ex = renderer.render_for_sft(msgs)[0]
    mi, raw_weights = tml_tinker.training_example_to_tinker_model_input_and_weights(ex)
    tokens = mi.to_ints()
    base_weights = [float(w) for w in raw_weights]
    lmask = label_token_mask(tokens, base_weights, renderer.tokenizer)
    total = 0.0
    for bw, lm in zip(base_weights, lmask):
        if bw <= 0.0:
            continue
        total += 1.0 if lm > 0.0 else float(format_weight)
    return max(1.0, total)


def cluster_grouped_batches(
    rows: list[dict],
    batch_size: int,
    seed: int,
    epoch: int,
) -> list[list[int]]:
    """Shuffle cluster groups deterministically per epoch and pack into batches."""
    groups: dict[object, list[int]] = {}
    for idx, row in enumerate(rows):
        cid = row.get("cluster_id", f"singleton:{idx}")
        groups.setdefault(cid, []).append(idx)
    cluster_keys = list(groups.keys())
    rng = random.Random(seed * 1009 + epoch)
    rng.shuffle(cluster_keys)
    ordered_indices: list[int] = []
    for key in cluster_keys:
        ordered_indices.extend(groups[key])
    return [ordered_indices[i : i + batch_size] for i in range(0, len(ordered_indices), batch_size)]


def normalized_cluster_weights(rows: list[dict]) -> list[float]:
    raw = cluster_weights(rows)
    mean_w = sum(raw) / len(raw) if raw else 1.0
    return [w / mean_w for w in raw]


def build_sft_datum(
    row: dict,
    renderer,
    sample_weight: float = 1.0,
    format_weight: float = 1.0,
    norm_denom: float | None = None,
):
    """Render one chat row into a Tinker Datum plus shifted label-only eval weights."""
    import torch
    from tinker_cookbook.supervised.common import datum_from_model_input_weights
    from tml_renderers import chat, tinker as tml_tinker

    label_kind = str(row.get("label_kind") or ("next_open" if "gap_bucket" in row else "rth"))
    n_fields = FIELDS_PER_DATASET.get(label_kind, 5)
    denom = float(norm_denom) if norm_denom is not None else nominal_weight_denom(label_kind, renderer, format_weight)

    msgs = [chat.OpenAIMessage.from_openai_chat_dict(m) for m in row["messages"]]
    examples = renderer.render_for_sft(msgs)
    mi, raw_weights = tml_tinker.training_example_to_tinker_model_input_and_weights(examples[0])
    tokens = mi.to_ints()
    base_weights = [float(w) for w in raw_weights]
    lmask = label_token_mask(tokens, base_weights, renderer.tokenizer)

    scale = float(sample_weight) / denom if denom > 0.0 else float(sample_weight)
    combined: list[float] = []
    for bw, lm in zip(base_weights, lmask):
        if bw <= 0.0:
            combined.append(0.0)
        elif lm > 0.0:
            combined.append(1.0 * scale)
        else:
            combined.append(float(format_weight) * scale)

    w_tensor = torch.tensor(combined, dtype=torch.float32)
    datum = datum_from_model_input_weights(mi, w_tensor, reduction="none")
    n_targets = len(datum.loss_fn_inputs["target_tokens"].data)
    shifted_label_weights = [float(w) * float(sample_weight) for w in lmask[1 : n_targets + 1]]
    shifted_all_weights = [float(w) * float(sample_weight) for w in base_weights[1 : n_targets + 1]]
    return datum, shifted_label_weights, shifted_all_weights, mi.length, float(sample_weight) * float(n_fields)


def _is_retryable_rpc_error(exc: Exception) -> bool:
    """Return True only for transient RPC/network faults; fail fast on deterministic 4xx/user errors."""
    if isinstance(exc, (ValueError, TypeError, KeyError, AssertionError)):
        return False
    cat = getattr(exc, "category", None)
    if cat is not None:
        cat_val = str(getattr(cat, "value", cat)).lower()
        if cat_val == "user":
            return False
        if cat_val in ("server", "unknown"):
            return True
    status = getattr(exc, "status_code", None)
    if status is None:
        resp = getattr(exc, "response", None)
        status = getattr(resp, "status_code", None)
    if isinstance(status, int) and 400 <= status < 500:
        return status in (408, 409, 429)
    return True


async def _retry_rpc(fn, attempts: int = 6):
    for attempt in range(attempts):
        try:
            return await fn()
        except Exception as exc:  # noqa: BLE001 - retry transient throttles/network errors only
            if attempt == attempts - 1 or not _is_retryable_rpc_error(exc):
                raise
            delay = min(30.0, 1.5 * (2**attempt)) + random.uniform(0.0, 0.5)
            await asyncio.sleep(delay)


def _as_float_list(seq) -> list[float]:
    if hasattr(seq, "tolist"):
        return [float(x) for x in seq.tolist()]
    if hasattr(seq, "data"):
        return [float(x) for x in seq.data]
    return [float(x) for x in seq]


def _compute_masked_nll(
    outputs: list,
    weight_lists: list[list[float]],
) -> float:
    total_lp = 0.0
    total_w = 0.0
    for out, wts in zip(outputs, weight_lists, strict=True):
        lps = _as_float_list(out["logprobs"])
        for lp, w in zip(lps, wts, strict=True):
            if w > 0.0:
                total_lp += lp * float(w)
                total_w += float(w)
    if total_w <= 0.0:
        return float("nan")
    return -total_lp / total_w


def _compute_field_nll(
    outputs: list,
    weight_lists: list[list[float]],
    field_weights: list[float],
) -> float:
    """Compute proper sequence NLL per target field over prefix-free value+terminator spans."""
    total_lp = 0.0
    total_fw = 0.0
    for out, wts, fw in zip(outputs, weight_lists, field_weights, strict=True):
        lps = _as_float_list(out["logprobs"])
        row_lp = 0.0
        for lp, w in zip(lps, wts, strict=True):
            if w > 0.0:
                row_lp += lp * float(w)
        total_lp += row_lp
        total_fw += float(fw)
    if total_fw <= 0.0:
        return float("nan")
    return -total_lp / total_fw


async def _eval_val_nll(
    training_client,
    val_items: list[tuple],
    chunk_size: int = 32,
) -> dict[str, float]:
    datums = [item[0] for item in val_items]
    lbl_wts = [item[1] for item in val_items]
    all_wts = [item[2] for item in val_items]
    field_wts = [item[4] for item in val_items]
    outputs: list = []
    for i in range(0, len(datums), chunk_size):
        batch = datums[i : i + chunk_size]
        res = await _retry_rpc(lambda b=batch: training_client.forward(b, loss_fn="cross_entropy"))
        outputs.extend(res.loss_fn_outputs)
    return {
        "val_label_nll": _compute_field_nll(outputs, lbl_wts, field_wts),
        "val_label_nll_tok": _compute_masked_nll(outputs, lbl_wts),
        "val_all_nll": _compute_masked_nll(outputs, all_wts),
    }


def _load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


async def run_smoke(model_id: str) -> dict:
    """1-step synthetic LoRA smoke test + compute_logprobs alignment check + cleanup."""
    import tinker
    from tml_renderers import chat
    from tml_renderers.renderers import Inkling2
    from tml_renderers.tinker import token_spans_to_tinker_model_input

    renderer = Inkling2(effort=0)
    synth_rows = [
        {
            "cluster_id": 1,
            "messages": [
                {"role": "user", "content": "Synthetic macro print positive."},
                {"role": "assistant", "content": "direction: up\nmove_5: up\nmove_30: up\nmove_60: up\nvol_30: mid"},
            ],
        },
        {
            "cluster_id": 2,
            "messages": [
                {"role": "user", "content": "Synthetic macro print negative."},
                {"role": "assistant", "content": "direction: down\nmove_5: down\nmove_30: down\nmove_60: down\nvol_30: high"},
            ],
        },
    ]
    denom = nominal_weight_denom("rth", renderer, 0.25)
    built = [build_sft_datum(r, renderer, sample_weight=1.0, format_weight=0.25, norm_denom=denom) for r in synth_rows]
    datums = [b[0] for b in built]

    service_client = tinker.ServiceClient(display_name="lopjlb-news-impact-sft-smoke")
    training_client = await service_client.create_lora_training_client(
        base_model=model_id,
        rank=16,
        seed=42,
        train_mlp=True,
        train_attn=True,
        train_unembed=True,
    )
    fwd_future = training_client.forward_backward(datums, loss_fn="cross_entropy")
    opt_future = training_client.optim_step(
        tinker.types.AdamParams(learning_rate=1.5e-4, beta1=0.9, beta2=0.95, eps=1e-12, weight_decay=0.05, grad_clip_norm=1.0)
    )
    fwd_res = await fwd_future
    await opt_future
    train_nll = _compute_field_nll(fwd_res.loss_fn_outputs, [b[1] for b in built], [b[4] for b in built])

    val_metrics = await _eval_val_nll(training_client, built)
    save_res = await training_client.save_weights_for_sampler(name="smoke-tmp")
    ckpt_path = save_res.path

    sampling_client = await service_client.create_sampling_client(model_path=ckpt_path)
    spans, _ = renderer.render_for_completion(
        [chat.OpenAIMessage.from_openai_chat_dict({"role": "user", "content": "Synthetic macro print positive."})]
    )
    tok = renderer.tokenizer
    prefix_ids = token_spans_to_tinker_model_input(spans).to_ints() + [
        tok.encode_special("message_model"),
        tok.encode_special("content_text"),
    ]
    cand_ids = tok.encode_ordinary("direction: up\nmove_5: up\nmove_30: up\n")
    full_input = tinker.ModelInput.from_ints(prefix_ids + cand_ids)
    lps = await sampling_client.compute_logprobs(full_input, prompt_logprobs_last_n=len(cand_ids))
    tail = lps[-len(cand_ids) :]
    assert len(tail) == len(cand_ids) and all(x is not None for x in tail), f"bad logprobs tail: {tail}"

    rest = tinker.RestClient()
    await rest.delete_checkpoint_from_tinker_path(ckpt_path)
    remaining = rest.list_user_checkpoints(limit=20).result().checkpoints
    return {
        "smoke": "ok",
        "train_label_nll": round(train_nll, 4),
        "val_label_nll": round(val_metrics["val_label_nll"], 4),
        "logprobs_resp_len": len(lps),
        "cand_len": len(cand_ids),
        "cand_logprob_sum": round(sum(float(x) for x in tail), 4),
        "remaining_checkpoints": len(remaining),
    }


async def evaluate_checkpoint(
    tinker_path: str,
    rows: list[dict],
    dataset: str,
    split: str,
    run_name: str,
    train_centroids: dict[str, dict[str, float]] | None = None,
    concurrency: int = 10,
    cache_dir: Path = DEFAULT_SFT_CACHE_DIR,
) -> tuple[list[dict], dict]:
    """Greedy sampling + exact prefix-free compute_logprobs scoring with persistent caching."""
    import tinker
    from tml_renderers import chat
    from tml_renderers.renderers import Inkling2
    from tml_renderers.tinker import token_spans_to_tinker_model_input

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{run_name}_{dataset}_{split}.jsonl"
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
    uncached_rows: list[tuple[str, dict]] = []
    for row in rows:
        prompt = row["messages"][0]["content"]
        key = hashlib.sha256(f"{tinker_path}\n{dataset}\n{prompt}".encode("utf-8")).hexdigest()
        row_keys.append(key)
        if key not in cached and key not in dict(uncached_rows):
            uncached_rows.append((key, row))

    started = time.monotonic()
    sampled_live = 0

    if uncached_rows:
        service_client = tinker.ServiceClient(display_name=f"lopjlb-eval-{run_name}-{dataset}-{split}")
        sampling_client = await service_client.create_sampling_client(model_path=tinker_path)
        sem = asyncio.Semaphore(max(1, concurrency))
        write_lock = asyncio.Lock()

        async def _score_cand(prefix_ids: list[int], cand_ids: list[int]) -> float:
            full_input = tinker.ModelInput.from_ints(prefix_ids + cand_ids)
            async with sem:
                lps = await _retry_rpc(
                    lambda: sampling_client.compute_logprobs(
                        full_input, prompt_logprobs_last_n=len(cand_ids)
                    )
                )
            tail = lps[-len(cand_ids) :]
            if len(tail) != len(cand_ids) or any(x is None for x in tail):
                raise RuntimeError(f"Unexpected None in compute_logprobs tail: {tail}")
            return sum(float(x) for x in tail)

        with cache_path.open("a") as cache_handle:

            async def _eval_one(key: str, row: dict) -> None:
                nonlocal sampled_live
                prompt = row["messages"][0]["content"]
                spans, parser = renderer.render_for_completion(
                    [chat.OpenAIMessage.from_openai_chat_dict({"role": "user", "content": prompt})]
                )
                model_input = token_spans_to_tinker_model_input(spans)
                base_tokens = model_input.to_ints() + [
                    tok.encode_special("message_model"),
                    tok.encode_special("content_text"),
                ]

                # Step A: fast greedy generation (with 512 fallback if un-tuned/verbose).
                parsed = None
                greedy_text = ""
                greedy_stop = "unknown"
                comp_tokens = 0
                for max_toks in (96, 512):
                    async with sem:
                        res = await _retry_rpc(
                            lambda mt=max_toks: sampling_client.sample(
                                prompt=model_input,
                                num_samples=1,
                                sampling_params=tinker.types.SamplingParams(
                                    max_tokens=mt,
                                    temperature=0,
                                    stop=stop_list,
                                ),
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
                    parsed = parse_model_response(greedy_text, label_kind=dataset)
                    if parsed is not None:
                        break

                if parsed is None:
                    parsed = {
                        "direction": "flat",
                        "bucket_5": "flat",
                        "bucket_30": "flat",
                        "bucket_60": "flat",
                        "vol_bucket": "mid",
                        **(
                            {"gap_direction": "flat", "gap_bucket": "flat"}
                            if dataset == "next_open"
                            else {}
                        ),
                    }

                # Step B: exact normalized class logprobs.
                lp_gap: dict[str, float] | None = None
                if dataset == "next_open":
                    gap_coros = {
                        b: _score_cand(
                            base_tokens,
                            tok.encode_ordinary(f"gap_direction: {direction_from_bucket(b)}\ngap: {b}\n"),
                        )
                        for b in MOVE_BUCKETS
                    }
                    gap_vals = await asyncio.gather(*gap_coros.values())
                    lp_gap = dict(zip(gap_coros.keys(), gap_vals))
                    prefix_30 = base_tokens + tok.encode_ordinary(
                        f"gap_direction: {parsed['gap_direction']}\ngap: {parsed['gap_bucket']}\n"
                    )
                    vol_prefix = (
                        f"gap_direction: {parsed['gap_direction']}\ngap: {parsed['gap_bucket']}\n"
                        f"direction: {parsed['direction']}\nmove_5: {parsed['bucket_5']}\n"
                        f"move_30: {parsed['bucket_30']}\nmove_60: {parsed['bucket_60']}\nvol_30:"
                    )
                else:
                    prefix_30 = base_tokens
                    vol_prefix = (
                        f"direction: {parsed['direction']}\nmove_5: {parsed['bucket_5']}\n"
                        f"move_30: {parsed['bucket_30']}\nmove_60: {parsed['bucket_60']}\nvol_30:"
                    )

                c30_coros = {
                    b: _score_cand(
                        prefix_30,
                        tok.encode_ordinary(
                            f"direction: {direction_from_bucket(b)}\nmove_5: {parsed['bucket_5']}\nmove_30: {b}\n"
                        ),
                    )
                    for b in MOVE_BUCKETS
                }
                c30_vals = await asyncio.gather(*c30_coros.values())
                lp_30 = dict(zip(c30_coros.keys(), c30_vals))

                prefix_vol = base_tokens + tok.encode_ordinary(vol_prefix)
                end_id = tok.encode_special("end_message")
                vol_coros = {
                    vb: _score_cand(prefix_vol, tok.encode_ordinary(f" {vb}") + [end_id])
                    for vb in VOL_BUCKETS
                }
                vol_vals = await asyncio.gather(*vol_coros.values())
                lp_vol = dict(zip(vol_coros.keys(), vol_vals))

                entry = {
                    "key": key,
                    "tinker_path": tinker_path,
                    "prompt_tokens": model_input.length,
                    "completion_tokens": comp_tokens,
                    "stop_reason": greedy_stop,
                    "parsed_ok": parse_model_response(greedy_text, label_kind=dataset) is not None,
                    "greedy": parsed,
                    "lp_gap": lp_gap,
                    "lp_30": lp_30,
                    "lp_vol": lp_vol,
                }
                async with write_lock:
                    cache_handle.write(json.dumps(entry) + "\n")
                    cache_handle.flush()
                    cached[key] = entry
                    sampled_live += 1

            await asyncio.gather(*(_eval_one(k, r) for k, r in uncached_rows))

    preds: list[dict] = []
    parse_ok = 0
    prompt_tokens = 0
    completion_tokens = 0
    stop_reasons: Counter[str] = Counter()
    for key in row_keys:
        entry = cached[key]
        if entry.get("parsed_ok"):
            parse_ok += 1
        prompt_tokens += int(entry.get("prompt_tokens", 0))
        completion_tokens += int(entry.get("completion_tokens", 0))
        stop_reasons[str(entry.get("stop_reason", "unknown"))] += 1

        g = entry["greedy"]
        probs_30 = softmax_from_logprobs(entry["lp_30"], MOVE_BUCKETS)
        probs_vol = softmax_from_logprobs(entry["lp_vol"], VOL_BUCKETS)
        pred = {
            "direction": g["direction"],
            "bucket_5": g["bucket_5"],
            "bucket_30": g["bucket_30"],
            "bucket_60": g["bucket_60"],
            "excess_5": float(
                train_centroids["5"][g["bucket_5"]]
                if train_centroids and "5" in train_centroids
                else 0.0
            ),
            "excess_30": (
                expected_from_probs(probs_30, train_centroids["30"])
                if train_centroids and "30" in train_centroids
                else float(probs_30["up"] + 2 * probs_30["up_big"] - probs_30["down"] - 2 * probs_30["down_big"])
            ),
            "excess_60": float(
                train_centroids["60"][g["bucket_60"]]
                if train_centroids and "60" in train_centroids
                else 0.0
            ),
            "probs_30": probs_30,
            "lp_30": entry["lp_30"],
            "vol_bucket": g["vol_bucket"],
            "vol_probs": probs_vol,
            "lp_vol": entry["lp_vol"],
        }
        if dataset == "next_open" and entry.get("lp_gap"):
            probs_gap = softmax_from_logprobs(entry["lp_gap"], MOVE_BUCKETS)
            pred["gap_direction"] = g["gap_direction"]
            pred["gap_bucket"] = g["gap_bucket"]
            pred["probs_gap"] = probs_gap
            pred["lp_gap"] = entry["lp_gap"]
            pred["gap_excess"] = (
                expected_from_probs(probs_gap, train_centroids["gap"])
                if train_centroids and "gap" in train_centroids
                else float(probs_gap["up"] + 2 * probs_gap["up_big"] - probs_gap["down"] - 2 * probs_gap["down_big"])
            )
        preds.append(pred)

    meta = {
        "tinker_path": tinker_path,
        "parse_ok": parse_ok,
        "parse_failed": len(rows) - parse_ok,
        "parse_fail_rate": (len(rows) - parse_ok) / len(rows) if rows else 0.0,
        "sampled_live": sampled_live,
        "cache_hits": len(rows) - sampled_live,
        "stop_reasons": dict(stop_reasons),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "eval_wall_seconds": round(time.monotonic() - started, 3),
    }
    return preds, meta


async def train_sft_run(
    run_name: str,
    dataset_mode: str,
    labels_dir: Path,
    model_id: str = DEFAULT_MODEL_ID,
    rank: int = 16,
    peak_lr: float = 1.5e-4,
    format_weight: float = 0.25,
    epochs: int = 4,
    batch_size: int = 16,
    eval_every: int = 9,
    seed: int = 42,
    upsample_next_open: int = 2,
    select_on: str = "auto",
    runs_dir: Path = DEFAULT_SFT_RUNS_DIR,
    eval_concurrency: int = 10,
) -> dict:
    """Train LoRA SFT on Inkling-2-Mini with class-token val NLL early stopping & eval."""
    import tinker
    from tml_renderers.renderers import Inkling2

    if ":free" not in model_id:
        raise SystemExit(f"Paid model {model_id} blocked unless explicitly approved.")

    renderer = Inkling2(effort=0)
    run_dir = runs_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    lineage: dict[str, str] = {}
    if dataset_mode == "next_open":
        no_tr_path = labels_dir / "next_open_train.jsonl"
        no_va_path = labels_dir / "next_open_val.jsonl"
        lineage["next_open_train"] = file_sha256(no_tr_path)
        lineage["next_open_val"] = file_sha256(no_va_path)
        no_train = _load_rows(no_tr_path)
        no_val = _load_rows(no_va_path)
        train_rows = no_train
        train_weights = normalized_cluster_weights(no_train)
        val_sets = {"next_open": (no_val, normalized_cluster_weights(no_val))}
    elif dataset_mode == "joint":
        no_tr_path = labels_dir / "next_open_train.jsonl"
        no_va_path = labels_dir / "next_open_val.jsonl"
        rth_tr_path = labels_dir / "train.jsonl"
        rth_va_path = labels_dir / "val.jsonl"
        for k, p in (
            ("next_open_train", no_tr_path),
            ("next_open_val", no_va_path),
            ("rth_train", rth_tr_path),
            ("rth_val", rth_va_path),
        ):
            lineage[k] = file_sha256(p)
        no_train = _load_rows(no_tr_path)
        rth_train = _load_rows(rth_tr_path)
        no_w = normalized_cluster_weights(no_train)
        rth_w = normalized_cluster_weights(rth_train)
        train_rows = []
        train_weights = []
        for _ in range(upsample_next_open):
            train_rows.extend(no_train)
            train_weights.extend(no_w)
        train_rows.extend(rth_train)
        train_weights.extend(rth_w)
        no_val = _load_rows(no_va_path)
        rth_val = _load_rows(rth_va_path)
        val_sets = {
            "next_open": (no_val, normalized_cluster_weights(no_val)),
            "rth": (rth_val, normalized_cluster_weights(rth_val)),
        }
    else:
        raise ValueError(f"Unsupported dataset_mode: {dataset_mode}")

    denoms = {k: nominal_weight_denom(k, renderer, format_weight) for k in ("next_open", "rth")}
    train_items = [
        build_sft_datum(
            row,
            renderer,
            sample_weight=w,
            format_weight=format_weight,
            norm_denom=denoms[str(row.get("label_kind") or ("next_open" if "gap_bucket" in row else "rth"))],
        )
        for row, w in zip(train_rows, train_weights)
    ]
    val_items = {
        ds: [
            build_sft_datum(row, renderer, sample_weight=w, format_weight=format_weight, norm_denom=denoms[ds])
            for row, w in zip(rs, ws)
        ]
        for ds, (rs, ws) in val_sets.items()
    }
    train_tokens_per_epoch = sum(item[3] for item in train_items)

    epoch_batches = [cluster_grouped_batches(train_rows, batch_size, seed, ep) for ep in range(epochs)]
    total_steps = sum(len(batches) for batches in epoch_batches)

    service_client = tinker.ServiceClient(display_name=f"lopjlb-sft-{run_name}")
    training_client = await service_client.create_lora_training_client(
        base_model=model_id,
        rank=rank,
        seed=seed,
        train_mlp=True,
        train_attn=True,
        train_unembed=True,
        user_metadata={"run_name": run_name, "dataset_mode": dataset_mode},
    )
    rest = tinker.RestClient()

    def _select_score(val_res: dict[str, dict[str, float]]) -> float:
        if "rth" not in val_res:
            return val_res["next_open"]["val_label_nll"]
        if select_on == "next_open":
            return val_res["next_open"]["val_label_nll"]
        return 0.6 * val_res["next_open"]["val_label_nll"] + 0.4 * val_res["rth"]["val_label_nll"]

    started = time.monotonic()
    history: list[dict] = []
    best_score = float("inf")
    best_step = 0
    best_path: str | None = None

    async def _run_eval(step_num: int, train_nll: float | None = None) -> None:
        nonlocal best_score, best_step, best_path
        val_res: dict[str, dict[str, float]] = {}
        for ds_name, items in val_items.items():
            val_res[ds_name] = await _eval_val_nll(training_client, items)
        sel = _select_score(val_res)
        rec = {
            "step": step_num,
            "train_label_nll": round(train_nll, 5) if train_nll is not None else None,
            "select_nll": round(sel, 5),
            "val": {k: {mk: round(mv, 5) for mk, mv in v.items()} for k, v in val_res.items()},
        }
        if step_num > 0 and sel < best_score:
            save_res = await _retry_rpc(
                lambda: training_client.save_weights_for_sampler(name=f"{run_name}-step{step_num}")
            )
            new_path = save_res.path
            if best_path is not None:
                prev_path = best_path
                await _retry_rpc(lambda: rest.delete_checkpoint_from_tinker_path(prev_path))
            best_score = sel
            best_step = step_num
            best_path = new_path
            rec["saved_best"] = new_path
        history.append(rec)
        print(f"[{run_name}] step={step_num}/{total_steps} {json.dumps(rec)}", flush=True)

    # Step 0 pre-FT baseline NLL.
    await _run_eval(0)

    global_step = 0
    for ep_idx, batches in enumerate(epoch_batches):
        for batch_indices in batches:
            lr_now = cosine_lr(global_step, total_steps, peak_lr, warmup_frac=0.1, min_ratio=0.1)
            batch_datums = [train_items[i][0] for i in batch_indices]
            batch_lbl_wts = [train_items[i][1] for i in batch_indices]

            async def _step_once():
                fwd_fut = training_client.forward_backward(batch_datums, loss_fn="cross_entropy")
                opt_fut = training_client.optim_step(
                    tinker.types.AdamParams(
                        learning_rate=lr_now,
                        beta1=0.9,
                        beta2=0.95,
                        eps=1e-12,
                        weight_decay=0.05,
                        grad_clip_norm=1.0,
                    )
                )
                fwd_out = await fwd_fut
                await opt_fut
                return fwd_out

            fwd_out = await _retry_rpc(_step_once)
            batch_field_wts = [train_items[i][4] for i in batch_indices]
            train_lbl_nll = _compute_field_nll(fwd_out.loss_fn_outputs, batch_lbl_wts, batch_field_wts)
            global_step += 1

            if global_step % eval_every == 0 or global_step == total_steps:
                await _run_eval(global_step, train_lbl_nll)

    train_wall = round(time.monotonic() - started, 3)
    assert best_path is not None

    # Exact probabilistic evaluation on val for every split in val_sets.
    val_evals: dict[str, dict] = {}
    train_sources = {
        "next_open": _load_rows(labels_dir / "next_open_train.jsonl"),
        **({"rth": _load_rows(labels_dir / "train.jsonl")} if dataset_mode == "joint" else {}),
    }
    for ds_name, (val_rows, _) in val_sets.items():
        tr_rows = train_sources[ds_name]
        centroids = {
            "5": fit_bucket_centroids(tr_rows, "bucket_5", "excess_5"),
            "30": fit_bucket_centroids(tr_rows, "bucket_30", "excess_30"),
            "60": fit_bucket_centroids(tr_rows, "bucket_60", "excess_60"),
            **({"gap": fit_bucket_centroids(tr_rows, "gap_bucket", "gap_excess")} if ds_name == "next_open" else {}),
        }
        preds, eval_meta = await evaluate_checkpoint(
            tinker_path=best_path,
            rows=val_rows,
            dataset=ds_name,
            split="val",
            run_name=run_name,
            train_centroids=centroids,
            concurrency=eval_concurrency,
        )
        scored = score_probabilistic(val_rows, preds, ds_name, train_centroids=centroids)
        val_evals[ds_name] = {**eval_meta, **scored}

    summary = {
        "run_name": run_name,
        "model_id": model_id,
        "dataset_mode": dataset_mode,
        "labels_dir": str(labels_dir),
        "lineage_sha256": lineage,
        "hyperparams": {
            "rank": rank,
            "peak_lr": peak_lr,
            "format_weight": format_weight,
            "epochs": epochs,
            "batch_size": batch_size,
            "total_steps": total_steps,
            "eval_every": eval_every,
            "seed": seed,
            "train_mlp": True,
            "train_attn": True,
            "train_unembed": True,
            "loss_weighting": "prefix_free_constant_denom",
            "select_metric": "val_label_field_nll",
            "norm_denoms": {k: round(v, 4) for k, v in denoms.items()},
        },
        "tokens": {
            "train_tokens_per_epoch": train_tokens_per_epoch,
            "total_train_tokens": train_tokens_per_epoch * epochs,
            "cost_usd": 0.0,
        },
        "best_step": best_step,
        "best_select_nll": round(best_score, 5),
        "best_tinker_path": best_path,
        "train_wall_seconds": train_wall,
        "history": history,
        "val_evals": val_evals,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LoRA SFT training and logprobs eval on Tinker.")
    parser.add_argument("--confirm-vendor-terms", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--run-name", default="no_v2_r16_lr1.5e4")
    parser.add_argument("--dataset-mode", choices=("next_open", "joint"), default="next_open")
    parser.add_argument("--labels-dir", type=Path, default=ROOT / "data" / "labels_v2")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--format-weight", type=float, default=0.25)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-every", type=int, default=9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--upsample-next-open", type=int, default=2)
    parser.add_argument("--select-on", choices=("auto", "next_open", "joint"), default="auto")
    parser.add_argument("--eval-concurrency", type=int, default=10)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if not args.confirm_vendor_terms:
        raise SystemExit("Refusing to upload prompts/tokens to Tinker without --confirm-vendor-terms.")
    if args.smoke:
        out = asyncio.run(run_smoke(args.model))
        print(json.dumps(out, indent=2))
        return

    summary = asyncio.run(
        train_sft_run(
            run_name=args.run_name,
            dataset_mode=args.dataset_mode,
            labels_dir=args.labels_dir,
            model_id=args.model,
            rank=args.rank,
            peak_lr=args.lr,
            format_weight=args.format_weight,
            epochs=args.epochs,
            batch_size=args.batch_size,
            eval_every=args.eval_every,
            seed=args.seed,
            upsample_next_open=args.upsample_next_open,
            select_on=args.select_on,
            eval_concurrency=args.eval_concurrency,
        )
    )
    compact = {
        "run_name": summary["run_name"],
        "best_step": summary["best_step"],
        "best_select_nll": summary["best_select_nll"],
        "best_tinker_path": summary["best_tinker_path"],
        "train_wall_seconds": summary["train_wall_seconds"],
        "val_summary": {
            ds: {
                "primary": val["bootstrap_ci"]["primary_target"],
                "dir_nf": val["bootstrap_ci"]["dir_nf"]["point"],
                "cl_dir": val["bootstrap_ci"]["cl_dir"]["point"],
                "macro_f1": val["bootstrap_ci"]["macro_f1"]["point"],
                "spearman": val["bootstrap_ci"]["spearman"]["point"],
                "rps": val["bootstrap_ci"]["rps"]["point"],
                "vol_acc": val["vol_30"]["row"]["accuracy"],
                "vol_rps": val["bootstrap_ci"]["vol_rps"]["point"],
                "vol_monotone": val["vol_30"]["row"]["monotone"],
                "parse_fail_rate": val["parse_fail_rate"],
            }
            for ds, val in summary["val_evals"].items()
        },
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()

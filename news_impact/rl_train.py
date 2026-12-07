"""On-policy CISPO RLVR trainer for prior-anchored verbalized probability forecasting."""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Any

from news_impact.audit import PROB_RL_SUFFIX, explicit_prob_rps_reward, format_masked_prompt, parse_prob_rl_response
from news_impact.bayes import compute_causal_bayes_priors
from news_impact.dataset import (
    MOVE_BUCKETS, V3_DIR, VOL_BUCKETS, direction_from_bucket,
    fit_move_thresholds, fit_vol_thresholds, load_jsonl, move_bucket, vol_bucket,
)
from news_impact.metrics import fit_bucket_centroids, multiclass_log_loss, ranked_probability_score, spearman_rank_corr, expected_from_probs

HARD_RUN_CAP_USD = 10.0
MODEL_PRICING_PER_M: dict[str, tuple[float, float, float]] = {
    "thinkingmachines/Inkling-2-Mini:peft:65536:free": (0.0, 0.0, 0.0),
    "thinkingmachines/Inkling-2-Mini": (0.15, 0.50, 0.75),
    "thinkingmachines/Inkling-2-Small": (0.30, 1.00, 1.50),
    "Qwen/Qwen3.5-9B": (0.30, 0.807, 1.463),
}


def cosine_lr(step: int, total_steps: int, peak_lr: float, warmup_frac: float = 0.1, min_ratio: float = 0.1) -> float:
    if total_steps <= 1:
        return peak_lr
    w = max(1, int(round(total_steps * warmup_frac)))
    if step < w:
        return peak_lr * float(step + 1) / float(w)
    prog = min(1.0, max(0.0, float(step - w) / float(max(1, total_steps - w))))
    return peak_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def estimate_and_check_cost(model_id: str, prefill_toks: int, sample_toks: int, train_toks: int, allow_paid: bool, max_cost_usd: float) -> float:
    if model_id not in MODEL_PRICING_PER_M:
        raise SystemExit(f"Unknown model pricing for {model_id}.")
    pr, sr, tr = MODEL_PRICING_PER_M[model_id]
    is_free = ":free" in model_id or (pr == sr == tr == 0.0)
    if not is_free and not allow_paid:
        raise SystemExit(f"Paid model {model_id} blocked without --allow-paid.")
    cost = (prefill_toks * pr + sample_toks * sr + train_toks * tr) / 1e6
    cap = min(float(max_cost_usd), HARD_RUN_CAP_USD)
    if cost > cap + 1e-9:
        raise SystemExit(f"Estimated cost ${cost:.4f} exceeds cap ${cap:.2f}.")
    return round(cost, 4)


def _is_retryable_error(exc: Exception) -> bool:
    if isinstance(exc, (ValueError, TypeError, KeyError, AssertionError)):
        return False
    cat = getattr(exc, "category", None)
    if cat is not None and str(getattr(cat, "value", cat)).lower() == "user":
        return False
    sc = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    return not (isinstance(sc, int) and 400 <= sc < 500 and sc not in (408, 409, 429))


async def retry_rpc(fn: Any, attempts: int = 4) -> Any:
    for i in range(attempts):
        try:
            return await fn()
        except Exception as exc:  # noqa: BLE001
            if i == attempts - 1 or not _is_retryable_error(exc):
                raise
            await asyncio.sleep(min(8.0, 0.75 * (2 ** i)))


def make_renderer(model_id: str, *, effort: int = 0) -> tuple[Any, str]:
    from tml_renderers.renderers import Inkling2, Qwen35

    low = model_id.lower()
    if "qwen3.5" in low or "qwen35" in low:
        return Qwen35().disable_thinking(), "qwen35"
    return Inkling2(effort=effort), "inkling2"


def assistant_text_prefix_ids(renderer: Any, family: str, prompt_ids: list[int]) -> list[int]:
    tok = renderer.tokenizer
    if family == "inkling2":
        return prompt_ids + [tok.encode_special("message_model"), tok.encode_special("content_text")]
    tail = tok.decode(prompt_ids[-8:])
    return list(prompt_ids) if "</think>" in tail else prompt_ids + tok.encode("\n</think>\n\n", allowed_special="all")


def load_rl_splits(split_scheme: str = "dev_2024_2025", *, z_only: bool = False, include_bayes: bool = True, v3_dir: Path = V3_DIR) -> dict:
    tr_all = [copy.deepcopy(r) for r in load_jsonl(v3_dir / "train.jsonl") if not r.get("burn_in")]
    if split_scheme == "dev_2024_2025":
        cutoff, tr_rows = "2023-01-01", [r for r in tr_all if r["session"] < "2023-01-01"]
        es_rows = [r for r in tr_all if "2023-01-01" <= r["session"] < "2024-01-01"]
        eval_sets = {"dev_2024_2025": [r for r in tr_all if r["session"] >= "2024-01-01"]}
    else:
        cutoff, tr_rows = "2025-01-01", [r for r in tr_all if r["session"] < "2025-01-01"]
        es_rows = [r for r in tr_all if r["session"] >= "2025-01-01"]
        eval_sets = {"val_2026": [r for r in load_jsonl(v3_dir / "val.jsonl") if r.get("has_surprise")]}
    s_th = fit_move_thresholds([float(r["spy_gap_excess"]) for r in tr_rows])
    t_th = fit_move_thresholds([float(r["tlt_gap_excess"]) for r in tr_rows])
    v_th = fit_vol_thresholds([float(r["spy_day_gk_rv"]) for r in tr_rows])
    all_rows = tr_rows + es_rows + [r for rs in eval_sets.values() for r in rs]
    for r in all_rows:
        r["spy_gap_bucket"] = move_bucket(float(r["spy_gap_excess"]), s_th)
        r["tlt_gap_bucket"] = move_bucket(float(r["tlt_gap_excess"]), t_th)
        r["spy_day_vol_bucket"] = vol_bucket(float(r["spy_day_gk_rv"]), v_th)
    priors = compute_causal_bayes_priors(all_rows, s_th, t_th, v_th, cutoff) if include_bayes else {}
    for r in all_rows:
        bl = priors.get(r["session"], {}).get("lines") if include_bayes else None
        r["messages"] = [{"role": "user", "content": format_masked_prompt(r, z_only=z_only, bayes_lines=bl)}, {"role": "assistant", "content": ""}]
    centroids = {"spy_gap": fit_bucket_centroids(tr_rows, "spy_gap_bucket", "spy_gap_excess"), "tlt_gap": fit_bucket_centroids(tr_rows, "tlt_gap_bucket", "tlt_gap_excess")}
    return {"train_rows": tr_rows, "es_rows": es_rows, "eval_sets": eval_sets, "thresholds": {"spy_gap": s_th, "tlt_gap": t_th, "day_vol": v_th}, "centroids": centroids}


async def eval_prob_split(sampler: Any, renderer: Any, family: str, rows: list[dict], centroids: dict, sem: asyncio.Semaphore, *, prefill_text: bool = True, max_tokens: int = 96) -> dict:
    import tinker
    from tml_renderers import chat, tinker as tml_tinker

    stop = renderer.stop()
    stop_list = stop if isinstance(stop, list) else None

    async def _one(row: dict) -> dict | None:
        spans, _ = renderer.render_for_completion([chat.OpenAIMessage.from_openai_chat_dict({"role": "user", "content": row["messages"][0]["content"] + PROB_RL_SUFFIX})])
        pids = tml_tinker.token_spans_to_tinker_model_input(spans).to_ints()
        s_in = tinker.ModelInput.from_ints(assistant_text_prefix_ids(renderer, family, pids) if prefill_text else pids)
        async with sem:
            res = await retry_rpc(lambda: sampler.sample(prompt=s_in, num_samples=1, sampling_params=tinker.types.SamplingParams(max_tokens=max_tokens, temperature=0, stop=stop_list)))
        return parse_prob_rl_response(renderer.tokenizer.decode(res.sequences[0].tokens))

    preds = await asyncio.gather(*(_one(r) for r in rows))
    unif_m, unif_v = {b: 0.2 for b in MOVE_BUCKETS}, {v: 1.0 / 3.0 for v in VOL_BUCKETS}
    sp = [p["spy"] if p else unif_m for p in preds]
    tp = [p["tlt"] if p else unif_m for p in preds]
    vp = [p["vol"] if p else unif_v for p in preds]
    rps_s = float(ranked_probability_score([r["spy_gap_bucket"] for r in rows], sp, MOVE_BUCKETS) or 0.0)
    rps_t = float(ranked_probability_score([r["tlt_gap_bucket"] for r in rows], tp, MOVE_BUCKETS) or 0.0)
    rps_v = float(ranked_probability_score([r["spy_day_vol_bucket"] for r in rows], vp, VOL_BUCKETS) or 0.0)
    return {
        "n": len(rows), "parse_fail": round(sum(p is None for p in preds) / max(1, len(rows)), 4),
        "es_rps_comp": round(rps_s + rps_t + 0.5 * rps_v, 5),
        "spy_rps": round(rps_s, 5), "spy_spearman": spearman_rank_corr([expected_from_probs(x, centroids["spy_gap"]) for x in sp], [float(r["spy_gap_excess"]) for r in rows]),
        "tlt_rps": round(rps_t, 5), "tlt_spearman": spearman_rank_corr([expected_from_probs(x, centroids["tlt_gap"]) for x in tp], [float(r["tlt_gap_excess"]) for r in rows]),
        "vol_rps": round(rps_v, 5), "vol_acc": round(sum(max(VOL_BUCKETS, key=x.__getitem__) == r["spy_day_vol_bucket"] for x, r in zip(vp, rows)) / max(1, len(rows)), 4),
    }


async def run_cispo_rl(args: argparse.Namespace) -> dict:
    if not args.confirm_vendor_terms:
        raise SystemExit("Pass --confirm-vendor-terms to run training.")
    import tinker, torch
    from tinker.types import TensorData
    from tml_renderers import chat, tinker as tml_tinker

    bundle = load_rl_splits(args.split_scheme, z_only=args.z_only, include_bayes=not args.no_bayes)
    tr_rows, es_rows = bundle["train_rows"], bundle["es_rows"]
    est_cost = estimate_and_check_cost(
        args.model,
        prefill_toks=(args.steps * args.groups_per_batch * (args.group_size + 1) + len(es_rows) * 3) * 600,
        sample_toks=args.steps * args.groups_per_batch * args.group_size * args.max_tokens + len(es_rows) * 3 * args.max_tokens,
        train_toks=args.steps * args.groups_per_batch * args.group_size * 680,
        allow_paid=args.allow_paid, max_cost_usd=args.max_cost_usd,
    )
    renderer, family = make_renderer(args.model, effort=0)
    stop = renderer.stop()
    stop_list = stop if isinstance(stop, list) else None
    sc = tinker.ServiceClient(display_name=f"lopjlb-cispo-{args.run_name}")
    tc = await sc.create_lora_training_client(base_model=args.model, rank=args.rank, seed=args.seed, train_mlp=True, train_attn=True, train_unembed=True)
    ref_sampler = (await sc.create_sampling_client(base_model=args.model)) if args.kl_coef > 0.0 else None
    sem = asyncio.Semaphore(max(1, args.concurrency))
    best_score, best_step, best_path = float("inf"), 0, None
    sampler = await retry_rpc(lambda: tc.save_weights_and_get_sampling_client())
    es0 = await eval_prob_split(sampler, renderer, family, es_rows, bundle["centroids"], sem, prefill_text=not args.no_prefill, max_tokens=args.max_tokens)
    best_score = es0["es_rps_comp"]
    rng, pool, cursor, no_imp = random.Random(args.seed), list(range(len(tr_rows))), 0, 0
    rng.shuffle(pool)

    for step in range(1, args.steps + 1):
        if cursor + args.groups_per_batch > len(pool):
            rng.shuffle(pool)
            cursor = 0
        batch = [tr_rows[pool[cursor + k]] for k in range(args.groups_per_batch)]
        cursor += args.groups_per_batch

        async def _roll(row: dict):
            spans, _ = renderer.render_for_completion([chat.OpenAIMessage.from_openai_chat_dict({"role": "user", "content": row["messages"][0]["content"] + PROB_RL_SUFFIX})])
            pids = tml_tinker.token_spans_to_tinker_model_input(spans).to_ints()
            ob_ids = assistant_text_prefix_ids(renderer, family, pids) if not args.no_prefill else pids
            async with sem:
                res = await retry_rpc(lambda: sampler.sample(prompt=tinker.ModelInput.from_ints(ob_ids), num_samples=args.group_size, sampling_params=tinker.types.SamplingParams(max_tokens=args.max_tokens, temperature=args.temperature, top_p=0.95, stop=stop_list)))
            rews = [explicit_prob_rps_reward(parse_prob_rl_response(renderer.tokenizer.decode(s.tokens)), row) for s in res.sequences]
            return ob_ids, res.sequences, rews

        groups = await asyncio.gather(*(_roll(r) for r in batch))
        pending: list[tuple[list[int], list[int], list[float], float]] = []
        for ob_ids, seqs, rews in groups:
            mu = sum(rews) / len(rews)
            sd = math.sqrt(sum((x - mu) ** 2 for x in rews) / len(rews))
            if sd < 1e-6:
                continue
            for seq, rv in zip(seqs, rews):
                if seq.tokens and seq.logprobs and len(seq.logprobs) == len(seq.tokens) and all(x is not None for x in seq.logprobs):
                    pending.append((ob_ids, [int(t) for t in seq.tokens], [float(x) for x in seq.logprobs], (rv - mu) / max(sd, 0.05)))

        ref_tails = [None] * len(pending)
        if ref_sampler is not None and pending:
            async def _ref(ob: list[int], ac: list[int]) -> list[float]:
                async with sem:
                    out = await retry_rpc(lambda: ref_sampler.compute_logprobs(tinker.ModelInput.from_ints(ob + ac), prompt_logprobs_last_n=len(ac)))
                return [float(x) for x in out[-len(ac) :]]
            ref_tails = list(await asyncio.gather(*(_ref(ob, ac) for ob, ac, _, _ in pending)))

        datums = []
        for (ob, ac, lps, adv), rtail in zip(pending, ref_tails):
            tok_adv = [adv - args.kl_coef * (lp - rl) for lp, rl in zip(lps, rtail)] if rtail is not None else [adv] * len(ac)
            full, pad = ob + ac, len(ob) - 1
            datums.append(tinker.Datum(model_input=tinker.ModelInput.from_ints(full[:-1]), loss_fn_inputs={
                "target_tokens": TensorData.from_torch(torch.tensor(full[1:], dtype=torch.int64)),
                "logprobs": TensorData.from_torch(torch.tensor([0.0] * pad + lps, dtype=torch.float32)),
                "advantages": TensorData.from_torch(torch.tensor([0.0] * pad + tok_adv, dtype=torch.float32)),
            }))
        if datums:
            lr_now = cosine_lr(step - 1, args.steps, args.lr)
            await retry_rpc(lambda: asyncio.gather(tc.forward_backward(datums, loss_fn="cispo"), tc.optim_step(tinker.types.AdamParams(learning_rate=lr_now, beta1=0.9, beta2=0.95, eps=1e-12, weight_decay=0.01, grad_clip_norm=1.0))))
            sampler = await retry_rpc(lambda: tc.save_weights_and_get_sampling_client())

        if step % args.eval_every == 0 or step == args.steps:
            es = await eval_prob_split(sampler, renderer, family, es_rows, bundle["centroids"], sem, prefill_text=not args.no_prefill, max_tokens=args.max_tokens)
            if es["es_rps_comp"] < best_score - 1e-6:
                sr = await retry_rpc(lambda: tc.save_weights_for_sampler(name=f"{args.run_name}-step{step}"))
                best_score, best_step, best_path, no_imp = es["es_rps_comp"], step, sr.path, 0
            else:
                no_imp += 1
            if args.patience > 0 and no_imp >= args.patience:
                break
    return {"run_name": args.run_name, "best_step": best_step, "best_es_rps": best_score, "best_path": best_path, "est_cost_usd": est_cost}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="On-policy CISPO RLVR trainer on ordinal -RPS.")
    p.add_argument("--run-name", default="small_rl_cispo_probs_bayes")
    p.add_argument("--model", default="thinkingmachines/Inkling-2-Small")
    p.add_argument("--split-scheme", choices=("dev_2024_2025", "full_2026_val"), default="dev_2024_2025")
    p.add_argument("--z-only", action="store_true")
    p.add_argument("--no-bayes", action="store_true")
    p.add_argument("--no-prefill", action="store_true")
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--lr", type=float, default=1.5e-5)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--eval-every", type=int, default=4)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--groups-per-batch", type=int, default=10)
    p.add_argument("--kl-coef", type=float, default=0.05)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-tokens", type=int, default=96)
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-cost-usd", type=float, default=8.0)
    p.add_argument("--allow-paid", action="store_true")
    p.add_argument("--confirm-vendor-terms", action="store_true")
    args = p.parse_args(argv)
    print(json.dumps(asyncio.run(run_cispo_rl(args)), indent=2))


if __name__ == "__main__":
    main()

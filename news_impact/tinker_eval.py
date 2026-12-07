"""Gated zero-shot Tinker evaluator with SHA-256 prompt caching and backoff retries.

Imported lazily only when both --include-tinker and --confirm-vendor-terms are passed.
"""

from __future__ import annotations

import asyncio
import json
import random
import time
from collections import Counter
from pathlib import Path

from news_impact.baselines import parse_model_response, prompt_cache_key

FORMAT_APPENDIX_RTH = (
    "\nReply with these exact key: value lines only:\n"
    "direction: up|down|flat\n"
    "move_5: down_big|down|flat|up|up_big\n"
    "move_30: down_big|down|flat|up|up_big\n"
    "move_60: down_big|down|flat|up|up_big\n"
    "vol_30: low|mid|high"
)

FORMAT_APPENDIX_NEXT_OPEN = (
    "\nReply with these exact key: value lines only:\n"
    "gap_direction: up|down|flat\n"
    "gap: down_big|down|flat|up|up_big\n"
    "direction: up|down|flat\n"
    "move_5: down_big|down|flat|up|up_big\n"
    "move_30: down_big|down|flat|up|up_big\n"
    "move_60: down_big|down|flat|up|up_big\n"
    "vol_30: low|mid|high"
)


def format_eval_prompt(base_prompt: str, dataset: str) -> str:
    appendix = FORMAT_APPENDIX_NEXT_OPEN if dataset == "next_open" else FORMAT_APPENDIX_RTH
    return f"{base_prompt}{appendix}"


def _load_cache(cache_path: Path) -> dict[str, dict]:
    cached: dict[str, dict] = {}
    if not cache_path.exists():
        return cached
    for line in cache_path.read_text().splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if "key" in item:
            cached[item["key"]] = item
    return cached


def _cache_usable(entry: dict | None, max_tokens: int) -> bool:
    if entry is None:
        return False
    if entry.get("stop_reason") == "length" and int(entry.get("max_tokens", 0)) < max_tokens:
        return False
    return True


async def evaluate_tinker_zero_shot(
    rows: list[dict],
    dataset: str,
    split: str,
    model_id: str,
    max_tokens: int = 512,
    concurrency: int = 8,
    cache_dir: Path = Path("data/evals/tinker_cache"),
) -> dict:
    """Sample untuned Tinker model on eval rows with bounded concurrency and prompt caching."""
    import tinker
    from tml_renderers import chat
    from tml_renderers.renderers import Inkling2
    from tml_renderers.tinker import token_spans_to_tinker_model_input

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{dataset}_{split}.jsonl"
    cached = _load_cache(cache_path)

    row_items: list[tuple[str, str]] = []
    unique_uncached: dict[str, str] = {}
    cache_hits = 0
    for row in rows:
        prompt = format_eval_prompt(row["messages"][0]["content"], dataset)
        key = prompt_cache_key(model_id, prompt)
        row_items.append((key, prompt))
        if _cache_usable(cached.get(key), max_tokens):
            cache_hits += 1
        elif key not in unique_uncached:
            unique_uncached[key] = prompt

    started = time.monotonic()
    sampled_live = 0

    if unique_uncached:
        service_client = tinker.ServiceClient(display_name=f"lopjlb-news-impact-{dataset}-{split}")
        sampling_client = await service_client.create_sampling_client(base_model=model_id)
        renderer = Inkling2(effort=0)
        stop = renderer.stop()
        stop_list = stop if isinstance(stop, list) else None
        sem = asyncio.Semaphore(max(1, concurrency))
        write_lock = asyncio.Lock()

        with cache_path.open("a") as cache_handle:

            async def _sample_one(key: str, prompt: str) -> None:
                nonlocal sampled_live
                spans, parser = renderer.render_for_completion(
                    [chat.OpenAIMessage.from_openai_chat_dict({"role": "user", "content": prompt})]
                )
                model_input = token_spans_to_tinker_model_input(spans)
                n_prompt = model_input.length

                async with sem:
                    result = None
                    for attempt in range(6):
                        try:
                            result = await sampling_client.sample(
                                prompt=model_input,
                                num_samples=1,
                                sampling_params=tinker.types.SamplingParams(
                                    max_tokens=max_tokens,
                                    temperature=0,
                                    stop=stop_list,
                                ),
                            )
                            break
                        except Exception as exc:  # noqa: BLE001 - retry throttles/transient RPCs
                            if attempt == 5:
                                raise RuntimeError(f"Tinker sampling failed after 6 attempts: {exc}") from exc
                            delay = min(30.0, 1.5 * (2**attempt)) + random.uniform(0.0, 0.5)
                            await asyncio.sleep(delay)

                assert result is not None
                sequence = result.sequences[0]
                text = ""
                try:
                    parsed_result = parser.parse_tokens(sequence.tokens)
                    text_parts = [
                        msg.content.text
                        for msg in getattr(parsed_result, "messages", [])
                        if type(msg.content).__name__ == "Text" and hasattr(msg.content, "text")
                    ]
                    text = "\n".join(text_parts)
                except Exception:  # noqa: BLE001 - truncated streams hit ParseError on unterminated_content
                    text = ""
                if not text:
                    text = renderer.tokenizer.decode(sequence.tokens)
                entry = {
                    "key": key,
                    "model_id": model_id,
                    "max_tokens": max_tokens,
                    "stop_reason": str(sequence.stop_reason),
                    "prompt_tokens": n_prompt,
                    "completion_tokens": len(sequence.tokens),
                    "text": text,
                }
                async with write_lock:
                    cache_handle.write(json.dumps(entry) + "\n")
                    cache_handle.flush()
                    cached[key] = entry
                    sampled_live += 1

            await asyncio.gather(*(_sample_one(key, prompt) for key, prompt in unique_uncached.items()))

    predictions: list[dict | None] = []
    parse_ok = 0
    parse_failed = 0
    prompt_tokens_total = 0
    completion_tokens_total = 0
    stop_reasons: Counter[str] = Counter()

    for key, _ in row_items:
        entry = cached[key]
        prompt_tokens_total += int(entry.get("prompt_tokens", 0))
        completion_tokens_total += int(entry.get("completion_tokens", 0))
        stop_reasons[str(entry.get("stop_reason", "unknown"))] += 1
        parsed = parse_model_response(entry["text"], label_kind=dataset)
        if parsed is None:
            parse_failed += 1
        else:
            parse_ok += 1
        predictions.append(parsed)

    wall_seconds = round(time.monotonic() - started, 3)
    total = parse_ok + parse_failed
    return {
        "predictions": predictions,
        "parse_ok": parse_ok,
        "parse_failed": parse_failed,
        "parse_fail_rate": (parse_failed / total) if total else 0.0,
        "cache_hits": cache_hits,
        "sampled_live": sampled_live,
        "stop_reasons": dict(stop_reasons),
        "prompt_tokens": prompt_tokens_total,
        "completion_tokens": completion_tokens_total,
        "wall_seconds": wall_seconds,
    }

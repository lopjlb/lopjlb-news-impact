# Tinker Platform Engineering Notes

Technical notes from running `macro_v3` post-training, RLVR, and calibrated inference on Tinker (`tinker==0.42.0`, `tinker-cookbook==0.8.0`, `tml-renderers==0.5.0`, Python 3.12). Dates omitted where invariant; full experiment metrics live in [REPORT.md](REPORT.md).

---

## 1. Billing, `TrainingClient.forward()`, and Prefix Caching

- **`TrainingClient.forward()` bills at the full `training` token rate with zero prefix-cache discount.** Reconciling `tinker --format json billing usage` against `Qwen/Qwen3.5-9B` exact shifted token counts (`2*(291,893 - 493) + 9*(48,761 - 76) = 1,020,965` tokens × `$1.463/M` = `$1.4937` billed) verified this directly. Running 13-candidate early-stopping checks via `tc.forward()` on `small_dpo_nodate` cost `~$3.71` vs `~$0.74` for training itself; switching early-stopping evals to ephemeral `save_weights_and_get_sampling_client()` + `compute_logprobs` would capture cached sampling prefill (~50x cheaper on `Inkling-2`).
- **Observed `sampling_prefill` prefix-cache discounts:** **90% off on `Inkling-2`** (`$0.15 -> $0.015/M` Mini, `$0.30 -> $0.03/M` Small) and **80% off on `Qwen/Qwen3.5-9B`** (`$0.30 -> $0.06/M`).
- **CLI telemetry gaps:** `tinker auth status` reports `Tinker accessible: no` with HTTP 402 on a zero balance without distinguishing billing from invalid credentials, no CLI subcommand prints live prepaid cash balance (`tinker billing usage` lags real time by a few hours and emits `BrokenPipeError` when piped to `head` or a closing Python reader).

## 2. Tokenization and Renderers

- **Multi-token label odds bias on H200k (`Inkling2`):** `' up'`, `' down'`, `' flat'`, `' low'`, `' mid'`, and `' high'` are 1 token each, whereas `' up_big'` and `' down_big'` split into 3 tokens (`[' up', '_', 'big']`). Without value+terminator masking and a constant label-independent weight denominator, `format_weight=0.25` created an exact `4:1` odds distortion toward `*_big` (`gap NLL 1.913 -> 1.547` once fixed in [`train_sft.py`](../news_impact/train_sft.py)).
- **`Inkling2(effort=0)` model divergence:** `Inkling-2-Small(effort=0)` responded concisely without thinking in `~33` tokens (`0%` parse failures), whereas `Inkling-2-Mini(effort=0)` still opened `<|content_thinking|>` for `450-1024+` tokens (`53.5%` truncated at `max_tokens=1024`). Raising `effort=1` on `Small` truncated `492/493` STaR teacher rollouts at `max_tokens=256`.
- **`Qwen35.disable_thinking()` token boundary:** `Qwen35.render_for_completion()` ends with `<|im_start|>assistant\n<think>\n` even after `disable_thinking()`, whereas `render_for_sft()` inserts `\n</think>\n\n`. Appending `tok.encode("\n</think>\n\n", allowed_special="all")` restores exact token-ID alignment. On thinking-enabled `Qwen35` SFT, `render_for_sft()` sets `base_weight=0.0` on `<think>`, requiring token-string tracking (`cot_token_masks`) so interior thinking tokens are masked from visible-label weights.
- **Truncated streams, spans, and catalog access:** `parser.parse_tokens(sequence.tokens)` raises `ParseError: unterminated_content` when `stop_reason == "length"`; fall back to `tokenizer.decode`. `TokenSpan` omits `.tokens` (use `token_spans_to_tinker_model_input(spans).length`). Fetching `https://tinker-docs.thinkingmachines.ai/tinker/models.json` returns HTTP 403 for Python's default `urllib` User-Agent (pass an explicit `User-Agent`).

## 3. RL, Custom Loss Ergonomics, and Retries

- **`forward_backward_custom` and ephemeral snapshots:** Client-side PyTorch custom objectives (`differentiable_rps + reverse_kl`, cross-model distillation, and `compute_dpo_loss`) worked cleanly on first run alongside MoE telemetry (`e_frac_oversubscribed`, `e_max_violation`). `save_weights_and_get_sampling_client()` avoided storage clutter during RL.
- **Native `loss_fn="cispo"` input schema:** `tc.forward_backward(..., loss_fn="cispo")` accepts strictly `['advantages', 'logprobs', 'target_tokens']` and rejects `"mask"` produced by `tinker_cookbook.rl.data_processing.trajectory_to_data()`; mask prompt tokens with `advantages=0.0`.
- **Concurrent reference KL and adapter prefixing:** Switching `ref_sampler.compute_logprobs` from sequential loops to bounded `asyncio.gather` cut RL step latency ~3x (`~40s` Mini, `~55s` Small). Adapters trained with `<|message_model|><|content_text|>` prefilled leave Mini's default thinking trigger unchanged and truncate at `max_tokens=96` unless prefilled at inference (`prefill_text=True`).
- **Fail-fast retries & Async API:** Filter `RequestFailedError(category=User)` and non-retryable 4xx `APIStatusError` (`400/401/402/403/404/422`) out of RPC retries. Direct `await` on non-`*_async` `ServiceClient`/`RestClient` methods avoids `FutureWarning` and `AwaitableConcurrentFuture` incompatibilities.

## 4. Low-SNR Optimization Dynamics and Storage

- **Cookbook `get_lr` overfitting:** `hyperparam_utils.get_lr` (`5.4e-4` Mini, `4.275e-4` Small, `4.125e-4` Qwen3.5-9B) is tuned for high-SNR SFT and erased `TLT` ranking on `n=493` macro rows (`lr=4e-5` `+0.300` -> `lr=3e-4` `+0.171` -> `lr=5e-4` `+0.013`).
- **Logprob overconfidence vs verbalized probabilities:** Token-level `compute_logprobs` required `es_2023` temperatures `T=4.2-17.4` on `Inkling-2-Small` while hitting the `T=25.0` upper bound on `Inkling-2-Mini` `TLT`. Prompting for explicit probability vectors (`~72` tokens, single call, `13x` fewer RPCs) yielded calibrated `T=1.0` predictions trainable directly under `-RPS` CISPO RLVR.
- **Checkpoint footprint:** Observed `sampler_weights` sizes: `Qwen/Qwen3.5-9B` (`r=8`) `0.09 GB`; `Inkling-2-Mini` (`r=8/16/32`) `0.37 / 0.74 / 1.48 GB`; `Inkling-2-Small` (`r=8`) `4.17 GB`. Pruning superseded runs (`17 -> 3`) kept storage at `8.72 / 100 GB` (`$0.00` storage charge).

## 5. Packaging, Auth, Market Clocks, and Vendor Terms

- **Install & auth:** `tinker-cookbook==0.8.0` pulls `torch` + CUDA libraries (`~2 GB` class) even for client sampling-only workflows. `get_tokenizer()` raises `RuntimeError` on `Inkling-2` models (use `tml_renderers`). CLI auth requires pasting a key into `~/.tinker/credentials.json` (`0600`), and `:free` models still require a positive prepaid balance.
- **Data timestamps & dividend adjustment:** Naive FMP economic calendar timestamps are UTC across DST (`2026-09-11 12:30:00` and `2026-11-10 13:30:00` both map to `08:30 ET`), whereas `news/stock` `publishedDate` behaves as Eastern time (`~35m` lag vs article bylines), making lagged RTH news headlines unsuited for 5-minute return labels. Calendar records exhibit occasional mis-stamped pre-open RTH prints (`03:00-08:45 ET`, filtered via `preopen_reason`) and tag pre-2023 MoM CPI prints as `Medium`. Local daily equity/bond caches omit ex-dividend gap adjustments (`175` TLT ex-div days in 2012-2026); joining `dividends/{SYM}.json` reduced daily-vs-1min open-gap median discrepancy to `0.71 bps`.
- **Vendor terms & RSS rate limit:** Standard individual-tier Financial Modeling Prep and Massive market-data terms prohibit training/fine-tuning/evaluating AI models unless covered by a commercial/enterprise license. A single live GET test on `financialjuice.com/feed.ashx?xy=rss` returned HTTP 200 valid XML with `0` matching US `Actual` release prints in that rolling window, while an immediate follow-up returned HTTP `429` (stopped cleanly without retry).

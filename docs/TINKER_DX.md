# Tinker Platform Notes

Observations from `macro_v3` post-training, RLVR, and inference on Tinker (`tinker==0.42.0`, `tinker-cookbook==0.8.0`, `tml-renderers==0.5.0`, Python 3.12). Full benchmark results live in [REPORT.md](REPORT.md).

---

## 1. Billing, `TrainingClient.forward()`, and Prefix Caching

- **`TrainingClient.forward()` bills at the full `training` rate with no prefix-cache discount.** Reconciled `tinker --format json billing usage` against exact `Qwen/Qwen3.5-9B` shifted token counts:

$$2(291{,}893 - 493) + 9(48{,}761 - 76) = 1{,}020{,}965 \text{ tokens} \times \$1.463/\text{M} = \$1.4937$$

  Thirteen-candidate ES checks via `tc.forward()` on `small_dpo_nodate` cost `~$3.71` vs `~$0.74` for training; switching ES evals to `save_weights_and_get_sampling_client()` + `compute_logprobs` cuts ES cost ~50x on `Inkling-2`.
- **`sampling_prefill` cache discounts:** `90%` off on `Inkling-2` (`$0.15 -> $0.015/M` Mini, `$0.30 -> $0.03/M` Small) and `80%` off on `Qwen/Qwen3.5-9B` (`$0.30 -> $0.06/M`).
- **CLI gaps:** `tinker auth status` returns `Tinker accessible: no` on HTTP 402 zero balance without distinguishing billing from bad credentials; `tinker billing usage` lags live spend by hours, prints no prepaid cash balance, and raises `BrokenPipeError` when piped to `head` or a closing Python reader.

## 2. Tokenization & Renderers

- **H200k (`Inkling2`) label odds bias:** `' up'`, `' down'`, `' flat'`, `' low'`, `' mid'`, `' high'` are 1 token each; `' up_big'` and `' down_big'` split into 3 tokens (`[' up', '_', 'big']`). Uniform `format_weight=0.25` creates a `4:1` gradient bias toward `*_big` unless value+terminator tokens are masked (`label_token_mask`) with a constant denominator (`gap NLL 1.913 -> 1.547`, [`train_sft.py`](../news_impact/train_sft.py)).
- **`Inkling2(effort=0)` length divergence:** `Inkling-2-Small(effort=0)` answers in `~33` tokens (`0%` parse fail); `Inkling-2-Mini(effort=0)` still opens `<|content_thinking|>` for `450-1024+` tokens (`53.5%` truncated at `max_tokens=1024`). `Small(effort=1)` truncated `492/493` STaR rollouts at `max_tokens=256`.
- **`Qwen35.disable_thinking()` alignment:** `render_for_completion()` still emits `<|im_start|>assistant\n<think>\n` after `disable_thinking()`, while `render_for_sft()` inserts `\n</think>\n\n`; append `tok.encode("\n</think>\n\n", allowed_special="all")` at inference. For thinking-enabled `Qwen35` SFT, `render_for_sft()` sets `base_weight=0.0` on `<think>`, requiring token-string tracking (`cot_token_masks`) to avoid overwriting interior thinking weights.
- **Truncated streams, spans, and catalog:** `parser.parse_tokens()` raises `ParseError: unterminated_content` when `stop_reason == "length"` (fall back to `tokenizer.decode`). `TokenSpan` lacks `.tokens` (`token_spans_to_tinker_model_input(spans).length`). Fetching `tinker-docs.thinkingmachines.ai/tinker/models.json` returns HTTP 403 without a custom `User-Agent`.

## 3. RL, Custom Losses, and Retries

- **Client-side PyTorch objectives:** `forward_backward_custom` executed differentiable `RPS + reverse KL`, forward-KL distillation, and ordinal DPO on first attempt alongside MoE stats (`e_frac_oversubscribed`, `e_max_violation`). `save_weights_and_get_sampling_client()` avoided RL checkpoint bloat.
- **`loss_fn="cispo"` schema:** Accepts only `['advantages', 'logprobs', 'target_tokens']` and rejects the `"mask"` key emitted by `trajectory_to_data()`; zero out `advantages` on prompt tokens instead.
- **Concurrency & adapter prefixing:** Bounded `asyncio.gather` on `ref_sampler.compute_logprobs` cut RL step latency ~3x (`~40s` Mini, `~55s` Small). Adapters trained with `<|message_model|><|content_text|>` prefilled leave Mini's default thinking trigger intact and truncate at `max_tokens=96` unless prefilled at inference (`prefill_text=True`).
- **Retries & async:** Exclude `RequestFailedError(category=User)` and 4xx `APIStatusError` (`400/401/402/403/404/422`) from retries; `await` non-`*_async` `ServiceClient`/`RestClient` calls directly to avoid `FutureWarning`.

## 4. Low-SNR Optimization & Storage

- **`get_lr` overfitting:** `hyperparam_utils.get_lr` (`5.4e-4` Mini, `4.275e-4` Small, `4.125e-4` Qwen3.5-9B) erased `TLT` ranking on `n=493` macro rows (`lr=4e-5`: `+0.300`, `3e-4`: `+0.171`, `5e-4`: `+0.013`). STaR CoT ($1/n_{\text{think}}$ fixed with `think_close_weight=1.0`) still truncated `10/10` at `max_tokens=384` after 16 steps (`lr=5e-5`).
- **Logprob temperature vs probability vectors:** Token `compute_logprobs` needed $T \in [4.2, 17.4]$ on `Small` and hit the `T=25.0` ceiling on `Mini` `TLT`. Prompting for explicit 3-line probability vectors (`~72` tokens, single call, `13x` fewer RPCs) produced $T=1.0$ calibration trainable directly under $-\text{RPS}$ CISPO RLVR.
- **Checkpoint sizes:** `Qwen/Qwen3.5-9B` (`r=8`) `0.09 GB`; `Inkling-2-Mini` (`r=8/16/32`) `0.37 / 0.74 / 1.48 GB`; `Inkling-2-Small` (`r=8`) `4.17 GB`. Pruning (`17 -> 3`) holds storage at `8.72 / 100 GB` (`$0.00`).

## 5. Packaging, Market Clocks, and Vendor Terms

- **Install & auth:** `tinker-cookbook==0.8.0` pulls `torch` + CUDA (`~2 GB`+) even for sampling-only scripts; `get_tokenizer()` raises `RuntimeError` on `Inkling-2` (use `tml_renderers`). CLI auth reads `~/.tinker/credentials.json` (`0600`); `:free` models still require a positive prepaid balance.
- **Calendar & dividend alignment:** FMP calendar timestamps are naive UTC across DST (`12:30` summer and `13:30` winter both map to `08:30` ET), whereas `news/stock` `publishedDate` behaves as ET (`~35m` byline lag). Calendar filtering removes mis-stamped RTH prints (`03:00-08:45` ET via `preopen_reason`) and handles pre-2023 `Medium` CPI tags. Joining `dividends/{SYM}.json` (`175` TLT ex-div days in `2012-2026`) cut daily-vs-1m open-gap median error to `0.71 bps`.
- **Vendor terms & live RSS:** Individual-tier FMP and Massive terms prohibit AI training and evaluation without a commercial license. A live `financialjuice.com/feed.ashx?xy=rss` GET returned HTTP 200 valid XML (`0` US `Actual` items in that window), followed by HTTP `429` on an immediate retry.

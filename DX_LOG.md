# Tinker DX log

What broke, what was confusing, and what the docs did not say. Dates are America/Los_Angeles.

## 2026-12-06 — install

Pinned `tinker==0.42.0` and `tinker-cookbook==0.8.0` on Python 3.12.14. `uv add` resolved and installed both. Torch came in as a cookbook dependency (~2 GB class of packages). A sampling smoke test does not need torch locally. That install is heavier than the quickstart implies.

`models.json` still lists `thinkingmachines/Inkling-2-Mini:peft:65536:free` at $0 prefill/sample/train, and `Qwen/Qwen3.5-9B` with no retirement date. `Qwen/Qwen3.5-9B-Base` and first-gen `thinkingmachines/Inkling` still show `retirement_date` 2026-12-14.

## 2026-12-06 — auth

A browser login at https://tinker.thinkingmachines.ai/ does not authenticate the CLI or the SDK. `tinker auth login` only accepts an API key pasted from `/keys?new_key=true`. There is no device-code or "use my current browser session" flow. Credentials, once pasted, go to `~/.tinker/credentials.json`, outside the repo.

The free tier still requires a positive prepaid balance. `tinker billing usage` reports hourly estimates, not the cash balance, so the balance check is the billing page or a failed sample.

## 2026-12-06 — vendor terms for training

Checked before any training pull.

FMP Terms of Service, AI Use Policy, effective 2026-11-17, individual / personal-use plans: "You may not use FMP Data or the Services, directly or indirectly, to train, fine-tune, pre-train, develop, benchmark, evaluate, calibrate, or otherwise develop or improve any artificial intelligence or machine learning model, dataset, or system." A later section allows some personal AI analysis and then says that section does not permit training. Source: https://site.financialmodelingprep.com/terms-of-service

The NUC client docstring claims an Ultimate plan. That claim is unverified, and Ultimate is still an individual plan unless a separate enterprise agreement exists. Two probe calls are a depth check, not a training set. No historical pull until the account terms allow training.

Massive (formerly Polygon), Market Data Terms, updated 2026-11-03: you may not "use Information to train, fine-tune or distill an artificial-intelligence or machine-learning model unless expressly permitted." Business terms say the same unless the order form allows it. Source: https://massive.com/legal/market-data-terms-of-service

Massive Starter at $29 does not, by itself, allow this fine-tune. Not recommended until an order form says training is allowed. News endpoint itself is `GET /v2/reference/news`, `published_utc` as RFC3339 UTC. https://massive.com/docs/rest/stocks/news

## 2026-12-06 — login and balance

Website login does not fill the CLI. `tinker auth login` only stores a pasted key. The console "Copy key" button, clicked while Chrome was in the background, left the macOS pasteboard empty, so the paste path failed until the key text was read off the dialog. The key is stored for the signed-in personal org. The secret is only in `~/.tinker/credentials.json`, which is outside this repo.

`tinker auth status` then printed `Tinker accessible: no` with HTTP 402. The wording sounds like a bad credential. The body says the balance blocks access. Console balance page: remaining credit `$0.00`, due this month `$0.00`, checkpoint storage 0 GB and 0 of 100. There is no CLI command that prints the cash balance. `tinker billing usage` is an hourly estimate, and it was not called because the account cannot spend.

`scripts/smoke_sample.py` died in `create_sampling_client` with `tinker.BillingError` 402, before `sample()`. Same URL: https://tinker.thinkingmachines.ai/billing/balance. No tokens were sent. Free-tier rates are $0, and a $0 balance still blocks the call.

## 2026-12-06 — FMP news probe (two calls)

Both returned HTTP 200. Summary is in `probe-out/fmp_news_probe.json` (gitignored). The script and the JSON were removed from the NUC `/tmp`.

`news/stock` for SPY, `from=2021-01-01`, `to=2021-01-31`, `page=0`, `limit=250`: 120 items, 29 distinct days, 1 to 12 items per day. Earliest `2021-01-02 02:15:03`, latest `2021-01-31 12:26:41`. The month was not truncated (120 < 250). Fields: `image`, `publishedDate`, `publisher`, `site`, `symbol`, `text`, `title`, `url`. `publishedDate` is `YYYY-MM-DD HH:MM:SS` with no offset.

`news/general-latest` with `page=0`, `from=2021-01-01`, `limit=20`: 20 items, all on `2026-12-06`. The `from` parameter was ignored. This endpoint is not a history API. The NUC client's `get_general_news` already only requests page 0.

Clock check, one article, no extra FMP call. Fox Business byline for https://www.foxbusiness.com/politics/trump-calls-giant-cut-federal-interest-rate-time-essence is December 6, 2026 12:37pm EST. FMP `publishedDate` for that URL is `2026-12-06 13:12:02`. UTC would be `17:37`. The stamp is 35 minutes after the byline, so it is not the byline converted to UTC. The lopjlb client treats `publishedDate` as UTC. That assumption is wrong for this row. One row is not a CPI check. Do not label +5 minute moves off this clock until a known 08:30 ET release is compared.

Recommendation from these two calls: FMP stock news reaches at least 2021-01-02 for SPY, at about four SPY-tagged items a day in that month. That is a thin headline set, not a macro firehose, and the clock is not safe for a 5-minute label. `general-latest` cannot backfill. Massive would give an explicit UTC timestamp, and its standard terms still forbid training. Do not buy Starter on this evidence.

## 2026-12-06 — smoke sample after a $50 top-up

`tinker auth status` flipped to `Tinker accessible: yes` as soon as the balance was above zero. No CLI command shows the new cash balance.

The quickstart's `sampling_client.get_tokenizer()` plus `apply_chat_template` does not work for Inkling. It raises `RuntimeError: Thinking Machines models do not support get_tokenizer` and points at `tml-renderers`. `create_sampling_client` had already succeeded, so the failure is local, after the billable call is accepted.

Working path: `tml_renderers.renderers.Inkling2`, `render_for_completion` on an OpenAI-shaped user message, `token_spans_to_tinker_model_input`, then `sample`. `Inkling2()` does not request thinking. `Inkling2(effort=0)` adds a system line, `Thinking effort level: 0`. The model still opened `<|content_thinking|>` before the answer. `effort` does not turn thinking off.

One completed sample on `thinkingmachines/Inkling-2-Mini:peft:65536:free`: `stop_reason=stop`, 40 completion tokens, visible answer `ok`. Prompt asked for that single word. Rates for this model are $0 prefill and $0 sample. The earlier 16-token and 32-token attempts stopped on `length` inside the thinking trace and produced no answer. Budget 64 tokens for this prompt.

`tinker billing usage` for `2026-12-06T20:00:00Z` to `2026-12-06T23:00:00Z` printed an empty table. The docs say usage lags real time by a few hours, so this does not show the charge. It also does not show the prepaid balance.

## 2026-12-06 — labels

Proceeded with the historical pull on instruction after the terms warning. The files stay local. The individual-plan training prohibition is unchanged, and nothing here is published.

FMP pull: 76 calls, 0 errors. 6,202 SPY headlines from `2024-01-01 06:34:23` through `2026-11-30 18:26:37`. 13,174 US calendar rows. 35 news months needed 4 extra pages; none hit the 8-page cap. 37 calendar chunks.

Calendar clock holds across daylight saving time. High-impact CPI is `2026-09-11 12:30:00` and `2026-11-10 13:30:00`. Both are 08:30 America/New_York, so the naive calendar timestamp is UTC. News `publishedDate` is still read as Eastern. Under that reading, headline hours peak at 08:00-10:00 ET. Reading the same strings as UTC piles them at 03:00-06:00 ET, which is a worse match for a US cash-session feed. The Fox row remains 35 minutes after its byline.

SPY 1-minute extract: 269,772 bars, 695 sessions, `2024-01-02` through `2026-11-30`. The first bar of the session is 09:30 ET and the last is 15:59 ET, so `bar_ts_utc` is the bar start. QQQ 1-minute bars exist for 66 sessions starting `2026-07-06`. Seven SPY sessions are half days and were skipped.

Labeled set is RTH only, and only when the +60 minute close is still inside 16:00 ET. That drops the 08:30 ET releases (563 high-impact events, including CPI and payrolls). The 331 scheduled rows that remain are mostly FOMC and mid-morning PMIs. A next-open gap label for the 08:30 prints is not built.

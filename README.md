# LOPJLB News Impact

Research signal only. A headline or economic release goes in. The model returns a direction, a move-size bucket, a 30-minute realized-volatility bucket, a confidence, and a one-line rationale for SPY at +5, +30, and +60 minutes. Nothing here is investment advice, and nothing here places an order.

This repository is the code and the notes. Headlines, bars, JSONL labels, and credentials are not in git. Vendor terms do not allow publishing that data, and they restrict using it to train a model. See `DX_LOG.md`.

The next research step is a next-open label for the 8:30am Eastern releases (CPI, payrolls). Those prints are not in the current RTH set. Baselines come after that label exists.

Step 6 demo will be a CLI. A Streamlit app can wait until the checkpoint is worth clicking through.

## Setup

```bash
cd ~/lopjlb-news-impact
uv sync
uv run tinker auth login
uv run tinker auth status
uv run tinker auth whoami
```

`tinker auth login` does not reuse the browser session. It prints a console URL, and you paste a new API key. The key is stored in `~/.tinker/credentials.json`.

A `$0.00` balance makes `tinker auth status` and `create_sampling_client` return HTTP 402. The CLI does not print the cash balance. Check https://tinker.thinkingmachines.ai/billing/balance. After the account has credit, the free-tier smoke sample below is the access check.

Free-tier smoke sample (Inkling 2 Mini, $0 train/sample/prefill, still needs a positive prepaid balance):

```bash
uv run python scripts/smoke_sample.py
```

Usage for the last two UTC hours, estimates only:

```bash
uv run tinker billing usage 2026-12-06T18:00:00Z 2026-12-06T21:00:00Z
```

## Labels

The NUC extract and the FMP pull write only under `/tmp`, then the files are copied into `data/raw/` and deleted on the NUC. `data/` is gitignored.

```bash
scp scripts/extract_bars.py scripts/pull_fmp.py lopjlb:/tmp/
ssh lopjlb '/home/pierre/lopjlb/.venv/bin/python /tmp/extract_bars.py'
ssh lopjlb '/home/pierre/lopjlb/.venv/bin/python /tmp/pull_fmp.py'
uv run python -m unittest tests.test_leakage
uv run python -m news_impact.build
```

`data/labels/{train,val,test}.jsonl` is the time split. The user message has the headline, the prior 30-minute SPY return, and the release surprise when there is one. The assistant message is the bucket label. No price from after the headline is in the prompt.

## Data rules

Raw headlines, Parquet, JSONL, databases, adapters, and keys stay out of git. See `.gitignore`.

The NUC checkout is read-only. Extract scripts write only under `/tmp`, the result is copied here, then the `/tmp` file is deleted.

## Vendor terms

FMP's individual-plan AI Use Policy (effective 2026-11-17) prohibits using FMP data to train, fine-tune, or evaluate a model. Massive's market-data terms prohibit the same unless an order form allows it. See `DX_LOG.md`. Do not build a training set from either feed until the account terms allow it.

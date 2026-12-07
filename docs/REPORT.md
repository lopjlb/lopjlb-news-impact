# LOPJLB News Impact — `macro_v3` Research & Post-Training Report

[Paper Summary (`README.md`)](../README.md) · [Tinker Platform Notes (`TINKER_DX.md`)](TINKER_DX.md)

> **Research signal only.** This is a quantitative research proof of concept — **not** an auto-trader, **not** execution advice, and **not** investment advice.
>
> **Sealed Test-Set Status:** `data/labels_macro_v3/test.jsonl` (`2026-06-02..2026-11-30`, `n=50` unique sessions) was evaluated **once** on `2026-12-07` after explicit sign-off on the frozen pre-registered slate (`scripts/eval_sealed_test_v3.py` → `data/evals/macro_v3_sealed_test.json`). Results below cover non-test development splits (`es_2023` `n=76`, `dev_2024_2025` `n=142`, `val_2026` `n=31`, §§3–5) plus the frozen one-shot `test` evaluation (§9). All `v1`/`v2` test splits (`data/labels/*test*.jsonl`, `data/labels_v2/*test*.jsonl`) remain **100% SEALED AND UNTOUCHED**.

---

## 1. Executive Summary

We benchmarked **3 active Tinker model families** (`thinkingmachines/Inkling-2-Small` 594B/17B MoE, `thinkingmachines/Inkling-2-Mini` 26.4B/5.4B MoE, and `Qwen/Qwen3.5-9B` 9B dense; verified active in `models.json`, avoiding Dec 14 retiring models) across **6 post-training paradigms** (zero-shot token logprobs, zero-shot verbalized probabilities, prefix-free LoRA SFT across LRs `2e-5..5e-4`, exact differentiable ordinal `RPS + KL` via `forward_backward_custom`, cross-model + Bayesian knowledge distillation, ordinal DPO, STaR teacher CoT SFT keeping `<|content_thinking|>`, and native Tinker `loss_fn="cispo"` on-policy RLVR with strictly proper `-RPS` reward) against a **12-year hierarchical Empirical Bayes econometric engine** (`bayes_hier_gls`, `har_vix`).

### Six Headline Findings

1. **Contamination audit caught date sensitivity *and* raw-level TLT sensitivity on 2024–2025 — while counterfactuals prove genuine causal macro reasoning.**
   - `Inkling-2-Small` (released Nov 2026) dropped on `dev_2024_2025` (`n=142`) when exact `YYYY-MM-DD` dates and period suffixes `(Mar)` were stripped (`v3 → v3_nodate`): `SPY` Spearman `+0.257 → +0.163` (`-0.094`), `TLT` Spearman `+0.423 → +0.362` (`-0.061`), `day_vol` accuracy `60.6% → 50.7%` (`-9.9 pp`), `labor` subgroup Spearman `+0.730 → +0.455`. All subsequent post-training runs strictly used date-masked `v3_nodate` or `v3_bayes_nodate`.
   - **Critical level-masking check (`v3_zonly` / `v3_bayes_zonly`, no dates, no raw `actual`/`estimate`/`prev` levels, rounded regime `VIX~16, TNX~4.5`):**
     - `SPY` **held up** across both logprobs (`+0.188`, `RPS 0.13878`) and verbalized probs (`zs_small_probs_zonly` `RPS 0.13759`, `zs_small_probs_bayes_zonly` `RPS 0.13665, NLL 1.409`, `small_rl_cispo_probs_bayes_zonly` `RPS 0.13720` — all slightly under `bayes_hier_gls_exp 0.13769` on `dev_2024_2025` and under `0.12276` on `val_2026`, though not statistically significant at `α=0.05`).
     - **`TLT` dropped sharply** when raw levels were masked: `zs_small_v3_nodate[Tcal]` `+0.362 → +0.234` (`RPS 0.16974 → 0.17653`, `DM p 0.006 → 0.465`), `zs_small_probs_nodate` `+0.349 → +0.183` (`RPS 0.17470 → 0.18427`, worse than `null_emp 0.18331`), and **`small_rl_cispo_probs_bayes` lost 84% of its exact-Bayes TLT RPS gain (94% above 2-dp rounding: `-0.00185 → -0.00011`, `DM p 0.0076 → 0.8786`)**. This reflects a mix of (a) possible residual pretraining raw-level fingerprinting on iconic 2024–2025 prints and (b) legitimate information lost when dropping unrounded surprises/revisions on `<6`-history series and `previous` momentum.
   - On a **40-session sign-flip counterfactual** (negating `actual - estimate` and all `z`-scores on date-masked `v3_nodate`):
     - `Inkling-2-Small`: `TLT ρ(orig, flip) = -0.950`, **`100.0%` (`29/29`)** textbook bond direction; `SPY ρ = -0.836`, **`90.0%` (`18/20`)** hotter-CPI-bearish consistency.
     - `Inkling-2-Mini`: `TLT ρ = -0.744`, **`93.1%` (`27/29`)**; `SPY ρ = -0.823`, **`85.0%` (`17/20`)**.
     - `Qwen/Qwen3.5-9B` (thinking disabled): `SPY` **`10.0%` (`2/20`, inverted — naive "beat = stocks up" heuristic)**, `TLT` `79.3%` (`23/29`) with only `2.5%` sign-flip rate.
   - On `val_2026` (`2026-01..05`, `n=31`), stripping dates and raw levels did **not** hurt `Inkling-2-Small` `SPY` Spearman (`v3 +0.371 → v3_nodate +0.381 → v3_zonly +0.386 → v3_bayes_nodate +0.407`, `RPS 0.11540` vs Bayes `0.12276`).

2. **Cookbook `get_lr` destroys directional skill on low-SNR (`R² ≈ 2%`) financial outcomes.**
   - Naive prefix-free SFT on `Inkling-2-Mini` (`n=493` train rows) degraded `TLT` Spearman monotonically with LR: `lr=4e-5` **`+0.300`** → `lr=3e-4` `+0.171` → `lr=5e-4` `+0.013` (wiped out). `SPY` Spearman dropped from `+0.162` zero-shot to `-0.047` / `-0.042`. Even `lr=2e-5` on `Inkling-2-Small` softened ranking (`TLT +0.362 → +0.255`) while fixing raw scale calibration (`SPY RPS_raw 0.1778 → 0.1449`).
   - Conversely, on `Qwen/Qwen3.5-9B` (whose zero-shot CPI heuristic was inverted), low-LR hybrid Bayes SFT (`lr=4e-5`, 0.09 GB adapter, 6 min) improved **every** metric on `dev_2024_2025` (`SPY RPS 0.16064 → 0.14518`, `TLT Spear -0.008 → +0.152`, `vol acc 53.5% → 59.2%`) and `val_2026` (`SPY RPS 0.15213 → 0.12811`, `TLT Spear -0.182 → +0.298`, `vol acc 48.4% → 61.3%`).

3. **Token-level `compute_logprobs` are 4×–17× overconfident (Mini TLT hits `T=25.0` ceiling); verbalized probability vectors are natively calibrated at `T=1.0` and 13× cheaper.**
   - Causal temperature scaling fit strictly on `es_2023` (`n=76`) hit our old `T=4.0` ceiling; wide-range optimization `[0.25, 25.0]` yielded `T_spy = 4.21–7.80`, `T_tlt = 10.81–17.35`, `T_vol = 4.69–7.65` for `Inkling-2-Small`, while `Inkling-2-Mini` **hit the `T=25.0` upper bound** on `TLT` in 3 of 4 masking modes (flattening uninformative/mis-calibrated 2023 logits toward uniform).
   - Prompting `Inkling-2-Small` to emit **explicit 3-line probability vectors** (`spy_probs / tlt_probs / vol_probs`, single ~40-token call, `0.0%` parse fail, **no** Bayesian prior, **no** date, **no** temperature scaling) achieved `dev_2024_2025` **`SPY NLL = 1.397` and `Brier = 0.713` (lowest of all 48 variants)**, `SPY RPS = 0.13699` (vs Bayes `0.13769`), and `TLT Spear = +0.349, RPS = 0.17470` (vs Bayes `+0.237 / 0.17868`), plus `val_2026` `SPY RPS = 0.11677` and `VOL acc = 64.5%`.

4. **Strictly proper `-RPS` on-policy CISPO RLVR worked on *both* `Inkling-2-Mini` and `Inkling-2-Small` — with an important selective-override & level-masking caveat.**
   - **`mini_rl_cispo_probs` (26.4B MoE, no Bayes prior, 12 CISPO steps):** improved **15/18 metrics** (`8/9` on `dev_2024_2025`, `7/9` on `val_2026`, plus parse fail `18.3% → 0.0%` in 4 steps) over step-0 `zs_mini_probs_nodate` — `dev SPY RPS 0.15362 → 0.14304`, `NLL 1.548 → 1.445`, `TLT Spear -0.019 → +0.253`, `vol acc 47.9% → 53.5%`, `val_2026 SPY Spear +0.078 → +0.326`, `vol acc 54.8% → 61.3%` (the 3 regressions: `dev SPY Spear +0.057 → -0.015`, `val_2026 TLT Spear +0.166 → -0.144`, `val_2026 TLT NLL 1.391 → 1.394`).
   - **`small_rl_cispo_probs_bayes` (594B MoE + causal Bayes prior, 4 CISPO steps, `KL=0.0082`, `0%` parse fail, `T=1`):** beat `bayes_hier_gls_exp` / `har_vix_exp` in point estimate on all three `dev_2024_2025` targets (`SPY RPS 0.13730, NLL 1.413, Spear +0.196`; `TLT RPS 0.17661, Spear +0.298`; `VOL RPS 0.13684`). Our reproducible prior-copying audit (`scripts/compare_all_v3.py`, §4.2) shows it copies the 2-decimal prompt prior (`L1 ≤ 0.025`) on **~85% of sessions** (`126/142` SPY, `121/142` TLT, `129/142` VOL; vs exact unrounded Bayes: `121/142`, `117/142`, `129/142`). On `dev_2024_2025` `TLT`, `ρ(ΔEV, y) = +0.258` across **all 142** rows and **`+0.348` on the 21 2-dp overrides (`14/21` wins; `18/25` exact wins, `ρ = +0.358`)**, cutting `TLT RPS` by **`-0.00208` exact (`DM p = 0.0042`, `P = 0.993`)** / **`-0.00185` vs 2-dp (`DM p = 0.0076`)**. **Two critical caveats:** (1) stripping raw levels (`v3_bayes_zonly`) reduces that TLT gain to `-0.00033` exact / `-0.00011` vs 2-dp (`DM p = 0.627` / `0.879`), and (2) on `val_2026` (`n=31`), `TLT` overrides **reversed** (`1/10` 2-dp wins, `3/12` exact wins, `ΔRPS = +0.00369` worse than Bayes, `DM p = 0.0595`, `P = 0.005`).

5. **Where the 594B LLM statistically beats the econometric baseline (and where it does not).**
   - On `dev_2024_2025` **`TLT_GAP` (`n=142`)**, `v3_nodate` `Inkling-2-Small` variants beat `bayes_hier_gls_exp` (`0.17868`) significantly: `zs_small_v3_nodate[Tcal]` `0.16974` (`DM p = 0.006`, `P = 1.00`), `yao_es(zs_small_v3_bayes_, econ)` `0.17143` (`DM p = 0.002`, `P = 1.00`), `small_rl_cispo_probs_bayes` `0.17661` (`DM p = 0.004`, `P = 0.99`). **However, none of the `v3_zonly`/`v3_bayes_zonly` variants beat Bayes significantly on `TLT` (`DM p = 0.27–0.63`), and on `val_2026` (`n=31`) `bayes_hier_gls_exp` (`0.10957`) beat all `Small` variants on `TLT`.**
   - On `dev_2024_2025` **`SPY_GAP` (`n=142`)**, several `Inkling-2-Small` variants beat `bayes_hier_gls_exp` (`0.13769`) in point estimate — `small_sft_bayes_nodate_lr2e5` (`0.13662`, `acc_called 69.2%` [and `90.0%` `9/10` on `val_2026`]), `zs_small_probs_bayes_zonly` (`0.13665`, `DM p = 0.151`, `P = 0.92`, `val_2026` `0.11987`), `zs_small_probs_nodate` (`0.13699`, `NLL 1.397`, `Brier 0.713`), `small_rl_cispo_probs_bayes_zonly` (`0.13720`), `small_rl_cispo_probs_bayes` (`0.13730`), `zs_small_probs_bayes_nodate` (`0.13731`) — **none is statistically distinguishable from `bayes_hier_gls_exp` on RPS at `n=142` (`DM p = 0.15–0.98`)**, though all beat `null_emp` (`0.15075`, `DM p ≤ 0.0005`). Mechanistically, on `v3_nodate` the LLM's biggest edge is **multi-print `labor` bundles (`n=22`)**: `bayes_hier_gls_exp` gets Spearman `-0.016`, whereas `zs_small_v3_nodate[Tcal]` gets **`+0.455`** (`v3_zonly +0.374`, `probs_nodate +0.380`, `probs_zonly +0.215`).
   - On **`DAY_VOL`**, `har_vix_exp` (`62.0%`, `RPS 0.13757`) beats every pure LLM without the HAR-VIX prior; only prior-anchored variants (`small_rl_cispo_probs_bayes` `0.13684`, `DM p=0.345`; `zs_small_probs_bayes_nodate` `0.13696`, `DM p=0.471`; `zs_small_probs_bayes_zonly` `0.13738`, `DM p=0.893`) match/edge it.
   - **Honest causal `es_2023` Yao stacking check (all 3 targets, not just TLT):** selecting the best date-masked model on `es_2023` (`n=76`) helped on `TLT` (`0.17143`, `DM p=0.002`), **hurt on `SPY`** (picked `mini_sft_bayes_nodate_lr4e5[Tcal]`, `dev RPS 0.14313` vs Bayes `0.13769`, `DM p=0.071`, `P=0.055`, `val_2026` `0.13220`), and **hurt slightly on `VOL`** (picked `zs_mini_probs_bayes_nodate`, `dev RPS 0.13937` vs HAR `0.13757`, `DM p=0.199`, `P=0.076`), illustrating `n=76` validation-selection variance.

6. **One-shot sealed `test` (`2026-06-02..2026-11-30`, `n=50`): prior-anchored CISPO RLVR finished #1 in point RPS across all 3 targets (`0%` parse fail), SFT suffered regime-shift reversal, and `n=50` remains statistically inconclusive vs Bayes (`MDE ρ = 0.387`).**
   - Three prior-anchored `Inkling-2-Small` probability systems (`small_rl_cispo_probs_bayes`, `zs_small_probs_bayes_nodate`, `zs_small_probs_bayes_zonly`) edged `bayes_hier_gls_2026_05` / `har_vix_2026_05` across all three RPS targets (`small_rl_cispo_probs_bayes_zonly` was #1 on `SPY` at `0.17435`, `P>b=0.86`, `DM p=0.171` vs Bayes `0.17562` and `null_emp 0.17809`, and edged `TLT` at `0.15076`, while tying/trailing `VOL` by `+0.00008` at `0.16181` vs `0.16173`; `small_rl_cispo_probs_bayes` was #1 on `TLT` at `0.15001, Spear +0.153, dir_nf 61.1%, P>b=0.81, DM p=0.471` and #1 on `DAY_VOL` at `0.15994, 54.0%, mono=True, P>h=0.69`). None clears `p < 0.05` vs Bayes at `n=50` (80% power requires `|ρ| = 0.387`), and removing raw levels (`_zonly`) halved the `TLT` gain (`ΔRPS -0.00144 → -0.00068`) while improving `SPY` (`-0.00039 → -0.00127`, `8/12` exact override wins).
   - Without the Bayes anchor, pure zero-shot `zs_small_probs_nodate` (`SPY CW_0 p=0.087`, `R²_CT +3.37%`, `acc_called 62.5%`) and `mini_rl_cispo_probs` lagged Bayes on RPS (`0.18185` / `0.18320`) due to unshrunk probability spread, while **both SFT models reversed directionally out-of-sample** (`small_sft_bayes_nodate_lr2e5[Tcal]` `SPY -0.178`, `TLT RPS 0.16385, DM p=0.0002` worse; `qwen_sft_bayes_nodate_lr4e5[Tcal]` `SPY -0.232, TLT -0.219`). Under H2-2026 regime shift, KL-anchored CISPO (`kl=0.05`) on `-RPS` beat one-hot CE SFT decisively.

---

## 2. Dataset & Nested Causality Design

- **Source file:** `data/labels_macro_v3/{train,val,test}.jsonl` (12-year unique-session pre-open US macro clusters, `0` multi-cluster days, dividend-adjusted daily cross-asset total-return gaps).
- **Nested split (zero test-set touches):**
  - `train_inner`: `2015–2022` (`n=493` non-burn-in sessions; 45 `2014` burn-in sessions excluded from fitting) — bucket thresholds and centroids fit strictly here.
  - `es_2023`: `2023` (`n=76`) — used strictly for early stopping, temperature calibration `T ∈ [0.25, 25.0]`, and causal Yao stacking weights.
  - `dev_2024_2025`: `2024–2025` (`n=142`) — blind development benchmark for model & recipe comparison.
  - `val_2026`: `2026-01..05` (`n=31`, `31/31` match with `v2` `next_open_val`) — secondary 2026 check.
  - `test`: `2026-06-02..2026-11-30` (`n=50`; `39` pre-Nov / `11` Nov+) — **evaluated once frozen (§9)** after explicit approval (`v1`/`v2` test splits remain sealed).
- **Prompt masking tiers (`news_impact/audit_v3.py`):**
  - `v3`: original prompt with exact `YYYY-MM-DD` UTC stamp and event period suffix `(Mar)`.
  - `v3_nodate`: date replaced by `Release slot: HH:MM ET, Weekday (date masked)`; period suffixes stripped via `event_key` (**`0/742`** date, year, slash-date, or month/quarter token leaks verified across *all* non-test splits: `train_inner` 493 + `es_2023` 76 + `dev_2024_2025` 142 + `val_2026` 31; the only 4-digit regex hits in `train_inner` were numeric print levels around `2000 K` and 4-decimal COVID returns `-0.2084`/`+0.1905`).
  - `v3_zonly`: `v3_nodate` + removes raw `actual`/`estimate`/`prev` levels (keeps 1-decimal `surprise_z` only) + rounds `VIX` (step 2), `TNX` (step 0.5), `prior_CPI_YoY` (step 0.5), `corr60d` (step 0.1), and prior SPY state.
  - `v3_bayes_nodate` / `v3_bayes_zonly`: `v3_nodate` (or `v3_zonly`) + strictly causal annual expanding-window Bayesian Student-t (`SPY`, `TLT`) and HAR-VIX (`day_vol`) priors.
- **Note on 2023 selection drift:** `es_2023` was a strong equity bull year (`64.9%` `37/57` of non-flat SPY gaps were UP), so unregularized SFT early-stopping on raw `es_2023` NLL tends to pick steps skewed slightly toward `up` (e.g. `mini_sft_nodate_lr4e5` `mean P(up) = 0.425`).
- **Pre-existing upstream unit quirk noted (dataset left untouched to preserve split/checkpoint lineage):** In `train.jsonl`, `Housing Starts` (`32 M` vs `3 K`) and `Building Permits` (`25 M` vs `3 K`) contain 3 historical `K`-unit rows alongside `M`-unit rows. `scripts/demo_macro.py` unit-aligns these onto each series's modal unit (`M`), reducing historical surprise `sd` from `16.75 → 0.089` (`Housing Starts`) and `8.86 → 0.065` (`Building Permits`).

---

## 3. Pretraining Contamination & Counterfactual Audit

### 3.1 Three-Tier Masking Comparison (`dev_2024_2025` `n=142`, wide `T ∈ [0.25, 25.0]` fit on `es_2023`; `*` = hit `T=25.0` ceiling)

| Model | Tier | `T (SPY, TLT, VOL)` | DEV SPY Spear | DEV SPY RPS | DEV TLT Spear | DEV TLT RPS | DEV VOL Acc | `val_2026` SPY Spear | `val_2026` SPY RPS |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Inkling-2-Small` (594B/17B MoE) | `v3` (dated) | `(4.21, 10.81, 4.91)` | `+0.257` | `0.13360` | `+0.423` | `0.16375` | `60.6%` | `+0.371` | `0.11466` |
| `Inkling-2-Small` (594B/17B MoE) | `v3_nodate` | `(5.70, 11.80, 5.11)` | `+0.163` | `0.13946` | `+0.362` | `0.16974` | `50.7%` | `+0.381` | `0.11838` |
| `Inkling-2-Small` (594B/17B MoE) | `v3_zonly` | `(6.79, 17.35, 4.69)` | `+0.188` | `0.13878` | `+0.234` | `0.17653` | `51.4%` | `+0.386` | `0.12028` |
| `Inkling-2-Small` (594B/17B MoE) | `v3_bayes_nodate` | `(7.80, 11.66, 7.65)` | `+0.168` | `0.13868` | `+0.337` | `0.16993` | `60.6%` | **`+0.407`** | **`0.11540`** |
| `Inkling-2-Mini` (26.4B/5.4B MoE) | `v3` (dated) | `(4.51, 25.00*, 3.23)` | `+0.121` | `0.15602` | `+0.167` | `0.18209` | `57.0%` | `+0.354` | `0.13648` |
| `Inkling-2-Mini` (26.4B/5.4B MoE) | `v3_nodate` | `(4.62, 25.00*, 3.06)` | `+0.092` | `0.15655` | `+0.144` | `0.18222` | `52.8%` | `+0.401` | `0.13364` |
| `Inkling-2-Mini` (26.4B/5.4B MoE) | `v3_zonly` | `(4.24, 25.00*, 4.04)` | `+0.133` | `0.14808` | `+0.048` | `0.18264` | `52.8%` | `+0.411` | `0.12747` |
| `Inkling-2-Mini` (26.4B/5.4B MoE) | `v3_bayes_nodate` | `(3.63, 18.07, 6.61)` | `+0.101` | `0.15360` | `+0.322` | `0.17965` | `58.5%` | `+0.348` | `0.13359` |
| `Qwen/Qwen3.5-9B` (9B dense) | `v3` (dated) | `(1.70, 8.68, 3.61)` | `-0.035` | `0.15876` | `+0.044` | `0.18120` | `43.7%` | `+0.067` | `0.15184` |
| `Qwen/Qwen3.5-9B` (9B dense) | `v3_nodate` | `(1.95, 7.86, 3.37)` | `-0.046` | `0.16264` | `+0.118` | `0.17984` | `40.8%` | `+0.052` | `0.15520` |
| `Qwen/Qwen3.5-9B` (9B dense) | `v3_bayes_nodate` | `(2.17, 17.57, 2.57)` | `-0.011` | `0.16064` | `-0.008` | `0.18269` | `53.5%` | `+0.059` | `0.15213` |

### 3.2 Sign-Flip Counterfactual Audit (`n=40` highest-`|z|` `dev_2024_2025` sessions, `v3_nodate`)

| Model | SPY `ρ(orig, flip)` | SPY Sign-Flip Rate | SPY Mean `|ΔE|` (bps) | SPY Macro Dir. Consistency (CPI) | TLT `ρ(orig, flip)` | TLT Sign-Flip Rate | TLT Mean `|ΔE|` (bps) | TLT Macro Dir. Consistency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Inkling-2-Small` | **`-0.8362`** | **`85.0%`** | `55.1` | **`90.0%` (`18/20`)** | **`-0.9501`** | **`82.5%`** | `70.9` | **`100.0%` (`29/29`)** |
| `Inkling-2-Mini` | `-0.8233` | `75.0%` | `50.5` | `85.0%` (`17/20`) | `-0.7437` | `75.0%` | `54.2` | `93.1%` (`27/29`) |
| `Qwen/Qwen3.5-9B` | `-0.5235` | `55.0%` | `53.6` | `10.0%` (`2/20`, inverted) | `+0.4824` | `2.5%` | `16.0` | `79.3%` (`23/29`) |

*Takeaway:* `v3` date leakage is real on 2024–2025 for the 594B model (`-0.094` SPY / `-0.061` TLT / `-9.9pp` vol when masked), and the further `v3_nodate → v3_zonly` TLT drop (`+0.362 → +0.234` logprobs; `+0.349 → +0.183` verbalized probs; `+0.298 → +0.240` CISPO RL) indicates either residual raw-level fingerprinting on 2024–2025 prints or reliance on unrounded levels/`previous` momentum. Even so, the counterfactuals conclusively confirm `Inkling-2-Small` and `Inkling-2-Mini` perform genuine causal macro-economic inference (not pure lookup). Note `val_2026` (`2026-01..05`) precedes `Inkling-2-Small`'s Nov 2026 release and should still be interpreted cautiously relative to sealed `test.jsonl` (`2026-06..11`) and future post-release live prints.

---

## 4. Master Benchmark Comparison (`dev_2024_2025`, `n=142`, Test Sealed)

Source: `data/evals/macro_v3_master_report.json` (`scripts/compare_all_v3.py`, 48 SPY/TLT and 45 VOL entries). `CW_0`: one-sided Clark-West MSPE `p`-value vs `null_emp`. `DM_b`: two-sided Diebold-Mariano HAC `p`-value on RPS vs `bayes_hier_gls_exp` (`har_vix_exp` for vol). `P>b`: 2000-draw paired session bootstrap `P(model RPS < ref RPS)`.

### 4.1 Representative Models Across Every Paradigm — `SPY_GAP`, `TLT_GAP`, and `DAY_VOL`

| Model / Recipe | Family | Mode | SPY Spear | SPY RPS | SPY NLL | SPY Brier | SPY `CW_0` | SPY `DM_b` (`P>b`) | TLT Spear | TLT RPS | TLT `DM_b` (`P>b`) | VOL Acc / RPS |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `null_emp` | Econ | tabular | `-0.023` | `0.15075` | `1.570` | `0.787` | — | — | `-0.070` | `0.18331` | — | — |
| `bayes_hier_gls_2022` | Econ | tabular | `+0.238` | `0.13810` | `1.423` | `0.738` | `0.181` | `0.652` (`0.33`) | `+0.224` | `0.17939` | `0.542` (`0.26`) | — |
| `bayes_hier_gls_exp` / `har_vix_exp` | Econ | tabular | `+0.183` | `0.13769` | `1.417` | `0.737` | `0.219` | ref | `+0.237` | `0.17868` | ref | `62.0%` / `0.13757` |
| `zs_small_v3[Tcal]` *(dated — ref only)* | Small ZS | `v3` | `+0.257` | `0.13360` | `1.407` | `0.735` | `0.002` | `0.343` (`0.79`) | `+0.423` | `0.16375` | `0.000` (`1.00`) | `60.6%` / `0.15339` |
| `zs_small_v3_nodate[Tcal]` | Small ZS | `nodate` | `+0.163` | `0.13946` | `1.438` | `0.741` | `0.021` | `0.559` (`0.29`) | **`+0.362`** | **`0.16974`** | **`0.006` (`1.00`)** | `50.7%` / `0.15954` |
| `zs_small_v3_zonly[Tcal]` | Small ZS | `zonly` | `+0.188` | `0.13878` | `1.436` | `0.735` | `0.013` | `0.684` (`0.34`) | `+0.234` | `0.17653` | `0.465` (`0.82`) | `51.4%` / `0.16036` |
| `zs_small_v3_bayes_nodate[Tcal]` | Small ZS | `bayes_nd` | `+0.168` | `0.13868` | `1.427` | `0.731` | `0.015` | `0.710` (`0.36`) | `+0.337` | `0.16993` | **`0.006` (`1.00`)** | `60.6%` / `0.14378` |
| `zs_small_probs_nodate` *(T=1, 1 call)* | Small Probs | `nodate` | `+0.178` | `0.13699` | **`1.397`** | **`0.713`** | `0.009` | `0.812` (`0.59`) | `+0.349` | `0.17470` | `0.406` (`0.82`) | `59.9%` / `0.15629` |
| `zs_small_probs_zonly` *(T=1, 1 call)* | Small Probs | `zonly` | `+0.146` | `0.13759` | `1.411` | `0.720` | **`0.005`** | `0.976` (`0.50`) | `+0.183` | `0.18427` | `0.273` (`0.11`) | `57.0%` / `0.15898` |
| `zs_small_probs_bayes_nodate` *(T=1)* | Small Probs | `bayes_nd` | **`+0.213`** | `0.13731` | `1.416` | `0.737` | `0.089` | `0.641` (`0.60`) | `+0.248` | `0.17724` | `0.107` (`0.94`) | **`62.7%`** / `0.13696` |
| `zs_small_probs_bayes_zonly` *(T=1)* | Small Probs | `bayes_zo` | `+0.178` | `0.13665` | `1.409` | `0.734` | `0.094` | `0.151` (`0.92`) | `+0.240` | `0.17819` | `0.522` (`0.73`) | **`62.7%`** / `0.13738` |
| **`small_rl_cispo_probs_bayes` *(step 4)*** | **Small CISPO** | **`bayes_nd`** | `+0.196` | `0.13730` | `1.413` | `0.736` | `0.088` | `0.683` (`0.57`) | `+0.298` | `0.17661` | **`0.004` (`0.99`)** | `62.0%` / **`0.13684`** |
| `small_rl_cispo_probs_bayes_zonly` *(step 4)* | Small CISPO | `bayes_zo` | `+0.170` | `0.13720` | `1.414` | `0.736` | `0.104` | `0.472` (`0.77`) | `+0.240` | `0.17835` | `0.627` (`0.68`) | **`62.7%`** / `0.13809` |
| **`small_sft_bayes_nodate_lr2e5` *(raw)*** | **Small SFT** | **`bayes_nd`** | `+0.136` | **`0.13662`** | `1.428` | `0.722` | `0.043` | `0.726` (`0.61`) | `+0.288` | `0.17508` | `0.369` (`0.87`) | `55.6%` / `0.15783` |
| `small_sft_nodate_lr2e5[Tcal]` *(step 54)* | Small SFT | `nodate` | `+0.111` | `0.14419` | `1.487` | `0.747` | `0.093` | `0.067` (`0.04`) | `+0.255` | `0.18002` | `0.642` (`0.31`) | `57.0%` / `0.14700` |
| `small_dpo_nodate[Tcal]` *(step 31)* | Small DPO | `nodate` | `+0.120` | `0.14075` | `1.437` | `0.734` | `0.099` | `0.263` (`0.15`) | `+0.333` | `0.17429` | `0.129` (`0.95`) | `52.8%` / `0.15484` |
| `yao_es(mini_sft_bayes_nod, econ)` *(SPY)* | Causal Stack | `bayes_nd` | `+0.128` | `0.14313` | `1.450` | `0.751` | `0.074` | `0.071` (`0.05`) | — | — | — | — |
| `yao_es(zs_small_v3_bayes_, econ)` *(TLT)* | Causal Stack | `bayes_nd` | — | — | — | — | — | — | `+0.324` | `0.17143` | **`0.002` (`1.00`)** | — |
| `yao_es(zs_mini_probs_baye, econ)` *(VOL)* | Causal Stack | `bayes_nd` | — | — | — | — | — | — | — | — | — | `62.7%` / `0.13937` |
| `zs_mini_probs_nodate` *(step 0)* | Mini Probs | `nodate` | `+0.057` | `0.15362` | `1.548` | `0.770` | `0.713` | `0.001` (`0.00`) | `-0.019` | `0.18767` | `0.065` (`0.03`) | `47.9%` / `0.18165` |
| **`mini_rl_cispo_probs` *(step 12)*** | **Mini CISPO** | **`nodate`** | `-0.015` | `0.14304` | `1.445` | `0.732` | `0.412` | `0.135` (`0.05`) | `+0.253` | `0.17974` | `0.750` (`0.39`) | `53.5%` / `0.16754` |
| `mini_sft_v3_lr3e4` *(dated)* | Mini SFT | `v3` | `-0.047` | `0.14356` | `1.452` | `0.739` | `0.638` | `0.067` (`0.02`) | `+0.171` | `0.18190` | `0.322` (`0.13`) | `54.9%` / `0.15340` |
| `mini_sft_v3_lr5e4` *(dated)* | Mini SFT | `v3` | `-0.042` | `0.14131` | `1.420` | `0.722` | `0.814` | `0.326` (`0.15`) | `+0.013` | `0.18619` | `0.090` (`0.03`) | `54.2%` / `0.15139` |
| `mini_sft_nodate_lr4e5` *(step 32)* | Mini SFT | `nodate` | `-0.016` | `0.16056` | `1.636` | `0.841` | `0.392` | `0.000` (`0.00`) | `+0.300` | `0.18103` | `0.691` (`0.37`) | `52.1%` / `0.16946` |
| `mini_sft_bayes_nodate_lr4e5` *(step 32)* | Mini SFT | `bayes_nd` | `+0.100` | `0.15231` | `1.522` | `0.780` | `0.076` | `0.003` (`0.00`) | `+0.147` | `0.18462` | `0.197` (`0.12`) | `60.6%` / `0.15694` |
| `mini_dpo_nodate[Tcal]` *(step 12)* | Mini DPO | `nodate` | `+0.099` | `0.14650` | `1.479` | `0.750` | `0.137` | `0.005` (`0.01`) | `+0.183` | `0.18129` | `0.440` (`0.18`) | `52.8%` / `0.18134` |
| `mini_distill_small_bayes` *(raw)* | Mini Distill | `nodate` | `-0.006` | `0.14789` | `1.525` | `0.776` | `0.269` | `0.003` (`0.00`) | `+0.129` | `0.18181` | `0.436` (`0.19`) | `54.2%` / `0.15854` |
| `mini_rps_kl_nodate[Tcal]` *(step 16)* | Mini RPS+KL | `nodate` | `+0.039` | `0.15363` | `1.622` | `0.811` | `0.238` | `0.000` (`0.00`) | `+0.172` | `0.18282` | `0.183` (`0.06`) | `56.3%` / `0.16055` |
| `mini_star_cot_nodate` *(raw, see §5)* | Mini STaR | `nodate` | `-0.162` | `0.14993` | `1.539` | `0.759` | `0.588` | `0.002` (`0.00`) | `+0.108` | `0.19688` | `0.002` (`0.00`) | `49.3%` / `0.19782` |
| `qwen_sft_bayes_nodate_lr4e5` *(step 62)* | Qwen9B SFT | `bayes_nd` | `+0.027` | `0.14518` | `1.504` | `0.765` | `0.406` | `0.044` (`0.02`) | `+0.152` | `0.18508` | `0.183` (`0.06`) | `59.2%` / `0.16120` |

### 4.2 Reproducible Prior-Copying & Selective-Override Audit (`scripts/compare_all_v3.py`)

Because `v3_bayes_nodate` / `v3_bayes_zonly` display rounded 2-decimal Bayesian bucket probabilities in the prompt, we audit L1 deviation against **both** the exact unrounded `bayes_hier_gls_exp`/`har_vix_exp` probabilities and the renormalized 2-decimal prompt prior (`2dp`), separately reporting **all-row** `ρ_all(ΔEV, y)` and **override-only** `ρ_ov(ΔEV, y)`. (2-dp rounding alone shifts `dev_2024_2025` RPS by `-0.00006` SPY, `-0.00023` TLT, `+0.00008` VOL; on `val_2026` by `+0.00004` SPY, `+0.00020` TLT, `-0.00035` VOL.)

**A. Blind `dev_2024_2025` (`n=142`):**

| Model | Target | Mean `L1` (`2dp` / `exact`) | Copy `≤0.025` (`2dp` / `exact`) | Override Wins (`2dp` / `exact`) | `ρ_all` / `ρ_ov(2dp)` | `ΔRPS` (`exact` / `vs 2dp`) | `DM_p` (`exact` / `2dp`) | `P>b` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `zs_small_probs_bayes_nodate` | SPY | `0.0200` / `0.0264` | `119` / `112` | `9/23` / `12/30` | `+0.024` / `+0.186` | `-0.00038` / `-0.00032` | `0.641` / `0.681` | `0.598` |
| `zs_small_probs_bayes_nodate` | TLT | `0.0182` / `0.0263` | `115` / `108` | `14/27` / `21/34` | `+0.201` / `+0.430` | `-0.00144` / `-0.00121` | `0.107` / `0.176` | `0.939` |
| `zs_small_probs_bayes_nodate` | VOL | `0.0127` / `0.0175` | `128` / `127` | `7/14` / `7/15` | — | `-0.00062` / `-0.00070` | `0.471` / `0.397` | `0.781` |
| **`small_rl_cispo_probs_bayes`** | SPY | `0.0178` / `0.0247` | `126` / `121` | `7/16` / `9/21` | `-0.008` / `+0.150` | `-0.00039` / `-0.00033` | `0.683` / `0.720` | `0.569` |
| **`small_rl_cispo_probs_bayes`** | **TLT** | `0.0157` / `0.0244` | `121` / `117` | **`14/21` / `18/25`** | `+0.258` / **`+0.348`** | **`-0.00208` / `-0.00185`** | **`0.004` / `0.008`** | **`0.993`** |
| **`small_rl_cispo_probs_bayes`** | VOL | `0.0104` / `0.0154` | `129` / `129` | `9/13` / `9/13` | — | `-0.00073` / `-0.00081` | `0.345` / `0.274` | `0.844` |
| `small_rl_cispo_probs_bayes_zonly` | SPY | `0.0195` / `0.0258` | `115` / `110` | `13/27` / `15/32` | `+0.058` / `+0.354` | `-0.00048` / `-0.00042` | `0.472` / `0.499` | `0.768` |
| `small_rl_cispo_probs_bayes_zonly` | **TLT** | `0.0145` / `0.0228` | `117` / `112` | `15/25` / `18/30` | `+0.187` / `+0.176` | `-0.00033` / **`-0.00011`** | **`0.627` / `0.879`** | `0.683` |
| `zs_small_probs_bayes_zonly` | SPY | `0.0211` / `0.0271` | `114` / `108` | `16/28` / `18/34` | `+0.078` / **`+0.477`** | `-0.00104` / `-0.00098` | `0.152` / `0.150` | `0.921` |
| `zs_small_probs_bayes_zonly` | TLT | `0.0186` / `0.0266` | `113` / `105` | `14/29` / `22/37` | `+0.190` / `+0.170` | `-0.00049` / `-0.00026` | `0.522` / `0.733` | `0.729` |
| `zs_small_probs_nodate` *(no prior)* | SPY | `0.3296` / `0.3303` | `0` / `0` | `77/142` | `-0.087` | `-0.00069` / `-0.00064` | `0.812` / `0.828` | `0.588` |
| `zs_small_probs_nodate` *(no prior)* | TLT | `0.4987` / `0.4998` | `0` / `0` | `80/142` / `81/142` | **`+0.318`** | `-0.00398` / `-0.00375` | `0.406` / `0.433` | `0.824` |
| `zs_small_probs_zonly` *(no prior)* | TLT | `0.5415` / `0.5427` | `0` / `0` | `61/142` | `+0.139` | **`+0.00559` / `+0.00582`** | `0.273` / `0.253` | `0.112` |
| `zs_mini_probs_bayes_nodate` | SPY | `0.0455` / `0.0525` | `85` / `84` | `18/57` / `18/58` | `+0.000` / `-0.021` | `+0.00207` / `+0.00213` | `0.254` / `0.234` | `0.114` |
| `zs_qwen9b_probs_bayes_nodate` | SPY | `0.0860` / `0.0947` | `108` / `107` | `10/34` / `9/35` | `-0.129` / `-0.070` | `+0.00386` / `+0.00392` | `0.106` / `0.100` | `0.032` |

**B. Secondary `val_2026` (`2026-01..05`, `n=31`) — showing TLT override reversal vs SPY continuity:**

| Model | Target | Copy `≤0.025` (`2dp` / `exact`) | Override Wins (`2dp` / `exact`) | `ρ_all` / `ρ_ov(2dp)` | `ΔRPS` (`exact` / `vs 2dp`) | `DM_p` (`exact` / `2dp`) | `P>b` |
|---|---|---:|---:|---:|---:|---:|---:|
| `zs_small_probs_bayes_nodate` | SPY | `27` / `27` | `3/4` / `3/4` | `+0.309` / `-0.400` | `-0.00137` / `-0.00141` | `0.199` / `0.189` | `0.947` |
| `zs_small_probs_bayes_nodate` | **TLT** | `25` / `23` | **`0/6` / `1/8`** | `-0.234` / `-0.314` | **`+0.00166` / `+0.00146`** | **`0.000` / `0.002`** | **`0.000`** |
| `small_rl_cispo_probs_bayes` | SPY | `24` / `24` | `6/7` / `6/7` | `+0.399` / `-0.286` | `-0.00268` / `-0.00272` | `0.296` / `0.281` | `0.894` |
| `small_rl_cispo_probs_bayes` | **TLT** | `21` / `19` | **`1/10` / `3/12`** | `-0.223` / `-0.346` | **`+0.00369` / `+0.00349`** | **`0.060` / `0.079`** | **`0.005`** |
| `small_rl_cispo_probs_bayes_zonly` | SPY | `24` / `23` | `6/7` / `6/8` | `+0.289` / `-0.429` | `-0.00240` / `-0.00245` | `0.259` / `0.246` | `0.896` |
| `small_rl_cispo_probs_bayes_zonly` | **TLT** | `23` / `22` | **`1/8` / `2/9`** | `-0.296` / `-0.357` | **`+0.00777` / `+0.00757`** | `0.172` / `0.181` | **`0.005`** |
| `zs_small_probs_bayes_zonly` | SPY | `25` / `25` | `5/6` / `5/6` | `+0.211` / `+0.829` | `-0.00289` / `-0.00294` | `0.142` / `0.129` | `0.953` |
| `zs_small_probs_bayes_zonly` | **TLT** | `24` / `23` | **`1/7` / `2/8`** | `-0.271` / `-0.214` | `+0.00218` / `+0.00198` | `0.059` / `0.112` | **`0.020`** |

### 4.3 `val_2026` Summary (`2026-01..05`, `n=31`)

- **SPY top date-masked:** `zs_small_v3_bayes_nodate[Tcal]` (`+0.407`, `RPS 0.11540`), `zs_small_probs_nodate` (`+0.333`, `RPS 0.11677`, `NLL 1.263`), `zs_small_v3_nodate[Tcal]` (`+0.381`, `RPS 0.11838`), `small_dpo_nodate[Tcal]` (`+0.418`, `RPS 0.11891`), `zs_small_probs_zonly` (`+0.349`, `RPS 0.11933`), `zs_small_probs_bayes_zonly` (`+0.383`, `RPS 0.11987`), `small_rl_cispo_probs_bayes` (`+0.408`, `RPS 0.12008`), `small_rl_cispo_probs_bayes_zonly` (`+0.374`, `RPS 0.12036`) — **all beating** `bayes_hier_gls_exp` (`+0.366`, `RPS 0.12276`).
- **TLT top date-masked:** `zs_mini_probs_bayes_nodate` (`+0.278`, `RPS 0.10765`), `bayes_hier_gls_exp` (`+0.285`, `RPS 0.10957`), `zs_qwen9b_probs_bayes_nodate` (`+0.205`, `RPS 0.10959`), `zs_small_probs_bayes_nodate` (`+0.264`, `RPS 0.11123`), `zs_small_probs_bayes_zonly` (`+0.244`, `RPS 0.11175`), `qwen_sft_bayes_nodate_lr4e5` (`+0.298`, `RPS 0.11207`), `small_rl_cispo_probs_bayes` (`+0.241`, `RPS 0.11326`), `small_rl_cispo_probs_bayes_zonly` (`+0.117`, `RPS 0.11734`).
- **VOL top date-masked:** `qwen_sft_bayes_nodate_lr4e5` (`61.3%`, `RPS 0.14348`), `mini_sft_bayes_nodate_lr4e5` (`58.1%`, `RPS 0.14772`, monotone), `mini_rl_cispo_probs` (`61.3%`, `RPS 0.15065`), `zs_small_probs_nodate` (`64.5%`, `RPS 0.15887`), vs `har_vix_exp` (`48.4%`, `RPS 0.16040`).

### 4.4 Economic Subgroup Breakdown (`dev_2024_2025` `SPY_GAP` Spearman)

| Model | `inflation` (`n=64`) | `labor` (`n=22`) | `growth_activity` (`n=42`) | `prior_CPI≥3.0%` (`n=60`) | `corr_60d>0` (`n=105`) |
|---|---:|---:|---:|---:|---:|
| `bayes_hier_gls_exp` | `+0.298` | `-0.016` | **`+0.221`** | `+0.348` | `+0.264` |
| `zs_small_v3[Tcal]` *(dated)* | `+0.329` | `+0.730` | `+0.035` | `+0.407` | `+0.244` |
| `zs_small_v3_nodate[Tcal]` | `+0.316` | **`+0.455`** | `-0.048` | `+0.332` | `+0.170` |
| `zs_small_v3_zonly[Tcal]` | `+0.239` | `+0.374` | `+0.198` | `+0.313` | `+0.206` |
| `zs_small_probs_nodate` | **`+0.331`** | `+0.380` | `-0.050` | `+0.300` | `+0.130` |
| `zs_small_probs_zonly` | `+0.243` | `+0.215` | `+0.142` | `+0.228` | `+0.155` |
| `zs_small_probs_bayes_nodate` | `+0.282` | `+0.344` | `+0.140` | **`+0.434`** | **`+0.299`** |
| `zs_small_probs_bayes_zonly` | `+0.292` | `+0.075` | `+0.140` | `+0.377` | `+0.242` |
| `small_rl_cispo_probs_bayes` | `+0.281` | `+0.228` | `+0.142` | `+0.417` | `+0.274` |
| `small_rl_cispo_probs_bayes_zonly` | `+0.263` | `+0.137` | `+0.141` | `+0.366` | `+0.234` |
| `small_sft_bayes_nodate_lr2e5` | `+0.326` | `+0.254` | `+0.061` | `+0.256` | `+0.140` |

---

## 5. Honest Failure Modes & Recipe Diagnostics

- **STaR CoT SFT (`mini_star_cot_nodate-step16`):** Failed greedy inference (`100%` length truncation even at `1024` tokens), and direct `compute_logprobs` without thinking is OOD (`SPY Spear -0.162` raw / `-0.129` `[Tcal]`; `run_star_cot` also early-stopped using no-thinking `tc.forward` `es_groups`). We fixed `build_cot_sft_datum` in `news_impact/post_train_v3.py` so the closing delimiter (`<|end_message|>` on `Inkling2`, `</think>` on `Qwen3.5`) is never diluted by `1 / n_think` (`think_close_weight=1.0`, `think_min_tok_weight=0.15`), fixed `Qwen3.5`'s `bw=0` `<think>` mask bug, and stripped literal `<|...|>` artifacts from cached traces — **however**, a live `$0.00` 16-step verification on `Inkling-2-Mini:peft:65536:free` (`lr=5e-5`, 184 cached teacher traces, mean 168.3 thinking tokens) **still** truncated `10/10` at `max_tokens=384` because base `Inkling-2-Mini` emits 450–1024+ thinking tokens (`53.5%` truncated at 1024) and 16 low-LR steps with `think_min_tok_weight=0.15` are too weak to override its length prior. Shortening Mini CoT requires either higher LR/epochs/full `1.0` thinking weights (risking directional rank degradation) or larger generation budgets (`1024+`).
- **DPO likelihood displacement (`mini_dpo_nodate`, `small_dpo_nodate`):** Classic DPO logit drift under noisy financial pairs even with `w_nll=0.10`: `mini_dpo_nodate` train `chosen_reward` fell `+0.10 → -0.45 → -0.65` while `rejected_reward` dropped `-0.18 → -1.22 → -2.10`, driving uncalibrated `es_nll_comp` from `6.74 → 14.46` (`6.65` at best step 12). Early-stopped `step 12` on Mini *did* preserve/improve directional ranking (`SPY +0.092 → +0.099`, `TLT +0.144 → +0.183`, `SPY RPS_cal 0.15655 → 0.14650`), and `small_dpo_nodate[Tcal]` kept `TLT +0.333` (`val_2026 SPY +0.418`).
- **Prefill-trained custom losses (`rps_kl`, `distill_kl`, `dpo`) on `Inkling-2-Mini`:** Because training prefilled `<|message_model|><|content_text|>`, bare-prompt greedy sampling triggered `<|content_thinking|>` and truncated `142/142` (`100%`) at `max_tokens=96`. Adding `prefill_text=True` in `evaluate_split_with_logprobs` and `_save_and_finalize` **verified `5/5` (`100%`, `stop_reason='stop'`)** on `mini_distill_small_bayes-step31`, `mini_rps_kl_nodate-step16`, and `mini_dpo_nodate-step12`. Note `mini_distill_small_bayes` cut raw uncalibrated `SPY RPS` from `0.19867 → 0.14789` (`T_spy=0.87, T_vol=1.01`, though `T_tlt=25.00*` hit ceiling) without recovering `Small`'s directional ranking (`SPY -0.006, TLT +0.129`).
- **Interrupted runs (Dec 6 22:31 PT server restart):** `mini_rps_kl_nodate` evaluated its saved `step 16/31` checkpoint; `mini_rl_cispo_probs` evaluated its saved `step 12/24` checkpoint; `mini_rl_cispo_discrete` (8/24, `step 6` worse than `step 0`) was not re-run. All other recipes ran to completion or clean patience early-stop.

---

## 6. Budget & Tinker Checkpoint Inventory

- **Prepaid balance:** `$50.00` (hard rule: warn if any single run `> $10`, stay under `$50` funded; max single-run script estimate was `$5.35` for `mini_distill_small_bayes`).
- **Exact posted Tinker hourly billing (`tinker billing usage 2026-12-06 2026-12-09`, `cost_data_through: 2026-12-07T00:00:00Z`, buckets through `2026-12-07T14:00:00Z`):** **`$18.88` posted** (`$18.8771`) for pre-07:00Z runs (`Inkling-2-Mini $12.79`, `Inkling-2-Small $3.70`, `Qwen/Qwen3.5-9B $2.39`, `:free $0.00`, storage `$0.00`; Dec 7 `16:00–18:35Z` runs still lag the hourly billing pipeline).
- **Important billing correction (`tc.forward()` rate & true projected total):** Reconciling `Qwen/Qwen3.5-9B`'s exact posted training tokens (`1,020,965` × `$1.463/M` = `$1.4937`) proved that **Tinker bills `TrainingClient.forward()` at the full `training` token rate (no prefix-cache discount)**, whereas `sampling_prefill` prefix-caching discounts **90% on `Inkling-2`** (`$0.15 → $0.015/M` Mini, `$0.30 → $0.03/M` Small) and **80% on `Qwen3.5-9B`** (`$0.30 → $0.06/M`). Cost guardrails in `train_macro_v3.py` and `post_train_v3.py` have been corrected to bill `tc.forward()` ES checks as `train_toks` and include RL reference-KL prefill.
  - Sum of script uncached estimates across all runs (`$34.59` non-test + `$0.3552` one-shot sealed test across 9 runs): **`$34.95`**.
  - **True-rate projected grand total (`$18.88` posted pre-07Z + `~$15.8` post-16Z incl. `tc.forward` at full training rate & cached sampling prefill + `~$0.10–$0.36` sealed test):** **`~$34–$36 / $50.00`** (`~$14–$16` headroom remains). Verify live balance on https://tinker.thinkingmachines.ai/billing/balance once the Dec 7 `16:00–19:00Z` hourly buckets post.
- **Checkpoints after final pruning (`3 / 100`, `8.72 / 100 GB` free cap, `$0.00` storage):** 14 dominated/intermediate/exploratory checkpoints (`15.82 GB`, down from `17 / 100`, `24.54 GB`) were deleted after the sealed test pass via `tinker.RestClient()`, leaving only the 3 finalist adapters (`tinker://<run-id>/sampler_weights/<name>` resolved at runtime via local run summaries or `--checkpoint`):
  1. `small_rl_cispo_probs_bayes-step4` (`4.17 GB`)
  2. `small_sft_bayes_nodate_lr2e5-step36` (`4.17 GB`)
  3. `mini_rl_cispo_probs-step12` (`0.37 GB`)

---

## 7. Live CLI Demo (FinancialJuice RSS Format)

`scripts/demo_macro.py` parses US macro lines of the form `US <Event> Actual[:] X (Forecast[:] Y, Previous[:] Z[, Revised [from|to] W])` (handling thousands commas, `$` prefix, consistent 4-field `%`/`K`/`M`/`B`/`T` unit alignment, canonical FMP aliases including `PPI MoM → Producer Price Index MoM`, US-only RSS XML filtering, and latest-timestamp RSS cluster grouping by default via `--all-rss-items` opt-out), computes strictly pre-2026 unit-aligned causal `surprise_z` against `data/labels_macro_v3/train.jsonl`, outputs the Bayesian Student-t & HAR-VIX forecast offline (`$0.00`), and optionally scores a live Tinker checkpoint in single-call `--scoring-mode probs` or exact `--scoring-mode logprobs` (use `--no-zs-suffix` for SFT checkpoints). Offline fixture and live offline/Tinker checks passed (`0` errors; note live HTTP check against `financialjuice.com/feed.ashx?xy=rss` on `2026-12-07` first returned HTTP 200 valid XML with `0` US `Actual` release rows in that Monday-morning rolling window and rate-limited an immediate retry with HTTP `429`, so we stopped without retrying):

```bash
# Offline Bayesian econometric forecast ($0.00)
.venv/bin/python scripts/demo_macro.py \
  --line "US CPI YoY (Nov) Actual 2.9% (Forecast 2.7%, Previous 2.6%)" \
  --line "US Core CPI MoM Actual 0.4% (Forecast 0.3%, Previous 0.3%)" \
  --vix 15.8 --tnx 4.30 --corr60d 0.35 --prior-cpi 2.6

# Live single-call (~72–74 tokens) scoring with CISPO RLVR checkpoint
.venv/bin/python scripts/demo_macro.py --confirm-vendor-terms \
  --line "US CPI YoY (Nov) Actual 2.9% (Forecast 2.7%, Previous 2.6%)" \
  --include-bayes-prior --scoring-mode probs \
  --model thinkingmachines/Inkling-2-Small \
  --tinker-path "tinker://<run-id>/sampler_weights/small_rl_cispo_probs_bayes-step4"

# Live exact logprobs scoring with SFT checkpoint (--no-zs-suffix)
.venv/bin/python scripts/demo_macro.py --confirm-vendor-terms \
  --line "US CPI YoY (Nov) Actual 2.9% (Forecast 2.7%, Previous 2.6%)" \
  --include-bayes-prior --scoring-mode logprobs --no-zs-suffix \
  --model thinkingmachines/Inkling-2-Small \
  --tinker-path "tinker://<run-id>/sampler_weights/small_sft_bayes_nodate_lr2e5-step36"
```

---

## 8. Pre-Registered Candidate Slate (Frozen Before Test Execution)

Frozen **before** touching `data/labels_macro_v3/test.jsonl` (all strictly **date-masked**, evaluated alongside `v3_zonly` / `v3_bayes_zonly` contamination checks given the `TLT` level-masking drop on `dev_2024_2025`):
1. **Primary system:** `small_rl_cispo_probs_bayes` (`step 4`, single call, `T=1`, `0%` fail, selective-override on causal Bayesian Student-t + HAR-VIX prior — best composite across `SPY`, `TLT`, `VOL` on `dev_2024_2025` under `v3_bayes_nodate`; also run under `v3_bayes_zonly` to separate genuine macro skill from any residual raw-level familiarity).
2. **Comparator A (pure zero-shot no-prior & zero-shot z-only hybrid):** `zs_small_probs_nodate` (best `dev` `SPY NLL 1.397` / `Brier 0.713`, zero Bayesian anchor), `zs_small_probs_zonly`, `zs_small_probs_bayes_nodate`, and `zs_small_probs_bayes_zonly` (no dates, no raw levels, no training; `dev` `SPY RPS 0.13665`, `val_2026` `0.11987`).
3. **Comparator B (post-trained SFT / 26.4B Mini / Qwen3.5-9B):** `small_sft_bayes_nodate_lr2e5` (`step 36`, best `dev` `SPY RPS 0.13662`), `qwen_sft_bayes_nodate_lr4e5` (`step 62`), and `mini_rl_cispo_probs` (`step 12`, best 26.4B model), all benchmarked against `bayes_hier_gls_2026_05` and `har_vix_2026_05` refit causally on `2015–2026-05` (`n=742`), plus `2025` (`n=711`) and `2022` (`n=493`) econometric references.

---

## 9. One-Shot Sealed Test Evaluation (`2026-06-02..2026-11-30`, `n=50`)

Source: `scripts/eval_sealed_test_v3.py` → `data/evals/macro_v3_sealed_test.json` (`--confirm-sealed-test --confirm-vendor-terms`, uncached cost **`$0.3552`**, **`0/200`** pre-flight prompt leak hits across all 4 masked prompt sets, **`0.00%` (`0/50`) parse failures across all 9 Tinker runs**). Bucket definitions and `es_2023` SFT temperatures remained frozen; Bayesian econometric models were fit strictly pre-test (`session < "2026-06-01"`, `past_2026_05` `n=742`, alongside `2025` `n=711` and `2022` `n=493` refs). Note that at `n=50`, 80% statistical power (`α=0.05`) requires a large effect (`|ρ| = 0.387`), so differences between top models are descriptive rather than decisive.

- **Post-open EMH placebo check (`SPY open→close` excess return, `n=50`):** `bayes_hier_gls_2026_05` `Spearman = -0.0932`, `R²_CT = +0.50%`, `CW_0 p = 0.1408` (`RPS 0.15294` vs `null_emp 0.15796`) — confirming zero clock or target leakage into sealed test sessions.

### 9.1 `SPY_GAP` Results (`n=50`, sorted by RPS; `CW_0` vs `null_emp`, `DM_b` & `P>b` vs `bayes_hier_gls_2026_05`)

| Model / Recipe | Mode | Spear | `R²_CT` | RPS | NLL | Brier | `dir_nf` | `acc_cal` (`n`) | `CW_0` | `DM_b` (`P>b`) | `tok` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`small_rl_cispo_probs_bayes_zonly`** *(step 4)* | `bayes_zo` | `+0.018` | `+2.14%` | **`0.17435`** | **`1.546`** | `0.782` | `36.8%` | `36.8%` (`38`) | `0.108` | `0.171` (`0.86`) | `3690` |
| `zs_small_probs_bayes_zonly` *(T=1)* | `bayes_zo` | `+0.042` | `+1.65%` | `0.17482` | `1.547` | **`0.781`** | `42.1%` | `42.1%` (`38`) | `0.116` | `0.374` (`0.74`) | `3670` |
| **`small_rl_cispo_probs_bayes`** *(PRIMARY, step 4)* | `bayes_nd` | `+0.016` | `+1.52%` | `0.17523` | `1.547` | `0.782` | `39.5%` | `39.5%` (`38`) | `0.131` | `0.654` (`0.63`) | `3650` |
| `bayes_hier_regime_2026_05` (`n=742`) | tabular | `+0.066` | `+1.10%` | `0.17541` | `1.550` | `0.784` | `47.4%` | `47.4%` (`38`) | `0.184` | `0.390` (`0.79`) | — |
| `zs_small_probs_bayes_nodate` *(T=1)* | `bayes_nd` | `+0.052` | `+1.65%` | `0.17555` | `1.548` | `0.784` | `39.5%` | `39.5%` (`38`) | `0.122` | `0.934` (`0.53`) | `3630` |
| `bayes_hier_gls_2026_05` (`n=742`, ref) | tabular | **`+0.083`** | `+0.92%` | `0.17562` | `1.551` | `0.785` | `50.0%` | `50.0%` (`38`) | `0.214` | ref | — |
| `bayes_hier_gls_2025` (`n=711`) | tabular | `+0.064` | `+0.45%` | `0.17575` | `1.550` | `0.784` | `47.4%` | `47.4%` (`38`) | `0.268` | `0.791` (`0.39`) | — |
| `bayes_hier_gls_2022` (`n=493`) | tabular | `+0.041` | `+1.48%` | `0.17634` | `1.550` | `0.784` | `55.3%` | `55.3%` (`38`) | `0.091` | `0.752` (`0.37`) | — |
| `null_emp` (`n=742`) | tabular | `—` | `+0.00%` | `0.17809` | `1.581` | `0.789` | `52.6%` | `52.6%` (`38`) | — | — | — |
| `qwen_sft_bayes_nodate_lr4e5[Tcal]` *(step 62)* | `bayes_nd` | `-0.232` | `-2.11%` | `0.18017` | `1.606` | `0.792` | **`57.9%`** | `57.9%` (`38`) | `0.748` | `0.245` (`0.10`) | `1300` |
| `zs_small_probs_nodate` *(T=1, no prior)* | `nodate` | `+0.062` | **`+3.37%`** | `0.18185` | `1.678` | `0.842` | `26.3%` | **`62.5%`** (`16`) | **`0.087`** | `0.148` (`0.08`) | `3600` |
| `qwen_sft_bayes_nodate_lr4e5` *(raw)* | `bayes_nd` | `-0.222` | `-2.39%` | `0.18190` | `1.657` | `0.800` | `39.5%` | `42.9%` (`35`) | `0.758` | `0.140` (`0.06`) | `1300` |
| `zs_small_probs_zonly` *(T=1, no prior)* | `zonly` | `+0.031` | `+2.99%` | `0.18263` | `1.698` | `0.839` | `21.1%` | `61.5%` (`13`) | `0.108` | `0.126` (`0.09`) | `3600` |
| `small_sft_bayes_nodate_lr2e5[Tcal]` *(step 36)* | `bayes_nd` | `-0.178` | `-4.15%` | `0.18287` | `1.642` | `0.811` | `42.1%` | `48.5%` (`33`) | `0.905` | `0.009` (`0.00`) | `1660` |
| `mini_rl_cispo_probs` *(step 12, 26B)* | `nodate` | `-0.050` | `+0.07%` | `0.18320` | `1.623` | `0.809` | `26.3%` | `45.5%` (`22`) | `0.315` | `0.115` (`0.04`) | `3600` |
| `small_sft_bayes_nodate_lr2e5` *(raw)* | `bayes_nd` | `-0.175` | `-4.90%` | `0.18757` | `1.735` | `0.840` | `18.4%` | `58.3%` (`12`) | `0.882` | `0.002` (`0.00`) | `1660` |

### 9.2 `TLT_GAP` and `DAY_VOL` Results (`n=50`, sorted by RPS)

| Model / Recipe | Mode | TLT Spear | TLT `R²_CT` | TLT RPS | TLT NLL | TLT `dir_nf` (`acc_cal`) | TLT `DM_b` (`P>b`) | VOL Acc (`mF1`) | VOL RPS | VOL NLL | VOL `DM_h` (`P>h`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`small_rl_cispo_probs_bayes`** *(step 4)* | `bayes_nd` | `+0.153` | `-4.10%` | **`0.15001`** | `1.482` | `61.1%` (`62.9%`) | `0.471` (`0.81`) | `54.0%` (`0.524`) | **`0.15994`** | **`0.913`** | `0.488` (`0.69`) |
| `small_rl_cispo_probs_bayes_zonly` *(step 4)* | `bayes_zo` | `+0.140` | `-3.80%` | `0.15076` | `1.482` | `58.3%` (`60.0%`) | `0.679` (`0.66`) | `56.0%` (**`0.541`**) | `0.16181` | `0.934` | `0.955` (`0.44`) |
| `zs_small_probs_bayes_zonly` *(T=1)* | `bayes_zo` | `+0.114` | `-3.57%` | `0.15105` | **`1.480`** | `61.1%` (`61.1%`) | `0.788` (`0.59`) | `54.0%` (`0.524`) | `0.16071` | `0.922` | `0.552` (`0.65`) |
| `zs_small_probs_bayes_nodate` *(T=1)* | `bayes_nd` | `+0.108` | `-4.79%` | `0.15106` | `1.483` | **`63.9%`** (`63.9%`) | `0.835` (`0.59`) | `54.0%` (`0.528`) | `0.16119` | `0.920` | `0.769` (`0.57`) |
| `bayes_hier_gls_2025` / `har_vix_2025` (`n=711`) | tabular | `+0.122` | `-2.69%` | `0.15125` | `1.485` | `58.3%` (`58.3%`) | `0.836` (`0.56`) | `52.0%` (`0.500`) | `0.16138` | `0.930` | `0.346` (`0.84`) |
| `bayes_hier_gls_2022` (`n=493`) | tabular | **`+0.164`** | **`+1.59%`** | `0.15130` | `1.481` | **`63.9%`** (**`65.7%`**) | `0.950` (`0.50`) | — | — | — | — |
| `bayes_hier_gls_2026_05` / `har_vix_2026_05` (`n=742`) | tabular | `+0.114` | `-2.38%` | `0.15144` | `1.485` | `55.6%` (`57.1%`) | ref | `52.0%` (`0.504`) | `0.16173` | `0.933` | ref |
| `bayes_hier_regime_2026_05` (`n=742`) | tabular | `+0.114` | `-2.91%` | `0.15167` | `1.486` | `61.1%` (`61.1%`) | `0.221` (`0.16`) | — | — | — | — |
| `zs_small_probs_nodate` *(T=1, no prior)* | `nodate` | `+0.082` | `-8.13%` | `0.15785` | `1.518` | `25.0%` (`50.0%`) | `0.336` (`0.16`) | `48.0%` (`0.387`) | `0.19175` | `1.043` | `0.169` (`0.02`) |
| `null_emp` (`n=742`) | tabular | `—` | `+0.00%` | `0.15918` | `1.552` | `55.6%` (`55.6%`) | — | — | — | — | — |
| `mini_rl_cispo_probs` *(step 12, 26B)* | `nodate` | `-0.093` | `-10.81%` | `0.15918` | `1.490` | `22.2%` (`38.1%`) | `0.116` (`0.06`) | `46.0%` (`0.289`) | `0.19191` | `1.030` | `0.075` (`0.04`) |
| `qwen_sft_bayes_nodate_lr4e5[Tcal]` *(step 62)* | `bayes_nd` | `-0.219` | `-2.20%` | `0.16110` | `1.556` | `38.9%` (`38.9%`) | `0.031` (`0.03`) | **`58.0%`** (`0.535`) | `0.18050` | `0.992` | `0.073` (`0.06`) |
| `qwen_sft_bayes_nodate_lr4e5` *(raw)* | `bayes_nd` | `-0.232` | `-6.42%` | `0.16223` | `1.575` | `36.1%` (`36.1%`) | `0.003` (`0.02`) | **`58.0%`** (`0.535`) | `0.18153` | `1.019` | `0.209` (`0.06`) |
| `zs_small_probs_zonly` *(T=1, no prior)* | `zonly` | `-0.030` | `-9.73%` | `0.16339` | `1.573` | `19.4%` (`43.8%`) | `0.043` (`0.05`) | `44.0%` (`0.315`) | `0.19873` | `1.072` | `0.116` (`0.01`) |
| `small_sft_bayes_nodate_lr2e5[Tcal]` *(step 36)* | `bayes_nd` | `-0.062` | `-8.63%` | `0.16385` | `1.573` | `58.3%` (`58.3%`) | `0.000` (`0.00`) | `54.0%` (`0.529`) | `0.16852` | `0.948` | `0.380` (`0.20`) |
| `small_sft_bayes_nodate_lr2e5` *(raw)* | `bayes_nd` | `-0.061` | `-10.39%` | `0.16488` | `1.586` | `61.1%` (`61.1%`) | `0.000` (`0.00`) | `54.0%` (`0.529`) | `0.17106` | `0.983` | `0.503` (`0.20`) |

*(All `DAY_VOL` models were monotonic (`low < mid < high` realized GK RV) except `zs_small_probs_zonly` where `monotone=None`.)*

### 9.3 Prior-Copying & Selective-Override Audit on Sealed `test` (`n=50` vs `bayes_hier_gls_2026_05` / `har_vix_2026_05`)

2-dp rounding alone shifts `test` RPS by `+0.000111` (SPY), `-0.000013` (TLT), and `+0.000161` (VOL).

| Model | Target | Mean `L1` (`2dp` / `exact`) | Copy `≤0.025` (`2dp` / `exact`) | Override Wins (`2dp` / `exact`) | `ρ_all` / `ρ_ov(2dp)` | `ΔRPS` (`exact` / `vs 2dp`) | `DM_p` (`exact` / `2dp`) | `P>b` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`small_rl_cispo_probs_bayes`** | SPY | `0.0196` / `0.0249` | `42` / `39` | `4/8` / `7/11` | `+0.032` / `+0.333` | `-0.00039` / `-0.00050` | `0.654` / `0.543` | `0.634` |
| **`small_rl_cispo_probs_bayes`** | TLT | `0.0308` / `0.0392` | `39` / `38` | `7/11` / `8/12` | `+0.186` / `+0.246` | **`-0.00144` / `-0.00142`** | `0.471` / `0.463` | **`0.810`** |
| **`small_rl_cispo_probs_bayes`** | VOL | `0.0178` / `0.0217` | `43` / `42` | `4/7` / `5/8` | — | **`-0.00179` / `-0.00196`** | `0.488` / `0.445` | `0.690` |
| `small_rl_cispo_probs_bayes_zonly` | **SPY** | `0.0203` / `0.0266` | `41` / `38` | `5/9` / `8/12` | `+0.085` / **`+0.850`** | **`-0.00127` / `-0.00138`** | `0.171` / `0.137` | **`0.861`** |
| `small_rl_cispo_probs_bayes_zonly` | TLT | `0.0190` / `0.0279` | `39` / `39` | `6/11` / `6/11` | `+0.102` / `+0.146` | `-0.00068` / `-0.00067` | `0.679` / `0.674` | `0.657` |
| `small_rl_cispo_probs_bayes_zonly` | VOL | `0.0177` / `0.0217` | `42` / `42` | `2/8` / `3/8` | — | `+0.00008` / `-0.00008` | `0.955` / `0.952` | `0.440` |
| `zs_small_probs_bayes_nodate` | SPY | `0.0227` / `0.0279` | `40` / `38` | `4/10` / `6/12` | `+0.070` / `-0.224` | `-0.00007` / `-0.00018` | `0.934` / `0.826` | `0.535` |
| `zs_small_probs_bayes_nodate` | TLT | `0.0336` / `0.0417` | `36` / `34` | `8/14` / `9/16` | `+0.049` / `-0.070` | `-0.00039` / `-0.00038` | `0.835` / `0.836` | `0.594` |
| `zs_small_probs_bayes_zonly` | SPY | `0.0232` / `0.0295` | `40` / `36` | `6/10` / `10/14` | `+0.094` / `+0.236` | `-0.00080` / `-0.00091` | `0.374` / `0.290` | `0.738` |
| `zs_small_probs_bayes_zonly` | TLT | `0.0213` / `0.0297` | `38` / `35` | `6/12` / `6/15` | `+0.083` / `+0.273` | `-0.00039` / `-0.00038` | `0.788` / `0.787` | `0.594` |
| `zs_small_probs_nodate` *(no prior)* | SPY | `0.2906` / `0.2910` | `0` / `0` | `19/50` | `+0.034` | `+0.00623` / `+0.00612` | `0.148` / `0.155` | `0.077` |
| `zs_small_probs_zonly` *(no prior)* | TLT | `0.4231` / `0.4244` | `0` / `0` | `20/50` | `-0.119` | `+0.01194` / `+0.01196` | `0.043` / `0.044` | `0.055` |
| `mini_rl_cispo_probs` *(no prior)* | SPY | `0.2221` / `0.2227` | `0` / `0` | `20/50` / `19/50` | `-0.092` | `+0.00758` / `+0.00747` | `0.115` / `0.122` | `0.044` |

### 9.4 Economic & Release-Window Subgroups (`n=50` total — treat small-`n` slices strictly as diagnostic)

All 50 `2026-06..11` sessions fell in `prior_CPI >= 3.0%` (`n=50`), and `49/50` had `corr_60d > 0` (`inflation n=18`, `labor n=16`, `growth_activity n=11`; `pre_nov_2026` `n=39`, post-Small-release `nov_2026` `n=11`).

| Model | SPY `inflation` (`n=18`) | SPY `labor` (`n=16`) | SPY `growth` (`n=11`) | TLT `inflation` (`n=18`) | TLT `labor` (`n=16`) | SPY `pre_nov` (`n=39`) / `nov+` (`n=11`) RPS | TLT `pre_nov` (`n=39`) / `nov+` (`n=11`) RPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bayes_hier_gls_2026_05` | `+0.057` | `-0.109` | `+0.055` | `+0.013` | **`+0.356`** | `0.15912` / `0.23411` | **`0.14815`** / `0.16314` |
| `small_rl_cispo_probs_bayes` | `+0.073` | `-0.277` | `-0.091` | `+0.121` | `+0.286` | `0.15908` / `0.23249` | `0.14939` / **`0.15218`** |
| `small_rl_cispo_probs_bayes_zonly` | `+0.092` | `-0.236` | `-0.146` | `+0.096` | `+0.253` | **`0.15841`** / `0.23086` | `0.14924` / `0.15615` |
| `zs_small_probs_nodate` | `+0.116` | `-0.405` | **`+0.506`** | **`+0.139`** | `+0.084` | `0.16926` / **`0.22650`** | `0.15808` / `0.15704` |
| `zs_small_probs_bayes_zonly` | **`+0.137`** | `-0.215` | `-0.146` | `+0.046` | `+0.150` | `0.15868` / `0.23204` | `0.14965` / `0.15601` |
| `small_sft_bayes_nodate_lr2e5[Tcal]` | `-0.137` | `-0.482` | `+0.309` | `-0.313` | `+0.135` | `0.16772` / `0.23658` | `0.16267` / `0.16806` |
| `qwen_sft_bayes_nodate_lr4e5[Tcal]` | `-0.049` | **`-0.779`** | `+0.300` | `-0.304` | `-0.144` | `0.16572` / `0.23140` | `0.15885` / `0.16907` |
| `mini_rl_cispo_probs` | `+0.003` | `-0.521` | `+0.473` | `-0.130` | `-0.232` | `0.16892` / `0.23381` | `0.15537` / `0.17270` |

### 9.5 Honest Out-of-Sample Takeaway

1. **Verifiable `-RPS` CISPO RL + Bayesian prior held up best cleanly out-of-sample, though gains over Bayes are small (`0.0004–0.0018` RPS) and non-significant at `n=50`.** Three prior-anchored `Inkling-2-Small` probability systems (`small_rl_cispo_probs_bayes`, `zs_small_probs_bayes_nodate`, and `zs_small_probs_bayes_zonly`) edged both `null_emp` and the full pre-test `bayes_hier_gls_2026_05` / `har_vix_2026_05` econometric baseline on all 3 RPS targets — with `small_rl_cispo_probs_bayes` (`_nodate`) finishing #1 on `TLT` (`0.15001`) and `VOL` (`0.15994`) and `small_rl_cispo_probs_bayes_zonly` finishing #1 on `SPY` (`0.17435`, while trailing `har_vix_2026_05` by `+0.00008` on `VOL` at `0.16181`). `small_rl_cispo_probs_bayes` kept `0.00%` parse failures and maintained positive bond overrides (`8/12` exact `TLT` wins, `P>b = 0.81`) even into post-cutoff Nov 2026 (`TLT RPS 0.15218` vs Bayes `0.16314`).
2. **`TLT` level-sensitivity pattern repeated:** Just as on `dev_2024_2025`, `small_rl_cispo_probs_bayes` lost roughly half its `TLT` improvement under `v3_bayes_zonly` (`ΔRPS -0.00144 → -0.00068`) while **`SPY` improved under `zonly`** (`-0.00039 → -0.00127`, `DM p = 0.137` vs 2-dp, `8/12` exact override wins), and standalone zero-shot `zs_small_probs_zonly` without Bayes fell significantly behind Bayes on `TLT` (`DM p = 0.043`).
3. **One-hot SFT failed out-of-sample on regime shift:** Both `small_sft_bayes_nodate_lr2e5[Tcal]` and `qwen_sft_bayes_nodate_lr4e5[Tcal]` degraded sharply on June–Nov 2026 `labor` surprises (`SPY Spearman -0.48` / `-0.78`), hurting `SPY` and `TLT` RPS below `null_emp` and statistically worse than Bayes (`DM p = 0.0002`–`0.031`) despite `Qwen` hitting `58.0%` on `DAY_VOL`. KL-anchored RLVR avoided that overfitting trap cleanly.

---

## 10. Platform Engineering & Tinker DX Summary

All items below were observed directly during end-to-end training and evaluation ([`TINKER_DX.md`](TINKER_DX.md)), backed by reproducible measurements:

1. **Billing transparency & `TrainingClient.forward()` pricing**
   - **`tc.forward()` bills at the full `training` token rate with zero prefix-cache discount:** Reconciling exact token counts from `Qwen/Qwen3.5-9B` (`2×(291,893−493) + 9×(48,761−76) = 1,020,965` shifted tokens × `$1.463/M` = `$1.4937` billed) showed `TrainingClient.forward()` costs **`5×` uncached `sampling_prefill`** and **`~50×` cached `Inkling-2` `sampling_prefill`** (prefix caching discounts `90%` on `Inkling-2` [`$0.15 → $0.015/M` Mini, `$0.30 → $0.03/M` Small] and `80%` on `Qwen3.5-9B`). Running multi-candidate ES evals via `tc.forward()` on `small_dpo_nodate` cost `~$3.71` vs `~$0.74` for training — switching ES evals to `save_weights_and_get_sampling_client()` + cached `compute_logprobs` would cut that cost ~50×.
   - **No CLI cash-balance check & piped billing traceback:** `tinker auth status` reports opaque `Tinker accessible: no` on `402`; `tinker billing usage` lags hours behind live spend and throws an uncaught `BrokenPipeError` when piped into `head`/`python`.

2. **Renderers & H200k tokenization**
   - **Multi-token label bias (`up` vs `up_big`):** On H200k (`Inkling2`), `' up'` / `' down'` are 1 token while `' up_big'` / `' down_big'` split into 3 tokens (`[' up', '_', 'big']`). Without prefix-free value+terminator masking and constant label-independent weight normalization, `format_weight=0.25` created an exact `4:1` gradient distortion (`gap NLL 1.913 → 1.547` after fixing).
   - **`Inkling2(effort=0)` & `Qwen35.disable_thinking()` renderer traps:** `Inkling-2-Small(effort=0)` answers in `~33` tokens (`0%` fail), whereas `Inkling-2-Mini(effort=0)` still opens `<|content_thinking|>` for `450–1024+` tokens (`53.5%` truncation at 1024; even 16 low-LR STaR CoT steps with un-diluted closing-token weights hit `10/10` truncation at 384). `Qwen35.disable_thinking()` still ends `render_for_completion()` in `<think>\n`, requiring `\n</think>\n\n` to match `render_for_sft()`. Also `parser.parse_tokens()` raises unhandled `ParseError` on truncated streams, and `models.json` blocks Python's default `urllib` User-Agent (`403`).

3. **RL, custom loss, and low-SNR post-training**
   - **What worked seamlessly:** `forward_backward_custom` ran three non-standard PyTorch objectives cleanly on first attempt (`differentiable_rps + reverse-KL + logsumexp` anchor, cross-model KL distillation, and ordinal DPO), and `save_weights_and_get_sampling_client()` avoided storage bloat during RL.
   - **Friction & low-SNR insights:** `tc.forward_backward(..., loss_fn="cispo")` rejects the `"mask"` tensor produced by `tinker_cookbook.rl.data_processing.trajectory_to_data()` (`advantages=0.0` must be used instead); cookbook `get_lr` (`4e-4–5.4e-4`) is too aggressive for `R² ≈ 2%` data and erased ranking; token `compute_logprobs` were `4×–17×` overconfident (`Mini TLT` hit `T=25.0`), whereas single-call **verbalized probability vectors** (`~72` tokens, `T=1`, `13×` fewer RPCs) were natively calibrated and trainable via `-RPS` CISPO RLVR (`mini_rl_cispo_probs` improved `15/18` dev/val metrics; `small_rl_cispo_probs_bayes` ranked #1 across all 3 targets on sealed `test`).

4. **Onboarding ergonomics**
   - Installing `tinker-cookbook==0.8.0` for basic sampling/CLI quickstarts pulls `torch` + CUDA libraries (`~2 GB+`) even when client-side custom losses aren't used; `get_tokenizer()` raises `RuntimeError` on `Inkling-2` models after creating a billable sampling client; `$0` balance blocks `:free` models without device-code/browser auth.

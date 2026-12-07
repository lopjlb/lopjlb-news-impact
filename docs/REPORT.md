# LOPJLB News Impact: `macro_v3` Research & Post-Training Report

[Paper Summary (`README.md`)](../README.md) · [Tinker Platform Notes (`TINKER_DX.md`)](TINKER_DX.md)

> **Research benchmark only.** Not an auto-trader, execution advice, or investment advice. Equations and model specifications live in [README.md §2](../README.md#2-methodology--statistical-audit).
>
> **Sealed Test Status:** `data/labels_macro_v3/test.jsonl` (`2026-06-02..2026-11-30`, $n=50$ unique sessions) was evaluated once on `2026-12-07` on the pre-registered slate (`scripts/eval_sealed_test_v3.py` -> `data/evals/macro_v3_sealed_test.json`). Sections 3-5 cover non-test development splits (`es_2023` $n=76$, `dev_2024_2025` $n=142$, `val_2026` $n=31$); Section 9 covers the one-shot `test` run. `v1`/`v2` test splits (`data/labels/*test*.jsonl`, `data/labels_v2/*test*.jsonl`) remain untouched.

---

## 1. Executive Summary

We benchmarked three active Tinker model families (`thinkingmachines/Inkling-2-Small` 594B/17B MoE, `thinkingmachines/Inkling-2-Mini` 26.4B/5.4B MoE, `Qwen/Qwen3.5-9B` 9B dense; active in `models.json`, excluding Dec 14 retiring models) across six post-training recipes against a 12-year hierarchical Empirical Bayes baseline (`bayes_hier_gls`, `har_vix`).

### Headline Findings

1. **Contamination audit caught date and raw-level `TLT` sensitivity while counterfactual flips show causal macro inference:**
   - Masking dates and period suffixes (`v3` -> `v3_nodate`) on `Inkling-2-Small` dropped `dev_2024_2025` ($n=142$) scores: `SPY` $\rho$: `+0.257` -> `+0.163` (`-0.094`), `TLT` $\rho$: `+0.423` -> `+0.362` (`-0.061`), `day_vol` acc: `60.6%` -> `50.7%` (`-9.9 pp`), `labor` $\rho$: `+0.730` -> `+0.455`. All post-training runs used `v3_nodate` or `v3_bayes_nodate`.
   - **Level masking (`v3_zonly` / `v3_bayes_zonly`, rounded regime `VIX~16, TNX~4.5`, no raw levels):** `SPY` held across logprobs (`+0.188`, `RPS 0.13878`) and verbalized probs (`zs_small_probs_zonly` `RPS 0.13759`, `zs_small_probs_bayes_zonly` `RPS 0.13665`, `NLL 1.409`, `small_rl_cispo_probs_bayes_zonly` `RPS 0.13720`). `TLT` dropped across every variant: `zs_small_v3_nodate[Tcal]` `+0.362` -> `+0.234` (`RPS 0.16974` -> `0.17653`, DM $p$: `0.006` -> `0.465`), `zs_small_probs_nodate` `+0.349` -> `+0.183` (`RPS 0.17470` -> `0.18427`, below `null_emp 0.18331`), and `small_rl_cispo_probs_bayes` lost `84%` of exact `TLT` RPS gains (`94%` vs 2-dp prior: `-0.00185` -> `-0.00011`, DM $p$: `0.0076` -> `0.8786`). Potential drivers: residual `2024-2025` raw-level familiarity and lost revision/`previous` signal on `<6`-history series.
   - **Sign-flip counterfactuals ($n=40$, `v3_nodate`):** negating surprises and $z$-scores yielded `Inkling-2-Small` `TLT` $\rho_{\text{orig,flip}} = -0.950$ (`100.0%`, `29/29`), `SPY` $-0.836$ (`90.0%`, `18/20`); `Inkling-2-Mini` `TLT` $-0.744$ (`93.1%`, `27/29`), `SPY` $-0.823$ (`85.0%`, `17/20`); `Qwen/Qwen3.5-9B` `SPY` `10.0%` (`2/20`, inverted beat heuristic), `TLT` `79.3%` (`23/29`, `2.5%` flip rate).
   - On `val_2026` (`2026-01..05`, $n=31$), masking raised `Inkling-2-Small` `SPY` $\rho$ (`v3 +0.371` -> `v3_nodate +0.381` -> `v3_zonly +0.386` -> `v3_bayes_nodate +0.407`, `RPS 0.11540` vs Bayes `0.12276`).

2. **Cookbook `get_lr` erases ranking under $R^2 \approx 2\%$:**
   - Prefix-free SFT on `Inkling-2-Mini` ($n=493$) monotonically degraded `TLT` $\rho$ with LR: `lr=4e-5` `+0.300` -> `lr=3e-4` `+0.171` -> `lr=5e-4` `+0.013`; `SPY` $\rho$ fell from `+0.162` to `-0.047` / `-0.042`. Even `lr=2e-5` on `Small` lowered `TLT` $\rho$ (`+0.362` -> `+0.255`) while calibrating scale (`SPY` raw RPS `0.1778` -> `0.1449`).
   - On `Qwen/Qwen3.5-9B`, low-LR hybrid Bayes SFT (`lr=4e-5`, `0.09 GB`, 6 min) improved all metrics on `dev_2024_2025` (`SPY RPS 0.16064` -> `0.14518`, `TLT` $\rho$ `-0.008` -> `+0.152`, `VOL` `53.5%` -> `59.2%`) and `val_2026` (`SPY RPS 0.15213` -> `0.12811`, `TLT` $\rho$ `-0.182` -> `+0.298`, `VOL` `48.4%` -> `61.3%`).

3. **Token `compute_logprobs` are `4x-17x` overconfident; verbalized probability vectors run calibrated at $T=1.0$ (`13x` fewer RPCs):**
   - Fitting $T \in [0.25, 25.0]$ on `es_2023` ($n=76$) gave $T_{\text{SPY}} \in [4.21, 7.80]$, $T_{\text{TLT}} \in [10.81, 17.35]$, $T_{\text{VOL}} \in [4.69, 7.65]$ for `Small`, while `Mini` hit the $T=25.0$ upper bound on `TLT` in 3 of 4 modes.
   - Single-call explicit 3-line probability outputs (`zs_small_probs_nodate`, ~40 tokens, `0.0%` parse fails, no prior, $T=1.0$) reached `dev_2024_2025` `SPY NLL 1.397` / `Brier 0.713` (lowest across 48 runs), `SPY RPS 0.13699` (Bayes `0.13769`), `TLT` $\rho = +0.349$ / `RPS 0.17470` (Bayes `+0.237` / `0.17868`), and `val_2026` `SPY RPS 0.11677` / `VOL 64.5%`.

4. **Verifiable $-\text{RPS}$ CISPO RLVR improved both `Mini` and `Small`, subject to selective-override and level-masking caveats:**
   - `mini_rl_cispo_probs` (no prior, 12 steps) improved `15/18` metrics (`8/9` dev, `7/9` val; parse fails `18.3%` -> `0.0%`), lifting `dev SPY RPS 0.15362` -> `0.14304`, `TLT` $\rho$ `-0.019` -> `+0.253`, and `val_2026 SPY` $\rho$ `+0.078` -> `+0.326` (3 regressions: `dev SPY` $\rho$ `+0.057` -> `-0.015`, `val_2026 TLT` $\rho$ `+0.166` -> `-0.144`, `val_2026 TLT NLL 1.391` -> `1.394`).
   - `small_rl_cispo_probs_bayes` (4 steps, `KL=0.0082`, `0%` parse fails, $T=1.0$) beat `bayes_hier_gls_exp` / `har_vix_exp` in point RPS on all three `dev_2024_2025` targets (`SPY 0.13730`, `TLT 0.17661`, `VOL 0.13684`). It copies the 2-decimal prompt prior ($\|p - p_{\text{prior}}\|_1 \le 0.025$) on ~85% of rows (`126/142` SPY, `121/142` TLT, `129/142` VOL) and overrides selectively on `dev TLT` (`14/21` 2-dp wins, $\rho(\Delta\text{EV}, y) = +0.348$; $\Delta\text{RPS} = -0.00208$ exact, DM $p = 0.0042$, $P = 0.993$). Caveats: `v3_bayes_zonly` cut exact `TLT` gain to `-0.00033` (DM $p = 0.627$), and `val_2026` ($n=31$) reversed on `TLT` (`1/10` 2-dp wins, $\Delta\text{RPS} = +0.00369$, DM $p = 0.0595$).

5. **Econometric vs LLM comparison (`dev_2024_2025`, $n=142$):**
   - **`TLT_GAP`:** `v3_nodate` `Small` models beat `bayes_hier_gls_exp` (`0.17868`) significantly: `zs_small_v3_nodate[Tcal]` `0.16974` (DM $p=0.006$, $P=1.00$), `yao_es` `0.17143` ($p=0.002$), `small_rl_cispo_probs_bayes` `0.17661` ($p=0.004$). Level-masked `zonly` variants did not ($p=0.27$-$0.63$), and Bayes (`0.10957`) led all `Small` runs on `val_2026`.
   - **`SPY_GAP`:** Six `Small` variants edged `bayes_hier_gls_exp` (`0.13769`, range `0.13662`-`0.13731`), all beating `null_emp` (`0.15075`, DM $p \le 0.0005$) and indistinguishable from Bayes ($p = 0.15$-$0.98$). Edge concentrated in multi-print `labor` bundles ($n=22$: Bayes $\rho = -0.016$ vs `zs_small_v3_nodate[Tcal]` `+0.455`).
   - **`DAY_VOL`:** `har_vix_exp` (`62.0%`, `RPS 0.13757`) beat all unanchored LLMs; prior-anchored `small_rl_cispo_probs_bayes` reached `0.13684` (DM $p=0.345$).
   - **Causal `es_2023` selection ($n=76$):** Selecting by `es_2023` NLL helped `TLT` (`0.17143`, DM $p=0.002$) but hurt `SPY` (picked `mini_sft_bayes_nodate_lr4e5[Tcal]`, `dev 0.14313`, DM $p=0.071$) and `VOL` (`0.13937`, DM $p=0.199$), reflecting small-$n$ selection variance.

6. **Sealed `test` (`2026-06-02..2026-11-30`, $n=50$):**
   - Prior-anchored CISPO RLVR finished #1 in point RPS across all three targets (`small_rl_cispo_probs_bayes_zonly` `SPY 0.17435`, $P>b=0.86$, DM $p=0.171$; `small_rl_cispo_probs_bayes` `TLT 0.15001`, $P>b=0.81$, DM $p=0.471$, `VOL 0.15994`, $P>h=0.69$). No difference vs Bayes clears $p < 0.05$ at $n=50$ ($\rho_{\text{MDE}} = 0.387$). SFT models reversed on June-Nov 2026 `labor` surprises (`SPY` $\rho = -0.178$ / `-0.232`, `TLT` DM $p \le 0.031$ worse than Bayes).

---

## 2. Dataset & Nested Causality Design

- **Source:** `data/labels_macro_v3/{train,val,test}.jsonl` (unique pre-open U.S. macro clusters, `0` multi-cluster days, dividend-adjusted daily gaps with trailing 20-session baseline `BASELINE_SESSIONS=20`).
- **Splits (zero test leakage):**
  - `train_inner` (`2015-2022`, $n=493$; 45 `2014` burn-in sessions excluded from fits): bucket thresholds and centroids.
  - `es_2023` (`2023`, $n=76$): early stopping, $T \in [0.25, 25.0]$ calibration, Yao stacking weights.
  - `dev_2024_2025` (`2024-2025`, $n=142$): development ablation suite.
  - `val_2026` (`2026-01..05`, $n=31$; matches `v2` `next_open_val`): pre-test `2026` check.
  - `test` (`2026-06-02..2026-11-30`, $n=50$; `39` pre-Nov / `11` Nov+): one-shot frozen test (§9). `v1`/`v2` test splits remain untouched.
- **Masking tiers (`news_impact/audit_v3.py`):**
  - `v3`: exact `YYYY-MM-DD` UTC stamp and period suffix `(Mar)`.
  - `v3_nodate`: replaced by `Release slot: HH:MM ET, Weekday (date masked)` with period suffixes stripped (`0/742` non-test leaks; 4-digit regex hits in `train_inner` were only numeric prints near `2000 K` and returns `-0.2084`/`+0.1905`).
  - `v3_zonly`: `v3_nodate` without raw `actual`/`estimate`/`prev` values, with regime features rounded (`VIX` step 2, `TNX` 0.5, `prior_CPI_YoY` 0.5, `corr60d` 0.1).
  - `v3_bayes_{nodate,zonly}`: appends strictly causal annual expanding-window Bayesian Student-$t$ and HAR-VIX probabilities.
- **2023 regime skew & upstream unit quirk:** Because `es_2023` had `64.9%` (`37/57`) up non-flat `SPY` gaps, unregularized SFT selected slightly bull-skewed checkpoints (e.g., `mini_sft_nodate_lr4e5` mean $P(\text{up}) = 0.425$). In `train.jsonl`, `Housing Starts` (`32 M`, `3 K`) and `Building Permits` (`25 M`, `3 K`) retain three historical `K`-unit rows to preserve checkpoint lineage; `scripts/demo_macro.py` unit-aligns historical surprises onto modal units at inference (`sd`: `16.75` -> `0.089` and `8.86` -> `0.065`).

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

### 3.2 Sign-Flip Counterfactual Audit ($n=40$ highest-$\lvert z \rvert$ `dev_2024_2025` sessions, `v3_nodate`)

| Model | SPY $\rho(\text{orig}, \text{flip})$ | SPY Sign-Flip Rate | SPY Mean $\lvert\Delta E\rvert$ (bps) | SPY Macro Dir. Consistency (CPI) | TLT $\rho(\text{orig}, \text{flip})$ | TLT Sign-Flip Rate | TLT Mean $\lvert\Delta E\rvert$ (bps) | TLT Macro Dir. Consistency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Inkling-2-Small` | **`-0.8362`** | **`85.0%`** | `55.1` | **`90.0%` (`18/20`)** | **`-0.9501`** | **`82.5%`** | `70.9` | **`100.0%` (`29/29`)** |
| `Inkling-2-Mini` | `-0.8233` | `75.0%` | `50.5` | `85.0%` (`17/20`) | `-0.7437` | `75.0%` | `54.2` | `93.1%` (`27/29`) |
| `Qwen/Qwen3.5-9B` | `-0.5235` | `55.0%` | `53.6` | `10.0%` (`2/20`, inverted) | `+0.4824` | `2.5%` | `16.0` | `79.3%` (`23/29`) |

`v3` date memorization is measurable on `2024-2025` for `Inkling-2-Small` (`-0.094` SPY, `-0.061` TLT, `-9.9 pp` VOL under masking). The `v3_nodate` -> `v3_zonly` `TLT` drop (`+0.362` -> `+0.234` logprobs, `+0.349` -> `+0.183` verbalized probs, `+0.298` -> `+0.240` CISPO) reflects either residual raw-level familiarity or unrounded revision/`previous` signal. Counterfactual flips show causal macro inference in both `Inkling-2` models. Note `val_2026` (`2026-01..05`) precedes `Inkling-2-Small`'s Nov `2026` release.

---

## 4. Master Benchmark Comparison (`dev_2024_2025`, $n=142$, Test Sealed)

Source: `data/evals/macro_v3_master_report.json` (`scripts/compare_all_v3.py`, 48 SPY/TLT and 45 VOL entries). `CW_0`: one-sided Clark-West MSPE $p$-value vs `null_emp`. `DM_b`: two-sided Diebold-Mariano HAC $p$-value on RPS vs `bayes_hier_gls_exp` (`har_vix_exp` for VOL). `P>b`: 2000-draw session bootstrap $P(\text{model RPS} < \text{ref RPS})$.

### 4.1 Representative Models Across Paradigms (`SPY_GAP`, `TLT_GAP`, `DAY_VOL`)

| Model / Recipe | Family | Mode | SPY Spear | SPY RPS | SPY NLL | SPY Brier | SPY `CW_0` | SPY `DM_b` (`P>b`) | TLT Spear | TLT RPS | TLT `DM_b` (`P>b`) | VOL Acc / RPS |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `null_emp` | Econ | tabular | `-0.023` | `0.15075` | `1.570` | `0.787` | - | - | `-0.070` | `0.18331` | - | - |
| `bayes_hier_gls_2022` | Econ | tabular | `+0.238` | `0.13810` | `1.423` | `0.738` | `0.181` | `0.652` (`0.33`) | `+0.224` | `0.17939` | `0.542` (`0.26`) | - |
| `bayes_hier_gls_exp` / `har_vix_exp` | Econ | tabular | `+0.183` | `0.13769` | `1.417` | `0.737` | `0.219` | ref | `+0.237` | `0.17868` | ref | `62.0%` / `0.13757` |
| `zs_small_v3[Tcal]` *(dated, ref only)* | Small ZS | `v3` | `+0.257` | `0.13360` | `1.407` | `0.735` | `0.002` | `0.343` (`0.79`) | `+0.423` | `0.16375` | `0.000` (`1.00`) | `60.6%` / `0.15339` |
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
| `yao_es(mini_sft_bayes_nod, econ)` *(SPY)* | Causal Stack | `bayes_nd` | `+0.128` | `0.14313` | `1.450` | `0.751` | `0.074` | `0.071` (`0.05`) | - | - | - | - |
| `yao_es(zs_small_v3_bayes_, econ)` *(TLT)* | Causal Stack | `bayes_nd` | - | - | - | - | - | - | `+0.324` | `0.17143` | **`0.002` (`1.00`)** | - |
| `yao_es(zs_mini_probs_baye, econ)` *(VOL)* | Causal Stack | `bayes_nd` | - | - | - | - | - | - | - | - | - | `62.7%` / `0.13937` |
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

### 4.2 Prior-Copying & Selective-Override Audit (`scripts/compare_all_v3.py`)

`v3_bayes_nodate` and `v3_bayes_zonly` display 2-decimal rounded Bayesian bucket probabilities in the prompt. We audit $\|p - p_{\text{prior}}\|_1$ against both exact unrounded `bayes_hier_gls_exp`/`har_vix_exp` probabilities and the renormalized 2-decimal prompt prior (`2dp`), reporting all-row $\rho_{\text{all}}(\Delta\text{EV}, y)$ and override-only $\rho_{\text{ov}}(\Delta\text{EV}, y)$. Rounding to 2 decimals alone shifts `dev_2024_2025` RPS by `-0.00006` (SPY), `-0.00023` (TLT), `+0.00008` (VOL), and `val_2026` RPS by `+0.00004`, `+0.00020`, `-0.00035`.

**A. Blind `dev_2024_2025` (`n=142`):**

| Model | Target | Mean `L1` (`2dp` / `exact`) | Copy `≤0.025` (`2dp` / `exact`) | Override Wins (`2dp` / `exact`) | $\rho_{\text{all}}$ / $\rho_{\text{ov}}(\text{2dp})$ | $\Delta\text{RPS}$ (`exact` / `vs 2dp`) | `DM_p` (`exact` / `2dp`) | `P>b` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `zs_small_probs_bayes_nodate` | SPY | `0.0200` / `0.0264` | `119` / `112` | `9/23` / `12/30` | `+0.024` / `+0.186` | `-0.00038` / `-0.00032` | `0.641` / `0.681` | `0.598` |
| `zs_small_probs_bayes_nodate` | TLT | `0.0182` / `0.0263` | `115` / `108` | `14/27` / `21/34` | `+0.201` / `+0.430` | `-0.00144` / `-0.00121` | `0.107` / `0.176` | `0.939` |
| `zs_small_probs_bayes_nodate` | VOL | `0.0127` / `0.0175` | `128` / `127` | `7/14` / `7/15` | - | `-0.00062` / `-0.00070` | `0.471` / `0.397` | `0.781` |
| **`small_rl_cispo_probs_bayes`** | SPY | `0.0178` / `0.0247` | `126` / `121` | `7/16` / `9/21` | `-0.008` / `+0.150` | `-0.00039` / `-0.00033` | `0.683` / `0.720` | `0.569` |
| **`small_rl_cispo_probs_bayes`** | **TLT** | `0.0157` / `0.0244` | `121` / `117` | **`14/21` / `18/25`** | `+0.258` / **`+0.348`** | **`-0.00208` / `-0.00185`** | **`0.004` / `0.008`** | **`0.993`** |
| **`small_rl_cispo_probs_bayes`** | VOL | `0.0104` / `0.0154` | `129` / `129` | `9/13` / `9/13` | - | `-0.00073` / `-0.00081` | `0.345` / `0.274` | `0.844` |
| `small_rl_cispo_probs_bayes_zonly` | SPY | `0.0195` / `0.0258` | `115` / `110` | `13/27` / `15/32` | `+0.058` / `+0.354` | `-0.00048` / `-0.00042` | `0.472` / `0.499` | `0.768` |
| `small_rl_cispo_probs_bayes_zonly` | **TLT** | `0.0145` / `0.0228` | `117` / `112` | `15/25` / `18/30` | `+0.187` / `+0.176` | `-0.00033` / **`-0.00011`** | **`0.627` / `0.879`** | `0.683` |
| `zs_small_probs_bayes_zonly` | SPY | `0.0211` / `0.0271` | `114` / `108` | `16/28` / `18/34` | `+0.078` / **`+0.477`** | `-0.00104` / `-0.00098` | `0.152` / `0.150` | `0.921` |
| `zs_small_probs_bayes_zonly` | TLT | `0.0186` / `0.0266` | `113` / `105` | `14/29` / `22/37` | `+0.190` / `+0.170` | `-0.00049` / `-0.00026` | `0.522` / `0.733` | `0.729` |
| `zs_small_probs_nodate` *(no prior)* | SPY | `0.3296` / `0.3303` | `0` / `0` | `77/142` | `-0.087` | `-0.00069` / `-0.00064` | `0.812` / `0.828` | `0.588` |
| `zs_small_probs_nodate` *(no prior)* | TLT | `0.4987` / `0.4998` | `0` / `0` | `80/142` / `81/142` | **`+0.318`** | `-0.00398` / `-0.00375` | `0.406` / `0.433` | `0.824` |
| `zs_small_probs_zonly` *(no prior)* | TLT | `0.5415` / `0.5427` | `0` / `0` | `61/142` | `+0.139` | **`+0.00559` / `+0.00582`** | `0.273` / `0.253` | `0.112` |
| `zs_mini_probs_bayes_nodate` | SPY | `0.0455` / `0.0525` | `85` / `84` | `18/57` / `18/58` | `+0.000` / `-0.021` | `+0.00207` / `+0.00213` | `0.254` / `0.234` | `0.114` |
| `zs_qwen9b_probs_bayes_nodate` | SPY | `0.0860` / `0.0947` | `108` / `107` | `10/34` / `9/35` | `-0.129` / `-0.070` | `+0.00386` / `+0.00392` | `0.106` / `0.100` | `0.032` |

**B. Secondary `val_2026` (`2026-01..05`, $n=31$): `TLT` override reversal vs `SPY` continuity**

| Model | Target | Copy `≤0.025` (`2dp` / `exact`) | Override Wins (`2dp` / `exact`) | $\rho_{\text{all}}$ / $\rho_{\text{ov}}(\text{2dp})$ | $\Delta\text{RPS}$ (`exact` / `vs 2dp`) | `DM_p` (`exact` / `2dp`) | `P>b` |
|---|---|---:|---:|---:|---:|---:|---:|
| `zs_small_probs_bayes_nodate` | SPY | `27` / `27` | `3/4` / `3/4` | `+0.309` / `-0.400` | `-0.00137` / `-0.00141` | `0.199` / `0.189` | `0.947` |
| `zs_small_probs_bayes_nodate` | **TLT** | `25` / `23` | **`0/6` / `1/8`** | `-0.234` / `-0.314` | **`+0.00166` / `+0.00146`** | **`0.000` / `0.002`** | **`0.000`** |
| `small_rl_cispo_probs_bayes` | SPY | `24` / `24` | `6/7` / `6/7` | `+0.399` / `-0.286` | `-0.00268` / `-0.00272` | `0.296` / `0.281` | `0.894` |
| `small_rl_cispo_probs_bayes` | **TLT** | `21` / `19` | **`1/10` / `3/12`** | `-0.223` / `-0.346` | **`+0.00369` / `+0.00349`** | **`0.060` / `0.079`** | **`0.005`** |
| `small_rl_cispo_probs_bayes_zonly` | SPY | `24` / `23` | `6/7` / `6/8` | `+0.289` / `-0.429` | `-0.00240` / `-0.00245` | `0.259` / `0.246` | `0.896` |
| `small_rl_cispo_probs_bayes_zonly` | **TLT** | `23` / `22` | **`1/8` / `2/9`** | `-0.296` / `-0.357` | **`+0.00777` / `+0.00757`** | `0.172` / `0.181` | **`0.005`** |
| `zs_small_probs_bayes_zonly` | SPY | `25` / `25` | `5/6` / `5/6` | `+0.211` / `+0.829` | `-0.00289` / `-0.00294` | `0.142` / `0.129` | `0.953` |
| `zs_small_probs_bayes_zonly` | **TLT** | `24` / `23` | **`1/7` / `2/8`** | `-0.271` / `-0.214` | `+0.00218` / `+0.00198` | `0.059` / `0.112` | **`0.020`** |

### 4.3 `val_2026` Summary (`2026-01..05`, $n=31$)

- **SPY top date-masked:** `zs_small_v3_bayes_nodate[Tcal]` (`+0.407`, `RPS 0.11540`), `zs_small_probs_nodate` (`+0.333`, `RPS 0.11677`, `NLL 1.263`), `zs_small_v3_nodate[Tcal]` (`+0.381`, `RPS 0.11838`), `small_dpo_nodate[Tcal]` (`+0.418`, `RPS 0.11891`), `zs_small_probs_zonly` (`+0.349`, `RPS 0.11933`), `zs_small_probs_bayes_zonly` (`+0.383`, `RPS 0.11987`), `small_rl_cispo_probs_bayes` (`+0.408`, `RPS 0.12008`), `small_rl_cispo_probs_bayes_zonly` (`+0.374`, `RPS 0.12036`); all beat `bayes_hier_gls_exp` (`+0.366`, `RPS 0.12276`).
- **TLT top date-masked:** `zs_mini_probs_bayes_nodate` (`+0.278`, `RPS 0.10765`), `bayes_hier_gls_exp` (`+0.285`, `RPS 0.10957`), `zs_qwen9b_probs_bayes_nodate` (`+0.205`, `RPS 0.10959`), `zs_small_probs_bayes_nodate` (`+0.264`, `RPS 0.11123`), `zs_small_probs_bayes_zonly` (`+0.244`, `RPS 0.11175`), `qwen_sft_bayes_nodate_lr4e5` (`+0.298`, `RPS 0.11207`), `small_rl_cispo_probs_bayes` (`+0.241`, `RPS 0.11326`), `small_rl_cispo_probs_bayes_zonly` (`+0.117`, `RPS 0.11734`).
- **VOL top date-masked:** `qwen_sft_bayes_nodate_lr4e5` (`61.3%`, `RPS 0.14348`), `mini_sft_bayes_nodate_lr4e5` (`58.1%`, `RPS 0.14772`, monotone), `mini_rl_cispo_probs` (`61.3%`, `RPS 0.15065`), `zs_small_probs_nodate` (`64.5%`, `RPS 0.15887`), vs `har_vix_exp` (`48.4%`, `RPS 0.16040`).

### 4.4 Economic Subgroup Breakdown (`dev_2024_2025` `SPY_GAP` Spearman)

| Model | `inflation` ($n=64$) | `labor` ($n=22$) | `growth_activity` ($n=42$) | `prior_CPI >= 3.0%` ($n=60$) | `corr_60d > 0` ($n=105$) |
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

## 5. Recipe Diagnostics & Failure Modes

- **STaR CoT SFT (`mini_star_cot_nodate-step16`):** Truncated `100%` at `1024` tokens during greedy sampling; unthinking `compute_logprobs` is OOD (`SPY` $\rho$ `-0.162` raw / `-0.129` `[Tcal]`; `run_star_cot` early-stopped on no-thinking `tc.forward` groups). After fixing closing-delimiter dilution ($1/n_{\text{think}}$ via `think_close_weight=1.0`, `think_min_tok_weight=0.15`), `Qwen3.5` `bw=0` `<think>` masking, and cached delimiter artifacts in `build_cot_sft_datum` (`news_impact/post_train_v3.py`), a 16-step check on `Inkling-2-Mini:peft:65536:free` (`lr=5e-5`, 184 traces, mean 168.3 thinking tokens) still truncated `10/10` at `max_tokens=384` because base `Mini` emits `450-1024+` thinking tokens (`53.5%` truncated at 1024).
- **DPO likelihood displacement (`mini_dpo_nodate`, `small_dpo_nodate`):** Under noisy pairs (`w_nll=0.10`), `mini_dpo_nodate` `chosen_reward` drifted `+0.10` -> `-0.45` -> `-0.65` while `rejected_reward` dropped `-0.18` -> `-1.22` -> `-2.10` (raw `es_nll_comp`: `6.74` -> `14.46`, `6.65` at step 12). Early-stopped step 12 preserved ranking (`SPY +0.092` -> `+0.099`, `TLT +0.144` -> `+0.183`, `SPY RPS_cal 0.15655` -> `0.14650`); `small_dpo_nodate[Tcal]` kept `TLT +0.333` (`val_2026 SPY +0.418`).
- **Prefill-trained custom losses (`rps_kl`, `distill_kl`, `dpo`) on `Inkling-2-Mini`:** Because training prefilled `<|message_model|><|content_text|>`, bare-prompt greedy sampling triggered `<|content_thinking|>` and truncated `142/142` at `max_tokens=96`. Enabling `prefill_text=True` resolved this (`5/5`, `stop_reason='stop'` on saved checkpoints). `mini_distill_small_bayes` cut raw `SPY RPS 0.19867` -> `0.14789` ($T_{\text{SPY}}=0.87, T_{\text{VOL}}=1.01$, $T_{\text{TLT}}=25.00^*$) without recovering `Small` ranking (`SPY -0.006, TLT +0.129`).
- **Interrupted runs (Dec 6 22:31 PT server restart):** `mini_rps_kl_nodate` evaluated step `16/31`; `mini_rl_cispo_probs` evaluated step `12/24`; `mini_rl_cispo_discrete` (`8/24`, step 6 below step 0) was excluded.

---

## 6. Budget & Tinker Checkpoint Inventory

- **Prepaid budget:** `$50.00` cap (warn threshold `>$10`/run; highest single-run estimate was `$5.35` for `mini_distill_small_bayes`).
- **Posted Tinker usage (`tinker billing usage 2026-12-06 2026-12-09`, `cost_data_through: 2026-12-07T00:00:00Z`, buckets through `2026-12-07T14:00:00Z`):** `$18.88` posted (`$18.8771`; `Inkling-2-Mini $12.79`, `Inkling-2-Small $3.70`, `Qwen/Qwen3.5-9B $2.39`, `:free $0.00`, storage `$0.00`; Dec 7 `16:00-18:35Z` buckets still lag).
- **`tc.forward()` billing reconciliation:** Reconciling exact `Qwen/Qwen3.5-9B` shifted training tokens proved `TrainingClient.forward()` bills at the full `training` rate (no prefix-cache discount), while `sampling_prefill` prefix-caching discounts `90%` on `Inkling-2` (`$0.15` -> `$0.015/M` Mini, `$0.30` -> `$0.03/M` Small) and `80%` on `Qwen/Qwen3.5-9B` (`$0.30` -> `$0.06/M`):

$$2(291{,}893 - 493) + 9(48{,}761 - 76) = 1{,}020{,}965 \text{ tokens} \times \$1.463/\text{M} = \$1.4937$$

  Uncached script estimate sum: `$34.95` (`$34.59` non-test + `$0.3552` sealed test across 9 runs). True-rate projected total: `~$34-$36 / $50.00` (`~$14-$16` headroom).
- **Checkpoints (`3 / 100`, `8.72 / 100 GB`, `$0.00` storage):** 14 superseded checkpoints (`15.82 GB`, down from `17 / 100`, `24.54 GB`) deleted via `tinker.RestClient()`; finalist adapters (`tinker://<run-id>/sampler_weights/<name>` resolved at runtime or via `--checkpoint`):
  1. `small_rl_cispo_probs_bayes-step4` (`4.17 GB`)
  2. `small_sft_bayes_nodate_lr2e5-step36` (`4.17 GB`)
  3. `mini_rl_cispo_probs-step12` (`0.37 GB`)

---

## 7. Live CLI Demo (FinancialJuice RSS Format)

`scripts/demo_macro.py` parses US release lines (`US <Event> Actual[:] X (Forecast[:] Y, Previous[:] Z[, Revised [from|to] W])`), handles thousands commas, `$`, consistent `%`/`K`/`M`/`B`/`T` units, canonical FMP aliases, US-only RSS XML filtering, and latest-timestamp cluster grouping (`--all-rss-items` to expand). It computes strictly pre-2026 causal $z_{e,t}$ against `data/labels_macro_v3/train.jsonl`, runs offline Bayesian Student-$t$ and HAR-VIX inference (`$0.00`), and optionally scores a Tinker checkpoint (`--scoring-mode probs` or exact `logprobs` with `--no-zs-suffix` for SFT). On `2026-12-07`, a live GET against `financialjuice.com/feed.ashx?xy=rss` returned HTTP 200 valid XML (`0` US `Actual` entries in that window), followed by HTTP `429` on immediate retry:

```bash
# Offline Bayesian econometric forecast ($0.00)
.venv/bin/python scripts/demo_macro.py \
  --line "US CPI YoY (Nov) Actual 2.9% (Forecast 2.7%, Previous 2.6%)" \
  --line "US Core CPI MoM Actual 0.4% (Forecast 0.3%, Previous 0.3%)" \
  --vix 15.8 --tnx 4.30 --corr60d 0.35 --prior-cpi 2.6

# Single-call (~72-74 tokens) CISPO RLVR scoring
.venv/bin/python scripts/demo_macro.py --confirm-vendor-terms \
  --line "US CPI YoY (Nov) Actual 2.9% (Forecast 2.7%, Previous 2.6%)" \
  --include-bayes-prior --scoring-mode probs \
  --model thinkingmachines/Inkling-2-Small \
  --tinker-path "tinker://<run-id>/sampler_weights/small_rl_cispo_probs_bayes-step4"

# Exact logprobs scoring with SFT checkpoint (--no-zs-suffix)
.venv/bin/python scripts/demo_macro.py --confirm-vendor-terms \
  --line "US CPI YoY (Nov) Actual 2.9% (Forecast 2.7%, Previous 2.6%)" \
  --include-bayes-prior --scoring-mode logprobs --no-zs-suffix \
  --model thinkingmachines/Inkling-2-Small \
  --tinker-path "tinker://<run-id>/sampler_weights/small_sft_bayes_nodate_lr2e5-step36"
```

---

## 8. Pre-Registered Candidate Slate (Frozen Pre-Test)

Frozen before reading `data/labels_macro_v3/test.jsonl` (all strictly date-masked, paired with `v3_zonly` / `v3_bayes_zonly` ablations):
1. **Primary:** `small_rl_cispo_probs_bayes` (`step 4`, single call, $T=1.0$, `0%` fails, `v3_bayes_nodate` and `v3_bayes_zonly`).
2. **Comparator A (zero-shot):** `zs_small_probs_nodate` (`dev SPY NLL 1.397` / `Brier 0.713`, no prior), `zs_small_probs_zonly`, `zs_small_probs_bayes_nodate`, `zs_small_probs_bayes_zonly`.
3. **Comparator B (SFT / 26.4B Mini / Qwen3.5-9B & Bayes):** `small_sft_bayes_nodate_lr2e5` (`step 36`), `qwen_sft_bayes_nodate_lr4e5` (`step 62`), `mini_rl_cispo_probs` (`step 12`), vs causal pre-test `bayes_hier_gls_2026_05` / `har_vix_2026_05` (`2015-2026-05`, $n=742$), `2025` ($n=711$), and `2022` ($n=493$).

---

## 9. One-Shot Sealed Test Evaluation (`2026-06-02..2026-11-30`, $n=50$)

Source: `scripts/eval_sealed_test_v3.py` -> `data/evals/macro_v3_sealed_test.json` (`--confirm-sealed-test --confirm-vendor-terms`, uncached cost `$0.3552`, `0/200` prompt leaks across 4 prompt sets, `0.00%` (`0/50`) parse fails across 9 runs). Bucket boundaries and `es_2023` SFT temperatures stayed frozen; Bayesian baselines fit pre-test (`session < "2026-06-01"`, $n=742$). At $n=50$, 80% power ($\alpha=0.05$) requires $\lvert\rho\rvert = 0.387$.

- **Post-open EMH placebo (`SPY open->close`, $n=50$):** `bayes_hier_gls_2026_05` $\rho = -0.0932$, $R^2_{\text{CT}} = +0.50\%$, `CW_0` $p = 0.1408$ (`RPS 0.15294` vs `null_emp 0.15796`); zero target leakage.

### 9.1 `SPY_GAP` Results ($n=50$, sorted by RPS; `CW_0` vs `null_emp`, `DM_b` & `P>b` vs `bayes_hier_gls_2026_05`)

| Model / Recipe | Mode | Spear | $R^2_{\text{CT}}$ | RPS | NLL | Brier | `dir_nf` | `acc_cal` ($n$) | `CW_0` | `DM_b` (`P>b`) | `tok` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`small_rl_cispo_probs_bayes_zonly`** *(step 4)* | `bayes_zo` | `+0.018` | `+2.14%` | **`0.17435`** | **`1.546`** | `0.782` | `36.8%` | `36.8%` (`38`) | `0.108` | `0.171` (`0.86`) | `3690` |
| `zs_small_probs_bayes_zonly` *(T=1)* | `bayes_zo` | `+0.042` | `+1.65%` | `0.17482` | `1.547` | **`0.781`** | `42.1%` | `42.1%` (`38`) | `0.116` | `0.374` (`0.74`) | `3670` |
| **`small_rl_cispo_probs_bayes`** *(PRIMARY, step 4)* | `bayes_nd` | `+0.016` | `+1.52%` | `0.17523` | `1.547` | `0.782` | `39.5%` | `39.5%` (`38`) | `0.131` | `0.654` (`0.63`) | `3650` |
| `bayes_hier_regime_2026_05` (`n=742`) | tabular | `+0.066` | `+1.10%` | `0.17541` | `1.550` | `0.784` | `47.4%` | `47.4%` (`38`) | `0.184` | `0.390` (`0.79`) | - |
| `zs_small_probs_bayes_nodate` *(T=1)* | `bayes_nd` | `+0.052` | `+1.65%` | `0.17555` | `1.548` | `0.784` | `39.5%` | `39.5%` (`38`) | `0.122` | `0.934` (`0.53`) | `3630` |
| `bayes_hier_gls_2026_05` (`n=742`, ref) | tabular | **`+0.083`** | `+0.92%` | `0.17562` | `1.551` | `0.785` | `50.0%` | `50.0%` (`38`) | `0.214` | ref | - |
| `bayes_hier_gls_2025` (`n=711`) | tabular | `+0.064` | `+0.45%` | `0.17575` | `1.550` | `0.784` | `47.4%` | `47.4%` (`38`) | `0.268` | `0.791` (`0.39`) | - |
| `bayes_hier_gls_2022` (`n=493`) | tabular | `+0.041` | `+1.48%` | `0.17634` | `1.550` | `0.784` | `55.3%` | `55.3%` (`38`) | `0.091` | `0.752` (`0.37`) | - |
| `null_emp` (`n=742`) | tabular | - | `+0.00%` | `0.17809` | `1.581` | `0.789` | `52.6%` | `52.6%` (`38`) | - | - | - |
| `qwen_sft_bayes_nodate_lr4e5[Tcal]` *(step 62)* | `bayes_nd` | `-0.232` | `-2.11%` | `0.18017` | `1.606` | `0.792` | **`57.9%`** | `57.9%` (`38`) | `0.748` | `0.245` (`0.10`) | `1300` |
| `zs_small_probs_nodate` *(T=1, no prior)* | `nodate` | `+0.062` | **`+3.37%`** | `0.18185` | `1.678` | `0.842` | `26.3%` | **`62.5%`** (`16`) | **`0.087`** | `0.148` (`0.08`) | `3600` |
| `qwen_sft_bayes_nodate_lr4e5` *(raw)* | `bayes_nd` | `-0.222` | `-2.39%` | `0.18190` | `1.657` | `0.800` | `39.5%` | `42.9%` (`35`) | `0.758` | `0.140` (`0.06`) | `1300` |
| `zs_small_probs_zonly` *(T=1, no prior)* | `zonly` | `+0.031` | `+2.99%` | `0.18263` | `1.698` | `0.839` | `21.1%` | `61.5%` (`13`) | `0.108` | `0.126` (`0.09`) | `3600` |
| `small_sft_bayes_nodate_lr2e5[Tcal]` *(step 36)* | `bayes_nd` | `-0.178` | `-4.15%` | `0.18287` | `1.642` | `0.811` | `42.1%` | `48.5%` (`33`) | `0.905` | `0.009` (`0.00`) | `1660` |
| `mini_rl_cispo_probs` *(step 12, 26B)* | `nodate` | `-0.050` | `+0.07%` | `0.18320` | `1.623` | `0.809` | `26.3%` | `45.5%` (`22`) | `0.315` | `0.115` (`0.04`) | `3600` |
| `small_sft_bayes_nodate_lr2e5` *(raw)* | `bayes_nd` | `-0.175` | `-4.90%` | `0.18757` | `1.735` | `0.840` | `18.4%` | `58.3%` (`12`) | `0.882` | `0.002` (`0.00`) | `1660` |

### 9.2 `TLT_GAP` and `DAY_VOL` Results (`n=50`, sorted by RPS)

| Model / Recipe | Mode | TLT Spear | TLT $R^2_{\text{CT}}$ | TLT RPS | TLT NLL | TLT `dir_nf` (`acc_cal`) | TLT `DM_b` (`P>b`) | VOL Acc (`mF1`) | VOL RPS | VOL NLL | VOL `DM_h` (`P>h`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`small_rl_cispo_probs_bayes`** *(step 4)* | `bayes_nd` | `+0.153` | `-4.10%` | **`0.15001`** | `1.482` | `61.1%` (`62.9%`) | `0.471` (`0.81`) | `54.0%` (`0.524`) | **`0.15994`** | **`0.913`** | `0.488` (`0.69`) |
| `small_rl_cispo_probs_bayes_zonly` *(step 4)* | `bayes_zo` | `+0.140` | `-3.80%` | `0.15076` | `1.482` | `58.3%` (`60.0%`) | `0.679` (`0.66`) | `56.0%` (**`0.541`**) | `0.16181` | `0.934` | `0.955` (`0.44`) |
| `zs_small_probs_bayes_zonly` *(T=1)* | `bayes_zo` | `+0.114` | `-3.57%` | `0.15105` | **`1.480`** | `61.1%` (`61.1%`) | `0.788` (`0.59`) | `54.0%` (`0.524`) | `0.16071` | `0.922` | `0.552` (`0.65`) |
| `zs_small_probs_bayes_nodate` *(T=1)* | `bayes_nd` | `+0.108` | `-4.79%` | `0.15106` | `1.483` | **`63.9%`** (`63.9%`) | `0.835` (`0.59`) | `54.0%` (`0.528`) | `0.16119` | `0.920` | `0.769` (`0.57`) |
| `bayes_hier_gls_2025` / `har_vix_2025` (`n=711`) | tabular | `+0.122` | `-2.69%` | `0.15125` | `1.485` | `58.3%` (`58.3%`) | `0.836` (`0.56`) | `52.0%` (`0.500`) | `0.16138` | `0.930` | `0.346` (`0.84`) |
| `bayes_hier_gls_2022` (`n=493`) | tabular | **`+0.164`** | **`+1.59%`** | `0.15130` | `1.481` | **`63.9%`** (**`65.7%`**) | `0.950` (`0.50`) | - | - | - | - |
| `bayes_hier_gls_2026_05` / `har_vix_2026_05` (`n=742`) | tabular | `+0.114` | `-2.38%` | `0.15144` | `1.485` | `55.6%` (`57.1%`) | ref | `52.0%` (`0.504`) | `0.16173` | `0.933` | ref |
| `bayes_hier_regime_2026_05` (`n=742`) | tabular | `+0.114` | `-2.91%` | `0.15167` | `1.486` | `61.1%` (`61.1%`) | `0.221` (`0.16`) | - | - | - | - |
| `zs_small_probs_nodate` *(T=1, no prior)* | `nodate` | `+0.082` | `-8.13%` | `0.15785` | `1.518` | `25.0%` (`50.0%`) | `0.336` (`0.16`) | `48.0%` (`0.387`) | `0.19175` | `1.043` | `0.169` (`0.02`) |
| `null_emp` (`n=742`) | tabular | - | `+0.00%` | `0.15918` | `1.552` | `55.6%` (`55.6%`) | - | - | - | - | - |
| `mini_rl_cispo_probs` *(step 12, 26B)* | `nodate` | `-0.093` | `-10.81%` | `0.15918` | `1.490` | `22.2%` (`38.1%`) | `0.116` (`0.06`) | `46.0%` (`0.289`) | `0.19191` | `1.030` | `0.075` (`0.04`) |
| `qwen_sft_bayes_nodate_lr4e5[Tcal]` *(step 62)* | `bayes_nd` | `-0.219` | `-2.20%` | `0.16110` | `1.556` | `38.9%` (`38.9%`) | `0.031` (`0.03`) | **`58.0%`** (`0.535`) | `0.18050` | `0.992` | `0.073` (`0.06`) |
| `qwen_sft_bayes_nodate_lr4e5` *(raw)* | `bayes_nd` | `-0.232` | `-6.42%` | `0.16223` | `1.575` | `36.1%` (`36.1%`) | `0.003` (`0.02`) | **`58.0%`** (`0.535`) | `0.18153` | `1.019` | `0.209` (`0.06`) |
| `zs_small_probs_zonly` *(T=1, no prior)* | `zonly` | `-0.030` | `-9.73%` | `0.16339` | `1.573` | `19.4%` (`43.8%`) | `0.043` (`0.05`) | `44.0%` (`0.315`) | `0.19873` | `1.072` | `0.116` (`0.01`) |
| `small_sft_bayes_nodate_lr2e5[Tcal]` *(step 36)* | `bayes_nd` | `-0.062` | `-8.63%` | `0.16385` | `1.573` | `58.3%` (`58.3%`) | `0.000` (`0.00`) | `54.0%` (`0.529`) | `0.16852` | `0.948` | `0.380` (`0.20`) |
| `small_sft_bayes_nodate_lr2e5` *(raw)* | `bayes_nd` | `-0.061` | `-10.39%` | `0.16488` | `1.586` | `61.1%` (`61.1%`) | `0.000` (`0.00`) | `54.0%` (`0.529`) | `0.17106` | `0.983` | `0.503` (`0.20`) |

*(All `DAY_VOL` models were monotonic (`low < mid < high` realized GK RV) except `zs_small_probs_zonly` where `monotone=None`.)*

### 9.3 Prior-Copying & Selective-Override Audit on Sealed `test` (`n=50` vs `bayes_hier_gls_2026_05` / `har_vix_2026_05`)

2-dp rounding alone shifts `test` RPS by `+0.000111` (SPY), `-0.000013` (TLT), and `+0.000161` (VOL).

| Model | Target | Mean `L1` (`2dp` / `exact`) | Copy `≤0.025` (`2dp` / `exact`) | Override Wins (`2dp` / `exact`) | $\rho_{\text{all}}$ / $\rho_{\text{ov}}(\text{2dp})$ | $\Delta\text{RPS}$ (`exact` / `vs 2dp`) | `DM_p` (`exact` / `2dp`) | `P>b` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`small_rl_cispo_probs_bayes`** | SPY | `0.0196` / `0.0249` | `42` / `39` | `4/8` / `7/11` | `+0.032` / `+0.333` | `-0.00039` / `-0.00050` | `0.654` / `0.543` | `0.634` |
| **`small_rl_cispo_probs_bayes`** | TLT | `0.0308` / `0.0392` | `39` / `38` | `7/11` / `8/12` | `+0.186` / `+0.246` | **`-0.00144` / `-0.00142`** | `0.471` / `0.463` | **`0.810`** |
| **`small_rl_cispo_probs_bayes`** | VOL | `0.0178` / `0.0217` | `43` / `42` | `4/7` / `5/8` | - | **`-0.00179` / `-0.00196`** | `0.488` / `0.445` | `0.690` |
| `small_rl_cispo_probs_bayes_zonly` | **SPY** | `0.0203` / `0.0266` | `41` / `38` | `5/9` / `8/12` | `+0.085` / **`+0.850`** | **`-0.00127` / `-0.00138`** | `0.171` / `0.137` | **`0.861`** |
| `small_rl_cispo_probs_bayes_zonly` | TLT | `0.0190` / `0.0279` | `39` / `39` | `6/11` / `6/11` | `+0.102` / `+0.146` | `-0.00068` / `-0.00067` | `0.679` / `0.674` | `0.657` |
| `small_rl_cispo_probs_bayes_zonly` | VOL | `0.0177` / `0.0217` | `42` / `42` | `2/8` / `3/8` | - | `+0.00008` / `-0.00008` | `0.955` / `0.952` | `0.440` |
| `zs_small_probs_bayes_nodate` | SPY | `0.0227` / `0.0279` | `40` / `38` | `4/10` / `6/12` | `+0.070` / `-0.224` | `-0.00007` / `-0.00018` | `0.934` / `0.826` | `0.535` |
| `zs_small_probs_bayes_nodate` | TLT | `0.0336` / `0.0417` | `36` / `34` | `8/14` / `9/16` | `+0.049` / `-0.070` | `-0.00039` / `-0.00038` | `0.835` / `0.836` | `0.594` |
| `zs_small_probs_bayes_zonly` | SPY | `0.0232` / `0.0295` | `40` / `36` | `6/10` / `10/14` | `+0.094` / `+0.236` | `-0.00080` / `-0.00091` | `0.374` / `0.290` | `0.738` |
| `zs_small_probs_bayes_zonly` | TLT | `0.0213` / `0.0297` | `38` / `35` | `6/12` / `6/15` | `+0.083` / `+0.273` | `-0.00039` / `-0.00038` | `0.788` / `0.787` | `0.594` |
| `zs_small_probs_nodate` *(no prior)* | SPY | `0.2906` / `0.2910` | `0` / `0` | `19/50` | `+0.034` | `+0.00623` / `+0.00612` | `0.148` / `0.155` | `0.077` |
| `zs_small_probs_zonly` *(no prior)* | TLT | `0.4231` / `0.4244` | `0` / `0` | `20/50` | `-0.119` | `+0.01194` / `+0.01196` | `0.043` / `0.044` | `0.055` |
| `mini_rl_cispo_probs` *(no prior)* | SPY | `0.2221` / `0.2227` | `0` / `0` | `20/50` / `19/50` | `-0.092` | `+0.00758` / `+0.00747` | `0.115` / `0.122` | `0.044` |

### 9.4 Economic & Release-Window Subgroups ($n=50$ total; diagnostic slices)

All 50 `2026-06..11` sessions had `prior_CPI >= 3.0%` ($n=50$), and `49/50` had `corr_60d > 0` (`inflation` $n=18$, `labor` $n=16$, `growth_activity` $n=11$; `pre_nov_2026` $n=39$, `nov_2026` $n=11$).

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

### 9.5 Out-of-Sample Summary

1. **Verifiable $-\text{RPS}$ CISPO RLVR + Bayes prior finished #1 in point RPS across all 3 targets, with small, inconclusive gains over Bayes (`0.0004-0.0018` RPS at $n=50$):** `small_rl_cispo_probs_bayes_zonly` led `SPY` (`0.17435`), while `small_rl_cispo_probs_bayes` (`_nodate`) led `TLT` (`0.15001`, `8/12` exact override wins, $P>b=0.81$, including post-cutoff Nov 2026 `0.15218` vs `0.16314`) and `VOL` (`0.15994`).
2. **`TLT` level-masking pattern held out-of-sample:** Under `v3_bayes_zonly`, `small_rl_cispo_probs_bayes` halved `TLT` $\Delta\text{RPS}$ (`-0.00144` -> `-0.00068`) while improving `SPY` (`-0.00039` -> `-0.00127`, DM $p=0.137$ vs 2-dp, `8/12` wins). Unanchored `zs_small_probs_zonly` lagged Bayes on `TLT` (DM $p=0.043$).
3. **One-hot SFT reversed on regime shift:** Both `small_sft_bayes_nodate_lr2e5[Tcal]` and `qwen_sft_bayes_nodate_lr4e5[Tcal]` failed on June-Nov 2026 `labor` prints (`SPY` $\rho = -0.48$ / `-0.78`), falling below `null_emp` on `SPY`/`TLT` and worse than Bayes on `TLT` (DM $p = 0.0002$-$0.031$).

---

## 10. Tinker Platform Notes

Detailed engineering notes live in [`TINKER_DX.md`](TINKER_DX.md):
- **`TrainingClient.forward()` billing:** Charged at the full `training` rate (`5x` uncached / `~50x` cached `Inkling-2` `sampling_prefill`); switching ES checks to `save_weights_and_get_sampling_client()` + `compute_logprobs` avoids this overhead.
- **Renderers & H200k tokens:** Masking value+terminator tokens removes H200k's `4:1` `*_big` gradient bias (`gap NLL 1.913 -> 1.547`); `Mini(effort=0)` emits `450-1024+` thinking tokens; `Qwen35.disable_thinking()` requires appending `\n</think>\n\n` at completion; `parser.parse_tokens()` fails on length truncation; `models.json` rejects default `urllib` User-Agent (`403`).
- **RLVR & calibration:** `loss_fn="cispo"` rejects `"mask"` (mask prompt tokens via `advantages=0.0`); `get_lr` (`4e-4` to `5.4e-4`) overfits $R^2 \approx 2\%$ targets; token `compute_logprobs` need $T=4$-$25$ whereas 3-line probability vectors calibrate at $T=1.0$ (`13x` fewer RPCs).
- **Packaging:** `tinker-cookbook==0.8.0` pulls `torch` + CUDA (`~2 GB`+) even for sampling-only usage; `get_tokenizer()` raises `RuntimeError` on `Inkling-2`.

# LOPJLB Macro News Impact

Scheduled U.S. macro releases carry weak overnight equity/Treasury gap signal and strong same-day volatility predictability, yet LLM post-training fails easily on $`n \lt 1{,}000`$ sessions. Across `$34.95` of uncached Tinker runs on `742` historical releases (`2015-2026-05`) and `50` sealed releases (`2026-06..11`), **prior-anchored CISPO RLVR** ranks first in Ranked Probability Score (RPS) on all three targets, while supervised fine-tuning (SFT) reverses out of sample. At $n=50$ (80% power MDE $\lvert\rho\rvert \ge 0.387$), point gains over Empirical Bayes (`0.0004` to `0.0018` RPS, Diebold-Mariano $p \ge 0.17$) remain statistically inconclusive. Full ablation logs live on tag [`archive/full-ablation-v3`](https://github.com/lopjlb/lopjlb-news-impact/tree/archive/full-ablation-v3).

Three choices survive:
1. **Mask dates and anchor to causal Bayesian priors (`v3_bayes_nodate`, `v3_bayes_zonly`).** Date masking blocks timeline lookup (`dev` `SPY` $\rho$: `0.257 -> 0.163` on `Inkling-2-Small`); expanding NIG and HAR-VIX priors preserve calibration.
2. **Use `~73`-token verbalized probability vectors.** Token-logprob scoring requires temperatures up to $T=25$, whereas three-line vectors run at $T=1.0$ with `0/50` sealed parse failures.
3. **Train on-policy with `-RPS` and KL restraint (`CISPO`, rank-8 all-linear LoRA, $`\beta_{\text{KL}}=0.05`$, 4 steps).** The policy copies the 2-dp prompt prior within $`L_1 \le 0.025`$ on `78-86%` of `test` (`85-91%` of `dev`) and overrides selectively.

## Task, Splits & Method

Simultaneous pre-open releases align in `America/New_York` clock order to predict five quantile return buckets (`down_big`, `down`, `flat`, `up`, `up_big`) for dividend-adjusted `SPY` and `TLT` overnight gaps plus three `SPY` daytime Garman-Klass volatility regimes (`low`, `mid`, `high`), using `SPY` open-to-close (`o2c`) as a placebo.

| Split | Dates | $n$ | Role |
|---|---|---:|---|
| `train_inner` | `2015-01..2022-12` | 493 | Thresholds, centroids, SFT/RL training |
| `es_2023` | `2023-01..2023-12` | 76 | Early stopping and calibration |
| `dev_2024_2025` | `2024-01..2025-12` | 142 | Masking, counterfactuals, recipe choice |
| `val_2026` | `2026-01..2026-05` | 31 | Pre-test temporal sanity check |
| `test` *(sealed)* | `2026-06..2026-11` | 50 | Frozen evaluation (`39` pre-Nov, `11` Nov+) |

**Targets and causal surprises** ($`n_{\text{hist}} \ge 6`$, simultaneous prints excluded, clipped to $[-5, 5]$):

```math
g_t = \frac{P_t^{\text{open}} + d_t}{P_{t-1}^{\text{close}}} - 1, \qquad y_t = g_t - m_{t,20}, \qquad z_{e,t} = \mathrm{clip}\left(\frac{s_{e,t} - \mu_{e,\lt t}}{\sigma_{e,\lt t}},\, -5,\, 5\right)
```

**Conjugate NIG GLS & HAR-VIX baseline** (`w_i = s_i^{-2}`, 64-point Gauss-Legendre bucket integration in `news_impact/bayes.py`, `metrics.py`):

```math
y_{\star} \mid x_{\star}, \mathcal{D} \sim t_{2a_n}\left(x_{\star}^\top m_n,\; \frac{b_n}{a_n}\bigl(s_{\star}^2 + x_{\star}^\top V_n x_{\star}\bigr)\right), \qquad \log \mathrm{BF}_{10} = \log p(\mathcal{D} \mid \mathcal{M}_1) - \log p(\mathcal{D} \mid \mathcal{M}_0)
```

**Epstein RPS & CISPO RLVR** (group-standardized rollouts, `loss_fn="cispo"`, `r = -0.5` on parse failure):

```math
\mathrm{RPS}(p, y) = \frac{1}{K-1}\sum_{c=1}^{K-1}\left(\sum_{j=1}^{c} p_j - \mathbf{1}_{y \le c}\right)^2, \qquad r = 1 - \frac{\mathrm{RPS}_{\text{SPY}} + \mathrm{RPS}_{\text{TLT}} + 0.5\,\mathrm{RPS}_{\text{VOL}}}{2.5}, \qquad A_{i,t} = \frac{r_i - \bar{r}}{\max(\sigma_r,\, 0.05)} - \beta_{\text{KL}}\bigl(\log \pi_{\text{old}} - \log \pi_{\text{ref}}\bigr)
```

## Walk-Forward Econometrics & Contamination

Expanding annual walk-forward folds (`2017-2025`, $n=629$ OOS) show `bayes_hier_gls` lowers `SPY` gap RPS from `0.1705` (null) to `0.1608` ($\rho = +0.107$, $`R^2_{\text{CT}} = +1.93\%`$, Clark-West $p = 0.0060$, full-train $n=711$ $`\log \mathrm{BF}_{10} = +11.55`$) and `TLT` RPS from `0.1828` to `0.1805` ($\rho = +0.141$, $p = 0.0010$, $`\log \mathrm{BF}_{10} = +7.68`$). Post-open `SPY` `o2c` placebo carries zero signal ($\rho = -0.002$, $p = 0.2197$, $`\log \mathrm{BF}_{10} = -1.16`$); `har_vix` hits `63.1%` day-vol accuracy (`RPS = 0.1274`, $`R^2_{\log \text{RV}} = 59.6\%`$).

![Figure 1: Contamination masking and sign-flip counterfactual audit](docs/figures/fig1_contamination.svg)

*Figure 1.* **A:** Date masking cuts `Inkling-2-Small` `dev` $\rho$ on `SPY` (`+0.257 -> +0.163`) and `TLT` (`+0.423 -> +0.362`); removing raw levels lowers `TLT` to `+0.234`. **B:** Negating surprise signs ($n=40$, `v3_nodate`) flips `Inkling-2-Small` (`90.0%` `SPY` CPI, `100.0%` `TLT`, $`\rho_{\text{flip}} = -0.84, -0.95`$) while `Qwen3.5-9B` fails (`10.0%` `SPY`, `2.5%` `TLT` flip rate).

## Sealed Test (`2026-06..11`, $n = 50$)

![Figure 2: One-shot sealed test Delta-RPS vs Empirical Bayes](docs/figures/fig2_sealed_test.svg)

*Figure 2.* Sealed-test $\Delta\text{RPS}$ vs pre-test Empirical Bayes (`0/50` parse fails, `0/200` leaks; `o2c` placebo $\rho = -0.093$, $p = 0.1408$). On `val_2026` ($n=31$), overrides helped `SPY` (`0.12008` vs `0.12276`) but reversed on `TLT` (`1/10`) and `VOL` (`1/7`).

| Model | Prompt | `SPY` $\rho$ | `SPY` RPS | `DM_b` ($`P \gt b`$) | `TLT` $\rho$ | `TLT` RPS | `DM_b` ($`P \gt b`$) | `VOL` Acc / RPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`small_rl_cispo_probs_bayes_zonly`** | `bayes_zo` | `+0.018` | **`0.17435`** | `0.171` (`0.86`) | `+0.140` | `0.15076` | `0.679` (`0.66`) | `56.0%` / `0.16181` |
| **`small_rl_cispo_probs_bayes`** | `bayes_nd` | `+0.016` | `0.17523` | `0.654` (`0.63`) | `+0.153` | **`0.15001`** | `0.471` (`0.81`) | `54.0%` / **`0.15994`** |
| `zs_small_probs_bayes_zonly` *(T=1)* | `bayes_zo` | `+0.042` | `0.17482` | `0.374` (`0.74`) | `+0.114` | `0.15105` | `0.788` (`0.59`) | `54.0%` / `0.16071` |
| `zs_small_probs_bayes_nodate` *(T=1)* | `bayes_nd` | `+0.052` | `0.17555` | `0.934` (`0.53`) | `+0.108` | `0.15106` | `0.835` (`0.59`) | `54.0%` / `0.16119` |
| `bayes_hier_gls_2026_05` / `har_vix_2026_05` | tabular | **`+0.083`** | `0.17562` | ref | `+0.114` | `0.15144` | ref | `52.0%` / `0.16173` |
| `null_emp` *(n=742)* | tabular | `-` | `0.17809` | `-` | `-` | `0.15918` | `-` | `-` |
| `zs_small_probs_nodate` *(T=1)* | `nodate` | `+0.061` | `0.18185` | `0.148` (`0.08`) | `+0.082` | `0.15785` | `0.336` (`0.16`) | `48.0%` / `0.19175` |
| `small_sft_bayes_nodate_lr2e5[Tcal]` | `bayes_nd` | `-0.178` | `0.18287` | `0.009` (`0.00`) | `-0.062` | `0.16385` | `0.000` (`0.00`) | `54.0%` / `0.16852` |
| `qwen_sft_bayes_nodate_lr4e5[Tcal]` | `bayes_nd` | `-0.232` | `0.18017` | `0.245` (`0.10`) | `-0.219` | `0.16110` | `0.031` (`0.03`) | **`58.0%`** / `0.18050` |

## What Failed

| Approach | Failure Mode | Evidence |
|---|---|---|
| High-LR SFT (`3e-4`..`5e-4`) | Overfits noise; erases ranking | `Mini` `dev` `TLT` $\rho$: `+0.300` (`4e-5`) to `+0.013` (`5e-4`) |
| Low-LR SFT (`2e-5`/`4e-5`) | Memorizes 2015-2022; flips sign | `test` `SPY` $\rho=-0.178, -0.232$; `labor` ($n=16$) $-0.482, -0.779$; `TLT` `DM_b p<=0.031` |
| Ordinal DPO | Chosen/rejected likelihood drop | Needs $`T_{\text{tlt}}=15.87\text{-}21.89`$; `dev` `SPY` `RPS=0.14075, 0.14650` |
| STaR CoT SFT | Calibration blow-up & truncation | `Mini` `dev` `SPY` $\rho=-0.162$; hits $`T_{\text{es}}=25.0`$ cap |
| Unanchored / `Mini` RL | Misses Empirical Bayes calibration | `zs_small_probs_nodate` trails `null_emp` on `SPY` (`0.18185` vs `0.17809`), edges `TLT` (`0.15785` vs `0.15918`); `mini_rl_cispo_probs` adds `+7.58`..`+30.17e-3` RPS |
| Off-policy distillation | Static-target exposure bias | Use reverse-KL `train_on_policy` (`Small -> Mini`); `SDFT` targets same-model context |

## Quickstart & References

Layout: `news_impact/` (`dataset`, `metrics`, `bayes`, `audit`, `rl_train`), `scripts/` (`run_eval`, `demo`, `plot`), `tests/test_core.py`, `docs/figures/`. Archives, JSONL splits, and adapters stay excluded (`data/` gitignored; commercial data license applies).

```bash
uv sync && .venv/bin/python -m unittest discover -s tests -q
.venv/bin/python scripts/run_eval.py && .venv/bin/python scripts/run_eval.py --summarize-sealed
.venv/bin/python scripts/plot.py
.venv/bin/python scripts/demo.py \
  --line "US CPI YoY (Nov) Actual 2.9% (Forecast 2.7%, Previous 2.6%)" \
  --vix 15.8 --tnx 4.30 --corr60d 0.35 --prior-cpi 2.6
.venv/bin/python scripts/demo.py --confirm-vendor-terms \
  --line "US CPI YoY (Nov) Actual 2.9% (Forecast 2.7%, Previous 2.6%)" \
  --include-bayes-prior --model thinkingmachines/Inkling-2-Small \
  --tinker-path "tinker://<run-id>/sampler_weights/small_rl_cispo_probs_bayes-step4"
```

- **Literature:** Campbell & Thompson (2008), *RFS*; Clark & West (2007), *J. Econometrics*; Diebold & Mariano (1995), *JBES*; Epstein (1969), *J. Appl. Meteorology*; Garman & Klass (1980), *J. Business*; Turtel et al. (2025), `arXiv:2505.17989`; Shenfeld et al. (2026), *SDFT* (`arXiv:2601.19897`).
- **Tinker & *Connectionism*:** He et al. (Sep 2025), *Defeating Nondeterminism*; Schulman et al. (Sep 2025), *LoRA Without Regret*; Lu et al. (Oct 2025), *On-Policy Distillation*; Jeen, Aitchison & Mantic (Mar 2026), *Predicting World Events*; Thinking Machines (Oct 2026), *One Year of Tinker*; Mantic & Thinking Machines (Nov 2026), *Scalable Forecasting Agent*; `tinker-cookbook` `recipes/forecasting`.

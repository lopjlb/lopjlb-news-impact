# Forecasting Macro Releases Under Low Signal-to-Noise

*Prior-anchored, proper-scoring RLVR against a 12-year causal Empirical Bayes baseline (2014-2026).*

*Research benchmark only. Not investment advice or trade execution.*

[Appendix: What Didn't Work & Ablations (`docs/APPENDIX.md`)](docs/APPENDIX.md) · [Extended Tables (`docs/REPORT.md`)](docs/REPORT.md)

---

## Summary

Scheduled U.S. macro releases explain roughly $R^2 \approx 2\%$ of overnight equity gap variance. That regime sits far from math or coding benchmarks: each session carries high outcome noise, naive supervised fine-tuning memorizes transient regimes, and raw token logprobabilities are `4x` to `17x` overconfident.

We compare three open-weight models (`Inkling-2-Small`, `Inkling-2-Mini`, `Qwen/Qwen3.5-9B`) against a strictly causal hierarchical Empirical Bayes baseline (`bayes_hier_gls` + `har_vix`, $N=792$ unique non-burn-in sessions, `2015-2026`). Three choices did almost all the work:

1. **Anchor on a calibrated econometric prior.** Passing causal expanding-window Student-$t$ and HAR-VIX probabilities inside the prompt preserves tail scale and stops unanchored drift.
2. **Replace multi-call logprobabilities with verbalized probability vectors.** Prompting for a compact 3-line distribution (~72 tokens, $T=1.0$) runs calibrated out of the box with zero post-hoc temperature tuning and `0%` parse failures on prior-anchored `Small` and all CISPO-trained runs.
3. **Train on-policy with a strictly proper scoring rule and tight KL regularization.** Early-stopped CISPO RLVR on negative Ranked Probability Score ($-\text{RPS}$, rank-8 all-linear LoRA, $\beta_{\text{KL}}=0.05$, 4 steps) learns to copy the Bayesian prior on `78-86%` of held-out `test` sessions (`85-91%` on `dev`) and override selectively on high-conviction clusters.

On the frozen one-shot `2026` H2 test set ($n=50$), prior-anchored CISPO RLVR ranks first in point RPS on all three targets (`SPY` gap, `TLT` gap, `SPY` daily volatility), while one-hot SFT checkpoints reverse directionally out of sample. Point gains over Empirical Bayes are small (`0.0004` to `0.0018` RPS) and statistically inconclusive at $n=50$ ($p \ge 0.17$; 80% power requires $\lvert\rho\rvert \ge 0.387$). Negative results, failed recipes (high-LR SFT, DPO, STaR CoT, off-policy distillation), and the full statistical audit live in [docs/APPENDIX.md](docs/APPENDIX.md).

---

## 1. The Task and Signal Regime

Each observation pairs one unique pre-open U.S. macro release cluster (`06:00-09:29` ET, zero multi-cluster days) with prior-session ($t-1$) cross-asset state (`VIX`, `VVIX`, 10-year yield `TNX`, 60-day stock-bond correlation, trailing inflation, prior return, and realized volatility). Models predict three next-session ordinal distributions:

- `spy_gap`: 5-class `SPY` dividend-adjusted excess overnight open gap.
- `tlt_gap`: 5-class `TLT` dividend-adjusted excess overnight open gap.
- `day_vol`: 3-class `SPY` Garman-Klass daily volatility.

$$g_t = \frac{O_t + D_t}{C_{t-1}} - 1, \qquad y_t = g_t - \operatorname{median}(g_{t-20:t-1}), \qquad z_{e,t} = \operatorname{clip}\left(\frac{(A_{e,t} - F_{e,t}) - \hat{\mu}_{e,<t}}{\hat{\sigma}_{e,<t}},\, -5,\, 5\right)$$

Five move classes (`down_big`, `down`, `flat`, `up`, `up_big`) split at $\pm 0.25\hat{\sigma}$ and $\pm 1.0\hat{\sigma}$ fit strictly on `train_inner`; three volatility classes split at `train_inner` tertiles. Surprises standardize strictly against earlier releases of the same canonical `event_key` ($\text{min\_hist} = 6$).

| Split | Period | Sessions ($n$) | Role |
|---|---|---:|---|
| `burn_in` | 2014 | 45 | Surprise warm-up only (excluded from all fits) |
| `train_inner` | 2015-2022 | 493 | Bucket boundaries, centroids, adapter training |
| `es_2023` | 2023 | 76 | Early stopping and baseline calibration |
| `dev_2024_2025` | 2024-2025 | 142 | Development benchmark and ablation suite |
| `val_2026` | 2026-01..05 | 31 | Pre-test `2026` check |
| `test` *(frozen)* | 2026-06..11 | 50 | One-shot sealed test (`39` pre-Nov / `11` Nov+ 2026) |

![Figure 1: Pre-open macro predictability across years and regimes (2017-2025)](docs/figures/fig1_econometric_regime.svg)

*Figure 1.* Expanding walk-forward econometric results (`2017-2025`, $n=629$ OOS). **A:** `bayes_hier_gls` achieves lower `SPY` gap RPS than the empirical null in `9/9` calendar years (`0.1608` vs `0.1705`, $R^2_{\text{CT}} = +1.93\%$, Clark-West $p = 0.0060$; full-train `2015-2025` $n=711$ profile $\log \text{BF}_{10} = +11.55$). **B:** Predictability concentrates in `inflation` prints ($\rho = +0.336$ `SPY`, $+0.271$ `TLT`), elevated inflation regimes (`prior_CPI >= 3.0%`), and positive stock-bond correlation (`corr_60d > 0`). By contrast, the post-open `SPY` open-to-close placebo shows zero directional signal ($\rho = -0.002$; full-train $n=711$ $\log \text{BF}_{10} = -1.16$), confirming markets price scheduled releases into the open.

In low-SNR forecasting, outcome data carries roughly $O(1)$ bit of useful supervision per session (consistent with the capacity analysis in *LoRA Without Regret*). A high-capacity update over 493 noisy sessions quickly fits idiosyncrasies of 2015-2022 instead of stable macro transmission.

---

## 2. The Method We Ended Up Using

Every surviving ingredient either injects causal structure, audits contamination, or removes overconfidence and variance.

### 2.1 Causal Empirical Bayes Anchor ([`bayes_macro.py`](news_impact/bayes_macro.py))

Excess gaps follow a conjugate Normal-Inverse-Gamma (NIG) hierarchical prior-volatility GLS regression ($w_i \propto \hat{\sigma}_{t-1}^{-2}$, using `VIX` implied daily volatility for `SPY` and trailing 20-day realized volatility `tlt_rv_20d` for `TLT`, geometric mean 1 on train) with family, event, and interaction shrinkage selected by marginal likelihood (Type-II MLE):

$$y_* \mid x_*, \mathcal{D} \sim t_{2a_n}\left(x_*^\top m_n,\, \sqrt{\frac{b_n}{a_n}\bigl(w_*^{-1} + x_*^\top V_n x_*\bigr)}\right)$$

Ordinal bucket probabilities integrate the predictive $t_{2a_n}$ CDF via 64-point Gauss-Legendre quadrature. Daily volatility follows an NIG HAR-VIX log-volatility regression ($R^2 = 59.6\%$, `RPS 0.1274` vs `null 0.2133` walk-forward). Complete posterior formulas and Garman-Klass definitions live in [docs/APPENDIX.md](docs/APPENDIX.md#6-full-mathematical-specification).

### 2.2 Contamination Masking and Counterfactual Verification ([`audit_v3.py`](news_impact/audit_v3.py))

Because pretraining windows overlap historical macro releases, dated prompts (`v3`) inflate development scores. We mask every post-training prompt across nested tiers (`0/742` non-test and `0/200` test prompt date leaks):

- `v3_nodate`: replaces calendar dates with ET release slot and weekday; strips period suffixes like `(Mar)`.
- `v3_zonly`: drops raw `actual`, `estimate`, and `previous` levels and rounds regime indicators (`VIX`, `TNX`, `prior_CPI`, `corr60d`).
- `v3_bayes_{nodate,zonly}`: appends causal expanding-window Bayesian Student-$t$ and HAR-VIX 2-decimal bucket probabilities.

![Figure 2: Contamination masking and sign-flip counterfactual audit](docs/figures/fig2_contamination_counterfactual.svg)

*Figure 2.* Separating causal reasoning from familiarity on `dev_2024_2025` ($n=142$). **A:** Masking dates drops `Inkling-2-Small` Spearman $\rho$ by `-0.094` on `SPY` (`+0.257` to `+0.163`) and `-0.061` on `TLT` (`+0.423` to `+0.362`). Masking raw levels (`v3_zonly`) preserves `SPY` (`+0.188`) but reduces `TLT` (`+0.362` to `+0.234`), pointing to either raw-level familiarity or dropped revision context. **B:** On sign-flip counterfactuals ($n=40$ highest-$\lvert z \rvert$ `v3_nodate` sessions), both `Inkling-2` models invert forecasts as macro economics predicts (`Small`: `90.0%` `SPY` CPI consistency, `100.0%` `TLT`, $\rho_{\text{orig,flip}} = -0.84 / -0.95$; `Mini`: `85.0% / 93.1%`), whereas base `Qwen/Qwen3.5-9B` applies an inverted beat heuristic on `SPY` (`10.0%`).

### 2.3 Single-Call Verbalized Probabilities

Raw token `compute_logprobs` on discrete labels required softmax temperatures $T \in [4.2, 17.3]$ on `Inkling-2-Small` and hit the $T=25.0$ ceiling on `Inkling-2-Mini` `TLT` (and took 13 sequential plug-in calls per session). Prompting the model to emit its full 3-line forecast directly in a single call (~72 tokens at $T=1.0$; `0.0%` parse failures across all splits when prior-anchored on `Small`, and `0.0%` on `dev`/`val_2026`/`test` unanchored, with `3.95%` (`3/76`) unanchored `nodate` and `1.32%` (`1/76`) `zonly` on `es_2023`) produces calibrated ordinal distributions immediately without post-hoc temperature scaling: on `dev_2024_2025`, unanchored zero-shot `zs_small_probs_nodate` achieved the lowest `SPY` NLL (`1.397`) and Brier (`0.713`) across all 48 runs.

### 2.4 On-Policy CISPO RLVR on $-\text{RPS}$ ([`post_train_v3.py`](news_impact/post_train_v3.py))

To fine-tune probability forecasts without one-hot overfitting, we optimize `Inkling-2-Small` (594B total / 17B active MoE) on-policy using Clipped Importance Sampling Policy Optimization (`loss_fn="cispo"`). Following *LoRA Without Regret*, we apply low-rank adapters (`r=8`, 1.04B shared-outer MoE LoRA parameters) across **all** linear layers (`train_mlp=True, train_attn=True, train_unembed=True`), with a conservative AdamW learning rate (`1.5e-5`), batch size `10` prompts $\times$ `8` rollouts (`80` datums/step), and per-token reference KL penalty ($\beta_{\text{KL}}=0.05$).

The reward is the negative weighted ordinal Ranked Probability Score (Epstein, 1969), a strictly proper scoring rule:

$$\text{RPS}(p, y) = \frac{1}{K-1}\sum_{j=1}^{K-1}\bigl(F_p(j) - \mathbf{1}[j \ge y]\bigr)^2, \qquad r = 1 - \frac{\text{RPS}_{\text{SPY}} + \text{RPS}_{\text{TLT}} + 0.5\,\text{RPS}_{\text{VOL}}}{2.5}$$

$$A_{i,t} = \frac{r_i - \mu_g}{\max(\sigma_g, 0.05)} - \beta_{\text{KL}}\bigl(\ln \pi_\theta(a_{i,t}) - \ln \pi_{\text{ref}}(a_{i,t})\bigr)$$

Malformed outputs receive $r = -0.5$. Like the continuous Brier reward in Tinker's `Prophet Arena` forecasting recipe (which trains with larger $G=32$) and Mantic's forecasting studies, continuous $-\text{RPS}$ minimizes within-group reward ties even under our smaller group budget ($G=8$). Early stopping on `es_2023` ($n=76$) selected **step 4** (`mean KL = 0.0082`, `0%` parse fails).

![Figure 3: Prior-copying and selective-override audit for CISPO RLVR](docs/figures/fig3_override_mechanics.svg)

*Figure 3.* Mechanism audit of `small_rl_cispo_probs_bayes` (step 4). **A:** Against the 2-decimal prompt prior, the policy stays within $\|p - p_{\text{prior}}\|_1 \le 0.025$ on `85-91%` of `dev_2024_2025` sessions, `68-77%` of `val_2026`, and `78-86%` of `test` sessions, concentrating adjustments on a small override subset (`14/21` `dev TLT` wins, `7/11` `test TLT` wins). Caution: `val_2026` ($n=31$) exhibited override reversals on `TLT` (`1/10` wins, DM $p=0.060$) and `VOL` (`1/7` wins, $\Delta\text{RPS} = +0.00068$, DM $p=0.426$). **B:** Stripping raw levels (`v3_bayes_zonly`) preserves or improves `SPY` gains (`-0.00039` to `-0.00127` on `test`) while cutting `TLT` gains by `84%` on `dev` (`DM p: 0.004 -> 0.627`) and `53%` on `test`.

---

## 3. Held-Out Evaluation (`2026-06..11`, $n=50$)

Before reading `test.jsonl`, we froze a 9-run candidate slate pairing `v3_bayes_nodate` and `v3_bayes_zonly` prompts against causal pre-test Bayesian fits (`2015-01` through `2026-05`, $n=742$). The evaluation ran once (`$0.36` uncached cost, `0/200` prompt leaks, `0/50` parse failures across all runs). On the post-open `SPY` open-to-close placebo, `bayes_hier_gls_2026_05` scored $\rho = -0.093$ (`CW_0 p = 0.141`).

![Figure 4: One-shot sealed test Delta-RPS vs Empirical Bayes (2026 H2, n = 50)](docs/figures/fig4_sealed_test_rps.svg)

*Figure 4.* One-shot sealed test $\Delta\text{RPS} = \text{RPS}_{\text{model}} - \text{RPS}_{\text{bayes}}$ (negative beats the pre-test Bayesian baseline). Both prior-anchored CISPO RLVR configurations finish ahead of Empirical Bayes in point RPS on `SPY` and `TLT`, and `nodate` leads `DAY_VOL`; unanchored zero-shot models and one-hot SFT checkpoints trail Bayes across all targets (with SFT and unanchored `zonly` worse than `null_emp` on both `SPY` and `TLT`, while unanchored `nodate` trails `null_emp` on `SPY` and edges it on `TLT`: `0.15785` vs `0.15918`).

| Model / Recipe | Prompt | SPY $\rho$ | SPY RPS (↓) | `DM_b` (`P>b`) | TLT $\rho$ | TLT RPS (↓) | `DM_b` (`P>b`) | VOL Acc / RPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`small_rl_cispo_probs_bayes_zonly`** *(step 4)* | `bayes_zo` | `+0.018` | **`0.17435`** | `0.171` (`0.86`) | `+0.140` | `0.15076` | `0.679` (`0.66`) | `56.0%` / `0.16181` |
| **`small_rl_cispo_probs_bayes`** *(primary, step 4)* | `bayes_nd` | `+0.016` | `0.17523` | `0.654` (`0.63`) | `+0.153` | **`0.15001`** | `0.471` (`0.81`) | `54.0%` / **`0.15994`** |
| `zs_small_probs_bayes_zonly` *(T=1)* | `bayes_zo` | `+0.042` | `0.17482` | `0.374` (`0.74`) | `+0.114` | `0.15105` | `0.788` (`0.59`) | `54.0%` / `0.16071` |
| `zs_small_probs_bayes_nodate` *(T=1)* | `bayes_nd` | `+0.052` | `0.17555` | `0.934` (`0.53`) | `+0.108` | `0.15106` | `0.835` (`0.59`) | `54.0%` / `0.16119` |
| `bayes_hier_gls_2026_05` / `har_vix_2026_05` | tabular | **`+0.083`** | `0.17562` | ref | `+0.114` | `0.15144` | ref | `52.0%` / `0.16173` |
| `null_emp` *(n=742)* | tabular | - | `0.17809` | - | - | `0.15918` | - | - |
| `zs_small_probs_nodate` *(no prior)* | `nodate` | `+0.062` | `0.18185` | `0.148` (`0.08`) | `+0.082` | `0.15785` | `0.336` (`0.16`) | `48.0%` / `0.19175` |
| `small_sft_bayes_nodate_lr2e5[Tcal]` *(SFT)* | `bayes_nd` | `-0.178` | `0.18287` | `0.009` (`0.00`) | `-0.062` | `0.16385` | `0.000` (`0.00`) | `54.0%` / `0.16852` |
| `qwen_sft_bayes_nodate_lr4e5[Tcal]` *(SFT)* | `bayes_nd` | `-0.232` | `0.18017` | `0.245` (`0.10`) | `-0.219` | `0.16110` | `0.031` (`0.03`) | **`58.0%`** / `0.18050` |

*Selected rows from the 16-entry sealed test ledger (`DM_b`: two-sided Newey-West HAC Diebold-Mariano $p$-value on RPS vs `bayes_hier_gls_2026_05`; `P>b`: 2000-draw session bootstrap probability of lower RPS). See [docs/REPORT.md §9](docs/REPORT.md#sealed-test) for all models, raw SFT scores, and `pre_nov` (`n=39`) / `nov+` (`n=11`) release-window slices.*

### Key Takeaways

1. **Prior anchoring dominates unanchored prompting.** Adding the Bayesian baseline moves `Inkling-2-Small` `SPY` RPS from `0.18185` to `0.17555` (and `0.17523` / `0.17435` after CISPO RLVR), and `VOL` RPS from `0.19175` to `0.15994`.
2. **RLVR preserves calibration where SFT breaks.** Both temperature-calibrated SFT runs reversed on June-November 2026 `labor` prints (`SPY` $\rho = -0.48$ and $-0.78$), scoring significantly worse than Empirical Bayes on `TLT` (`DM p = 0.0002` and `0.031`). Prior-anchored CISPO RLVR gained slightly over zero-shot prior prompting on all three targets without hurting parse reliability or tail calibration.
3. **Sample size caps statistical certainty.** At $n=50$ sessions, none of the positive gains over Empirical Bayes reach $p < 0.05$ (`0.0004` to `0.0018` RPS, `P>b = 0.63` to `0.86`). Detecting an effect of $\rho \approx 0.15$ at 80% power requires $n \approx 350$ held-out sessions.

---

## 4. What We Tried That Did Not Work, and What to Try Next

Everything that failed during development is documented with plots and root causes in [docs/APPENDIX.md](docs/APPENDIX.md):

- **Pretraining-scale SFT learning rates (`3e-4` to `5e-4`)** erased `Inkling-2-Mini` `TLT` ranking relative to `4e-5` (`+0.300` down to `+0.013`).
- **One-hot cross-entropy SFT** even at low LR (`2.5e-5` / `4e-5`) memorized 2015-2022 patterns and reversed on 2026 H2 labor prints.
- **Ordinal DPO** suffered simultaneous `chosen` and `rejected` likelihood displacement under noisy macro pairs (`es_nll_comp: 6.74 -> 14.46`).
- **STaR CoT SFT** on `Inkling-2-Mini` truncated `10/10` greedy traces at `384` tokens (zero-shot `Mini` hit `stop_reason='length'` on `72.5%`, `103/142`, with `53.5%`, `76/142`, unparseable at `max_tokens=1024`) even after fixing closing-delimiter dilution.
- **Off-policy forward-KL distillation** (`Small -> Mini`) calibrated scale (`SPY RPS 0.19867 -> 0.14789`) without transferring `Small`'s directional ranking (`SPY -0.006`).

**Grounded next steps aligned with Tinker Cookbook (`0.8.0`) and *Connectionism*:**

- **Expand effective sample size across global releases and reference-anchored rewards.** Mantic's Nov 2026 forecasting post combined 45,000 synthetic quantitative questions with reference-model-anchored scoring to tame reward stochasticity; pooling G10 macro calendars, central-bank decisions, and earnings surprises is the highest-leverage path past the $n=50$ power bound.
- **Single-RPC-per-head categorical scoring via `DecisionRenderer`.** `tinker_cookbook.recipes.decisions` maps choices to single-token IDs (`choice#A..E`) and scores all classes of one head in one `sample(..., max_tokens=1, target_prompt_logprobs=...)` call (`3` concurrent RPCs across `SPY`, `TLT`, `VOL`, down from `13` sequential plug-in calls), eliminating multi-token label splitting while supporting direct differentiable RPS training via `decision_dist_datums` and `probability_loss`.
- **On-policy distillation (`reverse KL`) and self-distillation (`forward KL`).** For cross-model `Small -> Mini` transfer, replace off-policy bucket matching with `tinker_cookbook.distillation.train_on_policy` so `Mini` grades its own rollouts against `Small` via dense per-token reverse KL. Separately, to internalize demonstrations or context within the *same* model family without catastrophic forgetting, `tinker_cookbook.distillation.sdft` (`SDFT`, top-K forward KL by default via `topk_prompt_logprobs`, with optional `reverse=True`) or `recipes/prompt_distillation` applies (noting SDFT's cookbook caveat for long-thinking models).
- **Multi-seed RL scaling, `KL0` checks, sampler evals, and `Dimuon`.** Start with an on-policy (`num_substeps=1`) `KL0` check of `optim/kl_sample_train_v1` (per *Defeating Nondeterminism* and `recipes/rl_numerics_check`), then scale multi-seed async runs with `loss_fn="stable_reinforce"` for off-policy lag tolerance and move SFT/DPO early-stopping checks from `TrainingClient.forward()` to `SamplerNLLEvaluator`. Reserve `Dimuon` primarily for SFT/distillation benchmarks (where it benefits from higher LoRA rank at `~15x` AdamW LR; RL efficiency is comparable to AdamW at `~60x` LR, tuned directly on the target model).

---

## 5. Repository Layout & Quickstart

```text
news_impact/       Dataset builder, Empirical Bayes models, metrics, SFT/RL trainers
scripts/           Econ study, dev aggregator, sealed test runner, CLI demo, figure builder
scripts/data/      Source extraction utilities (intraday parquet bars, FMP calendar pulls)
tests/             81 offline unit, leakage, tokenizer, loss, parser, doc, and figure tests
docs/              APPENDIX.md (negative results & audit), REPORT.md (full tables), figures/
```

```bash
uv sync
.venv/bin/python -m unittest discover -s tests -q

# Offline econometric walk-forward study, dev aggregator, and SVG figures ($0.00)
.venv/bin/python scripts/run_econ_study.py
.venv/bin/python scripts/compare_all_v3.py
.venv/bin/python scripts/build_figures.py

# Offline Bayesian forecast from a FinancialJuice-format headline ($0.00)
.venv/bin/python scripts/demo_macro.py \
  --line "US CPI YoY (Nov) Actual 2.9% (Forecast 2.7%, Previous 2.6%)" \
  --vix 15.8 --tnx 4.30 --corr60d 0.35 --prior-cpi 2.6

# Single-call (~72 token) CISPO RLVR scoring via Tinker
.venv/bin/python scripts/demo_macro.py --confirm-vendor-terms \
  --line "US CPI YoY (Nov) Actual 2.9% (Forecast 2.7%, Previous 2.6%)" \
  --include-bayes-prior --scoring-mode probs \
  --model thinkingmachines/Inkling-2-Small \
  --tinker-path "tinker://<run-id>/sampler_weights/small_rl_cispo_probs_bayes-step4"
```

**Data availability:** Market prices, headlines, labeled JSONL splits, API keys, and adapter weights stay excluded (`data/` is gitignored). Reproducing builds requires local market and calendar archives under a commercial data license; individual-tier FMP and Massive terms prohibit AI training and evaluation.

---

## References

- **Econometrics & scoring:** Campbell & Thompson (2008), *RFS*; Clark & West (2007), *J. Econometrics*; Diebold & Mariano (1995), *JBES*; Epstein (1969), *J. Appl. Meteorology*; Garman & Klass (1980), *J. Business*; Yao et al. (2018), *Bayesian Analysis*.
- **Post-training & forecasting:** Rafailov et al. (2023), *DPO* (*NeurIPS*); Zelikman et al. (2022), *STaR* (*NeurIPS*); Turtel et al. (2025), *Outcome-based Reinforcement Learning to Predict the Future* (`arXiv:2505.17989`); Shenfeld et al. (2026), *Self-Distillation Enables Continual Learning* (`arXiv:2601.19897`).
- **Thinking Machines Lab (*Connectionism* & Tinker):** He et al. (Sep 2025), *Defeating Nondeterminism in LLM Inference*; Bernstein (Sep 2025), *Modular Manifolds*; Schulman et al. (Sep 2025), *LoRA Without Regret*; Lu et al. (Oct 2025), *On-Policy Distillation*; Jeen, Aitchison & Mantic (Mar 2026), *Training LLMs to Predict World Events*; Zhu et al. & Thinking Machines (Aug 2026), *Putting Task Expertise into RL Achieves State-of-the-Art Performance on Text-to-SQL*; Thinking Machines (Oct 2026), *One Year of Tinker: Turning Your Expertise into Custom Models*; Cook et al. (Nov 2026), *End-to-End 4-Bit Training*; Mantic & Thinking Machines (Nov 2026), *Training a Scalable Forecasting Agent*; `tinker-cookbook` `recipes/forecasting` and `recipes/decisions`.

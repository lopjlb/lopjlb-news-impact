# Appendix: What Didn't Work, Diagnostics & Methodology Audit

[Back to Summary (`README.md`)](../README.md) · [Extended Tables (`REPORT.md`)](REPORT.md)

This appendix records every recipe that underperformed or failed during `macro_v3` development, the full mathematical specification omitted from the streamlined `README.md`, the exact hyperparameter ledger across all runs, and a verification table checking each claim against `tinker==0.42.0`, `tinker-cookbook==0.8.0`, and Thinking Machines Lab's published *Connectionism* research.

---

## 1. Negative Results & Recipe Failure Modes

### 1.1 High-LR SFT Overfitting and `get_lr` Calibration Scope

![Figure 5: SFT learning-rate overfitting and token logprob overconfidence](figures/fig5_sft_lr_overfitting.svg)

*Figure 5.* **A:** `Inkling-2-Mini` SFT Spearman $\rho$ on `dev_2024_2025` ($n=142$) declines as learning rate approaches the pretraining sweep start `get_lr = 5.4e-4`. **B:** Fitted `es_2023` ($n=76$) softmax calibration temperatures $T \in [0.25, 25.0]$ for 13-call token `compute_logprobs` across all 11 evaluated model/tier modes (`4.2-17.3` on `Inkling-2-Small`, `1.7-17.6` on `Qwen3.5-9B`, and hitting the `T=25.0` ceiling on `Inkling-2-Mini` `TLT` in 3 of 4 prompt modes), versus $T=1.0$ calibration for single-call verbalized probability vectors.

*LoRA Without Regret* showed that LoRA achieves near-zero regret relative to full fine-tuning at roughly `10x` the full-FT learning rate on standard instruction-tuning and pretraining distributions, with initial curves largely invariant to rank under $1/r$ scaling. In `tinker_cookbook.hyperparam_utils`, `get_lr()` explicitly documents that it returns *"an AdamW LoRA SFT sweep starting point, not a tuned optimum"*, calibrated from short sweeps on plain pretraining text (`reference_lr = 7.5e-4`; multipliers `0.72` for `Inkling-2-Mini` -> `5.4e-4`, `0.57` for `Inkling-2-Small` -> `4.275e-4`, `0.55` for `Qwen/Qwen3.5-9B` -> `4.125e-4`).

On `n=493` macro releases with $R^2 \approx 2\%$, pretraining-scale learning rates overshoot:

- `mini_sft_nodate_lr4e5` (`lr=4e-5`, `r=8`, `2` epochs, `v3_nodate`): `dev TLT` $\rho = +0.300$, `SPY` $\rho = -0.016$.
- `mini_sft_v3_lr3e4` (`lr=3e-4`, `r=16`, `5` epochs, dated `v3`): `dev TLT` $\rho = +0.171$, `SPY` $\rho = -0.047$.
- `mini_sft_v3_lr5e4` (`lr=5e-4`, `r=32`, `5` epochs, dated `v3`): `dev TLT` $\rho = +0.013$, `SPY` $\rho = -0.042$.

**Confound disclosure:** The three `Mini` runs vary rank (`8/16/32`), epochs (`2/5/5`), and prompt masking (`v3_nodate` vs dated `v3`) alongside peak LR. Note that dated `v3` prompts normally *boost* `2024-2025` ranking (Figure 2A), so the monotonic collapse from `+0.300` to `+0.013` occurs *despite* date availability. Once a task's LR scale is tuned on one model (here `2e-5` to `4e-5`, an order of magnitude below `get_lr`), `hyperparam_utils.transfer_lr(lr, from_model, to_model)` scales it across families (`4e-5 * 0.57 / 0.72 = 3.17e-5` for `Mini -> Small`).

### 1.2 One-Hot SFT Regime Reversal on 2026 H2 Labor Prints

Even low-LR, temperature-calibrated, prior-anchored SFT failed out of sample. Both `small_sft_bayes_nodate_lr2e5` (actual `peak_lr = 2.5e-5`, step 36) and `qwen_sft_bayes_nodate_lr4e5` (`peak_lr = 4.0e-5`, step 62) looked competitive on `dev_2024_2025` (`Small` reached the best raw `SPY` RPS of `0.13662`; `Qwen` improved every target over zero-shot), yet collapsed on the June-November 2026 sealed test (`n=50`):

- `Small SFT [Tcal]`: `SPY` $\rho = -0.178$ (`labor` slice $n=16$: `-0.482`), `SPY` RPS `0.18287` (worse than Bayes `0.17562`, `DM p = 0.009`), `TLT` RPS `0.16385` (`DM p = 0.0002`).
- `Qwen 9B SFT [Tcal]`: `SPY` $\rho = -0.232$ (`labor` slice: `-0.779`), `TLT` $\rho = -0.219$, `TLT` RPS `0.16110` (`DM p = 0.031`).

In addition, `es_2023` ($n=76$) had `64.9%` (`37/57`) positive non-flat `SPY` gaps, biasing early-stopped SFT checkpoints slightly bullish (for example `mini_sft_nodate_lr4e5` mean $P(\text{up}) = 0.425$). Hard one-hot cross-entropy forces models to assign `100%` target mass to single noisy realizations; when equity reaction functions to labor surprises flip sign ("good news is bad news" vs growth scare), those memorized slopes invert directly.

### 1.3 Token Logprob Overconfidence & Multi-Token Label Odds Bias

Exact discrete scoring factored the joint distribution via 13 sequential plug-in calls:

$$P(s, t, v \mid x) \approx P(s \mid x)\, P(t \mid x, \hat{s})\, P(v \mid x, \hat{s}, \hat{t}), \qquad p_k(T) \propto \exp(\ell_k / T)$$

Two pathologies emerged:
1. **High overconfidence:** Zero-shot token logprobabilities needed $T \in [4.21, 7.80]$ (`SPY`), $[10.81, 17.35]$ (`TLT`), and $[4.69, 7.65]$ (`VOL`) on `Inkling-2-Small`, and hit the `T = 25.0` cap on `Inkling-2-Mini` `TLT` in `v3`, `v3_nodate`, and `v3_zonly`.
2. **H200k `4:1` branch-token gradient bias (`train_sft.py`):** Under `H200kBaseChatTokenizer`, `' down'`, `' flat'`, `' up'`, `' low'`, `' mid'`, and `' high'` encode as 1 token each, whereas `' down_big'` and `' up_big'` split into 3 tokens (`[' up', '_', 'big']`). Applying `format_weight = 0.25` to newline/EOS terminators while assigning `1.0` to value tokens weighted the `'_'` continuation token `4x` as heavily as the `'\n'` terminator at the branch right after `' up'`/`' down'`, biasing conditional odds toward `*_big`. Weighting value+terminator tokens equally at `1.0` via `label_token_mask` (keeping framing tokens at `0.25`) with a label-independent constant denominator (`norm_denom = 15.75` for `Inkling-2`, `14.0` for `Qwen3.5`) cut `v2` `next_open` validation gap NLL from `1.913` to `1.547`.

**Cookbook alternative:** `tinker_cookbook.recipes.decisions` (`DecisionRenderer`) avoids both multi-token splitting and 13-call plug-in overhead by mapping every category of a decision head to a single-token suffix (`choice#A..E`) and reading all class logprobabilities in a single `sample(..., max_tokens=1, target_prompt_logprobs=...)` RPC (`3` concurrent RPCs across `SPY`, `TLT`, and `VOL` via `asyncio.gather`, verified across `Inkling-2-Small`, `Inkling-2-Mini`, and `Qwen/Qwen3.5-9B`). For training, `decision_dist_datums` paired with `probability_loss` applies any differentiable PyTorch proper scoring rule (including RPS or Brier) directly to `choice_probs` via `forward_backward_custom`.

### 1.4 Ordinal DPO Likelihood Displacement

![Figure 6: DPO likelihood displacement versus CISPO RLVR early stopping](figures/fig6_dpo_and_rl_curves.svg)

*Figure 6.* **A:** `mini_dpo_nodate` ($\beta = 0.15$, `lr = 3e-5`, $w_{\text{nll}} = 0.10$) widens its preference margin (`+0.28` -> `+0.77` -> `+1.45`) while pushing *both* `chosen_reward` (`+0.10` -> `-0.45` -> `-0.65`) and `rejected_reward` (`-0.18` -> `-1.22` -> `-2.10`) downward, driving composite `es_2023` NLL from `6.74` to `14.46`. **B:** By contrast, prior-anchored `small_rl_cispo_probs_bayes` (`lr = 1.5e-5`, $\beta_{\text{KL}} = 0.05$) reaches its best `es_2023` composite RPS (`0.42095` vs `0.42254` baseline) at step 4 with `mean_kl = 0.0082`, then mean-reverts gently without NLL blowup.

Our ordinal DPO objective added a gentle NLL anchor:

$$\mathcal{L}_{\text{DPO+NLL}} = -\ln \sigma\left(\beta \bigl[(\ln \pi_\theta(y_w \mid x) - \ln \pi_{\text{ref}}(y_w \mid x)) - (\ln \pi_\theta(y_l \mid x) - \ln \pi_{\text{ref}}(y_l \mid x))\bigr]\right) - \frac{w_{\text{nll}}}{30}\ln \pi_\theta(y_w \mid x)$$

Note that `mini_dpo_nodate` ran at `lr = 3e-5` (`3x` above `tinker_cookbook.preference.train_dpo`'s default `1e-5`). Early-stopping at step 12 preserved ranking on `Mini` (`SPY +0.092 -> +0.099`, `TLT +0.144 -> +0.183`, `SPY RPS_cal 0.15655 -> 0.14650`), and `small_dpo_nodate[Tcal]` (`lr = 1.5e-5`, step 31) retained `dev TLT` $\rho = +0.333$ (`val_2026 SPY +0.418`), but neither matched prior-anchored CISPO RLVR or justified pairwise construction overhead.

### 1.5 STaR Chain-of-Thought Truncation on Looped `Inkling-2-Mini`

`mini_star_cot_nodate` (184 filtered `Small` reasoning traces, `r=16`, `lr=5e-5`, mean `168.3` thinking tokens) truncated `100%` of greedy completions at `max_tokens=1024`; scoring its adapter via unthinking `compute_logprobs` was out of distribution (`SPY` $\rho = -0.162$ raw / `-0.129` `[Tcal]`).

We identified and fixed three implementation flaws in `build_cot_sft_datum` ([`post_train_v3.py`](../news_impact/post_train_v3.py)):
1. $1/n_{\text{think}}$ gradient dilution on the closing thinking delimiter (fixed via `think_close_weight = 1.0`, `think_min_tok_weight = 0.15`).
2. Tracking `<think>`/`</think>` on prompt-masked (`base_weight = 0.0`) prefix tokens in `Qwen3.5` (where `Qwen35` prefills `<|im_start|>assistant\n<think>\n` at weight `0.0`).
3. Stripping cached delimiter artifacts.

Even after those fixes, a 16-step verification run on `Inkling-2-Mini` (`lr=5e-5`) still truncated `10/10` samples at `max_tokens=384`. Base `Inkling-2-Mini` (a 26.4B sparse MoE with middle 12 of 24 layers looped 3x for 48 effective layers) emits `450-1024+` thinking tokens even at `effort=0` (`dev_2024_2025` at `max_tokens=1024`: `72.5%`, `103/142`, hit `stop_reason='length'`, mean `985.1` completion tokens, `53.5%`, `76/142`, unparseable; `val_2026`: `61.3%`, `19/31`). Consistent with Tinker's `sample_reasoning.py` (which defaults to `max_tokens=4096` even below `effort=0.2`), concise reasoning on `Mini` requires either much larger generation budgets (`4096+`) or length-penalized on-policy RL.

### 1.6 Off-Policy Forward-KL Distillation vs On-Policy Distillation

`mini_distill_small_bayes` trained `Inkling-2-Mini` (`r=16`, `lr=5e-5`, 31 steps) via `forward_backward_custom` against fixed blended bucket probabilities ($0.45$ `Small` teacher + $0.40$ Bayes prior + $0.15$ label, forward KL $H(p_{\text{tgt}}, p_\theta) = -\sum_k p_{\text{tgt},k}\ln p_{\theta,k}$ with $w_{\text{distill}}=1.0$, $w_{\text{rps}}=0.5$, $w_{\text{kl}}=0.05$, and $w_{\text{fmt}}=0.02$). It calibrated raw scale (`SPY RPS 0.19867 -> 0.14789`, fitted $T_{\text{SPY}} = 0.87$, $T_{\text{VOL}} = 1.01$), yet failed to transfer `Small`'s directional ranking (`SPY` $\rho = -0.006$, `TLT` $\rho = +0.129$, $T_{\text{TLT}} = 25.0^*$).

This was **off-policy** bucket-level forward-KL distillation, **not** Thinking Machines' **On-Policy Distillation** (*On-Policy Distillation*, Oct 2025; `tinker_cookbook.distillation.train_on_policy`), where a student (`Mini`) generates rollouts on-policy and minimizes per-token **reverse KL** $\text{KL}(\pi_\theta \| \pi_{\text{teacher}})$ against a larger teacher (`Small`). Separately, `tinker_cookbook.distillation.sdft` (`SDFT`, Shenfeld et al., 2026) is **same-model** on-policy self-distillation minimizing **top-K forward KL** by default via `topk_prompt_logprobs` (with an optional `reverse=True` top-K reverse-KL mode; teacher conditioned on in-context demonstrations, student unconditioned; the cookbook flags compatibility caveats for long-thinking models unless demonstrations match). Off-policy forward KL only supervises candidate prefixes, leaving generation trajectories unregularized.

### 1.7 Custom Differentiable `RPS + reverse KL` & Prefill Alignment

`mini_rps_kl_nodate` optimized:

$$\mathcal{L}_{\text{row}} = w_{\text{rps}}\,\text{RPS}_{\text{comp}} + w_{\text{nll}}\,\text{NLL}_{\text{comp}} + w_{\text{kl}}\,\text{KL}_{\text{comp}}(p_\theta \| p_{\text{ref}}) - w_{\text{fmt}}\sum_{h \in \{s,t,v\}} \operatorname{logsumexp}(\ell_h)$$

where composite terms sum heads with weights $(1, 1, 0.5)$ for $(\text{SPY}, \text{TLT}, \text{VOL})$, via `forward_backward_custom` (`r=8`, `lr=3e-5`, evaluated at step `16/31` after a Dec 6 server restart). It achieved `dev SPY RPS 0.15363` (`+0.039`) and `TLT +0.172`, trailing verbalized `mini_rl_cispo_probs` (`SPY 0.14304`, `TLT +0.253`). Because `rps_kl`, `distill_kl`, and `dpo` trained with `<|message_model|><|content_text|>` prefilled, bare-prompt greedy sampling left `Mini`'s default `<|content_thinking|>` trigger intact and truncated `142/142` at `max_tokens=96`; setting `prefill_text=True` at inference restored clean stops (`5/5`).

An interrupted discrete-label CISPO run (`mini_rl_cispo_discrete`, step `8/24`, step 6 below step 0) was also excluded in favor of verbalized probability rollouts (`mini_rl_cispo_probs`, which lifted `15/18` dev/val metrics over step 0 and cut parse failures from `18.3%` to `0.0%`, though unanchored `26B` `Mini` still trailed `Small` + Bayes on sealed `test`).

---

## 2. Unresolved Caveat: Level-Masking `TLT` Sensitivity & `val_2026` Reversal

Stripping raw numeric levels (`v3_zonly` / `v3_bayes_zonly`) left `SPY` intact across every paradigm (`test SPY RPS`: `0.17435` `zonly` vs `0.17523` `nodate`) while attenuating `TLT` across every variant:

| Model | Split | `nodate` TLT $\rho$ / RPS | `zonly` TLT $\rho$ / RPS | Exact $\Delta\text{RPS}$ drop |
|---|---|---:|---:|---|
| `zs_small_v3[Tcal]` | `dev` ($n=142$) | `+0.362` / `0.16974` | `+0.234` / `0.17653` | `DM p: 0.006 -> 0.465` |
| `zs_small_probs` *(no prior)* | `dev` ($n=142$) | `+0.349` / `0.17470` | `+0.183` / `0.18427` | Below `null_emp` (`0.18331`) |
| `small_rl_cispo_probs_bayes` | `dev` ($n=142$) | `+0.298` / `0.17661` | `+0.240` / `0.17835` | `-84%` (`-0.00208 -> -0.00033`) |
| `small_rl_cispo_probs_bayes` | `test` ($n=50$) | `+0.153` / `0.15001` | `+0.140` / `0.15076` | `-53%` (`-0.00144 -> -0.00068`) |

Two mechanisms explain this pattern and cannot be separated at current sample size: (a) residual familiarity with raw `2024-2025` macro print levels (`actual`, `previous`, unrounded `TNX`), and (b) economic content carried by unrounded `previous` / revision prints on series with `<6` observations or asymmetric threshold crossings (e.g., CPI crossing `3.0%`). Because the `TLT` drop *also* appeared on the post-cutoff `Nov 2026` slice (`n=11`: `0.15218` `nodate` vs `0.15615` `zonly` vs `0.16314` Bayes), at least part of the gap may reflect level/revision information. Meanwhile, on `val_2026` (`2026-01..05`, $n=31$), `TLT` overrides reversed (`1/10` 2-dp wins, $\Delta\text{RPS} = +0.00369$, DM $p = 0.060$) alongside `DAY_VOL` (`1/7` 2-dp wins, $\Delta\text{RPS} = +0.00068$, DM $p = 0.426$), underscoring how noisy a 31-session slice is.

---

## 3. Model Architecture & Shared-Outer MoE LoRA Ledger

All fine-tuning runs attached LoRA across every linear module (`train_mlp=True, train_attn=True, train_unembed=True`). For MoE expert layers, Tinker applies a shared-outer LoRA parameterization (sharing the factor attached to the model hidden dimension across experts while keeping the other factor expert-specific). Parameter counts below come from `tinker_cookbook.hyperparam_utils.get_lora_param_count`:

| Model | Architecture | Active / Effective Params | `get_lr` Start | LoRA `r=8` Params | Adapter Size (`r=8`) |
|---|---|---:|---:|---:|---:|
| `thinkingmachines/Inkling-2-Small` | Sparse MoE (594B total) | 17B active | `4.275e-4` | `1,044,945,408` | `4.17 GB` |
| `thinkingmachines/Inkling-2-Mini` | Looped sparse MoE (26.4B total; 24 layers, middle 12 looped 3x -> 48 eff., 8/128 experts) | 3.4B raw / 5.4B eff. active | `5.400e-4` | `92,779,008` | `0.37 GB` |
| `Qwen/Qwen3.5-9B` | Dense transformer (9B) | 9B active | `4.125e-4` | `23,646,208` | `0.09 GB` |

---

## 4. Complete Hyperparameter Ledger (`macro_v3_runs`)

| Run Slug | Mode | Prompt | Rank | Peak LR | Batch / Group | Steps (`best/total`) | Key Extra Params |
|---|---|---|---:|---:|---|---:|---|
| `small_rl_cispo_probs_bayes` | `rl_grpo_probs` (`cispo`) | `v3_bayes_nodate` | `8` | `1.5e-5` | `10 x 8` | `4 / 16` | $\beta_{\text{KL}}=0.05$, `prefill_text=True` |
| `small_rl_cispo_probs_bayes_zonly` | eval of above | `v3_bayes_zonly` | `8` | `1.5e-5` | - | `4` | level-masked eval only |
| `mini_rl_cispo_probs` | `rl_grpo_probs` (`cispo`) | `v3_nodate` | `8` | `4.0e-5` | `12 x 8` | `12 / 24`* | $\beta_{\text{KL}}=0.02$ |
| `small_sft_bayes_nodate_lr2e5` | `sft` | `v3_bayes_nodate` | `8` | **`2.5e-5`**† | `16` | `36 / 62`‡ | `format_weight=0.25`, `norm_denom=15.75` |
| `small_sft_nodate_lr2e5` | `sft` | `v3_nodate` | `8` | `2.0e-5` | `16` | `54 / 62` | prefix-free constant denom |
| `qwen_sft_bayes_nodate_lr4e5` | `sft` | `v3_bayes_nodate` | `8` | `4.0e-5` | `16` | `62 / 62` | `format_weight=0.25`, `norm_denom=14.0` |
| `mini_sft_bayes_nodate_lr4e5` | `sft` | `v3_bayes_nodate` | `8` | `4.0e-5` | `16` | `32 / 62`‡ | `format_weight=0.25`, `norm_denom=15.75` |
| `mini_sft_nodate_lr4e5` | `sft` | `v3_nodate` | `8` | `4.0e-5` | `16` | `32 / 62`‡ | `format_weight=0.25`, `norm_denom=15.75` |
| `mini_sft_v3_lr3e4` | `sft` | `v3` *(dated)* | `16` | `3.0e-4` | `16` | `60 / 155` | `5` epochs |
| `mini_sft_v3_lr5e4` | `sft` | `v3` *(dated)* | `32` | `5.0e-4` | `16` | `90 / 155` | `5` epochs |
| `small_dpo_nodate` | `dpo` | `v3_nodate` | `8` | `1.5e-5` | `16` | `31 / 31` | $\beta=0.20$, $w_{\text{nll}}=0.10$ |
| `mini_dpo_nodate` | `dpo` | `v3_nodate` | `8` | `3.0e-5` | `16` | `12 / 62`‡ | $\beta=0.15$, $w_{\text{nll}}=0.10$ |
| `mini_distill_small_bayes` | `distill_kl` *(off-policy)* | `v3_nodate` | `16` | `5.0e-5` | `16` | `31 / 31` | $w_{\text{distill}}=1.0, w_{\text{t}}=0.45, w_{\text{b}}=0.40, w_{\text{rps}}=0.5, w_{\text{kl}}=0.05, w_{\text{fmt}}=0.02$ |
| `mini_rps_kl_nodate` | `rps_kl` | `v3_nodate` | `8` | `3.0e-5` | `16` | `16 / 31`* | $w_{\text{rps}}=1.0, w_{\text{kl}}=0.1, w_{\text{nll}}=0.05, w_{\text{fmt}}=0.02$ |
| `mini_star_cot_nodate` | `star_cot` | `v3_nodate` | `16` | `5.0e-5` | - | `16 / 24` | `184` `Small` CoT traces |

*\*Interrupted by Dec 6 server restart; evaluated at last best checkpoint. †Run slug uses `lr2e5`, recorded `peak_lr` in `summary.json` is `2.5e-5`. ‡Stopped early before the scheduled denominator (`steps_run`: `60` for `small_sft_bayes_nodate_lr2e5`, `56` for both `mini_sft_*_lr4e5`, `36` for `mini_dpo_nodate`). All training runs used `seed = 42`.*

---

## 5. Statistical Audit & Scope Bounds

| Method / Quantity | Audit Result | Scope & Nuance |
|---|---|---|
| Profile $\log \text{BF}_{10}$ | Exact NIG evidence | Type-II MLE over $(\tau_{\text{fam}}, \tau_{\text{ev}}, \tau_{\text{int}})$ with variance-anchored $b_0$; slightly optimistic vs full hyperprior integration. |
| 13-call `compute_logprobs` | Exact token prefixing | Greedy plug-in conditional factorization rather than 75-call joint marginalization. |
| Clark-West (2007) | Exact for nested models | Used for `bayes_hier_gls` vs `null_emp`; non-nested LLM comparisons use DM HAC ($L = \min(4, \lfloor n/4 \rfloor)$ vs $t_{n-1}$) and cluster bootstrap ($B=2000$). |
| Negative $R^2_{\text{CT}}$ with lower RPS | Mathematically consistent | Fixed `train_inner` centroids amplify tail MSE in $R^2_{\text{CT}}$ while heteroskedastic Student-$t$ tails lower full-CDF RPS. |
| Held-out `es_2023` stacking | Verified non-test only | Model selection and Yao simplex optimization share `es_2023` ($n=76$), adding selection variance vs LOO-CV (helped `TLT` `0.17143`, `p=0.002`; hurt `SPY` `0.14313`). |
| Power check (`mde_power_table`) | Closed-form Fisher-$z$ | At $\alpha=0.05$, 80% power needs $\lvert\rho\rvert \ge 0.485$ ($n=31$), $0.387$ ($n=50$), $0.317$ ($n=76$), $0.233$ ($n=142$), $0.112$ ($n=629$). |
| Calendar & dividend alignment | Verified pre-open | FMP calendar times are naive UTC across DST (`12:30` summer / `13:30` winter = `08:30` ET); `news/stock` `publishedDate` acts as ET. Joining `175` `TLT` ex-div dates cut daily-vs-1m open-gap median error to `0.71 bps`. |
| Upstream unit quirk | Preserved for lineage | `Housing Starts` (`32 M`, `3 K`) and `Building Permits` (`25 M`, `3 K`) keep 3 historical `K`-unit rows in `train.jsonl`; `scripts/demo_macro.py` aligns onto modal units at inference. |
| Multiplicity & seeds | Known limitation | Single seed (`42`); 48 dev variants screened before locking the 9-run sealed slate; live open markets reprice within milliseconds of `08:30:00` ET. |

---

## 6. Full Mathematical Specification

**Garman-Klass daily volatility** (`rv5d`, `rv20d`: trailing 5- and 20-day means of $\hat{\sigma}_{\text{GK}}$):

$$\hat{\sigma}_{\text{GK},t} = \sqrt{\max\left(10^{-10},\, \tfrac{1}{2}\left(\ln\frac{H_t}{L_t}\right)^2 - (2\ln 2 - 1)\left(\ln\frac{C_t}{O_t}\right)^2\right)}$$

**Conjugate NIG hierarchical prior-volatility GLS regression** (`vix_daily_sigma` for `SPY`, `tlt_rv_20d` for `TLT`; $V_0 = \operatorname{diag}(16,\, \tau_{\text{fam}}^2 I,\, \tau_{\text{ev}}^2 I,\, \tau_{\text{int}}^2 I)$):

$$y_i \mid \beta, \sigma^2 \sim \mathcal{N}(x_i^\top \beta,\, \sigma^2 / w_i), \qquad \beta \mid \sigma^2 \sim \mathcal{N}(0,\, \sigma^2 V_0), \qquad \sigma^2 \sim \text{Inv-Gamma}(a_0, b_0)$$

$$V_n = (V_0^{-1} + X^\top W X)^{-1}, \qquad m_n = V_n X^\top W y, \qquad a_n = a_0 + \frac{n}{2}, \qquad b_n = b_0 + \frac{1}{2}(y^\top W y - y^\top W X m_n)$$

**NIG HAR-VIX log-volatility model** (predictors standardized and clipped to $[-5, 5]$ on train):

$$\ln \hat{\sigma}_{\text{GK},t} = \beta_0 + \sum_{k \in \{1,5,20\}} \beta_k \ln \bar{\sigma}_{\text{GK},t-k} + \gamma_1 \ln \text{VIX}_{t-1} + \gamma_2 \ln \text{VVIX}_{t-1} + \gamma_3 \Delta_5 \text{VIX}_{t-1} + \gamma_4 r_{t-1} + \gamma_5 \lvert r_{t-1} \rvert + \varepsilon_t$$

**Proper scoring rules & inference statistics:**

$$\text{NLL}(p, y) = -\ln p_y, \qquad \text{Brier}(p, y) = \sum_{k=1}^{K}\bigl(p_k - \mathbf{1}[k = y]\bigr)^2, \qquad R^2_{\text{CT}} = 1 - \frac{\sum_{i=1}^n (y_i - \hat{y}_i)^2}{\sum_{i=1}^n (y_i - \bar{y}_i)^2}$$

$$f_i^{\text{CW}} = (y_i - \hat{y}_{0,i})^2 - \bigl[(y_i - \hat{y}_{1,i})^2 - (\hat{y}_{0,i} - \hat{y}_{1,i})^2\bigr], \qquad \text{DM} = \frac{\bar{d}}{\sqrt{\hat{V}_{\text{HAC}}/n}}, \qquad \hat{V}_{\text{HAC}} = \hat{\gamma}_0 + 2\sum_{k=1}^{L}\left(1 - \frac{k}{L+1}\right)\hat{\gamma}_k$$

$$\rho_{\text{MDE}}(n) = \tanh\left(\frac{z_{1-\alpha/2} + z_{\text{power}}}{\sqrt{n - 3}}\right)$$

---

## 7. Alignment Check Against Tinker Cookbook (`0.8.0`) & *Connectionism*

| Choice / Recommendation | Reference in Cookbook / Blog | Status in This Repo |
|---|---|---|
| All-linear LoRA (`mlp + attn + unembed`) | *LoRA Without Regret* (Sep 2025) | Matched across all runs (`r=8` to `32`) |
| Small LoRA rank (`r=8`) for outcome RL | *LoRA Without Regret* ($O(1)$ bit/episode) | Matched (`r=8` on `Mini` & `Small` CISPO) |
| Continuous proper-scoring RL reward | `recipes/forecasting` (Brier, `group_size=32`, `importance_sampling`), Mantic (Mar 2026) | Matched reward ($-\text{RPS}$ ordinal); smaller `G=8` with `cispo` for budget |
| Temporal split with pre-cutoff hygiene | `recipes/forecasting` temporal split guide | Exceeded (3-tier date/level masking + sign-flip audit + frozen test) |
| Task-specific LR tuning + `transfer_lr` | `hyperparam_utils.py` (`get_lr` is sweep start) | Applied (`1.5e-5` to `4e-5`; ~10-20x below `get_lr`) |
| `prompt_logprobs_last_n` prefix caching | `SamplingClient.compute_logprobs` docstring | Used in post-hoc & ref logprob calls (`train_sft.py`, `train_macro_v3.py`, `audit_v3.py`, `post_train_v3.py`, `demo_macro.py`) |
| `SamplerNLLEvaluator` over `tc.forward()` | `supervised/nll_evaluator.py` (`NLLEvaluator` deprecated) | Partial: `rl_grpo_probs` uses `save_weights_and_get_sampling_client()`; SFT/DPO/custom-loss ES still calls `tc.forward()` (upgrade target) |
| `qwen3_5_disable_thinking` / `Qwen35.disable_thinking()` | `renderers/qwen3_5.py` and `tml_renderers==0.5.0` | Applied: `make_renderer()` assigns the returned renderer (`<think>\n\n</think>\n\n`) |
| `DecisionRenderer` (`target_prompt_logprobs`) | `recipes/decisions` (1 RPC/head, `probability_loss`) | Recommended upgrade (`3` concurrent RPCs vs `13` sequential plug-in calls; direct RPS loss) |
| On-policy distillation (`reverse KL`) | *On-Policy Distillation* (Oct 2025), `distillation/train_on_policy.py` | Recommended upgrade for cross-model `Small -> Mini` transfer |
| Self-distillation (`SDFT`, top-K `forward KL` default) | `distillation/sdft.py` (`arXiv:2601.19897`, `topk_prompt_logprobs`, opt. `reverse=True`) | Separate same-model option for internalizing prompt context/demos (note long-thinking caveat) |
| On-policy `KL0` check + async `stable_reinforce` | *Defeating Nondeterminism*, `recipes/rl_numerics_check`, Mantic (Nov 2026) | Recommended for scaled multi-seed RL runs (`optim/kl_sample_train_v1`) |
| `Dimuon` LoRA optimizer | `tinker.DimuonOptimizerConfig` / `DimuonParams` | Benchmark on SFT/distillation first (`~15x` AdamW LR); RL comparable at `~60x` LR (tune directly) |
| Reference-anchored reward + scale | Mantic (Nov 2026, 45k synthetic questions, ref-blended log score) | Prompt-side Bayes anchor applied; reward-side ref blend & scale are next steps |

# Probabilistic Macro Release Forecasting

*Empirical Bayes baselines, contamination audits, and verifiable proper-scoring RL ($2014$-$2026$).*

*Research benchmark only. Not investment advice or trade execution.*

[Extended Report (`docs/REPORT.md`)](docs/REPORT.md) · [Tinker Platform Notes (`docs/TINKER_DX.md`)](docs/TINKER_DX.md)

---

## Abstract

Pre-open macro surprises drive $R^2 \approx 2\%$ of overnight equity gap variance, a regime where standard post-training defaults overfit noise or distort multi-token outcome odds. We benchmark three active model families (`Inkling-2-Small`, `Inkling-2-Mini`, `Qwen/Qwen3.5-9B`) across six post-training recipes against a 12-year causal hierarchical Empirical Bayes baseline (`bayes_hier_gls` + `har_vix`, $N=792$ unique non-burn-in sessions, `2015-2026`). Counterfactual sign flips on date-masked inputs confirm causal macro inference in `Inkling-2` (`90%` SPY, `100%` TLT consistency) alongside both date memorization and raw-level sensitivity on `2024-2025` Treasury moves. Default SFT learning rates (`4e-4` to `5.4e-4`) erase directional ranking, and token logprobabilities are `4x-17x` overconfident, whereas single-call verbalized probability vectors (`T=1.0`, ~72 tokens) are calibrated out of the box and trainable via native CISPO RLVR on $-\text{RPS}$. On frozen `2026` H2 test sessions ($n=50$), prior-anchored CISPO RLVR ranks first in point Ranked Probability Score on all three targets (`0%` parse failures) while SFT checkpoints reverse directionally out of sample. Point gains over the Bayesian econometric baseline are small ($0.0004$-$0.0018$ RPS) and inconclusive at $n=50$ ($p \ge 0.17$).

---

## 1. Task & Dataset

Each observation pairs one unique pre-open U.S. macro release cluster (`06:00-09:29` ET; zero multi-cluster days) with prior-session ($t-1$) cross-asset state and predicts three next-session targets: SPY excess open gap (`spy_gap`), TLT excess open gap (`tlt_gap`), and SPY daily Garman-Klass volatility (`day_vol`).

| Split | Period | Sessions ($n$) | Role |
|---|---|---:|---|
| `burn_in` | 2014 | 45 | Expanding surprise warm-up only (excluded from fits) |
| `train_inner` | 2015-2022 | 493 | Bucket thresholds, centroids, model training |
| `es_2023` | 2023 | 76 | Early stopping, temperature scaling, stacking weights |
| `dev_2024_2025` | 2024-2025 | 142 | Development benchmark and ablation suite |
| `val_2026` | 2026-01..05 | 31 | Secondary pre-test `2026` check |
| `test` *(frozen)* | 2026-06..11 | 50 | One-shot held-out test (`39` pre-Nov / `11` Nov+ 2026) |

**Targets.** Dividend-adjusted simple overnight total-return gap minus its trailing 20-session causal median, and Garman-Klass daily volatility (`rv5d`, `rv20d`: trailing 5- and 20-day means of $\hat{\sigma}_{\text{GK}}$):

$$g_t = \frac{O_t + D_t}{C_{t-1}} - 1, \qquad y_t = g_t - \operatorname{median}(g_{t-20:t-1})$$

$$\hat{\sigma}_{\text{GK},t} = \sqrt{\max\left(10^{-10},\, \tfrac{1}{2}\left(\ln\frac{H_t}{L_t}\right)^2 - (2\ln 2 - 1)\left(\ln\frac{C_t}{O_t}\right)^2\right)}$$

Five move classes (`down_big`, `down`, `flat`, `up`, `up_big`) split at $\pm 0.25\hat{\sigma}$ and $\pm 1.0\hat{\sigma}$ (sample standard deviation on `train_inner`); three volatility classes split at `train_inner` tertiles ($1/3$, $2/3$).

**Causal surprises.** Standardized strictly against prior prints of the same canonical `event_key` with period suffixes stripped (`min_hist = 6`, sample mean and sample std):

$$s_{e,t} = A_{e,t} - F_{e,t}, \qquad z_{e,t} = \operatorname{clip}\left(\frac{s_{e,t} - \hat{\mu}_{e,<t}}{\hat{\sigma}_{e,<t}},\, -5,\, 5\right)$$

**Prompt masking tiers (`0/742` non-test and `0/50` test date leaks):**
- `v3`: UTC release stamp and period suffixes retained.
- `v3_nodate`: date replaced by ET release slot and weekday; period suffixes stripped.
- `v3_zonly`: `v3_nodate` with raw `actual`/`estimate`/`previous` values dropped and regime controls rounded.
- `v3_bayes_{nodate,zonly}`: appends causal expanding-window Bayesian Student-$t$ and HAR-VIX probabilities.

---

## 2. Methodology & Statistical Audit

### Econometric Baselines ([`bayes_macro.py`](news_impact/bayes_macro.py))

Excess gaps follow a conjugate Normal-Inverse-Gamma (NIG) hierarchical VIX-GLS regression with family shrinkage ($w_i \propto \hat{\sigma}_{t-1}^{-2}$, geometric mean 1 on train; $V_0 = \operatorname{diag}(16,\, \tau_{\text{fam}}^2 I,\, \tau_{\text{ev}}^2 I,\, \tau_{\text{int}}^2 I)$ maximized over marginal log-likelihood):

$$y_i \mid \beta, \sigma^2 \sim \mathcal{N}(x_i^\top \beta,\, \sigma^2 / w_i), \qquad \beta \mid \sigma^2 \sim \mathcal{N}(0,\, \sigma^2 V_0), \qquad \sigma^2 \sim \text{Inv-Gamma}(a_0, b_0)$$

$$V_n = (V_0^{-1} + X^\top W X)^{-1}, \qquad m_n = V_n X^\top W y, \qquad a_n = a_0 + \frac{n}{2}, \qquad b_n = b_0 + \frac{1}{2}(y^\top W y - y^\top W X m_n)$$

$$y_* \mid x_*, \mathcal{D} \sim t_{2a_n}\left(x_*^\top m_n,\, \sqrt{\frac{b_n}{a_n}\bigl(w_*^{-1} + x_*^\top V_n x_*\bigr)}\right)$$

Bucket probabilities integrate the $t_{2a_n}$ CDF via 64-point Gauss-Legendre quadrature (using $w = 1/u$ on $\lvert z \rvert > 12$), and $\log \text{BF}_{10} = \ln p(y \mid \mathcal{M}_1, \hat{\tau}) - \ln p(y \mid \mathcal{M}_0)$. Volatility follows an NIG HAR-VIX regression (predictors standardized and clipped to $[-5, 5]$ on train):

$$\ln \hat{\sigma}_{\text{GK},t} = \beta_0 + \sum_{k \in \{1,5,20\}} \beta_k \ln \bar{\sigma}_{\text{GK},t-k} + \gamma_1 \ln \text{VIX}_{t-1} + \gamma_2 \ln \text{VVIX}_{t-1} + \gamma_3 \Delta_5 \text{VIX}_{t-1} + \gamma_4 r_{t-1} + \gamma_5 \lvert r_{t-1} \rvert + \varepsilon_t$$

### Scoring & Post-Training ([`stats_eval.py`](news_impact/stats_eval.py), [`train_sft.py`](news_impact/train_sft.py), [`post_train_v3.py`](news_impact/post_train_v3.py))

Models are scored by ordinal Ranked Probability Score (Epstein, 1969), multiclass NLL, multiclass Brier score (uniform 5-class baseline `0.80`), Campbell-Thompson $R^2_{\text{CT}}$, nested Clark-West $f_i^{\text{CW}}$, Newey-West HAC Diebold-Mariano ($L = \min(4, \lfloor n/4 \rfloor)$ vs $t_{n-1}$), cluster bootstrap ($B=2000$), and closed-form Fisher-$z$ MDE:

$$\text{RPS}(p, y) = \frac{1}{K-1}\sum_{j=1}^{K-1}\bigl(F_p(j) - \mathbf{1}[j \ge y]\bigr)^2, \qquad \text{NLL}(p, y) = -\ln p_y, \qquad \text{Brier}(p, y) = \sum_{k=1}^{K}\bigl(p_k - \mathbf{1}[k = y]\bigr)^2$$

$$R^2_{\text{CT}} = 1 - \frac{\sum_{i=1}^n (y_i - \hat{y}_i)^2}{\sum_{i=1}^n (y_i - \bar{y}_i)^2}, \qquad f_i^{\text{CW}} = (y_i - \hat{y}_{0,i})^2 - \bigl[(y_i - \hat{y}_{1,i})^2 - (\hat{y}_{0,i} - \hat{y}_{1,i})^2\bigr]$$

$$\text{DM} = \frac{\bar{d}}{\sqrt{\hat{V}_{\text{HAC}}/n}}, \quad \hat{V}_{\text{HAC}} = \hat{\gamma}_0 + 2\sum_{k=1}^{L}\left(1 - \frac{k}{L+1}\right)\hat{\gamma}_k, \qquad \rho_{\text{MDE}}(n) = \tanh\left(\frac{z_{1-\alpha/2} + z_{\text{power}}}{\sqrt{n - 3}}\right)$$

- **Logprob scoring & SFT:** Exact scoring uses 13-call plug-in conditioning $P(s,t,v \mid x) \approx P(s \mid x)\,P(t \mid x,\hat{s})\,P(v \mid x,\hat{s},\hat{t})$ with `es_2023` temperature scaling $p_k(T) \propto \exp(\ell_k/T)$. Masking value+terminator tokens (`label_token_mask`) with a label-independent constant denominator removes H200k's `4:1` gradient bias (`' up'` 1 token vs `' up_big'` 3 tokens; `gap NLL 1.913 -> 1.547`).
- **Custom differentiable objectives:** `forward_backward_custom` optimizes ordinal `RPS + reverse KL` with shift-invariant probability mass regularization, forward-KL distillation $H(p_{\text{tgt}}, p_\theta) = -\sum_k p_{\text{tgt},k}\ln p_{\theta,k}$, and ordinal DPO+NLL ($\mathcal{L}_{\text{DPO}} - \frac{w_{\text{nll}}}{30}\ln \pi_\theta(y_w \mid x)$):

$$\mathcal{L}_{\text{row}} = w_{\text{rps}}\,\text{RPS}_{\text{comp}} + w_{\text{kl}}\,\text{KL}(p_\theta \| p_{\text{ref}}) - w_{\text{fmt}}\sum_{h \in \{s,t,v\}} \operatorname{logsumexp}(\ell_h)$$

- **CISPO RLVR (`loss_fn="cispo"`):** Optimizes single-call verbalized probability vectors (`r = -0.5` on parse fail) with group-standardized advantages and per-token reference KL penalty:

$$r = 1 - \frac{\text{RPS}_{\text{SPY}} + \text{RPS}_{\text{TLT}} + 0.5\,\text{RPS}_{\text{VOL}}}{2.5}, \qquad A_{i,t} = \frac{r_i - \mu_g}{\max(\sigma_g, 0.05)} - \beta_{\text{KL}}\bigl(\ln \pi_\theta(a_{i,t}) - \ln \pi_{\text{ref}}(a_{i,t})\bigr)$$

### Methodological Audit

| Method / Quantity | Audit Result | Scope & Nuance |
|---|---|---|
| Profile $\log \text{BF}_{10}$ | Exact NIG evidence | Type-II MLE over $(\tau_{\text{fam}}, \tau_{\text{ev}}, \tau_{\text{int}})$ with variance-anchored $b_0$; slightly optimistic vs full hyperprior integration. |
| 13-call `compute_logprobs` | Exact token prefixing | Greedy plug-in conditional factorization rather than 75-call joint marginalization. |
| Clark-West (2007) | Exact for nested models | Used for `bayes_hier_gls` vs `null_emp`; non-nested LLM comparisons use DM HAC ($L \le 4$) and session bootstrap ($B=2000$). |
| Negative $R^2_{\text{CT}}$ with lower RPS | Mathematically consistent | Fixed `train_inner` centroids amplify tail MSE in $R^2_{\text{CT}}$ while heteroskedastic Student-$t$ tails lower full-CDF RPS. |
| Held-out `es_2023` stacking | Verified non-test only | Model selection and simplex optimization share `es_2023` ($n=76$), adding validation-selection variance vs LOO-CV. |
| Power check (`mde_power_table`) | Bug fixed (`ValueError` on bad args) | At $\alpha=0.05$, 80% power needs $\lvert\rho\rvert \ge 0.485$ ($n=31$), $0.387$ ($n=50$), $0.317$ ($n=76$), $0.233$ ($n=142$), $0.112$ ($n=629$). |

---

## 3. Experimental Results

### Table 1: Expanding Walk-Forward Econometric Benchmark (`2017-2025`, $n=629$ OOS)

| Target | Model | $\log \text{BF}_{10}$ | Spear $\rho$ | $R^2_{\text{CT}}$ | RPS (↓) | NLL (↓) | Dir Acc (`nf`) | `CW_0` $p$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `SPY gap` | `null_emp` | - | `-0.029` | `+0.00%` | `0.1705` | `1.583` | `47.1%` | - |
| `SPY gap` | `bayes_hier_gls` | `+11.55` | `+0.107` | `+1.93%` | **`0.1608`** | **`1.458`** | `52.9%` | `0.0060` |
| `SPY gap` | `bayes_hier_regime_sym` | - | **`+0.132`** | **`+2.09%`** | `0.1621` | `1.475` | `51.8%` | `0.0041` |
| `SPY gap_z` | `bayes_hier_gls` | **`+13.78`** | `+0.090` | `+0.85%` | `0.1750` | `1.570` | `53.9%` | `0.0039` |
| `SPY gap_z` | `bayes_hier_regime_sym` | - | `+0.124` | `+2.17%` | `0.1746` | `1.583` | `55.6%` | `0.0006` |
| `TLT gap` | `null_emp` | - | - | `+0.00%` | `0.1828` | `1.583` | `48.6%` | - |
| `TLT gap` | `bayes_hier_gls` | `+7.68` | `+0.141` | `+1.44%` | `0.1805` | `1.557` | `54.2%` | `0.0010` |
| `SPY o2c` *(placebo)* | `bayes_hier_gls` | `-1.16` | `-0.002` | `+0.06%` | `0.1703`* | `1.464` | `51.2%` | `0.2197` |

*Daily volatility ($n=629$ WF): `null` `47.2% / RPS 0.2133`, `har_only` `62.0% / 0.1314`, `har_vix` **`63.1% / 0.1274`** ($R^2 = 59.6\%$). `SPY gap` subgroups: `prior_CPI >= 3.0%` ($n=271$, $\rho=+0.203$, $p=0.0001$) vs `< 3.0%` ($n=358$, $+0.023$, $p=0.418$); `corr_60d > 0` ($n=217$, $+0.186$, $p=0.0004$); `inflation` ($n=182$, $+0.336$, $p=0.0175$). Note `*` on `SPY o2c`: lower RPS reflects VIX-GLS scale vs `null_emp` `0.1772`, not directional signal ($\rho=-0.002$).*

### Table 2: Contamination Masking (`dev_2024_2025`, $n=142$) & Counterfactual Flips ($n=40$)

| Model | Tier | `T (SPY, TLT, VOL)` | DEV SPY $\rho$ / RPS | DEV TLT $\rho$ / RPS | `val_2026` SPY $\rho$ / RPS | CF $\rho_{\text{orig,flip}}$ (SPY / TLT) | CF Consistency (SPY / TLT) |
|---|---|---|---:|---:|---:|---:|---:|
| `Inkling-2-Small` | `v3` *(dated)* | `(4.21, 10.81, 4.91)` | `+0.257` / `0.13360` | `+0.423` / `0.16375` | `+0.371` / `0.11466` | - | - |
| `Inkling-2-Small` | `v3_nodate` | `(5.70, 11.80, 5.11)` | `+0.163` / `0.13946` | **`+0.362` / `0.16974`** | `+0.381` / `0.11838` | **`-0.836` / `-0.950`** | **`90.0%` / `100.0%`** |
| `Inkling-2-Small` | `v3_zonly` | `(6.79, 17.35, 4.69)` | `+0.188` / `0.13878` | `+0.234` / `0.17653` | `+0.386` / `0.12028` | - | - |
| `Inkling-2-Small` | `v3_bayes_nodate` | `(7.80, 11.66, 7.65)` | `+0.168` / `0.13868` | `+0.337` / `0.16993` | **`+0.407` / `0.11540`** | - | - |
| `Inkling-2-Mini` | `v3_nodate` | `(4.62, 25.00*, 3.06)` | `+0.092` / `0.15655` | `+0.144` / `0.18222` | `+0.401` / `0.13364` | `-0.823` / `-0.744` | `85.0%` / `93.1%` |
| `Inkling-2-Mini` | `v3_zonly` | `(4.24, 25.00*, 4.04)` | `+0.133` / `0.14808` | `+0.048` / `0.18264` | `+0.411` / `0.12747` | - | - |
| `Qwen/Qwen3.5-9B` | `v3_nodate` | `(1.95, 7.86, 3.37)` | `-0.046` / `0.16264` | `+0.118` / `0.17984` | `+0.052` / `0.15520` | `-0.524` / `+0.482` | `10.0%` / `79.3%` *(2.5% flip)* |

### Table 3: Post-Training Comparison (`dev_2024_2025`, $n=142$; subset of 48 runs)

| Model / Recipe | Mode | SPY $\rho$ | SPY RPS (↓) | SPY NLL | SPY `DM_b` (`P>b`) | TLT $\rho$ | TLT RPS (↓) | TLT `DM_b` (`P>b`) | VOL Acc / RPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `null_emp` | tabular | `-0.023` | `0.15075` | `1.570` | - | `-0.070` | `0.18331` | - | - |
| `bayes_hier_gls_exp` / `har_vix_exp` | tabular | `+0.183` | `0.13769` | `1.417` | ref | `+0.237` | `0.17868` | ref | `62.0%` / `0.13757` |
| `zs_small_v3_nodate[Tcal]` | `nodate` | `+0.163` | `0.13946` | `1.438` | `0.560` (`0.29`) | **`+0.362`** | **`0.16974`** | **`0.006` (`1.00`)** | `50.7%` / `0.15954` |
| `zs_small_probs_nodate` *(T=1, no prior)* | `nodate` | `+0.178` | `0.13699` | **`1.397`** | `0.812` (`0.59`) | `+0.349` | `0.17470` | `0.406` (`0.82`) | `59.9%` / `0.15629` |
| `zs_small_probs_bayes_nodate` *(T=1)* | `bayes_nd` | **`+0.213`** | `0.13731` | `1.416` | `0.641` (`0.60`) | `+0.248` | `0.17724` | `0.107` (`0.94`) | **`62.7%`** / `0.13696` |
| `zs_small_probs_bayes_zonly` *(T=1)* | `bayes_zo` | `+0.178` | `0.13665` | `1.409` | `0.152` (`0.92`) | `+0.240` | `0.17819` | `0.522` (`0.73`) | **`62.7%`** / `0.13738` |
| **`small_rl_cispo_probs_bayes`** *(step 4)* | `bayes_nd` | `+0.196` | `0.13730` | `1.413` | `0.683` (`0.57`) | `+0.298` | `0.17661` | **`0.004` (`0.99`)** | `62.0%` / **`0.13684`** |
| `small_rl_cispo_probs_bayes_zonly` *(step 4)* | `bayes_zo` | `+0.170` | `0.13720` | `1.414` | `0.472` (`0.77`) | `+0.240` | `0.17835` | `0.627` (`0.68`) | **`62.7%`** / `0.13809` |
| `small_sft_bayes_nodate_lr2e5` *(raw)* | `bayes_nd` | `+0.136` | **`0.13662`** | `1.428` | `0.726` (`0.61`) | `+0.288` | `0.17508` | `0.369` (`0.87`) | `55.6%` / `0.15783` |
| `small_dpo_nodate[Tcal]` *(step 31)* | `nodate` | `+0.120` | `0.14075` | `1.437` | `0.263` (`0.15`) | `+0.333` | `0.17429` | `0.129` (`0.95`) | `52.8%` / `0.15484` |
| `zs_mini_probs_nodate` *(step 0)* | `nodate` | `+0.057` | `0.15362` | `1.548` | `0.001` (`0.00`) | `-0.019` | `0.18767` | `0.065` (`0.03`) | `47.9%` / `0.18165` |
| `mini_rl_cispo_probs` *(step 12)* | `nodate` | `-0.015` | `0.14304` | `1.445` | `0.135` (`0.05`) | `+0.253` | `0.17974` | `0.750` (`0.39`) | `53.5%` / `0.16754` |
| `mini_sft_nodate_lr4e5` *(step 32)* | `nodate` | `-0.016` | `0.16056` | `1.636` | `0.000` (`0.00`) | `+0.300` | `0.18103` | `0.691` (`0.37`) | `52.1%` / `0.16946` |
| `mini_sft_v3_lr5e4` *(dated)* | `v3` | `-0.042` | `0.14131` | `1.420` | `0.326` (`0.15`) | `+0.013` | `0.18619` | `0.090` (`0.03`) | `54.2%` / `0.15139` |
| `mini_distill_small_bayes` *(raw)* | `nodate` | `-0.006` | `0.14789` | `1.525` | `0.003` (`0.00`) | `+0.129` | `0.18181` | `0.436` (`0.19`) | `54.2%` / `0.15854` |
| `mini_rps_kl_nodate[Tcal]` *(step 16)* | `nodate` | `+0.039` | `0.15363` | `1.622` | `0.000` (`0.00`) | `+0.172` | `0.18282` | `0.183` (`0.06`) | `56.3%` / `0.16055` |
| `mini_star_cot_nodate` *(raw, truncated)* | `nodate` | `-0.162` | `0.14993` | `1.539` | `0.002` (`0.00`) | `+0.108` | `0.19688` | `0.002` (`0.00`) | `49.3%` / `0.19782` |
| `qwen_sft_bayes_nodate_lr4e5` *(step 62)* | `bayes_nd` | `+0.027` | `0.14518` | `1.504` | `0.044` (`0.02`) | `+0.152` | `0.18508` | `0.184` (`0.06`) | `59.2%` / `0.16120` |

### Table 4: One-Shot Sealed Test Evaluation (`2026-06-02..2026-11-30`, $n=50$)

Pre-registered slate, evaluated once (`0` date leaks, `0.00%` parse failures across all 9 runs, `$0.36` uncached cost, $\rho_{\text{MDE}} = 0.387$). Post-open placebo (`SPY o2c`): $\rho=-0.093$, `CW_0 p = 0.141`. Extended tables (`val_2026`, raw SFT, prior-copying) live in [docs/REPORT.md](docs/REPORT.md).

| Model / Recipe | Mode | SPY $\rho$ | SPY RPS (↓) | SPY `DM_b` (`P>b`) | TLT $\rho$ | TLT RPS (↓) | TLT `DM_b` (`P>b`) | VOL Acc / RPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `small_rl_cispo_probs_bayes_zonly` | `bayes_zo` | `+0.018` | **`0.17435`** | `0.171` (`0.86`) | `+0.140` | `0.15076` | `0.679` (`0.66`) | `56.0%` / `0.16181` |
| `zs_small_probs_bayes_zonly` *(T=1)* | `bayes_zo` | `+0.042` | `0.17482` | `0.374` (`0.74`) | `+0.114` | `0.15105` | `0.788` (`0.59`) | `54.0%` / `0.16071` |
| **`small_rl_cispo_probs_bayes`** *(primary)* | `bayes_nd` | `+0.016` | `0.17523` | `0.654` (`0.63`) | `+0.153` | **`0.15001`** | `0.471` (`0.81`) | `54.0%` / **`0.15994`** |
| `zs_small_probs_bayes_nodate` *(T=1)* | `bayes_nd` | `+0.052` | `0.17555` | `0.934` (`0.53`) | `+0.108` | `0.15106` | `0.835` (`0.59`) | `54.0%` / `0.16119` |
| `bayes_hier_regime_2026_05` *(n=742)* | tabular | `+0.066` | `0.17541` | `0.390` (`0.79`) | `+0.114` | `0.15167` | `0.221` (`0.16`) | - |
| `bayes_hier_gls_2026_05` / `har_vix_2026_05` | tabular | **`+0.083`** | `0.17562` | ref | `+0.114` | `0.15144` | ref | `52.0%` / `0.16173` |
| `bayes_hier_gls_2022` *(n=493)* | tabular | `+0.041` | `0.17634` | `0.752` (`0.37`) | **`+0.164`** | `0.15130` | `0.950` (`0.50`) | - |
| `null_emp` *(n=742)* | tabular | - | `0.17809` | - | - | `0.15918` | - | - |
| `zs_small_probs_nodate` *(no prior)* | `nodate` | `+0.062` | `0.18185` | `0.148` (`0.08`) | `+0.082` | `0.15785` | `0.336` (`0.16`) | `48.0%` / `0.19175` |
| `zs_small_probs_zonly` *(no prior)* | `zonly` | `+0.031` | `0.18263` | `0.126` (`0.09`) | `-0.030` | `0.16339` | `0.043` (`0.05`) | `44.0%` / `0.19873` |
| `qwen_sft_bayes_nodate_lr4e5[Tcal]` | `bayes_nd` | `-0.232` | `0.18017` | `0.245` (`0.10`) | `-0.219` | `0.16110` | `0.031` (`0.03`) | **`58.0%`** / `0.18050` |
| `small_sft_bayes_nodate_lr2e5[Tcal]` | `bayes_nd` | `-0.178` | `0.18287` | `0.009` (`0.00`) | `-0.062` | `0.16385` | `0.000` (`0.00`) | `54.0%` / `0.16852` |
| `mini_rl_cispo_probs` *(26B, no prior)* | `nodate` | `-0.050` | `0.18320` | `0.115` (`0.04`) | `-0.093` | `0.15918` | `0.116` (`0.06`) | `46.0%` / `0.19191` |

---

## 4. Negative Results & Bounds

- **High-LR SFT overfitting:** Cookbook `get_lr` (`5.4e-4`) erased `Inkling-2-Mini` `TLT` ranking (`+0.300` at `4e-5` down to `+0.013` at `5e-4`). Both frozen SFT runs reversed on June-Nov 2026 `labor` prints.
- **Level-masking `TLT` drop:** Stripping raw numbers (`v3_bayes_zonly`) cut `dev_2024_2025` `TLT` gains by `84%` (`DM p: 0.004 -> 0.627`) and halved sealed `test` `TLT` gains; `val_2026` ($n=31$) showed a `TLT` override reversal (`DM p = 0.060`).
- **STaR CoT truncation & DPO drift:** `Inkling-2-Mini` emits `450-1024+` thinking tokens at `effort=0`, truncating `10/10` at `max_tokens=384` even after fixing $1/n_{\text{think}}$ closing-token dilution (`lr=5e-5`, 16 steps). DPO showed chosen and rejected likelihood downward drift on noisy pairs.
- **Experiment scope:** `Housing Starts` and `Building Permits` in `train.jsonl` hold three historical `K`-unit rows alongside modal `M` prints (aligned at inference in `scripts/demo_macro.py`); training runs used a single seed (`42`); dev search covered 48 variants; live open markets reprice within milliseconds of `08:30:00` ET.

---

## 5. Platform Notes (Tinker)

| Area | Observation | Practice |
|---|---|---|
| `TrainingClient.forward()` | Billed at `training` rate (no prefix cache), ~50x costlier than cached `Inkling-2` `sampling_prefill` (90% off). | Use `save_weights_and_get_sampling_client()` + `compute_logprobs` for multi-candidate ES evals. |
| H200k & Renderers | `' up_big'` splits into 3 tokens vs 1 for `' up'`; `Qwen35.disable_thinking()` still emits `<think>\n`; `get_tokenizer()` fails on `Inkling-2`. | Mask value+terminator tokens with constant denominator; append `\n</think>\n\n`; use `tml_renderers`. |
| RLVR (`loss_fn="cispo"`) | Rejects `"mask"` key from `trajectory_to_data()`; `forward_backward_custom` runs custom PyTorch ordinal losses directly. | Zero out `advantages` on prompt tokens; run `ref_sampler.compute_logprobs` concurrently. |
| Calibration & CLI | Token `compute_logprobs` need `T=4-25`; `tinker billing usage` lags hours with no live cash-balance check. | Prompt for 3-line probability vectors (`T=1`, `13x` fewer RPCs); pre-compute exact token cost guards. |

---

## 6. Repository Layout & Quickstart

```text
news_impact/       Dataset builder, Empirical Bayes models, metrics, SFT/RL trainers
scripts/           Econ study, unified dev aggregator, sealed test runner, FinancialJuice CLI demo
scripts/data/      Source extraction utilities (intraday parquet bars, FMP calendar pulls)
tests/             74 offline unit, leakage, tokenizer, loss, and parser tests
docs/              Extended report (REPORT.md) and Tinker notes (TINKER_DX.md)
```

```bash
uv sync
.venv/bin/python -m unittest discover -s tests -q

# Offline econometric walk-forward study and dev aggregator ($0.00)
.venv/bin/python scripts/run_econ_study.py
.venv/bin/python scripts/compare_all_v3.py

# FinancialJuice-format release scoring (offline Bayesian forecast, $0.00)
.venv/bin/python scripts/demo_macro.py \
  --line "US CPI YoY (Nov) Actual 2.9% (Forecast 2.7%, Previous 2.6%)" \
  --vix 15.8 --tnx 4.30 --corr60d 0.35 --prior-cpi 2.6

# Live checkpoint scoring via Tinker (requires ~/.tinker/credentials.json)
.venv/bin/python scripts/demo_macro.py --confirm-vendor-terms \
  --line "US CPI YoY (Nov) Actual 2.9% (Forecast 2.7%, Previous 2.6%)" \
  --include-bayes-prior --scoring-mode probs \
  --model thinkingmachines/Inkling-2-Small \
  --tinker-path "tinker://<run-id>/sampler_weights/small_rl_cispo_probs_bayes-step4"
```

---

## 7. Data Availability & Licensing

Market prices, news headlines, labeled JSONL splits, API keys, and adapter weights are excluded (`data/` is gitignored). Reproducing dataset builds requires supplying local market and calendar archives under `data/raw/` via `scripts/data/` under a commercial data license; standard individual-tier FMP and Massive terms prohibit AI training and evaluation.

---

## References

- Campbell, J. Y., & Thompson, S. B. (2008). Predicting excess stock returns out of sample: Can anything beat the historical average? *Review of Financial Studies*.
- Clark, T. E., & West, K. D. (2007). Approximately normal tests for equal predictive accuracy in nested models. *Journal of Econometrics*.
- Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*.
- Epstein, E. S. (1969). A scoring system for probability forecasts of ranked categories. *Journal of Applied Meteorology*.
- Garman, M. B., & Klass, M. J. (1980). On the estimation of security price volatilities from historical data. *Journal of Business*.
- Rafailov, R., et al. (2023). Direct Preference Optimization: Your language model is secretly a reward model. *NeurIPS*.
- Yao, Y., Vehtari, A., Simpson, D., & Gelman, A. (2018). Using stacking to average Bayesian predictive distributions. *Bayesian Analysis*.
- Zelikman, E., Wu, Y., Mu, J., & Goodman, N. (2022). STaR: Bootstrapping reasoning with reasoning. *NeurIPS*.

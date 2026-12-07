"""Conjugate Normal-Inverse-Gamma hierarchical GLS and HAR-VIX models."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from news_impact.dataset import (
    MOVE_BUCKETS,
    VOL_BUCKETS,
    fit_move_thresholds,
    fit_vol_thresholds,
)
from news_impact.metrics import (
    multiclass_log_loss,
    ranked_probability_score,
    student_t_cdf,
    student_t_logpdf,
)

FAMILY_COLS = ("inf_z", "lab_z", "gro_z", "hou_z")
REGIME_MOD_COLS = ("spy_tlt_corr_60d", "prior_cpi_yoy", "log_vix", "tnx_chg_20d_bps")
HAR_ONLY_COLS = ("log_gk_1d", "log_gk_5d", "log_gk_20d")
HAR_VIX_COLS = (*HAR_ONLY_COLS, "log_vix", "log_vvix", "vix_chg_5d", "spy_ret_1d", "abs_spy_ret_1d")


def student_t_bucket_probs(df: float, loc: float, scale: float, thresholds: dict[str, float]) -> dict[str, float]:
    f_e, b_e = float(thresholds["flat"]), float(thresholds["big"])
    c_db, c_dn = student_t_cdf(-b_e, df, loc, scale), student_t_cdf(-f_e, df, loc, scale)
    c_fl, c_up = student_t_cdf(f_e, df, loc, scale), student_t_cdf(b_e, df, loc, scale)
    raw = {
        "down_big": max(0.0, c_db),
        "down": max(0.0, c_dn - c_db),
        "flat": max(0.0, c_fl - c_dn),
        "up": max(0.0, c_up - c_fl),
        "up_big": max(0.0, 1.0 - c_up),
    }
    tot = sum(raw.values())
    return {k: raw[k] / tot for k in MOVE_BUCKETS} if tot > 0.0 else {k: 1.0 / len(MOVE_BUCKETS) for k in MOVE_BUCKETS}


def student_t_vol_bucket_probs(df: float, loc: float, scale: float, vol_thresholds: dict[str, float]) -> dict[str, float]:
    c_lo = student_t_cdf(math.log(max(float(vol_thresholds["low"]), 1e-8)), df, loc, scale)
    c_hi = student_t_cdf(math.log(max(float(vol_thresholds["high"]), 1e-8)), df, loc, scale)
    raw = {"low": max(0.0, c_lo), "mid": max(0.0, c_hi - c_lo), "high": max(0.0, 1.0 - c_hi)}
    tot = sum(raw.values())
    return {k: raw[k] / tot for k in VOL_BUCKETS}


def _solve_nig(X: np.ndarray, y: np.ndarray, w: np.ndarray, prior_vars: np.ndarray, a0: float, b0: float) -> dict:
    """Exact conjugate Normal-Inverse-Gamma posterior and log marginal likelihood."""
    n, d = X.shape
    sw = np.sqrt(w)
    Xw, yw = X * sw[:, None], y * sw
    p0_diag = 1.0 / np.maximum(prior_vars, 1e-12)
    L = np.linalg.cholesky(np.diag(p0_diag) + (Xw.T @ Xw))
    rhs = Xw.T @ yw
    m_n = np.linalg.solve(L.T, np.linalg.solve(L, rhs))
    Vn = np.linalg.solve(L.T, np.linalg.solve(L, np.eye(d)))
    a_n = float(a0 + 0.5 * n)
    b_n = float(max(b0 + 0.5 * max(0.0, float(yw @ yw - rhs @ m_n)), 1e-18))
    log_ev = (
        -0.5 * n * math.log(2.0 * math.pi) + 0.5 * float(np.sum(np.log(p0_diag)))
        - float(np.sum(np.log(np.diag(L)))) + a0 * math.log(b0) - a_n * math.log(b_n)
        + math.lgamma(a_n) - math.lgamma(a0) + 0.5 * float(np.sum(np.log(w)))
    )
    return {"m_n": m_n, "Vn": Vn, "a_n": a_n, "b_n": b_n, "df": 2.0 * a_n, "log_evidence": float(log_ev)}


def _regime_raw(row: dict) -> dict[str, float | None]:
    f = row.get("features", {})
    vix = f.get("vix_close")
    return {
        "spy_tlt_corr_60d": float(f["spy_tlt_corr_60d"]) if f.get("spy_tlt_corr_60d") is not None else None,
        "prior_cpi_yoy": float(f["prior_cpi_yoy"]) if f.get("prior_cpi_yoy") is not None else None,
        "log_vix": math.log(max(float(vix), 1e-4)) if vix is not None else None,
        "tnx_chg_20d_bps": float(f["tnx_chg_20d_bps"]) if f.get("tnx_chg_20d_bps") is not None else None,
    }


class BayesianMacroModel:
    """Conjugate NIG hierarchical regression with optional prior-volatility GLS weights."""

    def __init__(self, mode: str = "hier", heteroskedastic: bool = False, min_series_count: int = 8) -> None:
        if mode not in ("null", "family_pooled", "hier", "hier_regime"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.mode, self.heteroskedastic, self.min_series_count = mode, heteroskedastic, min_series_count
        self.series_list: list[str] = []
        self.regime_stats: dict[str, tuple[float, float]] = {}
        self.scale_key: str | None = None
        self.w_norm_factor = 1.0
        self.a0, self.b0 = 2.0, 1e-4
        self.post: dict | None = None
        self.null_log_evidence: float | None = None
        self.selected_taus: dict[str, float] = {}

    def _compute_weights(self, rows: list[dict], scale_key: str | None, fit: bool) -> np.ndarray:
        if not self.heteroskedastic or not scale_key:
            return np.ones(len(rows), dtype=np.float64)
        sess_cnt = Counter(r.get("session", i) for i, r in enumerate(rows)) if fit else {}
        arr = np.asarray([
            (1.0 / (max(float(r.get("features", {}).get(scale_key) or 0.01), 1e-4) ** 2))
            / float(sess_cnt.get(r.get("session"), 1) if fit else 1)
            for r in rows
        ], dtype=np.float64)
        if fit:
            self.w_norm_factor = float(np.exp(np.mean(np.log(arr))))
        return arr / max(self.w_norm_factor, 1e-18)

    def _row_vector(self, row: dict) -> list[float]:
        f = row.get("features", {})
        vec = [1.0]
        if self.mode == "null":
            return vec
        fam_vals = [float(f.get(c) or 0.0) for c in FAMILY_COLS]
        vec.extend(fam_vals)
        if self.mode == "family_pooled":
            return vec
        item_z = {it["event_key"]: float(it.get("economic_sign", 1.0)) * float(it["surprise_z"])
                  for it in row.get("items", []) if it.get("surprise_z") is not None}
        vec.extend(item_z.get(ek, 0.0) for ek in self.series_list)
        if self.mode == "hier":
            return vec
        r_raw = _regime_raw(row)
        r_std = [
            max(-4.0, min(4.0, ((r_raw[c] - self.regime_stats[c][0]) / self.regime_stats[c][1])
                               if (r_raw[c] is not None and self.regime_stats[c][1] > 1e-12) else 0.0))
            for c in REGIME_MOD_COLS
        ]
        vec.extend(fv * rv for fv in fam_vals[:3] for rv in r_std)
        return vec

    def _prior_vars(self, tf: float, te: float, ti: float) -> np.ndarray:
        out = [16.0]
        if self.mode in ("family_pooled", "hier", "hier_regime"):
            out.extend([tf ** 2] * len(FAMILY_COLS))
        if self.mode in ("hier", "hier_regime"):
            out.extend([te ** 2] * len(self.series_list))
        if self.mode == "hier_regime":
            out.extend([ti ** 2] * (3 * len(REGIME_MOD_COLS)))
        return np.asarray(out, dtype=np.float64)

    def fit(self, train_rows: list[dict], target_key: str = "spy_gap_excess", scale_key: str | None = None) -> "BayesianMacroModel":
        rows = [r for r in train_rows if r.get(target_key) is not None]
        self.scale_key = scale_key
        y = np.asarray([float(r[target_key]) for r in rows], dtype=np.float64)
        w = self._compute_weights(rows, scale_key, fit=True)
        mu_w = float(np.sum(w * y) / max(np.sum(w), 1e-12))
        self.a0, self.b0 = 2.0, 2.0 * max(float(np.mean(w * ((y - mu_w) ** 2))), 1e-10)

        ek_counts: Counter[str] = Counter()
        for r in rows:
            for it in r.get("items", []):
                if it.get("surprise_z") is not None:
                    ek_counts[it["event_key"]] += 1
        self.series_list = sorted(ek for ek, c in ek_counts.items() if c >= self.min_series_count)
        self.regime_stats = {}
        for c in REGIME_MOD_COLS:
            clean = [v for v in (_regime_raw(r)[c] for r in rows) if v is not None]
            self.regime_stats[c] = (float(np.mean(clean)), max(float(np.std(clean, ddof=1)), 1e-6)) if len(clean) >= 2 else (0.0, 1.0)

        null_res = _solve_nig(np.ones((len(rows), 1), dtype=np.float64), y, w, np.asarray([16.0]), self.a0, self.b0)
        self.null_log_evidence = null_res["log_evidence"]
        if self.mode == "null":
            self.post, self.selected_taus = null_res, {}
            return self

        X = np.asarray([self._row_vector(r) for r in rows], dtype=np.float64)
        te_grid = (0.03, 0.1, 0.25, 0.5) if self.mode in ("hier", "hier_regime") else (0.1,)
        ti_grid = (0.02, 0.08, 0.2, 0.4) if self.mode == "hier_regime" else (0.1,)
        best_post, best_taus = None, (0.3, 0.1, 0.1)
        for tf in (0.05, 0.15, 0.3, 0.6, 1.2):
            for te in te_grid:
                for ti in ti_grid:
                    res = _solve_nig(X, y, w, self._prior_vars(tf, te, ti), self.a0, self.b0)
                    if best_post is None or res["log_evidence"] > best_post["log_evidence"]:
                        best_post, best_taus = res, (tf, te, ti)
        self.post = best_post
        self.selected_taus = {"tau_fam": best_taus[0], "tau_ev": best_taus[1], "tau_int": best_taus[2]}
        return self

    def log_bayes_factor_vs_null(self) -> float:
        assert self.post is not None and self.null_log_evidence is not None
        return float(self.post["log_evidence"] - self.null_log_evidence)

    def predict_dist(self, rows: list[dict]) -> list[tuple[float, float, float]]:
        assert self.post is not None
        df, m_n, Vn = float(self.post["df"]), self.post["m_n"], self.post["Vn"]
        var_scale = float(self.post["b_n"] / self.post["a_n"])
        w_star = self._compute_weights(rows, self.scale_key, fit=False)
        X_star = np.asarray([self._row_vector(r) for r in rows], dtype=np.float64)
        return [
            (df, float(X_star[i] @ m_n), math.sqrt(max(var_scale * (1.0 / max(float(w_star[i]), 1e-12) + max(0.0, float(X_star[i] @ (Vn @ X_star[i])))), 1e-16)))
            for i in range(len(rows))
        ]

    def predict_buckets(self, rows: list[dict], thresholds: dict[str, float]) -> tuple[list[dict[str, float]], list[float]]:
        dists = self.predict_dist(rows)
        return [student_t_bucket_probs(df, loc, sc, thresholds) for df, loc, sc in dists], [d[1] for d in dists]


def _vol_raw_map(row: dict) -> dict[str, float | None]:
    f = row.get("features", {})
    vix, vvix, r1 = f.get("vix_close"), f.get("vvix_close"), f.get("spy_ret_1d")
    return {
        "log_gk_1d": math.log(max(float(f["spy_gk_rv_1d"]), 1e-6)) if f.get("spy_gk_rv_1d") is not None else None,
        "log_gk_5d": math.log(max(float(f["spy_gk_rv_5d"]), 1e-6)) if f.get("spy_gk_rv_5d") is not None else None,
        "log_gk_20d": math.log(max(float(f["spy_gk_rv_20d"]), 1e-6)) if f.get("spy_gk_rv_20d") is not None else None,
        "log_vix": math.log(max(float(vix), 1e-4)) if vix is not None else None,
        "log_vvix": math.log(max(float(vvix), 1e-4)) if vvix is not None else None,
        "vix_chg_5d": float(f["vix_chg_5d"]) if f.get("vix_chg_5d") is not None else None,
        "spy_ret_1d": float(r1) if r1 is not None else None,
        "abs_spy_ret_1d": abs(float(r1)) if r1 is not None else None,
    }


class BayesianHarVixVolModel:
    """Conjugate NIG HAR-VIX log-volatility model."""

    def __init__(self, mode: str = "har_vix") -> None:
        if mode not in ("null", "har_only", "har_vix"):
            raise ValueError(f"Unsupported vol mode: {mode}")
        self.mode = mode
        self.cols = () if mode == "null" else (HAR_ONLY_COLS if mode == "har_only" else HAR_VIX_COLS)
        self.stats: dict[str, tuple[float, float]] = {}
        self.post: dict | None = None

    def _row_vec(self, row: dict) -> list[float]:
        raw = _vol_raw_map(row)
        return [1.0] + [
            max(-5.0, min(5.0, ((raw[c] - self.stats[c][0]) / self.stats[c][1])
                               if (raw[c] is not None and self.stats[c][1] > 1e-12) else 0.0))
            for c in self.cols
        ]

    def fit(self, train_rows: list[dict], target_rv_key: str = "spy_day_gk_rv") -> "BayesianHarVixVolModel":
        rows = [r for r in train_rows if r.get(target_rv_key) is not None and float(r[target_rv_key]) > 0]
        y = np.asarray([math.log(max(float(r[target_rv_key]), 1e-8)) for r in rows], dtype=np.float64)
        mu_y, s2_y = float(np.mean(y)), float(np.mean((y - np.mean(y)) ** 2))
        y_sd = max(float(np.std(y, ddof=1)), 1e-3)
        a0, b0 = 2.0, 2.0 * max(s2_y, 1e-6)
        self.stats = {
            c: (float(np.mean(cl)), max(float(np.std(cl, ddof=1)), 1e-6)) if len(cl := [v for v in (_vol_raw_map(r)[c] for r in rows) if v is not None]) >= 2 else (0.0, 1.0)
            for c in self.cols
        }
        X, w = np.asarray([self._row_vec(r) for r in rows], dtype=np.float64), np.ones(len(rows), dtype=np.float64)
        int_var = max(16.0, (2.0 * abs(mu_y) / y_sd) ** 2)
        if self.mode == "null":
            self.post = _solve_nig(X, y, w, np.asarray([int_var]), a0, b0)
            return self
        best_post = None
        for tau in (0.05, 0.15, 0.3, 0.6, 1.2, 2.5):
            res = _solve_nig(X, y, w, np.asarray([int_var] + [tau ** 2] * len(self.cols)), a0, b0)
            if best_post is None or res["log_evidence"] > best_post["log_evidence"]:
                best_post = res
        self.post = best_post
        return self

    def predict(self, rows: list[dict], vol_thresholds: dict[str, float], target_rv_key: str = "spy_day_gk_rv", target_bucket_key: str = "spy_day_vol_bucket") -> dict:
        assert self.post is not None
        df, m_n, Vn, vs = float(self.post["df"]), self.post["m_n"], self.post["Vn"], float(self.post["b_n"] / self.post["a_n"])
        X = np.asarray([self._row_vec(r) for r in rows], dtype=np.float64)
        probs_list, pred_buckets, pred_log, true_log, true_buckets, nlls, rpss, logs = [], [], [], [], [], [], [], []
        for i, row in enumerate(rows):
            loc = float(X[i] @ m_n)
            sc = math.sqrt(max(vs * (1.0 + max(0.0, float(X[i] @ (Vn @ X[i])))), 1e-16))
            pr = student_t_vol_bucket_probs(df, loc, sc, vol_thresholds)
            pb = max(VOL_BUCKETS, key=lambda k: pr[k])
            probs_list.append(pr)
            pred_buckets.append(pb)
            pred_log.append(loc)
            if row.get(target_rv_key) is not None and row.get(target_bucket_key):
                tb, trv = str(row[target_bucket_key]), math.log(max(float(row[target_rv_key]), 1e-8))
                true_buckets.append(tb)
                true_log.append(trv)
                nlls.append(-math.log(max(pr[tb], 1e-12)))
                rpss.append(float(ranked_probability_score([tb], [pr], VOL_BUCKETS)))
                logs.append(student_t_logpdf(trv, df, loc, sc))
        ya, pa = np.asarray(true_log, dtype=np.float64), np.asarray(pred_log, dtype=np.float64)
        return {
            "acc": (sum(a == b for a, b in zip(true_buckets, pred_buckets)) / len(true_buckets)) if true_buckets else None,
            "nll": multiclass_log_loss(true_buckets, probs_list) if true_buckets else None,
            "rps": ranked_probability_score(true_buckets, probs_list, VOL_BUCKETS) if true_buckets else None,
            "log_score": (sum(logs) / len(logs)) if logs else None,
            "r2_log_rv": float(1.0 - np.sum((ya - pa) ** 2) / max(np.sum((ya - np.mean(ya)) ** 2), 1e-12)) if len(ya) > 1 else None,
            "probs": probs_list, "pred_log_rv": pred_log, "row_rps": rpss,
        }


def compute_causal_bayes_priors(rows: list[dict], spy_th: dict[str, float], tlt_th: dict[str, float], vol_th: dict[str, float], base_cutoff: str = "2023-01-01") -> dict[str, dict]:
    """Build strictly causal annual expanding-window Bayesian prior lines keyed by session."""
    out: dict[str, dict] = {}
    for yr in sorted({int(r["session"][:4]) for r in rows}):
        past = [r for r in rows if not r.get("burn_in") and r["session"] < f"{yr}-01-01"]
        targets = [r for r in rows if r["session"].startswith(f"{yr}-")]
        if len(past) < 80:
            for r in targets:
                out[r["session"]] = {"lines": ["Causal Bayesian econ prior: na (early warmup)"]}
            continue
        if f"{yr}-01-01" >= base_cutoff:
            s_t, t_t, v_t = spy_th, tlt_th, vol_th
        else:
            s_t = fit_move_thresholds([float(r["spy_gap_excess"]) for r in past])
            t_t = fit_move_thresholds([float(r["tlt_gap_excess"]) for r in past])
            v_t = fit_vol_thresholds([float(r["spy_day_gk_rv"]) for r in past])
        ms = BayesianMacroModel(mode="hier", heteroskedastic=True).fit(past, "spy_gap_excess", "vix_daily_sigma")
        mt = BayesianMacroModel(mode="hier", heteroskedastic=True).fit(past, "tlt_gap_excess", "tlt_rv_20d")
        mv = BayesianHarVixVolModel(mode="har_vix").fit(past, "spy_day_gk_rv")
        sp_l, _ = ms.predict_buckets(targets, s_t)
        tp_l, _ = mt.predict_buckets(targets, t_t)
        vp_l = mv.predict(targets, v_t, "spy_day_gk_rv", "spy_day_vol_bucket")["probs"]
        for r, sd, sp, td, tp, vp in zip(targets, ms.predict_dist(targets), sp_l, mt.predict_dist(targets), tp_l, vp_l):
            out[r["session"]] = {
                "spy": sp, "tlt": tp, "vol": vp,
                "lines": [
                    f"Causal Bayesian econ prior (SPY gap): loc={sd[1]:+0.5f}, scale={sd[2]:0.5f}, P(db/d/f/u/ub)={sp['down_big']:.2f}/{sp['down']:.2f}/{sp['flat']:.2f}/{sp['up']:.2f}/{sp['up_big']:.2f}",
                    f"Causal Bayesian econ prior (TLT gap): loc={td[1]:+0.5f}, scale={td[2]:0.5f}, P(db/d/f/u/ub)={tp['down_big']:.2f}/{tp['down']:.2f}/{tp['flat']:.2f}/{tp['up']:.2f}/{tp['up_big']:.2f}",
                    f"Causal Bayesian HAR-VIX prior (day vol): P(low/mid/high)={vp['low']:.2f}/{vp['mid']:.2f}/{vp['high']:.2f}",
                ],
            }
    return out

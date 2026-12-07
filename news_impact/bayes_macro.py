"""Exact Student-t scoring, conjugate NIG hierarchical regression, HAR-VIX vol, and econ tests."""

from __future__ import annotations

import math
from collections import Counter
from typing import Sequence

import numpy as np

from news_impact.baselines import MOVE_BUCKETS, VOL_BUCKETS
from news_impact.stats_eval import (
    multiclass_brier,
    multiclass_log_loss,
    ranked_probability_score,
)

# Precomputed 64-point Gauss-Legendre quadrature nodes/weights on [-1, 1].
_GL_X64, _GL_W64 = np.polynomial.legendre.leggauss(64)
_GL_X48, _GL_W48 = np.polynomial.legendre.leggauss(48)

FAMILY_COLS = ("inf_z", "lab_z", "gro_z", "hou_z")
REGIME_MOD_COLS = ("spy_tlt_corr_60d", "prior_cpi_yoy", "log_vix", "tnx_chg_20d_bps")
HAR_ONLY_COLS = ("log_gk_1d", "log_gk_5d", "log_gk_20d")
HAR_VIX_COLS = (
    "log_gk_1d",
    "log_gk_5d",
    "log_gk_20d",
    "log_vix",
    "log_vvix",
    "vix_chg_5d",
    "spy_ret_1d",
    "abs_spy_ret_1d",
)
EVENT_VOL_COLS = (
    "is_cpi_day",
    "is_nfp_day",
    "is_pce_day",
    "is_ppi_day",
    "is_gdp_day",
    "is_retail_day",
    "is_jobless_day",
    "max_abs_z",
    "log_bundle_count",
)


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(float(x) / math.sqrt(2.0)))


def student_t_logpdf(x: float, df: float, loc: float = 0.0, scale: float = 1.0) -> float:
    s = max(float(scale), 1e-12)
    nu = max(float(df), 1e-3)
    z = (float(x) - float(loc)) / s
    log_c = math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu) - 0.5 * math.log(nu * math.pi) - math.log(s)
    return log_c - 0.5 * (nu + 1.0) * math.log1p((z * z) / nu)


def _std_t_pdf_vec(z: np.ndarray, df: float) -> np.ndarray:
    nu = float(df)
    log_c = math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu) - 0.5 * math.log(nu * math.pi)
    return np.exp(log_c - 0.5 * (nu + 1.0) * np.log1p((z * z) / nu))


def _std_t_upper_tail(az: float, df: float) -> float:
    """Upper tail P(T >= az) for az > 12 using smooth w = 1/u substitution."""
    nu = float(df)
    log_c = math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu) - 0.5 * math.log(nu * math.pi)
    b = 1.0 / az
    w = 0.5 * b * (_GL_X64 + 1.0)
    # w^(nu - 1) * c * (w^2 + 1/nu)^(-(nu+1)/2) -> log-space avoids underflow/overflow
    log_integrand = log_c + (nu - 1.0) * np.log(w) - 0.5 * (nu + 1.0) * np.log(w * w + 1.0 / nu)
    return float(0.5 * b * np.sum(_GL_W64 * np.exp(log_integrand)))


def student_t_cdf(x: float, df: float, loc: float = 0.0, scale: float = 1.0) -> float:
    """High-precision Student-t CDF for any df >= 1 (exact < 1e-12 vs Cauchy and Normal)."""
    nu = max(float(df), 1e-3)
    s = max(float(scale), 1e-12)
    z = (float(x) - float(loc)) / s
    if z == 0.0:
        return 0.5
    if nu > 1e5:
        return norm_cdf(z)
    az = abs(z)
    if az <= 12.0:
        u = 0.5 * az * (_GL_X64 + 1.0)
        integral = float(0.5 * az * np.sum(_GL_W64 * _std_t_pdf_vec(u, nu)))
        p = 0.5 + integral if z > 0 else 0.5 - integral
    else:
        tail = _std_t_upper_tail(az, nu)
        p = 1.0 - tail if z > 0 else tail
    return min(1.0, max(0.0, p))


def student_t_bucket_probs(df: float, loc: float, scale: float, thresholds: dict[str, float]) -> dict[str, float]:
    f_edge = float(thresholds["flat"])
    b_edge = float(thresholds["big"])
    c_db = student_t_cdf(-b_edge, df, loc, scale)
    c_dn = student_t_cdf(-f_edge, df, loc, scale)
    c_fl = student_t_cdf(f_edge, df, loc, scale)
    c_up = student_t_cdf(b_edge, df, loc, scale)
    raw = {
        "down_big": max(0.0, c_db),
        "down": max(0.0, c_dn - c_db),
        "flat": max(0.0, c_fl - c_dn),
        "up": max(0.0, c_up - c_fl),
        "up_big": max(0.0, 1.0 - c_up),
    }
    tot = sum(raw.values())
    if tot <= 0.0:
        return {k: 1.0 / len(MOVE_BUCKETS) for k in MOVE_BUCKETS}
    return {k: raw[k] / tot for k in MOVE_BUCKETS}


def student_t_vol_bucket_probs(df: float, loc: float, scale: float, vol_thresholds: dict[str, float]) -> dict[str, float]:
    log_lo = math.log(max(float(vol_thresholds["low"]), 1e-8))
    log_hi = math.log(max(float(vol_thresholds["high"]), 1e-8))
    c_lo = student_t_cdf(log_lo, df, loc, scale)
    c_hi = student_t_cdf(log_hi, df, loc, scale)
    raw = {
        "low": max(0.0, c_lo),
        "mid": max(0.0, c_hi - c_lo),
        "high": max(0.0, 1.0 - c_hi),
    }
    tot = sum(raw.values())
    return {k: raw[k] / tot for k in VOL_BUCKETS}


def student_t_crps(y: float, df: float, loc: float = 0.0, scale: float = 1.0) -> float:
    """Continuous Ranked Probability Score of Student-t predictive distribution."""
    s = max(float(scale), 1e-12)
    z = (float(y) - float(loc)) / s
    lo = min(-14.0, z - 8.0)
    hi = max(14.0, z + 8.0)
    # Split integral at z so integrand is smooth on [lo, z] and [z, hi].
    u1 = 0.5 * (z - lo) * _GL_X48 + 0.5 * (z + lo)
    f1 = np.array([student_t_cdf(float(u), df, 0.0, 1.0) for u in u1])
    i1 = 0.5 * (z - lo) * float(np.sum(_GL_W48 * (f1 * f1)))

    u2 = 0.5 * (hi - z) * _GL_X48 + 0.5 * (hi + z)
    f2 = np.array([student_t_cdf(float(u), df, 0.0, 1.0) for u in u2])
    i2 = 0.5 * (hi - z) * float(np.sum(_GL_W48 * ((f2 - 1.0) ** 2)))
    return s * (i1 + i2)


def _solve_nig(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    prior_vars: np.ndarray,
    a0: float,
    b0: float,
) -> dict:
    """Exact conjugate Normal-Inverse-Gamma posterior and log marginal likelihood."""
    n, d = X.shape
    sw = np.sqrt(w)
    Xw = X * sw[:, None]
    yw = y * sw

    p0_diag = 1.0 / np.maximum(prior_vars, 1e-12)
    P0 = np.diag(p0_diag)
    Pn = P0 + (Xw.T @ Xw)
    L = np.linalg.cholesky(Pn)
    rhs = Xw.T @ yw
    m_n = np.linalg.solve(L.T, np.linalg.solve(L, rhs))
    Vn = np.linalg.solve(L.T, np.linalg.solve(L, np.eye(d)))

    quad = float(yw @ yw - rhs @ m_n)
    a_n = float(a0 + 0.5 * n)
    b_n = float(max(b0 + 0.5 * max(0.0, quad), 1e-18))

    log_det_p0 = float(np.sum(np.log(p0_diag)))
    log_det_pn = float(2.0 * np.sum(np.log(np.diag(L))))
    log_ev = (
        -0.5 * n * math.log(2.0 * math.pi)
        + 0.5 * log_det_p0
        - 0.5 * log_det_pn
        + a0 * math.log(b0)
        - a_n * math.log(b_n)
        + math.lgamma(a_n)
        - math.lgamma(a0)
        + 0.5 * float(np.sum(np.log(w)))
    )
    return {
        "m_n": m_n,
        "Vn": Vn,
        "a_n": a_n,
        "b_n": b_n,
        "df": 2.0 * a_n,
        "s_post": math.sqrt(b_n / a_n),
        "log_evidence": float(log_ev),
    }


def _extract_regime_raw(row: dict) -> dict[str, float | None]:
    f = row.get("features", {})
    vix_val = f.get("vix_close")
    log_vix = math.log(max(float(vix_val), 1e-4)) if vix_val is not None else None
    return {
        "spy_tlt_corr_60d": float(f["spy_tlt_corr_60d"]) if f.get("spy_tlt_corr_60d") is not None else None,
        "prior_cpi_yoy": float(f["prior_cpi_yoy"]) if f.get("prior_cpi_yoy") is not None else None,
        "log_vix": log_vix,
        "tnx_chg_20d_bps": float(f["tnx_chg_20d_bps"]) if f.get("tnx_chg_20d_bps") is not None else None,
    }


class BayesianMacroModel:
    """Conjugate NIG hierarchical regression with optional VIX-GLS and regime interactions."""

    def __init__(
        self,
        mode: str = "hier",
        heteroskedastic: bool = False,
        zero_intercept: bool = False,
        symmetric_prior: bool = False,
        min_series_count: int = 8,
    ) -> None:
        if mode not in ("null", "family_pooled", "hier", "hier_regime"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.mode = mode
        self.heteroskedastic = heteroskedastic
        self.zero_intercept = zero_intercept
        self.symmetric_prior = symmetric_prior
        self.min_series_count = min_series_count
        self.feature_names: list[str] = []
        self.series_list: list[str] = []
        self.regime_stats: dict[str, tuple[float, float]] = {}
        self.scale_key: str | None = None
        self.w_norm_factor: float = 1.0
        self.a0: float = 2.0
        self.b0: float = 1e-4
        self.post: dict | None = None
        self.null_log_evidence: float | None = None
        self.selected_taus: dict[str, float] = {}
        self.target_std: float = 1.0
        self.train_bucket_prior: dict[str, float] = {}
        self.sym_bucket_prior: dict[str, float] = {}

    def _compute_weights(self, rows: list[dict], scale_key: str | None, fit: bool) -> np.ndarray:
        n = len(rows)
        if not self.heteroskedastic or not scale_key:
            return np.ones(n, dtype=np.float64)
        # Weight down clusters sharing the same session so multi-timestamp days are not double-counted.
        sess_cnt = Counter(r.get("session", i) for i, r in enumerate(rows)) if fit else {}
        raw = []
        for i, r in enumerate(rows):
            s_val = float(r.get("features", {}).get(scale_key) or 0.01)
            s_val = max(s_val, 1e-4)
            w_i = 1.0 / (s_val * s_val)
            if fit and r.get("session") in sess_cnt:
                w_i /= float(sess_cnt[r["session"]])
            raw.append(w_i)
        arr = np.asarray(raw, dtype=np.float64)
        if fit:
            self.w_norm_factor = float(np.exp(np.mean(np.log(arr))))
        return arr / max(self.w_norm_factor, 1e-18)

    def _row_vector(self, row: dict) -> list[float]:
        f = row.get("features", {})
        vec: list[float] = []
        if not self.zero_intercept:
            vec.append(1.0)
        if self.mode == "null":
            return vec

        fam_vals = [float(f.get(c) or 0.0) for c in FAMILY_COLS]
        vec.extend(fam_vals)
        if self.mode == "family_pooled":
            return vec

        item_z: dict[str, float] = {}
        for it in row.get("items", []):
            if it.get("surprise_z") is not None:
                item_z[it["event_key"]] = float(it.get("economic_sign", 1.0)) * float(it["surprise_z"])
        for ek in self.series_list:
            vec.append(item_z.get(ek, 0.0))
        if self.mode == "hier":
            return vec

        r_raw = _extract_regime_raw(row)
        r_std: list[float] = []
        for col in REGIME_MOD_COLS:
            mu, sd = self.regime_stats[col]
            val = r_raw.get(col)
            z = ((val - mu) / sd) if (val is not None and sd > 1e-12) else 0.0
            r_std.append(max(-4.0, min(4.0, z)))
        for fval in fam_vals[:3]:  # inf_z, lab_z, gro_z x regime modifiers
            for rv in r_std:
                vec.append(fval * rv)
        return vec

    def _build_prior_vars(self, tau_fam: float, tau_ev: float, tau_int: float) -> np.ndarray:
        # Under NIG (beta | sigma^2 ~ N(0, sigma^2 * V0)), V0 is dimensionless in units of sigma^2.
        vars_list: list[float] = []
        if not self.zero_intercept:
            vars_list.append(16.0)
        if self.mode in ("family_pooled", "hier", "hier_regime"):
            vars_list.extend([tau_fam ** 2] * len(FAMILY_COLS))
        if self.mode in ("hier", "hier_regime"):
            vars_list.extend([tau_ev ** 2] * len(self.series_list))
        if self.mode == "hier_regime":
            vars_list.extend([tau_int ** 2] * (3 * len(REGIME_MOD_COLS)))
        return np.asarray(vars_list, dtype=np.float64)

    def fit(
        self,
        train_rows: list[dict],
        target_key: str = "spy_gap_excess",
        scale_key: str | None = None,
        bucket_key: str | None = None,
    ) -> "BayesianMacroModel":
        rows = [r for r in train_rows if r.get(target_key) is not None]
        self.scale_key = scale_key
        y = np.asarray([float(r[target_key]) for r in rows], dtype=np.float64)
        w = self._compute_weights(rows, scale_key, fit=True)

        # Anchor baseline scale (a0, b0) purely to weighted variance of y so Bayes factors match exactly across modes.
        y_sd = float(np.std(y, ddof=1)) if len(y) > 1 else 1e-3
        self.target_std = max(y_sd, 1e-5)
        sw = np.sqrt(w)
        yw = y * sw
        if self.zero_intercept:
            s0_sq = float(np.mean(yw * yw))
        else:
            mu_w = float(np.sum(w * y) / max(np.sum(w), 1e-12))
            s0_sq = float(np.mean(w * ((y - mu_w) ** 2)))
        self.a0 = 2.0
        self.b0 = self.a0 * max(s0_sq, 1e-10)

        # Discover canonical series & regime standardization strictly on train_rows.
        ek_counts: Counter[str] = Counter()
        for r in rows:
            for it in r.get("items", []):
                if it.get("surprise_z") is not None:
                    ek_counts[it["event_key"]] += 1
        self.series_list = sorted(ek for ek, c in ek_counts.items() if c >= self.min_series_count)

        self.regime_stats = {}
        for col in REGIME_MOD_COLS:
            vals = [_extract_regime_raw(r)[col] for r in rows]
            clean = [v for v in vals if v is not None]
            if len(clean) >= 2:
                mu = float(np.mean(clean))
                sd = float(np.std(clean, ddof=1))
            else:
                mu, sd = 0.0, 1.0
            self.regime_stats[col] = (mu, max(sd, 1e-6))

        names: list[str] = []
        if not self.zero_intercept:
            names.append("intercept")
        if self.mode in ("family_pooled", "hier", "hier_regime"):
            names.extend(FAMILY_COLS)
        if self.mode in ("hier", "hier_regime"):
            names.extend(f"dev:{ek}" for ek in self.series_list)
        if self.mode == "hier_regime":
            for fcol in FAMILY_COLS[:3]:
                for rcol in REGIME_MOD_COLS:
                    names.append(f"{fcol}*{rcol}")
        self.feature_names = names

        X = np.asarray([self._row_vector(r) for r in rows], dtype=np.float64)

        # Always compute matching null evidence on the exact same (y, w, a0, b0) for Bayes Factors.
        if self.zero_intercept:
            # Zero-predictor zero-mean Gaussian/Student-t baseline evidence
            a_n = float(self.a0 + 0.5 * len(y))
            b_n = float(max(self.b0 + 0.5 * float(yw @ yw), 1e-18))
            self.null_log_evidence = float(
                -0.5 * len(y) * math.log(2.0 * math.pi)
                + self.a0 * math.log(self.b0)
                - a_n * math.log(b_n)
                + math.lgamma(a_n)
                - math.lgamma(self.a0)
                + 0.5 * float(np.sum(np.log(w)))
            )
        else:
            X_null = np.ones((len(rows), 1), dtype=np.float64)
            null_res = _solve_nig(X_null, y, w, np.asarray([16.0]), self.a0, self.b0)
            self.null_log_evidence = null_res["log_evidence"]

        if self.mode == "null":
            if self.zero_intercept:
                a_n = float(self.a0 + 0.5 * len(y))
                b_n = float(max(self.b0 + 0.5 * float(yw @ yw), 1e-18))
                self.post = {
                    "m_n": np.zeros(0, dtype=np.float64),
                    "Vn": np.zeros((0, 0), dtype=np.float64),
                    "a_n": a_n,
                    "b_n": b_n,
                    "df": 2.0 * a_n,
                    "s_post": math.sqrt(b_n / a_n),
                    "log_evidence": self.null_log_evidence,
                }
            else:
                self.post = null_res
            self.selected_taus = {}
        else:
            tau_fam_grid = (0.05, 0.15, 0.3, 0.6, 1.2)
            tau_ev_grid = (0.03, 0.1, 0.25, 0.5) if self.mode in ("hier", "hier_regime") else (0.1,)
            tau_int_grid = (0.02, 0.08, 0.2, 0.4) if self.mode == "hier_regime" else (0.1,)

            best_post = None
            best_taus = (0.3, 0.1, 0.1)
            for tf in tau_fam_grid:
                for te in tau_ev_grid:
                    for ti in tau_int_grid:
                        pv = self._build_prior_vars(tf, te, ti)
                        res = _solve_nig(X, y, w, pv, self.a0, self.b0)
                        if best_post is None or res["log_evidence"] > best_post["log_evidence"]:
                            best_post = res
                            best_taus = (tf, te, ti)
            self.post = best_post
            self.selected_taus = {"tau_fam": best_taus[0], "tau_ev": best_taus[1], "tau_int": best_taus[2]}

        if bucket_key:
            cnt = Counter(r[bucket_key] for r in rows if r.get(bucket_key))
            tot = max(1, sum(cnt.values()))
            self.train_bucket_prior = {b: cnt.get(b, 0) / tot for b in MOVE_BUCKETS}
            p_big = 0.5 * (self.train_bucket_prior["up_big"] + self.train_bucket_prior["down_big"])
            p_sm = 0.5 * (self.train_bucket_prior["up"] + self.train_bucket_prior["down"])
            self.sym_bucket_prior = {
                "down_big": p_big,
                "down": p_sm,
                "flat": self.train_bucket_prior["flat"],
                "up": p_sm,
                "up_big": p_big,
            }
        return self

    def log_bayes_factor_vs_null(self) -> float:
        assert self.post is not None and self.null_log_evidence is not None
        return float(self.post["log_evidence"] - self.null_log_evidence)

    def predict_dist(self, rows: list[dict]) -> list[tuple[float, float, float]]:
        """Return (df, loc, scale) Student-t predictive tuples for each row."""
        assert self.post is not None
        df = float(self.post["df"])
        m_n = self.post["m_n"]
        Vn = self.post["Vn"]
        var_scale = float(self.post["b_n"] / self.post["a_n"])

        w_star = self._compute_weights(rows, self.scale_key, fit=False)
        X_star = (
            np.zeros((len(rows), 0), dtype=np.float64)
            if len(m_n) == 0
            else np.asarray([self._row_vector(r) for r in rows], dtype=np.float64)
        )
        out: list[tuple[float, float, float]] = []
        for i in range(len(rows)):
            if len(m_n) == 0:
                loc = 0.0
                xvx = 0.0
            else:
                xi = X_star[i]
                loc = float(xi @ m_n)
                xvx = float(xi @ (Vn @ xi))
            pred_var = var_scale * (1.0 / max(float(w_star[i]), 1e-12) + max(0.0, xvx))
            out.append((df, loc, math.sqrt(max(pred_var, 1e-16))))
        return out

    def predict_buckets(
        self,
        rows: list[dict],
        thresholds: dict[str, float],
    ) -> tuple[list[dict[str, float]], list[float]]:
        dists = self.predict_dist(rows)
        probs_list: list[dict[str, float]] = []
        locs: list[float] = []
        for df, loc, sc in dists:
            probs = student_t_bucket_probs(df, loc, sc, thresholds)
            if self.symmetric_prior and self.train_bucket_prior and self.sym_bucket_prior:
                adj = {
                    b: probs[b] * (self.sym_bucket_prior[b] / max(self.train_bucket_prior[b], 1e-6))
                    for b in MOVE_BUCKETS
                }
                s = sum(adj.values())
                probs = {b: adj[b] / s for b in MOVE_BUCKETS}
            probs_list.append(probs)
            locs.append(loc)
        return probs_list, locs

    def posterior_summary(self) -> list[dict]:
        assert self.post is not None
        df = float(self.post["df"])
        m_n = self.post["m_n"]
        Vn = self.post["Vn"]
        var_scale = float(self.post["b_n"] / self.post["a_n"])
        out: list[dict] = []
        for idx, name in enumerate(self.feature_names):
            mean = float(m_n[idx])
            sd = math.sqrt(max(var_scale * float(Vn[idx, idx]), 1e-18))
            p_gt = 1.0 - student_t_cdf(0.0, df, mean, sd)
            out.append(
                {
                    "feature": name,
                    "mean": mean,
                    "sd": sd,
                    "t_stat": mean / sd,
                    "ci_low": mean - 1.96 * sd,
                    "ci_high": mean + 1.96 * sd,
                    "p_gt_0": p_gt,
                    "p_lt_0": 1.0 - p_gt,
                }
            )
        out.sort(key=lambda r: abs(r["t_stat"]), reverse=True)
        return out


def _vol_raw_map(row: dict, horizon: str = "day") -> dict[str, float | None]:
    f = row.get("features", {})
    if horizon == "1m" and f.get("prior_open_rv_30_1d") is not None:
        gk1 = f.get("prior_open_rv_30_1d")
        gk5 = f.get("prior_open_rv_30_5d") or gk1
        gk20 = f.get("prior_open_rv_30_20d") or gk5
    else:
        gk1 = f.get("spy_gk_rv_1d")
        gk5 = f.get("spy_gk_rv_5d")
        gk20 = f.get("spy_gk_rv_20d")
    vix_c = f.get("vix_close")
    vvix_c = f.get("vvix_close")
    r1 = f.get("spy_ret_1d")
    return {
        "log_gk_1d": math.log(max(float(gk1), 1e-6)) if gk1 is not None else None,
        "log_gk_5d": math.log(max(float(gk5), 1e-6)) if gk5 is not None else None,
        "log_gk_20d": math.log(max(float(gk20), 1e-6)) if gk20 is not None else None,
        "log_vix": math.log(max(float(vix_c), 1e-4)) if vix_c is not None else None,
        "log_vvix": math.log(max(float(vvix_c), 1e-4)) if vvix_c is not None else None,
        "vix_chg_5d": float(f["vix_chg_5d"]) if f.get("vix_chg_5d") is not None else None,
        "spy_ret_1d": float(r1) if r1 is not None else None,
        "abs_spy_ret_1d": abs(float(r1)) if r1 is not None else None,
        "is_cpi_day": float(f.get("is_cpi_day") or 0.0),
        "is_nfp_day": float(f.get("is_nfp_day") or 0.0),
        "is_pce_day": float(f.get("is_pce_day") or 0.0),
        "is_ppi_day": float(f.get("is_ppi_day") or 0.0),
        "is_gdp_day": float(f.get("is_gdp_day") or 0.0),
        "is_retail_day": float(f.get("is_retail_day") or 0.0),
        "is_jobless_day": float(f.get("is_jobless_day") or 0.0),
        "max_abs_z": float(f.get("max_abs_z") or 0.0),
        "log_bundle_count": math.log(max(float(f.get("bundle_count") or 1), 1.0)),
    }


class BayesianHarVixVolModel:
    """Conjugate NIG log-volatility model across HAR, VIX/leverage, and macro-calendar blocks."""

    def __init__(self, mode: str = "har_vix_event", horizon: str = "day") -> None:
        if mode not in ("null", "har_only", "har_vix", "har_vix_event"):
            raise ValueError(f"Unsupported vol mode: {mode}")
        self.mode = mode
        self.horizon = horizon
        self.cols: tuple[str, ...] = (
            ()
            if mode == "null"
            else HAR_ONLY_COLS
            if mode == "har_only"
            else HAR_VIX_COLS
            if mode == "har_vix"
            else HAR_VIX_COLS + EVENT_VOL_COLS
        )
        self.stats: dict[str, tuple[float, float]] = {}
        self.post: dict | None = None
        self.a0: float = 2.0
        self.b0: float = 0.2
        self.selected_tau: float = 1.0

    def _row_vec(self, row: dict) -> list[float]:
        raw = _vol_raw_map(row, horizon=self.horizon)
        out = [1.0]
        for c in self.cols:
            mu, sd = self.stats[c]
            v = raw.get(c)
            z = ((v - mu) / sd) if (v is not None and sd > 1e-12) else 0.0
            out.append(max(-5.0, min(5.0, z)))
        return out

    def fit(self, train_rows: list[dict], target_rv_key: str = "spy_day_gk_rv") -> "BayesianHarVixVolModel":
        rows = [r for r in train_rows if r.get(target_rv_key) is not None and float(r[target_rv_key]) > 0]
        y = np.asarray([math.log(max(float(r[target_rv_key]), 1e-8)) for r in rows], dtype=np.float64)
        mu_y = float(np.mean(y))
        s2_y = float(np.mean((y - mu_y) ** 2))
        y_sd = max(float(np.std(y, ddof=1)), 1e-3)
        self.a0 = 2.0
        self.b0 = self.a0 * max(s2_y, 1e-6)

        self.stats = {}
        for c in self.cols:
            vals = [_vol_raw_map(r, horizon=self.horizon)[c] for r in rows]
            clean = [v for v in vals if v is not None]
            if len(clean) >= 2:
                self.stats[c] = (float(np.mean(clean)), max(float(np.std(clean, ddof=1)), 1e-6))
            else:
                self.stats[c] = (0.0, 1.0)

        X = np.asarray([self._row_vec(r) for r in rows], dtype=np.float64)
        w = np.ones(len(rows), dtype=np.float64)
        int_var = max(16.0, (2.0 * abs(mu_y) / y_sd) ** 2)
        if self.mode == "null":
            self.post = _solve_nig(X, y, w, np.asarray([int_var]), self.a0, self.b0)
            self.selected_tau = 0.0
            return self

        best_post = None
        best_tau = 0.5
        for tau in (0.05, 0.15, 0.3, 0.6, 1.2, 2.5):
            pvars = np.asarray([int_var] + [tau ** 2] * len(self.cols))
            res = _solve_nig(X, y, w, pvars, self.a0, self.b0)
            if best_post is None or res["log_evidence"] > best_post["log_evidence"]:
                best_post = res
                best_tau = tau
        self.post = best_post
        self.selected_tau = best_tau
        return self

    def predict(
        self,
        rows: list[dict],
        vol_thresholds: dict[str, float],
        target_rv_key: str = "spy_day_gk_rv",
        target_bucket_key: str = "spy_day_vol_bucket",
    ) -> dict:
        assert self.post is not None
        df = float(self.post["df"])
        m_n = self.post["m_n"]
        Vn = self.post["Vn"]
        var_scale = float(self.post["b_n"] / self.post["a_n"])
        X = np.asarray([self._row_vec(r) for r in rows], dtype=np.float64)

        probs_list: list[dict[str, float]] = []
        pred_buckets: list[str] = []
        pred_log_rv: list[float] = []
        true_log_rv: list[float] = []
        true_buckets: list[str] = []
        nll_per_row: list[float] = []
        rps_per_row: list[float] = []
        log_scores: list[float] = []

        for i, row in enumerate(rows):
            xi = X[i]
            loc = float(xi @ m_n)
            pred_var = var_scale * (1.0 + max(0.0, float(xi @ (Vn @ xi))))
            sc = math.sqrt(max(pred_var, 1e-16))
            pr = student_t_vol_bucket_probs(df, loc, sc, vol_thresholds)
            pb = max(VOL_BUCKETS, key=lambda k: pr[k])
            probs_list.append(pr)
            pred_buckets.append(pb)
            pred_log_rv.append(loc)
            if row.get(target_rv_key) is not None and row.get(target_bucket_key):
                tb = str(row[target_bucket_key])
                trv = math.log(max(float(row[target_rv_key]), 1e-8))
                true_buckets.append(tb)
                true_log_rv.append(trv)
                nll_per_row.append(-math.log(max(pr[tb], 1e-12)))
                rps_per_row.append(float(ranked_probability_score([tb], [pr], VOL_BUCKETS)))
                log_scores.append(student_t_logpdf(trv, df, loc, sc))

        acc = (
            sum(1 for a, b in zip(true_buckets, pred_buckets) if a == b) / len(true_buckets)
            if true_buckets
            else None
        )
        mean_rv_by_pred = {}
        for vb in VOL_BUCKETS:
            vals = [
                float(rows[i][target_rv_key])
                for i, pb in enumerate(pred_buckets)
                if pb == vb and rows[i].get(target_rv_key) is not None
            ]
            mean_rv_by_pred[vb] = (sum(vals) / len(vals)) if vals else None
        mono = (
            None
            if any(mean_rv_by_pred[vb] is None for vb in VOL_BUCKETS)
            else bool(mean_rv_by_pred["low"] < mean_rv_by_pred["mid"] < mean_rv_by_pred["high"])
        )
        y_arr = np.asarray(true_log_rv, dtype=np.float64)
        p_arr = np.asarray(pred_log_rv, dtype=np.float64)
        r2 = (
            float(1.0 - np.sum((y_arr - p_arr) ** 2) / max(np.sum((y_arr - np.mean(y_arr)) ** 2), 1e-12))
            if len(y_arr) > 1
            else None
        )
        return {
            "accuracy": acc,
            "nll": multiclass_log_loss(true_buckets, probs_list, VOL_BUCKETS) if true_buckets else None,
            "brier": multiclass_brier(true_buckets, probs_list, VOL_BUCKETS) if true_buckets else None,
            "rps": ranked_probability_score(true_buckets, probs_list, VOL_BUCKETS) if true_buckets else None,
            "log_score": (sum(log_scores) / len(log_scores)) if log_scores else None,
            "r2_log_rv": r2,
            "monotone": mono,
            "mean_rv_by_pred": mean_rv_by_pred,
            "count_by_pred": {vb: sum(1 for pb in pred_buckets if pb == vb) for vb in VOL_BUCKETS},
            "row_nll": nll_per_row,
            "row_rps": rps_per_row,
            "row_log_scores": log_scores,
            "probs": probs_list,
            "pred_log_rv": pred_log_rv,
        }


def campbell_thompson_r2(y_true: Sequence[float], y_pred: Sequence[float], y_bench: Sequence[float]) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    yb = np.asarray(y_bench, dtype=np.float64)
    den = float(np.sum((yt - yb) ** 2))
    if den <= 1e-18:
        return 0.0
    return float(1.0 - np.sum((yt - yp) ** 2) / den)


def clark_west_test(y_true: Sequence[float], y_pred_large: Sequence[float], y_pred_null: Sequence[float]) -> dict:
    """Clark & West (2007) nested MSPE-adjusted one-sided test (positive = large beats null)."""
    yt = np.asarray(y_true, dtype=np.float64)
    y1 = np.asarray(y_pred_large, dtype=np.float64)
    y0 = np.asarray(y_pred_null, dtype=np.float64)
    n = len(yt)
    if n < 3:
        return {"n": n, "mean_f": 0.0, "t_stat": 0.0, "p_one_sided": 1.0}
    f = (yt - y0) ** 2 - ((yt - y1) ** 2 - (y0 - y1) ** 2)
    mean_f = float(np.mean(f))
    sd_f = float(np.std(f, ddof=1))
    if sd_f <= 1e-18:
        t_stat = 0.0 if abs(mean_f) <= 1e-18 else (10.0 if mean_f > 0 else -10.0)
    else:
        t_stat = mean_f / (sd_f / math.sqrt(n))
    p_one = 1.0 - student_t_cdf(t_stat, df=float(n - 1))
    return {"n": n, "mean_f": mean_f, "t_stat": float(t_stat), "p_one_sided": float(p_one)}


def diebold_mariano_test(loss_a: Sequence[float], loss_b: Sequence[float], max_lag: int = 4) -> dict:
    """Two-sided Diebold-Mariano HAC test on loss_a - loss_b (negative = A has lower loss)."""
    d = np.asarray(loss_a, dtype=np.float64) - np.asarray(loss_b, dtype=np.float64)
    n = len(d)
    if n < 3:
        return {"n": n, "mean_diff": 0.0, "dm_stat": 0.0, "p_two_sided": 1.0}
    mean_d = float(np.mean(d))
    dc = d - mean_d
    lag_cap = min(max_lag, max(0, n // 4))
    gamma0 = float(np.dot(dc, dc) / n)
    var_lr = gamma0
    for k in range(1, lag_cap + 1):
        cov_k = float(np.dot(dc[k:], dc[:-k]) / n)
        weight = 1.0 - float(k) / float(lag_cap + 1)
        var_lr += 2.0 * weight * cov_k
    if var_lr <= 1e-18:
        var_lr = max(gamma0, 1e-18)
    dm_stat = mean_d / math.sqrt(var_lr / n)
    p_two = 2.0 * min(student_t_cdf(dm_stat, df=float(n - 1)), 1.0 - student_t_cdf(dm_stat, df=float(n - 1)))
    return {
        "n": n,
        "mean_diff": mean_d,
        "dm_stat": float(dm_stat),
        "p_two_sided": float(min(1.0, max(0.0, p_two))),
    }


def paired_session_bootstrap(
    sessions: Sequence[str],
    loss_a: Sequence[float],
    loss_b: Sequence[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """Session-block paired bootstrap on loss_a - loss_b (negative favors A for losses)."""
    by_sess: dict[str, list[int]] = {}
    for i, s in enumerate(sessions):
        by_sess.setdefault(str(s), []).append(i)
    groups = list(by_sess.values())
    m = len(groups)
    d = np.asarray(loss_a, dtype=np.float64) - np.asarray(loss_b, dtype=np.float64)
    obs = float(np.mean(d))
    if m < 2:
        return {"n_sessions": m, "mean_diff": obs, "ci_low": obs, "ci_high": obs, "p_two_sided": 1.0, "prob_a_better": 0.5}

    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pick = rng.integers(0, m, size=m)
        idxs = [idx for g in pick for idx in groups[int(g)]]
        draws[b] = float(np.mean(d[idxs]))
    draws_sorted = np.sort(draws)
    ci_lo = float(draws_sorted[int(0.025 * (n_boot - 1))])
    ci_hi = float(draws_sorted[int(0.975 * (n_boot - 1))])
    p_le = float(np.mean(draws <= 0.0))
    p_ge = float(np.mean(draws >= 0.0))
    p_two = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "n_sessions": m,
        "mean_diff": obs,
        "ci_low": ci_lo,
        "ci_high": ci_hi,
        "p_two_sided": p_two,
        "prob_a_better": p_le,
    }


def yao_stacking_weights(log_prob_matrix: np.ndarray, steps: int = 800, lr: float = 0.2) -> list[float]:
    """Find simplex weights maximizing log score sum_i log sum_k w_k exp(ell_{i,k}) (Yao et al. 2018)."""
    mat = np.asarray(log_prob_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] == 0:
        return []
    n, k = mat.shape
    if k == 1:
        return [1.0]
    row_max = np.max(mat, axis=1, keepdims=True)
    prob_scaled = np.exp(np.clip(mat - row_max, -50.0, 0.0))
    w = np.full(k, 1.0 / k, dtype=np.float64)
    for step in range(steps):
        mix = np.maximum(prob_scaled @ w, 1e-18)
        grad = np.mean(prob_scaled / mix[:, None], axis=0)
        eta = lr / math.sqrt(1.0 + 0.02 * step)
        w = w * np.exp(np.clip(eta * grad, -10.0, 10.0))
        w = np.maximum(w, 1e-12)
        w /= float(np.sum(w))
    return [float(x) for x in w]


def mde_power_table(
    ns: Sequence[int] = (31, 76, 138, 450, 650),
    alpha: float = 0.05,
    power: float = 0.80,
) -> list[dict]:
    """Closed-form two-sided alpha=0.05, power=0.80 MDE for Spearman rho and binary accuracy."""
    if abs(alpha - 0.05) > 1e-9 or abs(power - 0.80) > 1e-9:
        raise ValueError("mde_power_table currently supports only alpha=0.05 and power=0.80")
    z_alpha = 1.959963984540054
    z_power = 0.8416212335729143
    crit = z_alpha + z_power
    out: list[dict] = []
    for n in ns:
        rho_mde = math.tanh(crit / math.sqrt(max(n - 3, 1)))
        acc_mde = 0.5 + 0.5 * crit / math.sqrt(max(n, 1))
        out.append({"n": int(n), "spearman_mde": rho_mde, "direction_acc_mde": acc_mde})
    return out

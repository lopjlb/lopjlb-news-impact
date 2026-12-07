"""Unit tests for 12-year macro_v3 dataset builder and Bayesian macro econometric models."""

from __future__ import annotations

import copy
import math
import unittest
from collections import Counter
from datetime import date, timedelta

import numpy as np
import pandas as pd

from news_impact.baselines import MOVE_BUCKETS, VOL_BUCKETS
from news_impact.bayes_macro import (
    BayesianHarVixVolModel,
    BayesianMacroModel,
    clark_west_test,
    diebold_mariano_test,
    norm_cdf,
    student_t_bucket_probs,
    student_t_cdf,
    yao_stacking_weights,
)
from news_impact.macro_v3 import (
    DailyAssetSeries,
    _causal_aligned_corr,
    classify_macro_family,
    compute_causal_surprises,
    economic_sign,
    is_consecutive_nyse_day,
)
from news_impact.train_macro_v3 import (
    apply_causal_bayes_prompts,
    build_macro_v3_datum,
    estimate_and_check_cost,
    macro_v3_nominal_denom,
    parse_macro_v3_response,
)


def _synthetic_daily_df(n_days: int = 340, start: date = date(2019, 1, 2)) -> pd.DataFrame:
    days: list[date] = []
    cur = start
    while len(days) < n_days:
        if cur.weekday() < 5 and (len(days) == 0 or is_consecutive_nyse_day(days[-1], cur) or True):
            if cur.weekday() < 5 and cur not in {
                date(2019, 1, 1),
                date(2019, 1, 21),
                date(2019, 2, 18),
                date(2019, 4, 19),
                date(2019, 5, 27),
                date(2019, 7, 4),
                date(2019, 9, 2),
                date(2019, 11, 28),
                date(2019, 12, 25),
                date(2020, 1, 1),
                date(2020, 1, 20),
                date(2020, 2, 17),
                date(2020, 4, 10),
            }:
                days.append(cur)
        cur += timedelta(days=1)

    rows = []
    for sym in ("SPY", "TLT", "VIX"):
        price = 100.0 if sym != "VIX" else 18.0
        for idx, d in enumerate(days):
            drift = 0.0005 * ((-1) ** idx) + (0.0003 if sym == "SPY" else -0.0002)
            op = price * (1.0 + drift)
            hi = op * 1.006
            lo = op * 0.994
            cl = op * (1.0 + 0.001 * math.sin(idx))
            rows.append(
                {
                    "symbol": sym,
                    "date": d.isoformat(),
                    "open": op,
                    "high": hi,
                    "low": lo,
                    "close": cl,
                    "volume": 1_000_000.0,
                    "dividend": 0.0,
                }
            )
            price = cl
    return pd.DataFrame(rows)


class BayesMathTests(unittest.TestCase):
    def test_student_t_cdf_exact_limits_and_buckets(self) -> None:
        for x in (-15.0, -3.0, -0.75, 0.0, 1.25, 4.0, 18.0):
            self.assertAlmostEqual(student_t_cdf(x, df=1.0), 0.5 + math.atan(x) / math.pi, places=10)
            self.assertAlmostEqual(student_t_cdf(x, df=2.0), 0.5 + x / (2.0 * math.sqrt(2.0 + x * x)), places=10)
            self.assertAlmostEqual(student_t_cdf(x, df=1e6), norm_cdf(x), places=10)
            self.assertAlmostEqual(student_t_cdf(x, df=1000.0), norm_cdf(x), places=3)

        probs = student_t_bucket_probs(df=12.0, loc=0.002, scale=0.005, thresholds={"flat": 0.0015, "big": 0.006})
        self.assertEqual(set(probs.keys()), set(MOVE_BUCKETS))
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=10)
        self.assertGreater(probs["up"] + probs["up_big"], probs["down"] + probs["down_big"])

    def test_yao_stacking_identifies_true_generator(self) -> None:
        rng = np.random.default_rng(7)
        y = rng.normal(0.0, 1.0, size=250)
        lp_good = -0.5 * math.log(2.0 * math.pi) - 0.5 * (y ** 2)
        lp_bad1 = -0.5 * math.log(2.0 * math.pi) - 0.5 * ((y - 1.5) ** 2)
        lp_bad2 = -0.5 * math.log(2.0 * math.pi * 9.0) - 0.5 * (y ** 2) / 9.0
        w = yao_stacking_weights(np.column_stack([lp_good, lp_bad1, lp_bad2]))
        self.assertAlmostEqual(sum(w), 1.0, places=6)
        self.assertTrue(all(v >= 0.0 for v in w))
        self.assertGreater(w[0], 0.9)

    def test_clark_west_and_diebold_mariano_signs(self) -> None:
        rng = np.random.default_rng(11)
        x = rng.normal(0.0, 1.0, size=180)
        y = 0.35 * x + rng.normal(0.0, 1.0, size=180)
        y_null = np.zeros_like(y)
        y_good = 0.32 * x
        cw = clark_west_test(y, y_good, y_null)
        self.assertGreater(cw["t_stat"], 2.0)
        self.assertLess(cw["p_one_sided"], 0.025)
        dm = diebold_mariano_test((y - y_good) ** 2, (y - y_null) ** 2, max_lag=3)
        self.assertLess(dm["dm_stat"], -2.0)
        self.assertLess(dm["p_two_sided"], 0.05)


class MacroV3CausalityTests(unittest.TestCase):
    def test_dividend_adjustment_cancels_ex_div_gap(self) -> None:
        df = pd.DataFrame(
            [
                {"symbol": "SPY", "date": "2024-03-14", "open": 500.0, "high": 502.0, "low": 499.0, "close": 500.0, "volume": 1.0, "dividend": 0.0},
                {"symbol": "SPY", "date": "2024-03-15", "open": 498.2, "high": 500.0, "low": 497.0, "close": 499.0, "volume": 1.0, "dividend": 1.8},
            ]
        )
        spy = DailyAssetSeries("SPY", df)
        self.assertAlmostEqual(spy.tr_gap_at(date(2024, 3, 15)), 0.0, places=10)
        self.assertAlmostEqual(spy.unadj_gap_at(date(2024, 3, 15)), -1.8 / 500.0, places=10)

    def test_economic_sign_and_family_taxonomy(self) -> None:
        self.assertEqual(economic_sign("Unemployment Rate"), -1.0)
        self.assertEqual(economic_sign("Initial Jobless Claims"), -1.0)
        self.assertEqual(economic_sign("Non Farm Payrolls"), 1.0)
        self.assertEqual(economic_sign("Core Inflation Rate MoM"), 1.0)
        self.assertEqual(classify_macro_family("Core PCE Price Index MoM"), "inflation")
        self.assertEqual(classify_macro_family("Average Hourly Earnings MoM"), "labor")
        self.assertEqual(classify_macro_family("Building Permits"), "housing")
        self.assertEqual(classify_macro_family("Philadelphia Fed Manufacturing Index"), "growth_activity")

    def test_causal_expanding_surprise_and_prior_bars_ignore_future(self) -> None:
        df = _synthetic_daily_df()
        spy = DailyAssetSeries("SPY", df)
        spy_dates = [d for d in spy.dates if date(2019, 1, 2) <= d <= date(2019, 2, 15)][:9]
        # January/February: 13:30 UTC is 08:30 EST (pre-open before March DST transition).
        events_a = []
        for idx, d in enumerate(spy_dates[:9]):
            # Calendar timestamps are naive UTC; 13:30 UTC is 08:30 EST / 09:30 EDT (Jan/Feb -> 08:30 EST).
            dt_str = f"{d.isoformat()} 13:30:00"
            events_a.append(
                {
                    "country": "US",
                    "impact": "High",
                    "date": dt_str,
                    "event": f"Non Farm Payrolls (Jan)",
                    "actual": 200.0 + (idx % 3) * 15.0 + idx * 5.0,
                    "estimate": 195.0,
                    "previous": 190.0,
                    "unit": "K",
                }
            )
        events_b = [dict(e) for e in events_a]
        events_b[-1]["actual"] = 99999.0  # Extreme future surprise on last date

        sk_a: Counter[str] = Counter()
        sk_b: Counter[str] = Counter()
        ca, snap_a = compute_causal_surprises(events_a, spy, sk_a, Counter())
        cb, snap_b = compute_causal_surprises(events_b, spy, sk_b, Counter())

        # Seventh release (index 6) should have z calculated strictly from indices 0..5, unaffected by index 8.
        keys_sorted = sorted(ca, key=lambda x: x[1])
        k6 = keys_sorted[6]
        self.assertIsNotNone(ca[k6][0]["surprise_z"])
        self.assertAlmostEqual(ca[k6][0]["surprise_z"], cb[k6][0]["surprise_z"], places=10)

        # Also check prior bar series index < day ignores day's own spiked bars (GK-RV, VIX, corr60d) and prior_cpi_yoy.
        target_d = spy.dates[100]
        tlt = DailyAssetSeries("TLT", df)
        vix = DailyAssetSeries("VIX", df)
        rv1_before = spy.trailing_gk_stats(target_d)[0]
        corr_before = _causal_aligned_corr(spy, tlt, target_d, 60)
        vix_before = float(vix.close[vix.causal_prior_index(target_d)])
        df_spiked = df.copy()
        df_spiked.loc[(df_spiked["symbol"] == "SPY") & (df_spiked["date"] == target_d.isoformat()), ["high", "close"]] = [999.0, 999.0]
        df_spiked.loc[(df_spiked["symbol"] == "TLT") & (df_spiked["date"] == target_d.isoformat()), ["open", "close"]] = [500.0, 500.0]
        df_spiked.loc[(df_spiked["symbol"] == "VIX") & (df_spiked["date"] == target_d.isoformat()), ["close"]] = [85.0]
        spy_spiked = DailyAssetSeries("SPY", df_spiked)
        tlt_spiked = DailyAssetSeries("TLT", df_spiked)
        vix_spiked = DailyAssetSeries("VIX", df_spiked)
        self.assertAlmostEqual(rv1_before, spy_spiked.trailing_gk_stats(target_d)[0], places=10)
        self.assertAlmostEqual(corr_before, _causal_aligned_corr(spy_spiked, tlt_spiked, target_d, 60), places=10)
        self.assertAlmostEqual(vix_before, float(vix_spiked.close[vix_spiked.causal_prior_index(target_d)]), places=10)
        self.assertEqual(snap_a[k6]["prior_cpi_yoy"], snap_b[k6]["prior_cpi_yoy"])


class BayesianMacroModelTests(unittest.TestCase):
    def test_bayes_macro_detects_signed_signal_and_rejects_noise(self) -> None:
        rng = np.random.default_rng(123)
        train_sig = []
        train_noise = []
        for i in range(160):
            z_nfp = float(rng.normal(0.0, 1.0))
            z_unemp = float(rng.normal(0.0, 1.0))
            # True economic signal: hot payrolls (+z_nfp) & lower unemployment (-z_unemp -> +1*economic_sign*z) move positively
            lab_bundle = 0.5 * (z_nfp + (-1.0) * z_unemp)
            y_sig = 0.004 * lab_bundle + float(rng.normal(0.0, 0.004))
            y_noi = float(rng.normal(0.0, 0.006))
            items = [
                {"event_key": "Non Farm Payrolls", "family": "labor", "impact": "High", "economic_sign": 1.0, "surprise_z": z_nfp},
                {"event_key": "Unemployment Rate", "family": "labor", "impact": "High", "economic_sign": -1.0, "surprise_z": z_unemp},
            ]
            base_row = {
                "session": f"2020-01-{(i % 28) + 1:02d}",
                "items": items,
                "features": {
                    "inf_z": 0.0,
                    "lab_z": lab_bundle,
                    "gro_z": 0.0,
                    "hou_z": 0.0,
                    "vix_daily_sigma": 0.01,
                    "spy_tlt_corr_60d": -0.3,
                    "prior_cpi_yoy": 2.1,
                    "vix_close": 16.0,
                    "tnx_chg_20d_bps": 5.0,
                },
            }
            train_sig.append({**base_row, "spy_gap_excess": y_sig})
            train_noise.append({**base_row, "spy_gap_excess": y_noi})

        m_sig = BayesianMacroModel(mode="hier", heteroskedastic=False).fit(train_sig, "spy_gap_excess")
        m_noi = BayesianMacroModel(mode="hier", heteroskedastic=False).fit(train_noise, "spy_gap_excess")
        self.assertGreater(m_sig.log_bayes_factor_vs_null(), 5.0)
        self.assertLess(m_noi.log_bayes_factor_vs_null(), 2.0)

    def test_har_vix_vol_monotone_calibration(self) -> None:
        rng = np.random.default_rng(99)
        train = []
        for i in range(180):
            gk = float(math.exp(rng.normal(-5.0, 0.45)))
            vix_c = float(max(10.0, 12.0 + 3000.0 * gk + rng.normal(0.0, 1.5)))
            rv_today = float(gk * math.exp(rng.normal(0.0, 0.2)))
            train.append(
                {
                    "spy_day_gk_rv": rv_today,
                    "features": {
                        "spy_gk_rv_1d": gk,
                        "spy_gk_rv_5d": gk,
                        "spy_gk_rv_20d": gk,
                        "vix_close": vix_c,
                        "vvix_close": 90.0,
                        "vix_chg_5d": 0.0,
                        "spy_ret_1d": 0.001,
                    },
                }
            )
        rvs = sorted(r["spy_day_gk_rv"] for r in train)
        vt = {"low": rvs[len(rvs) // 3], "high": rvs[(2 * len(rvs)) // 3]}
        for r in train:
            r["spy_day_vol_bucket"] = "low" if r["spy_day_gk_rv"] < vt["low"] else ("high" if r["spy_day_gk_rv"] >= vt["high"] else "mid")

        vol_model = BayesianHarVixVolModel(mode="har_vix").fit(train[:120], target_rv_key="spy_day_gk_rv")
        res = vol_model.predict(train[120:], vt, target_rv_key="spy_day_gk_rv", target_bucket_key="spy_day_vol_bucket")
        self.assertTrue(all(abs(sum(p.values()) - 1.0) < 1e-6 for p in res["probs"]))
        self.assertEqual(set(res["count_by_pred"].keys()), set(VOL_BUCKETS))
        self.assertTrue(res["monotone"])
        self.assertGreater(res["r2_log_rv"], 0.3)


class TrainMacroV3Tests(unittest.TestCase):
    def test_parse_macro_v3_response(self) -> None:
        clean = "gap_direction: up\ngap: up_big\ntlt_direction: down\ntlt_gap: down\nday_vol: high"
        p = parse_macro_v3_response(clean)
        self.assertEqual(p, {"gap_direction": "up", "gap": "up_big", "tlt_direction": "down", "tlt_gap": "down", "day_vol": "high"})

        with_thinking = (
            "<|content_thinking|>Considering CPI print.<|end_message|>"
            "gap_direction: flat\ngap: flat\ntlt_direction: up\ntlt_gap: up\nday_vol: low"
        )
        p2 = parse_macro_v3_response(with_thinking)
        self.assertEqual(p2["tlt_gap"], "up")
        self.assertEqual(p2["day_vol"], "low")

        self.assertIsNone(parse_macro_v3_response("gap_direction: up\ngap: huge\ntlt_direction: down\ntlt_gap: down\nday_vol: high"))
        self.assertIsNone(parse_macro_v3_response("gap_direction: up\ngap: up"))

    def test_estimate_and_check_cost_guardrails(self) -> None:
        free_cost = estimate_and_check_cost(
            "thinkingmachines/Inkling-2-Mini:peft:65536:free",
            prefill_toks=100_000,
            sample_toks=50_000,
            train_toks=500_000,
            allow_paid=False,
            max_cost_usd=0.0,
        )
        self.assertEqual(free_cost, 0.0)

        with self.assertRaises(SystemExit):
            estimate_and_check_cost(
                "thinkingmachines/Inkling-2-Mini",
                prefill_toks=100_000,
                sample_toks=0,
                train_toks=500_000,
                allow_paid=False,
                max_cost_usd=5.0,
            )
        with self.assertRaises(SystemExit):
            estimate_and_check_cost(
                "thinkingmachines/Inkling-2-Small",
                prefill_toks=0,
                sample_toks=0,
                train_toks=2_000_000,
                allow_paid=True,
                max_cost_usd=2.0,
            )
        mini_cost = estimate_and_check_cost(
            "thinkingmachines/Inkling-2-Mini",
            prefill_toks=1_000_000,
            sample_toks=1_000_000,
            train_toks=1_000_000,
            allow_paid=True,
            max_cost_usd=5.0,
        )
        self.assertAlmostEqual(mini_cost, 1.40, places=4)

    def test_macro_v3_prefix_free_weighting_unbiased(self) -> None:
        from tml_renderers.renderers import Inkling2

        renderer = Inkling2(effort=0)
        denom = macro_v3_nominal_denom(renderer, 0.25)
        r_up = {
            "messages": [
                {"role": "user", "content": "Macro release."},
                {"role": "assistant", "content": "gap_direction: up\ngap: up\ntlt_direction: flat\ntlt_gap: flat\nday_vol: mid"},
            ]
        }
        r_big = {
            "messages": [
                {"role": "user", "content": "Macro release."},
                {"role": "assistant", "content": "gap_direction: up\ngap: up_big\ntlt_direction: flat\ntlt_gap: flat\nday_vol: mid"},
            ]
        }
        d_up, _, _, _, fw1 = build_macro_v3_datum(r_up, renderer, 0.25, denom)
        d_big, _, _, _, fw2 = build_macro_v3_datum(r_big, renderer, 0.25, denom)
        self.assertEqual(fw1, 5.0)
        self.assertEqual(fw2, 5.0)
        t_up = d_up.loss_fn_inputs["target_tokens"].data
        w_up = d_up.loss_fn_inputs["weights"].data
        t_big = d_big.loss_fn_inputs["target_tokens"].data
        w_big = d_big.loss_fn_inputs["weights"].data
        branch = next(i for i, (a, b) in enumerate(zip(t_up, t_big)) if a != b)
        self.assertEqual(renderer.tokenizer.decode([t_up[branch]]), "\n")
        self.assertEqual(renderer.tokenizer.decode([t_big[branch]]), "_")
        self.assertAlmostEqual(w_up[branch], 1.0 / denom, places=6)
        self.assertAlmostEqual(w_big[branch], 1.0 / denom, places=6)

    def test_v3_bayes_causal_prompts_ignore_future_years(self) -> None:
        rng = np.random.default_rng(5)
        rows = []
        for idx, (yr, cnt) in enumerate(((2016, 45), (2017, 50), (2018, 20))):
            for k in range(cnt):
                d = f"{yr}-{(k % 11) + 1:02d}-{(k % 27) + 1:02d}"
                z = float(rng.normal(0.0, 1.0))
                gk = float(math.exp(-5.0 + 0.3 * math.sin(k)))
                rows.append(
                    {
                        "session": d,
                        "burn_in": False,
                        "items": [{"event_key": "Inflation Rate", "family": "inflation", "impact": "High", "economic_sign": 1.0, "surprise_z": z}],
                        "features": {
                            "inf_z": z, "lab_z": 0.0, "gro_z": 0.0, "hou_z": 0.0,
                            "vix_daily_sigma": 0.01, "tlt_rv_20d": 0.008,
                            "spy_gk_rv_1d": gk, "spy_gk_rv_5d": gk, "spy_gk_rv_20d": gk,
                            "vix_close": 16.0, "vvix_close": 88.0, "vix_chg_5d": 0.0, "spy_ret_1d": 0.001,
                        },
                        "spy_gap_excess": 0.002 * z + float(rng.normal(0.0, 0.004)),
                        "tlt_gap_excess": -0.002 * z + float(rng.normal(0.0, 0.004)),
                        "spy_day_gk_rv": gk,
                        "spy_day_vol_bucket": "mid",
                        "messages": [
                            {"role": "user", "content": "Header\nPredict the SPY gap."},
                            {"role": "assistant", "content": "gap_direction: flat\ngap: flat\ntlt_direction: flat\ntlt_gap: flat\nday_vol: mid"},
                        ],
                    }
                )
        rows_a = copy.deepcopy(rows)
        rows_b = copy.deepcopy(rows)
        for r in rows_b:
            if r["session"].startswith("2018-"):
                r["spy_gap_excess"] = 99.0
                r["tlt_gap_excess"] = -99.0
                r["spy_day_gk_rv"] = 99.0

        th = {"flat": 0.001, "big": 0.005, "scale": 0.005}
        vt = {"low": 0.004, "high": 0.008}
        apply_causal_bayes_prompts(rows_a, th, th, vt, base_cutoff_session="2018-01-01")
        apply_causal_bayes_prompts(rows_b, th, th, vt, base_cutoff_session="2018-01-01")

        # 2016 is warmup, 2017 uses strictly < 2017-01-01 (identical even though 2018 was spiked to 99.0)
        for ra, rb in zip(rows_a, rows_b):
            if ra["session"] < "2018-01-01":
                self.assertEqual(ra["messages"][0]["content"], rb["messages"][0]["content"])


if __name__ == "__main__":
    unittest.main()

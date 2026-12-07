"""Offline tests for dataset causality, Bayesian models, metrics, audit, demo, and hygiene."""

from __future__ import annotations

import math
import re
import subprocess
import sys
import unittest
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from news_impact.audit import explicit_prob_rps_reward, find_prompt_date_leaks, flip_row_surprises, format_masked_prompt, parse_prob_rl_response
from news_impact.bayes import BayesianHarVixVolModel, BayesianMacroModel, _solve_nig, student_t_bucket_probs
from news_impact.dataset import (
    MOVE_BUCKETS, DailyAssetSeries, assign_split_v3, classify_macro_family, compute_causal_surprises,
    economic_sign, fit_move_thresholds, fit_vol_thresholds, is_consecutive_nyse_day, load_jsonl,
    move_bucket, normalize_event_name, vol_bucket,
)
from news_impact.metrics import (
    clark_west_test, diebold_mariano_test, mde_power_table, multiclass_brier, multiclass_log_loss,
    paired_session_bootstrap, ranked_probability_score, spearman_rank_corr, student_t_cdf,
)
from scripts.demo import align_unit_values, canonicalize_fj_event, parse_financialjuice_line


def _synth_row(idx: int, z: float) -> dict:
    sg, tg, rv = 0.0025 * (-z) + (0.001 if idx % 2 else -0.001), -0.0020 * (-z), 0.004 + 0.001 * (idx % 5)
    return {
        "session": f"2020-{(idx // 20) + 1:02d}-{(idx % 20) + 1:02d}",
        "primary_family": "inflation" if idx % 2 == 0 else "labor",
        "spy_gap_excess": sg, "tlt_gap_excess": tg,
        "spy_gap_bucket": "down" if sg < -0.0018 else ("up" if sg > 0.0018 else "flat"),
        "tlt_gap_bucket": "up" if tg > 0.0018 else ("down" if tg < -0.0018 else "flat"),
        "spy_day_gk_rv": rv, "spy_day_vol_bucket": "high" if rv > 0.007 else ("low" if rv < 0.0045 else "mid"),
        "items": [{"event": "CPI YoY", "event_key": "Inflation Rate YoY", "impact": "High", "family": "inflation", "economic_sign": 1, "actual": 3.0 + 0.2 * z, "estimate": 3.0, "previous": 2.9, "unit": "%", "surprise": 0.2 * z, "surprise_z": z}],
        "features": {
            "et_clock": "08:30", "weekday": "Wed", "inf_z": z if idx % 2 == 0 else 0.0, "lab_z": z if idx % 2 == 1 else 0.0,
            "gro_z": 0.0, "hou_z": 0.0, "max_abs_z": abs(z), "bundle_count": 1, "vix_close": 18.0 + (idx % 6),
            "vix_daily_sigma": (18.0 + (idx % 6)) / (100.0 * math.sqrt(252.0)), "tlt_rv_20d": 0.008, "vvix_close": 95.0,
            "vix_chg_5d": 0.5, "tnx_chg_20d_bps": 10.0, "spy_tlt_corr_60d": 0.3, "prior_cpi_yoy": 3.1,
            "spy_ret_1d": 0.002, "spy_gk_rv_1d": rv, "spy_gk_rv_5d": rv, "spy_gk_rv_20d": rv,
        },
    }


class TestCorePipeline(unittest.TestCase):
    def test_dataset_helpers_and_causal_surprises(self) -> None:
        self.assertEqual(normalize_event_name("CPI YoY (Jan)"), "CPI YoY")
        self.assertEqual(classify_macro_family("Inflation Rate YoY"), "inflation")
        self.assertEqual(economic_sign("Inflation Rate YoY"), 1.0)
        self.assertEqual(economic_sign("Unemployment Rate"), -1.0)
        self.assertEqual(economic_sign("Non Farm Payrolls"), 1.0)
        self.assertEqual(assign_split_v3(date(2022, 5, 1)), "train")
        self.assertEqual(assign_split_v3(date(2026, 3, 2)), "val")
        self.assertEqual(assign_split_v3(date(2026, 7, 1)), "test")
        self.assertIsNone(assign_split_v3(date(2026, 6, 1)))
        with self.assertRaises(RuntimeError):
            load_jsonl(ROOT / "data" / "labels_macro_v3" / "test.jsonl")
        self.assertTrue(is_consecutive_nyse_day(date(2024, 12, 31), date(2025, 1, 2)))
        self.assertEqual(move_bucket(0.0, fit_move_thresholds([-0.02, -0.005, 0.0, 0.005, 0.02])), "flat")
        self.assertEqual(vol_bucket(0.003, fit_vol_thresholds([0.003, 0.005, 0.009])), "low")
        df = pd.DataFrame({
            "symbol": ["SPY"] * 24, "date": [f"2025-01-{d:02d}" for d in range(2, 26)],
            "open": [100.0 + i * 0.2 for i in range(24)], "high": [101.0 + i * 0.2 for i in range(24)],
            "low": [99.5 + i * 0.2 for i in range(24)], "close": [100.5 + i * 0.2 for i in range(24)], "dividend": [0.0] * 24,
        })
        ser = DailyAssetSeries("SPY", df)
        self.assertTrue(math.isfinite(float(ser.gk_rv[5])))
        self.assertIsNotNone(ser.tr_gap_at(date(2025, 1, 3)))
        days = (2, 3, 6, 7, 8, 10, 13, 14)
        cal = [{"country": "US", "impact": "High", "date": f"2025-01-{d:02d} 13:30:00", "event": "Inflation Rate YoY", "actual": 3.0 + (0.1 * ((i % 3) + 1) if i < 7 else 5.0), "estimate": 3.0} for i, d in enumerate(days)]
        cal.append({"country": "US", "impact": "Medium", "date": "2025-01-14 13:30:00", "event": "Inflation Rate YoY", "actual": 3.1, "estimate": 3.0})
        out = compute_causal_surprises(cal, {date(2025, 1, d) for d in days})
        ordered = [out[k] for k in sorted(out, key=lambda x: x[1])]
        self.assertIsNone(ordered[0][0]["surprise_z"])
        self.assertEqual(len(ordered[-1]), 1)
        self.assertEqual(ordered[-1][0]["surprise_z"], 5.0)

    def test_metrics_quadrature_and_stats(self) -> None:
        self.assertAlmostEqual(student_t_cdf(0.0, df=10.0), 0.5, places=10)
        self.assertAlmostEqual(student_t_cdf(-15.0, df=10.0) + student_t_cdf(15.0, df=10.0), 1.0, places=12)
        p_good = {"down_big": 0.05, "down": 0.1, "flat": 0.2, "up": 0.5, "up_big": 0.15}
        p_far = {"down_big": 0.5, "down": 0.15, "flat": 0.2, "up": 0.1, "up_big": 0.05}
        self.assertLess(ranked_probability_score(["up"], [p_good], MOVE_BUCKETS), ranked_probability_score(["up"], [p_far], MOVE_BUCKETS))
        self.assertGreater(multiclass_log_loss(["up"], [p_good]), 0.0)
        self.assertGreater(multiclass_brier(["up"], [p_good], MOVE_BUCKETS), 0.0)
        self.assertAlmostEqual(spearman_rank_corr([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]), 1.0, places=8)
        rng = np.random.default_rng(7)
        x = rng.normal(0, 1, 200)
        self.assertLess(clark_west_test(0.5 * x + rng.normal(0, 0.5, 200), 0.5 * x, np.zeros(200))["p_one_sided"], 0.01)
        self.assertLess(diebold_mariano_test([0.1] * 40, [0.3] * 40)["p_two_sided"], 0.01)
        self.assertGreater(paired_session_bootstrap([f"s{i}" for i in range(40)], [0.1] * 40, [0.3] * 40, n_boot=200)["prob_a_better"], 0.99)
        self.assertAlmostEqual(next(r["spearman_mde"] for r in mde_power_table() if r["n"] == 50), 0.387, places=2)
        with self.assertRaises(ValueError):
            mde_power_table(alpha=0.10)

    def test_bayes_models_and_student_t(self) -> None:
        X = np.column_stack([np.ones(20), np.linspace(-2.0, 2.0, 20)])
        post = _solve_nig(X, 0.5 * X[:, 1], np.ones(20), np.array([4.0, 1.0]), 2.0, 0.01)
        th = {"flat": 0.0018, "big": 0.0074}
        self.assertAlmostEqual(sum(student_t_bucket_probs(post["df"], 0.0, 0.005, th).values()), 1.0, places=8)
        rows = [_synth_row(i, ((i % 7) - 3) * 0.6) for i in range(60)]
        for mode in ("null", "family_pooled", "hier", "hier_regime"):
            probs, _ = BayesianMacroModel(mode=mode, heteroskedastic=(mode != "null")).fit(rows, "spy_gap_excess", "vix_daily_sigma").predict_buckets(rows[:5], th)
            self.assertAlmostEqual(sum(probs[0].values()), 1.0, places=6)
        self.assertGreater(BayesianMacroModel(mode="hier", heteroskedastic=True).fit(rows, "spy_gap_excess", "vix_daily_sigma").log_bayes_factor_vs_null(), 0.0)
        vout = BayesianHarVixVolModel(mode="har_vix").fit(rows, "spy_day_gk_rv").predict(rows[:5], {"low": 0.0045, "high": 0.007})
        self.assertAlmostEqual(sum(vout["probs"][0].values()), 1.0, places=6)

    def test_audit_rl_and_demo_parsers(self) -> None:
        row = _synth_row(2, 1.5)
        self.assertEqual(find_prompt_date_leaks([format_masked_prompt(row, bayes_lines=["Causal Bayesian econ prior: P=0.20"])]), [])
        self.assertTrue(find_prompt_date_leaks(["Session 2024-06-12 US CPI"]))
        flipped = flip_row_surprises(row)
        self.assertAlmostEqual(flipped["items"][0]["surprise_z"], -1.5)
        self.assertAlmostEqual(flipped["features"]["inf_z"], -1.5)
        parsed = parse_prob_rl_response("spy_probs: 0.10,0.20,0.40,0.20,0.10\ntlt_probs: 0.20,0.20,0.20,0.20,0.20\nvol_probs: 0.30,0.50,0.20")
        self.assertIsNotNone(parsed)
        self.assertTrue(0.0 <= explicit_prob_rps_reward(parsed, row) <= 1.0)
        self.assertEqual(explicit_prob_rps_reward(None, row), -0.5)
        self.assertIsNone(parse_prob_rl_response("garbage output"))
        cpi = parse_financialjuice_line("US CPI YoY (Nov) Actual 2.9% (Forecast 2.7%, Previous 2.6%)")
        self.assertEqual((cpi["event_key"], round(cpi["surprise"], 6)), ("Inflation Rate YoY", 0.2))
        nfp = parse_financialjuice_line("US Nonfarm Payrolls Actual 1.2M (Forecast 900K, Previous 850K)")
        self.assertEqual((nfp["event_key"], nfp["unit"]), ("Non Farm Payrolls", "K"))
        self.assertAlmostEqual(align_unit_values(1.2, "M", 900.0, "K", 850.0, "K")[0], 1200.0)
        self.assertEqual(canonicalize_fj_event("Core PCE YoY"), "Core PCE Price Index YoY")
        guard = subprocess.run([sys.executable, str(ROOT / "scripts" / "demo.py"), "--line", "US CPI YoY (Nov) Actual 2.9% (Forecast 2.7%, Previous 2.6%)", "--tinker-path", "tinker://dummy"], capture_output=True, text=True)
        self.assertNotEqual(guard.returncode, 0)

    def test_repo_hygiene_and_deterministic_svgs(self) -> None:
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertNotIn("!", re.sub(r"!\[[^\]]*\]\([^)]*\)", "", readme))
        self.assertIsNone(re.search(r"\\(?:operatorname|DeclareMathOperator|newcommand|renewcommand|def|let|hbox)\b|\$\$", readme))
        for block in re.findall(r"```math\n(.*?)\n```", readme, flags=re.S):
            self.assertIsNone(re.search(r"<[A-Za-z]", block))
        for p in [ROOT / "README.md", *sorted((ROOT / "docs" / "figures").glob("*.svg"))]:
            txt = p.read_text(encoding="utf-8")
            for bad in ("\u2014", "\u2013", "/home/", "/mnt/", "/Users/"):
                self.assertNotIn(bad, txt, f"{bad!r} in {p.name}")
            self.assertIsNone(re.search(r"tinker://[0-9a-f]{8}-", txt))
            if p.suffix == ".svg":
                self.assertNotIn("!", txt)
                ET.fromstring(txt)
        for target in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", readme):
            self.assertTrue((ROOT / target).exists(), f"Missing link target {target}")
        if (ROOT / "data" / "evals" / "macro_v3_sealed_test.json").exists():
            before = {p.name: p.read_bytes() for p in sorted((ROOT / "docs" / "figures").glob("*.svg"))}
            subprocess.run([sys.executable, str(ROOT / "scripts" / "plot.py")], check=True, stdout=subprocess.DEVNULL)
            for name, raw in before.items():
                self.assertEqual((ROOT / "docs" / "figures" / name).read_bytes(), raw)


if __name__ == "__main__":
    unittest.main()

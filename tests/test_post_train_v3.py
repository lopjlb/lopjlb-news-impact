"""Unit tests for prompt masking, contamination counterfactuals, custom RPS/KL/DPO/CoT/RL losses, and RSS parser."""

from __future__ import annotations

import asyncio
import copy
import math
import re
import unittest

import httpx
import numpy as np
import tinker
import torch

from news_impact.audit_v3 import (
    SUPPORTED_PROMPT_MODES,
    assistant_text_prefix_ids,
    fit_temperature_wide,
    flip_row_surprises,
    format_nodate_user_text,
    load_extended_macro_v3_split,
    make_renderer,
    summarize_counterfactual_flip,
)
from news_impact.baselines import MOVE_BUCKETS, VOL_BUCKETS
from news_impact.post_train_v3 import (
    build_cot_sft_datum,
    compute_causal_bayes_targets,
    compute_rps_kl_batch_loss,
    cot_label_and_thinking_masks,
    cot_token_masks,
    differentiable_rps,
    discrete_ordinal_reward,
    explicit_prob_rps_reward,
    forward_kl_ce_from_logits,
    ordinal_gaussian_target,
    parse_prob_rl_response,
    reverse_kl_from_logits,
)
from news_impact.stats_eval import ranked_probability_score
from news_impact.train_macro_v3 import parse_macro_v3_response
from news_impact.train_sft import _is_retryable_rpc_error, _retry_rpc
from scripts.demo_macro import (
    build_demo_row,
    canonicalize_fj_event,
    load_historical_surprise_stats_with_units,
    parse_financialjuice_line,
    parse_financialjuice_rss_xml,
    select_latest_rss_cluster,
)


def _fake_row(z_cpi: float = 1.5, z_nfp: float = 0.0) -> dict:
    items = [
        {
            "event": "Inflation Rate YoY (Mar)",
            "event_key": "Inflation Rate YoY",
            "impact": "High",
            "family": "inflation",
            "economic_sign": 1.0,
            "actual": 3.5,
            "estimate": 3.4,
            "previous": 3.2,
            "unit": "%",
            "surprise": 0.1,
            "surprise_z": z_cpi,
            "surprise_z_raw": z_cpi,
        }
    ]
    if z_nfp != 0.0:
        items.append(
            {
                "event": "Non Farm Payrolls (Mar/24)",
                "event_key": "Non Farm Payrolls",
                "impact": "High",
                "family": "labor",
                "economic_sign": 1.0,
                "actual": 250.0,
                "estimate": 200.0,
                "previous": 190.0,
                "unit": "K",
                "surprise": 50.0,
                "surprise_z": z_nfp,
                "surprise_z_raw": z_nfp,
            }
        )
    return {
        "session": "2024-04-10",
        "available_at": "2024-04-10T12:30:00Z",
        "primary_family": "inflation",
        "items": items,
        "spy_gap_bucket": "down_big",
        "tlt_gap_bucket": "down",
        "spy_day_vol_bucket": "high",
        "features": {
            "et_clock": "08:30",
            "weekday": "Wed",
            "inf_z": z_cpi,
            "lab_z": z_nfp,
            "gro_z": 0.0,
            "hou_z": 0.0,
            "vix_close": 14.98,
            "vix_pctile_252d": 0.43,
            "tnx_close": 4.37,
            "tnx_chg_20d_bps": 21.4,
            "spy_tlt_corr_60d": 0.412,
            "prior_cpi_yoy": 3.2,
            "spy_ret_1d": 0.0014,
            "spy_ret_20d": 0.0185,
            "spy_gk_rv_5d": 0.00612,
            "spy_gk_rv_20d": 0.00548,
        },
    }


class AuditMaskingTests(unittest.TestCase):
    def test_nodate_and_zonly_strip_dates_and_levels(self) -> None:
        r = _fake_row(1.5, 1.2)
        nd = format_nodate_user_text(r, z_only=False)
        self.assertNotIn("2024", nd)
        self.assertNotIn("(Mar)", nd)
        self.assertNotIn("(Mar/24)", nd)
        self.assertIn("actual=3.5%", nd)
        self.assertIn("08:30 ET, Wed (date masked)", nd)

        zo = format_nodate_user_text(r, z_only=True)
        self.assertNotIn("2024", zo)
        self.assertNotIn("actual=", zo)
        self.assertNotIn("3.5%", zo)
        self.assertNotIn("4.37", zo)
        self.assertIn("surprise_z=+1.5", zo)
        self.assertIn("VIX~14", zo)

    def test_counterfactual_flip_negates_surprises_and_detects_sensitivity(self) -> None:
        r = _fake_row(2.0)
        rf = flip_row_surprises(r)
        self.assertAlmostEqual(rf["items"][0]["actual"], 3.3, places=6)
        self.assertAlmostEqual(rf["items"][0]["surprise"], -0.1, places=6)
        self.assertAlmostEqual(rf["items"][0]["surprise_z"], -2.0, places=6)
        self.assertAlmostEqual(rf["features"]["inf_z"], -2.0, places=6)
        # Original row must remain unmutated.
        self.assertAlmostEqual(r["items"][0]["actual"], 3.5, places=6)

        centroids = {
            "spy_gap": {"down_big": -0.01, "down": -0.004, "flat": 0.0, "up": 0.004, "up_big": 0.01},
            "tlt_gap": {"down_big": -0.01, "down": -0.004, "flat": 0.0, "up": 0.004, "up_big": 0.01},
        }
        orig_e = [
            {
                "lp_spy_gap": {"down_big": -0.2, "down": -1.5, "flat": -3.0, "up": -4.0, "up_big": -5.0},
                "lp_tlt_gap": {"down_big": -0.2, "down": -1.5, "flat": -3.0, "up": -4.0, "up_big": -5.0},
            }
        ]
        flip_e = [
            {
                "lp_spy_gap": {"down_big": -5.0, "down": -4.0, "flat": -3.0, "up": -1.5, "up_big": -0.2},
                "lp_tlt_gap": {"down_big": -5.0, "down": -4.0, "flat": -3.0, "up": -1.5, "up_big": -0.2},
            }
        ]
        cf = summarize_counterfactual_flip([r], orig_e, flip_e, centroids)
        self.assertEqual(cf["tlt_gap"]["sign_flip_rate"], 1.0)
        self.assertEqual(cf["tlt_gap"]["macro_direction_consistency"], 1.0)
        self.assertGreater(cf["tlt_gap"]["mean_abs_delta_bps"], 100.0)

    def test_qwen35_prefix_matches_sft(self) -> None:
        from tml_renderers import chat, tinker as tml_tinker

        r, fam = make_renderer("Qwen/Qwen3.5-9B")
        u = chat.OpenAIMessage.from_openai_chat_dict({"role": "user", "content": "Test prompt."})
        a = chat.OpenAIMessage.from_openai_chat_dict({"role": "assistant", "content": "gap: flat"})
        sft_ids = tml_tinker.training_example_to_tinker_model_input_and_weights(r.render_for_sft([u, a])[0])[0].to_ints()
        spans, _ = r.render_for_completion([u])
        comp_ids = assistant_text_prefix_ids(r, fam, tml_tinker.token_spans_to_tinker_model_input(spans).to_ints())
        self.assertEqual(sft_ids[: len(comp_ids)], comp_ids)

    def test_fit_temperature_wide_handles_overconfident_logits(self) -> None:
        # True calibrated distribution is near [0.1, 0.2, 0.4, 0.2, 0.1], inflated by 10x in logit space.
        base_p = [0.1, 0.2, 0.4, 0.2, 0.1]
        sharp_lp = {b: 10.0 * math.log(p) for b, p in zip(MOVE_BUCKETS, base_p)}
        y_true = (
            ["down_big"] * 10 + ["down"] * 20 + ["flat"] * 40 + ["up"] * 20 + ["up_big"] * 10
        )
        t_hat = fit_temperature_wide([sharp_lp] * len(y_true), y_true, MOVE_BUCKETS, max_temp=25.0)
        self.assertAlmostEqual(t_hat, 10.0, delta=0.15)


class PostTrainLossTests(unittest.TestCase):
    def test_differentiable_rps_matches_reference_and_gradcheck(self) -> None:
        logits = torch.tensor([0.3, -0.4, 0.9, 0.1, -0.8], dtype=torch.float64, requires_grad=True)
        for y_idx, b in enumerate(MOVE_BUCKETS):
            val = differentiable_rps(logits, y_idx)
            probs = torch.softmax(logits.detach(), dim=0).tolist()
            ref = ranked_probability_score([b], [dict(zip(MOVE_BUCKETS, probs))], MOVE_BUCKETS)
            self.assertAlmostEqual(float(val.item()), float(ref), places=10)
            self.assertTrue(torch.autograd.gradcheck(lambda x: differentiable_rps(x, y_idx), (logits,), eps=1e-6))

        # Strictly proper: expected RPS is minimized at true probability vector p*.
        p_true = torch.tensor([0.1, 0.2, 0.4, 0.2, 0.1], dtype=torch.float64)
        l_true = torch.log(p_true)
        l_wrong = torch.log(torch.tensor([0.05, 0.1, 0.25, 0.35, 0.25], dtype=torch.float64))
        er_true = sum(float(p_true[k]) * float(differentiable_rps(l_true, k)) for k in range(5))
        er_wrong = sum(float(p_true[k]) * float(differentiable_rps(l_wrong, k)) for k in range(5))
        self.assertLess(er_true, er_wrong)

    def test_kl_and_batch_loss_format_anchor(self) -> None:
        p = torch.tensor([0.1, 0.2, 0.4, 0.2, 0.1])
        logits = torch.log(p)
        self.assertAlmostEqual(float(reverse_kl_from_logits(logits, p).item()), 0.0, places=6)
        self.assertGreater(float(reverse_kl_from_logits(logits + torch.tensor([1.0, 0.0, 0.0, 0.0, -1.0]), p).item()), 0.0)
        ce_self = float(forward_kl_ce_from_logits(logits, p).item())
        ce_other = float(forward_kl_ce_from_logits(torch.zeros(5), p).item())
        self.assertLess(ce_self, ce_other)

        # Fake 13-datum group to test compute_rps_kl_batch_loss shift-invariance of RPS & non-zero fmt grad.
        class _FakeTensor:
            def __init__(self, d):
                self.data = d

        class _FakeDatum:
            def __init__(self, w):
                self.loss_fn_inputs = {"weights": _FakeTensor(w)}

        datums = [_FakeDatum([0.0, 1.0, 1.0]) for _ in range(13)]
        lps = [torch.tensor([0.0, -1.2, -0.8], dtype=torch.float32, requires_grad=True) for _ in range(13)]
        meta = [
            {
                "y_spy": 2,
                "y_tlt": 1,
                "y_vol": 1,
                "ref_spy": p,
                "ref_tlt": p,
                "ref_vol": torch.tensor([0.3, 0.4, 0.3]),
                "tgt_spy": p,
                "tgt_tlt": p,
                "tgt_vol": torch.tensor([0.3, 0.4, 0.3]),
            }
        ]
        loss, metrics = compute_rps_kl_batch_loss(datums, lps, meta, w_rps=1.0, w_kl_ref=0.1, w_distill=0.2, w_fmt=0.05)
        loss.backward()
        self.assertGreater(metrics["fmt_pen"], 0.0)
        # Sum of gradients over the 5 SPY candidates equals -w_fmt (pushes total valid mass up uniformly!).
        spy_grad_sum = sum(float(lps[k].grad[1].item()) for k in range(5))
        self.assertAlmostEqual(spy_grad_sum, -0.05, places=5)

    def test_cot_mask_ignores_colons_inside_thinking_and_stays_prefix_free(self) -> None:
        r, fam = make_renderer("thinkingmachines/Inkling-2-Mini")
        think = "Key drivers: CPI hotter than consensus (z=+1.5). Regime: corr60d>0, VIX: 15."
        d_up, lm_up, _, _ = build_cot_sft_datum(
            "Macro print.", think, "gap_direction: up\ngap: up\ntlt_direction: down\ntlt_gap: down\nday_vol: high", r, fam
        )
        d_big, lm_big, _, _ = build_cot_sft_datum(
            "Macro print.", think, "gap_direction: up\ngap: up_big\ntlt_direction: down\ntlt_gap: down\nday_vol: high", r, fam
        )
        t_up = d_up.loss_fn_inputs["target_tokens"].data
        w_up = d_up.loss_fn_inputs["weights"].data
        t_big = d_big.loss_fn_inputs["target_tokens"].data
        w_big = d_big.loss_fn_inputs["weights"].data
        # No label mask inside thinking region!
        id_text = int(r.tokenizer.encode_special("content_text"))
        last_text_pos = max(i for i, tid in enumerate(t_up) if tid == id_text)
        self.assertEqual(sum(lm_up[: last_text_pos + 1]), 0.0)
        self.assertGreater(sum(lm_up[last_text_pos + 1 :]), 0.0)
        # Prefix-free equality at up vs up_big branch token!
        branch = next(i for i, (a, b) in enumerate(zip(t_up, t_big)) if a != b)
        self.assertAlmostEqual(w_up[branch], w_big[branch], places=6)

    def test_prob_rl_parser_and_rewards(self) -> None:
        txt = (
            "<|content_thinking|>Hot CPI means downside risk.<|end_message|>"
            "spy_probs: 0.20, 0.35, 0.25, 0.15, 0.05\n"
            "tlt_probs: 0.25, 0.40, 0.20, 0.10, 0.05\n"
            "vol_probs: 0.10, 0.30, 0.60"
        )
        parsed = parse_prob_rl_response(txt)
        self.assertIsNotNone(parsed)
        self.assertAlmostEqual(sum(parsed["spy"].values()), 1.0, places=6)
        self.assertAlmostEqual(sum(parsed["vol"].values()), 1.0, places=6)
        r = _fake_row()
        rew_good = explicit_prob_rps_reward(parsed, r)
        bad_txt = "spy_probs: 0.01,0.04,0.10,0.35,0.50\ntlt_probs: 0.01,0.04,0.10,0.35,0.50\nvol_probs: 0.80,0.15,0.05"
        rew_bad = explicit_prob_rps_reward(parse_prob_rl_response(bad_txt), r)
        self.assertGreater(rew_good, rew_bad)
        self.assertEqual(explicit_prob_rps_reward(None, r), -0.5)
        self.assertIsNone(parse_prob_rl_response("spy_probs: 0.5,0.5,0.5,0.5,0.5\ntlt_probs: 0.2,0.2,0.2,0.2,0.2\nvol_probs: 0.3,0.3,0.4"))
        self.assertIsNone(parse_prob_rl_response("spy_probs: -0.1,0.3,0.3,0.3,0.2\ntlt_probs: 0.2,0.2,0.2,0.2,0.2\nvol_probs: 0.3,0.3,0.4"))

        d_exact = discrete_ordinal_reward(
            {"gap_direction": "down", "gap": "down_big", "tlt_direction": "down", "tlt_gap": "down", "day_vol": "high"}, r
        )
        d_opp = discrete_ordinal_reward(
            {"gap_direction": "up", "gap": "up_big", "tlt_direction": "up", "tlt_gap": "up_big", "day_vol": "low"}, r
        )
        self.assertAlmostEqual(d_exact, 1.0, places=6)
        self.assertLess(d_opp, 0.2)
        self.assertEqual(discrete_ordinal_reward(None, r), -0.5)

    def test_ordinal_gaussian_target_and_causal_bayes_targets(self) -> None:
        g = ordinal_gaussian_target(2, 5, 0.8)
        self.assertAlmostEqual(sum(g), 1.0, places=8)
        self.assertAlmostEqual(g[0], g[4], places=8)
        self.assertGreater(g[2], g[1])

        rng = np.random.default_rng(7)
        rows = []
        for yr, cnt in ((2016, 45), (2017, 45), (2018, 15)):
            for k in range(cnt):
                z = float(rng.normal(0.0, 1.0))
                gk = float(math.exp(-5.0 + 0.2 * math.sin(k)))
                rows.append(
                    {
                        "session": f"{yr}-{(k % 11) + 1:02d}-{(k % 27) + 1:02d}",
                        "burn_in": False,
                        "items": [{"event_key": "Inflation Rate YoY", "family": "inflation", "impact": "High", "economic_sign": 1.0, "surprise_z": z}],
                        "features": {
                            "inf_z": z, "lab_z": 0.0, "gro_z": 0.0, "hou_z": 0.0,
                            "vix_daily_sigma": 0.01, "tlt_rv_20d": 0.008,
                            "spy_gk_rv_1d": gk, "spy_gk_rv_5d": gk, "spy_gk_rv_20d": gk,
                            "vix_close": 16.0, "vvix_close": 90.0, "vix_chg_5d": 0.0, "spy_ret_1d": 0.0,
                        },
                        "spy_gap_excess": -0.002 * z + float(rng.normal(0.0, 0.004)),
                        "tlt_gap_excess": -0.003 * z + float(rng.normal(0.0, 0.004)),
                        "spy_day_gk_rv": gk,
                        "spy_day_vol_bucket": "mid",
                    }
                )
        rows_b = copy.deepcopy(rows)
        for r in rows_b:
            if r["session"].startswith("2018-"):
                r["spy_gap_excess"] = 50.0
                r["tlt_gap_excess"] = -50.0
        th = {"flat": 0.001, "big": 0.005}
        vt = {"low": 0.004, "high": 0.008}
        ta = compute_causal_bayes_targets(rows, th, th, vt, "2018-01-01")
        tb = compute_causal_bayes_targets(rows_b, th, th, vt, "2018-01-01")
        for r in rows:
            if r["session"] < "2018-01-01":
                self.assertEqual(ta[r["session"]], tb[r["session"]])


class FinancialJuiceParserTests(unittest.TestCase):
    def test_parse_variants_and_unit_alignment(self) -> None:
        p1 = parse_financialjuice_line("US CPI YoY (Nov) Actual 2.9% (Forecast 2.7%, Previous 2.6%)")
        self.assertIsNotNone(p1)
        self.assertEqual(p1["event_key"], "Inflation Rate YoY")
        self.assertEqual(p1["family"], "inflation")
        self.assertAlmostEqual(p1["surprise"], 0.2, places=6)
        self.assertEqual(p1["unit"], "%")

        p2 = parse_financialjuice_line("US Nonfarm Payrolls (Nov) Actual 227K (Forecast 200K, Previous 12K, Revised 36K)")
        self.assertIsNotNone(p2)
        self.assertEqual(p2["event_key"], "Non Farm Payrolls")
        self.assertEqual(p2["previous"], 36.0)
        self.assertEqual(p2["previous_unrevised"], 12.0)
        self.assertAlmostEqual(p2["surprise"], 27.0, places=6)

        # Mixed M and K unit alignment (1.1M -> 1100K vs 900K -> +200K)
        p3 = parse_financialjuice_line("US Initial Jobless Claims Actual 1.1M (Forecast 900K, Previous 850K)")
        self.assertIsNotNone(p3)
        self.assertEqual(p3["unit"], "K")
        self.assertAlmostEqual(p3["surprise"], 200.0, places=6)
        self.assertEqual(p3["economic_sign"], -1.0)

        # Unparseable / missing forecast edge cases
        p4 = parse_financialjuice_line("US Retail Sales MoM Actual 0.4% (Forecast -, Previous 0.1%)")
        self.assertIsNotNone(p4)
        self.assertIsNone(p4["surprise"])
        self.assertIsNone(parse_financialjuice_line("Fed Chair speaks at conference"))
        self.assertIsNone(parse_financialjuice_line(""))
        self.assertEqual(canonicalize_fj_event("U.S. Core PCE MoM (Prelim)"), "Core PCE Price Index MoM")

    def test_rss_xml_filters_non_us(self) -> None:
        xml = """<?xml version="1.0" encoding="UTF-8"?>
        <rss version="2.0"><channel>
          <item><title>US Core CPI MoM Actual 0.4% (Forecast 0.3%, Previous 0.3%)</title><pubDate>Wed, 10 Apr 2024 12:30:00 GMT</pubDate></item>
          <item><title>UK CPI YoY Actual 3.2% (Forecast 3.1%, Previous 3.4%)</title><pubDate>Wed, 10 Apr 2024 06:00:00 GMT</pubDate></item>
          <item><title>US Oil Inventories commentary only</title></item>
        </channel></rss>"""
        items = parse_financialjuice_rss_xml(xml)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["event_key"], "Core Inflation Rate MoM")

    def test_mixed_unit_revised_colons_commas_aliases_and_rss_cluster(self) -> None:
        # Mixed M + K across Actual/Forecast/Previous/Revised must align all 4 values to K!
        p_mix = parse_financialjuice_line(
            "US Initial Jobless Claims Actual 1.1M (Forecast 1.0M, Previous 0.9M, Revised 950K)"
        )
        self.assertIsNotNone(p_mix)
        self.assertEqual(p_mix["unit"], "K")
        self.assertAlmostEqual(p_mix["actual"], 1100.0, places=6)
        self.assertAlmostEqual(p_mix["estimate"], 1000.0, places=6)
        self.assertAlmostEqual(p_mix["previous"], 950.0, places=6)
        self.assertAlmostEqual(p_mix["previous_unrevised"], 900.0, places=6)
        self.assertAlmostEqual(p_mix["surprise"], 100.0, places=6)

        # Colons, thousands commas, currency sign, and "Revised from" vs "Revised to"
        p_col = parse_financialjuice_line("US CPI YoY Actual: 2.9% (Forecast: 2.7%, Previous: 2.6%)")
        self.assertIsNotNone(p_col)
        self.assertAlmostEqual(p_col["surprise"], 0.2, places=6)

        p_com = parse_financialjuice_line("US Nonfarm Payrolls Actual 1,250K (Forecast 900K, Previous 850K)")
        self.assertIsNotNone(p_com)
        self.assertAlmostEqual(p_com["actual"], 1250.0, places=6)
        self.assertAlmostEqual(p_com["surprise"], 350.0, places=6)

        p_from = parse_financialjuice_line(
            "US Nonfarm Payrolls Actual 227K (Forecast 200K, Previous 36K, Revised from 12K)"
        )
        self.assertIsNotNone(p_from)
        self.assertAlmostEqual(p_from["previous"], 36.0, places=6)
        self.assertAlmostEqual(p_from["previous_unrevised"], 12.0, places=6)

        p_to = parse_financialjuice_line(
            "US Nonfarm Payrolls Actual 227K (Forecast 200K, Previous 12K, Revised to 36K)"
        )
        self.assertIsNotNone(p_to)
        self.assertAlmostEqual(p_to["previous"], 36.0, places=6)
        self.assertAlmostEqual(p_to["previous_unrevised"], 12.0, places=6)

        p_tb = parse_financialjuice_line("US Trade Balance Actual -$70.5B (Forecast -$72.0B, Previous -$68.1B)")
        self.assertIsNotNone(p_tb)
        self.assertEqual(p_tb["event_key"], "Balance of Trade")
        self.assertAlmostEqual(p_tb["surprise"], 1.5, places=6)

        # Canonical FMP event_key aliases matching train.jsonl
        self.assertEqual(canonicalize_fj_event("US PPI MoM"), "Producer Price Index MoM")
        self.assertEqual(canonicalize_fj_event("US Durable Goods Ex Transport MoM"), "Durable Goods Orders Ex Transp MoM")

        # Unit-aligned historical surprise stats (if train.jsonl exists locally)
        stats, umap = load_historical_surprise_stats_with_units()
        if "Housing Starts" in stats:
            self.assertEqual(umap["Housing Starts"], "M")
            self.assertLess(stats["Housing Starts"][1], 0.5)  # not corrupted to 16.75 by 3 K rows!
            self.assertIn("Producer Price Index MoM", stats)
            r_m = build_demo_row(
                [parse_financialjuice_line("US Housing Starts Actual 1.35M (Forecast 1.30M, Previous 1.28M)")],
                stats,
                unit_map=umap,
            )
            r_k = build_demo_row(
                [parse_financialjuice_line("US Housing Starts Actual 1350K (Forecast 1300K, Previous 1280K)")],
                stats,
                unit_map=umap,
            )
            self.assertAlmostEqual(r_m["items"][0]["surprise_z"], r_k["items"][0]["surprise_z"], places=6)
            self.assertEqual(r_k["items"][0]["unit"], "M")

        # FAMILY_PRIORITY chooses inflation over growth_activity regardless of argument order
        r_pri = build_demo_row(
            [
                parse_financialjuice_line("US Retail Sales MoM Actual 0.4% (Forecast 0.2%, Previous 0.1%)"),
                parse_financialjuice_line("US CPI YoY Actual 2.9% (Forecast 2.7%, Previous 2.6%)"),
            ],
            stats,
            unit_map=umap,
        )
        self.assertEqual(r_pri["primary_family"], "inflation")

        # RSS latest-cluster filtering avoids bundling different release days together
        xml_multi = """<?xml version="1.0" encoding="UTF-8"?>
        <rss version="2.0"><channel>
          <item><title>US CPI YoY Actual 2.9% (Forecast 2.7%, Previous 2.6%)</title><pubDate>Wed, 10 Apr 2024 12:30:00 GMT</pubDate></item>
          <item><title>US Core CPI MoM Actual 0.4% (Forecast 0.3%, Previous 0.3%)</title><pubDate>Wed, 10 Apr 2024 12:30:30 GMT</pubDate></item>
          <item><title>US Initial Jobless Claims Actual 215K (Forecast 220K, Previous 222K)</title><pubDate>Thu, 04 Apr 2024 12:30:00 GMT</pubDate></item>
        </channel></rss>"""
        all_it = parse_financialjuice_rss_xml(xml_multi)
        self.assertEqual(len(all_it), 3)
        latest = select_latest_rss_cluster(all_it)
        self.assertEqual(len(latest), 2)


class RobustnessRegressionTests(unittest.TestCase):
    def test_cot_closing_token_undiluted_and_qwen35_think_masked(self) -> None:
        long_think = "Key drivers: CPI hotter than consensus (z=+1.5). " * 12
        asst = "gap_direction: down\ngap: down_big\ntlt_direction: down\ntlt_gap: down\nday_vol: high"
        norm_denom = 15.75
        scale = 1.0 / norm_denom

        # 1) Inkling2: closing <|end_message|> of <|content_thinking|> must have full think_close_weight=1.0!
        r_ink, fam_ink = make_renderer("thinkingmachines/Inkling-2-Mini")
        d_ink, lm_ink, _, _ = build_cot_sft_datum(
            "Macro print.", long_think, asst, r_ink, fam_ink, think_weight_total=1.0, think_close_weight=1.0, think_min_tok_weight=0.15, norm_denom=norm_denom
        )
        t_ink = list(d_ink.loss_fn_inputs["target_tokens"].data)
        w_ink = list(d_ink.loss_fn_inputs["weights"].data)
        id_end = int(r_ink.tokenizer.encode_special("end_message"))
        id_text = int(r_ink.tokenizer.encode_special("content_text"))
        text_pos = max(i for i, tid in enumerate(t_ink) if tid == id_text)
        think_end_pos = max(i for i in range(text_pos) if t_ink[i] == id_end)
        self.assertAlmostEqual(w_ink[think_end_pos], scale, places=6)
        self.assertEqual(sum(lm_ink[: text_pos + 1]), 0.0)
        # Interior thinking token obeys think_min_tok_weight floor instead of starving to ~0.008.
        self.assertAlmostEqual(w_ink[think_end_pos - 1], 0.15 * scale, places=6)

        # 2) Qwen3.5 (thinking enabled): <think> has bw=0, yet interior thinking MUST be masked & colons ignored!
        r_qw, fam_qw = make_renderer("Qwen/Qwen3.5-9B", disable_thinking_qwen=False)
        d_qw, lm_qw, _, _ = build_cot_sft_datum(
            "Macro print.", "CPI: z=+1.5. Regime: hot.", asst, r_qw, fam_qw, think_close_weight=1.0, think_min_tok_weight=0.15, norm_denom=norm_denom
        )
        t_qw = list(d_qw.loss_fn_inputs["target_tokens"].data)
        w_qw = list(d_qw.loss_fn_inputs["weights"].data)
        close_pos = next(i for i, tid in enumerate(t_qw) if "</think>" in r_qw.tokenizer.decode([tid]))
        self.assertEqual(sum(lm_qw[: close_pos + 1]), 0.0)
        self.assertGreater(sum(lm_qw[close_pos + 1 :]), 0.0)
        self.assertAlmostEqual(w_qw[close_pos], scale, places=6)
        self.assertAlmostEqual(w_qw[close_pos - 1], 0.15 * scale, places=6)

        # Verify cot_token_masks returns non-empty body & close masks for Qwen3.5
        from tml_renderers import chat, tinker as tml_tinker
        ex = r_qw.render_for_sft([
            chat.OpenAIMessage.from_openai_chat_dict({"role": "user", "content": "x"}),
            chat.OpenAIMessage.from_openai_chat_dict({"role": "assistant", "reasoning_content": "a: b", "content": asst}),
        ])[0]
        mi, rw = tml_tinker.training_example_to_tinker_model_input_and_weights(ex)
        tb, tc, lm = cot_token_masks(mi.to_ints(), [float(x) for x in rw], r_qw.tokenizer, family="qwen35")
        self.assertGreater(sum(tb), 0.0)
        self.assertEqual(sum(tc), 1.0)
        self.assertGreater(sum(lm), 0.0)

    def test_parsers_reject_unclosed_thinking_and_trailing_garbage(self) -> None:
        unclosed_5 = (
            "<|content_thinking|>Draft:\n"
            "gap_direction: up\ngap: up\ntlt_direction: down\ntlt_gap: down\nday_vol: mid\nwait..."
        )
        self.assertIsNone(parse_macro_v3_response(unclosed_5))
        unclosed_q5 = "<think>\ngap_direction: up\ngap: up\ntlt_direction: down\ntlt_gap: down\nday_vol: mid\n"
        self.assertIsNone(parse_macro_v3_response(unclosed_q5))

        unclosed_p = (
            "<|content_thinking|>\n"
            "spy_probs: 0.2,0.2,0.2,0.2,0.2\ntlt_probs: 0.2,0.2,0.2,0.2,0.2\nvol_probs: 0.3,0.4,0.3"
        )
        self.assertIsNone(parse_prob_rl_response(unclosed_p))
        unclosed_qp = "<think>\nspy_probs: 0.2,0.2,0.2,0.2,0.2\ntlt_probs: 0.2,0.2,0.2,0.2,0.2\nvol_probs: 0.3,0.4,0.3"
        self.assertIsNone(parse_prob_rl_response(unclosed_qp))

        trailing_neg = "spy_probs: 0.2, 0.2, 0.2, 0.2, 0.2, -0.5\ntlt_probs: 0.2,0.2,0.2,0.2,0.2\nvol_probs: 0.3,0.4,0.3"
        self.assertIsNone(parse_prob_rl_response(trailing_neg))
        dup_bad = "spy_probs: 0.2,0.2,0.2,0.2,0.2\nspy_probs: -0.1,0.3,0.3,0.3,0.2\ntlt_probs: 0.2,0.2,0.2,0.2,0.2\nvol_probs: 0.3,0.4,0.3"
        self.assertIsNone(parse_prob_rl_response(dup_bad))

    def test_retry_rpc_fails_fast_on_user_and_4xx_errors(self) -> None:
        user_err = tinker.RequestFailedError("bad keys", "r1", tinker.types.RequestErrorCategory.User)
        srv_err = tinker.RequestFailedError("boom", "r2", tinker.types.RequestErrorCategory.Server)
        req = httpx.Request("POST", "https://example.invalid")
        bad_req = tinker.BadRequestError("bad", response=httpx.Response(400, request=req), body=None)
        billing_err = tinker.BillingError("no funds", response=httpx.Response(402, request=req), body=None)
        rate_err = tinker.RateLimitError("slow down", response=httpx.Response(429, request=req), body=None)
        int_err = tinker.InternalServerError("500", response=httpx.Response(500, request=req), body=None)

        self.assertFalse(_is_retryable_rpc_error(user_err))
        self.assertFalse(_is_retryable_rpc_error(bad_req))
        self.assertFalse(_is_retryable_rpc_error(billing_err))
        self.assertFalse(_is_retryable_rpc_error(ValueError("bad")))
        self.assertTrue(_is_retryable_rpc_error(srv_err))
        self.assertTrue(_is_retryable_rpc_error(rate_err))
        self.assertTrue(_is_retryable_rpc_error(int_err))

        calls = 0

        async def _fail_user():
            nonlocal calls
            calls += 1
            raise user_err

        with self.assertRaises(tinker.RequestFailedError):
            asyncio.run(_retry_rpc(_fail_user, attempts=5))
        self.assertEqual(calls, 1)

    def test_v3_bayes_zonly_mode_strips_levels_and_keeps_prior(self) -> None:
        self.assertIn("v3_bayes_zonly", SUPPORTED_PROMPT_MODES)
        from news_impact.train_macro_v3 import V3_DIR
        if (V3_DIR / "train.jsonl").exists():
            b = load_extended_macro_v3_split("dev_2024_2025", "v3_bayes_zonly", also_eval_val2026=False)
            dev_rows = b["eval_sets"]["dev_2024_2025"]
            self.assertEqual(len(dev_rows), 142)
            for r in dev_rows:
                txt = r["messages"][0]["content"]
                self.assertNotIn("actual=", txt)
                self.assertIn("surprise_z=", txt)
                self.assertIn("Causal Bayesian econ prior (SPY gap):", txt)
                self.assertIn("(date masked)", txt)

    def test_sealed_test_requires_opt_in_and_leak_validator(self) -> None:
        from pathlib import Path
        import subprocess
        import sys
        from scripts.eval_sealed_test_v3 import find_prompt_date_leaks

        repo_root = Path(__file__).resolve().parents[1]
        proc = subprocess.run(
            [sys.executable, "scripts/eval_sealed_test_v3.py"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("--confirm-sealed-test", proc.stderr + proc.stdout)

        bad_cases = [
            "Available at (UTC): 2026-07-10 12:30:00 (Jul)",
            "Nonfarm Payrolls on 2026-07-10 beat.",
            "CPI (Jul) actual=3.0%",
            "GDP (Q3) actual=2.8%",
            "Jobless claims 07/10/2026.",
        ]
        for txt in bad_cases:
            self.assertGreater(len(find_prompt_date_leaks([txt])), 0, msg=f"Missed leak in: {txt}")

        r = _fake_row(1.2, -0.8)
        r["items"].append(
            {
                "event": "Building Permits",
                "event_key": "Building Permits",
                "impact": "Medium",
                "family": "housing",
                "economic_sign": 1.0,
                "actual": 2000,
                "estimate": 1950,
                "previous": 1900,
                "unit": "K",
                "surprise": 50.0,
                "surprise_z": 0.4,
            }
        )
        nd = format_nodate_user_text(r, z_only=False)
        zo = format_nodate_user_text(r, z_only=True)
        self.assertEqual(find_prompt_date_leaks([nd, zo]), [])

    def test_mde_power_table_rejects_unsupported_alpha_power(self) -> None:
        from news_impact.bayes_macro import mde_power_table

        rows = mde_power_table(ns=(50, 142))
        self.assertEqual([r["n"] for r in rows], [50, 142])
        with self.assertRaises(ValueError):
            mde_power_table(alpha=0.01)
        with self.assertRaises(ValueError):
            mde_power_table(power=0.90)

    def test_frozen_slate_has_no_hardcoded_checkpoint_uris(self) -> None:
        from scripts.eval_sealed_test_v3 import FROZEN_SLATE

        for spec in FROZEN_SLATE:
            for val in spec.values():
                self.assertNotIn("tinker://", str(val))


if __name__ == "__main__":
    unittest.main()

"""Unit tests for baseline models, metrics, parsing, and token/cost estimates."""

from __future__ import annotations

import unittest

from news_impact.baselines import (
    DEFAULT_MODEL_ID,
    MOVE_BUCKETS,
    NEG_WORDS,
    POS_WORDS,
    SentimentBaseline,
    SurpriseOnlyBaseline,
    average_ranks,
    cluster_weights,
    direction_accuracy_non_flat,
    estimate_eval_tokens,
    headline_sentiment,
    macro_f1,
    parse_model_response,
    spearman_rank_corr,
    volatility_calibration,
)


class MetricTests(unittest.TestCase):
    def test_spearman_exact_ties_and_constant(self) -> None:
        self.assertAlmostEqual(spearman_rank_corr([1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]), 1.0)
        self.assertAlmostEqual(spearman_rank_corr([1.0, 2.0, 3.0, 4.0], [40.0, 30.0, 20.0, 10.0]), -1.0)
        self.assertEqual(average_ranks([10.0, 20.0, 20.0, 30.0]), [1.0, 2.5, 2.5, 4.0])
        # Ties on predicted values still yield well-defined rank correlation.
        corr = spearman_rank_corr([0.0, 1.0, 1.0, 2.0], [-0.01, 0.01, 0.02, 0.03])
        self.assertIsNotNone(corr)
        assert corr is not None
        self.assertGreater(corr, 0.9)
        self.assertIsNone(spearman_rank_corr([0.0, 0.0, 0.0], [1.0, 2.0, 3.0]))

    def test_macro_f1_perfect_and_all_flat(self) -> None:
        truth = list(MOVE_BUCKETS)
        self.assertAlmostEqual(macro_f1(truth, truth, MOVE_BUCKETS), 1.0)
        all_flat = ["flat"] * len(truth)
        self.assertAlmostEqual(macro_f1(truth, all_flat, MOVE_BUCKETS), 1.0 / 15.0)

    def test_direction_accuracy_excludes_true_flat_and_penalizes_flat_pred(self) -> None:
        truth = ["flat", "up", "up_big", "down", "down_big"]
        no_move = ["flat"] * 5
        res_none = direction_accuracy_non_flat(truth, no_move)
        self.assertEqual(res_none["n_non_flat"], 4)
        self.assertEqual(res_none["n_pred_non_flat"], 0)
        self.assertAlmostEqual(res_none["accuracy"], 0.0)
        self.assertIsNone(res_none["accuracy_when_called"])

        # True "flat" is ignored; 2 of 4 non-flat called (1 right, 1 wrong), 2 missed as flat.
        preds = ["up", "up", "down", "flat", "flat"]
        res = direction_accuracy_non_flat(truth, preds)
        self.assertAlmostEqual(res["accuracy"], 0.25)
        self.assertEqual(res["n_pred_non_flat"], 2)
        self.assertAlmostEqual(res["accuracy_when_called"], 0.5)

    def test_volatility_calibration_brier_and_monotonicity(self) -> None:
        y_true = ["low", "mid", "high"]
        rv = [0.001, 0.002, 0.003]
        perfect = volatility_calibration(y_true, y_true, rv)
        self.assertAlmostEqual(perfect["brier"], 0.0)
        self.assertTrue(perfect["monotone"])

        uniform = [{"low": 1 / 3, "mid": 1 / 3, "high": 1 / 3} for _ in y_true]
        unif_res = volatility_calibration(y_true, ["mid"] * 3, rv, vol_probs=uniform)
        self.assertAlmostEqual(unif_res["brier"], 2.0 / 3.0)
        self.assertIsNone(unif_res["monotone"])

        inverted = volatility_calibration(y_true, ["high", "mid", "low"], rv)
        self.assertFalse(inverted["monotone"])

    def test_cluster_weights_equalize_simultaneous_releases(self) -> None:
        rows = [
            {"cluster_id": 10},
            {"cluster_id": 10},
            {"cluster_id": 10},
            {"cluster_id": 10},
            {"cluster_id": 20},
        ]
        wts = cluster_weights(rows)
        self.assertEqual(wts[:4], [0.25, 0.25, 0.25, 0.25])
        self.assertEqual(wts[4], 1.0)
        self.assertAlmostEqual(sum(wts[:4]), wts[4])


class BaselineModelTests(unittest.TestCase):
    def test_sentiment_lexicon_disjoint_and_directional(self) -> None:
        self.assertTrue(POS_WORDS.isdisjoint(NEG_WORDS))
        self.assertGreater(headline_sentiment("Stocks surge and rally on strong earnings beat"), 0.0)
        self.assertLess(headline_sentiment("Market plunges on recession fears and weak guidance"), 0.0)
        self.assertEqual(headline_sentiment("Treasury releases quarterly auction schedule"), 0.0)

        train = [
            {"title": "Stocks rally strong", "vol_bucket": "high"},
            {"title": "Stocks surge strong", "vol_bucket": "high"},
            {"title": "Quiet update", "vol_bucket": "low"},
        ]
        model = SentimentBaseline().fit(train, "rth")
        preds, meta = model.predict([{"title": "Stocks plunge on weak demand"}, {"title": "Auction notice"}])
        self.assertEqual(preds[0]["bucket_30"], "down_big")
        self.assertEqual(preds[1]["bucket_30"], "flat")
        self.assertAlmostEqual(meta["non_neutral_coverage"], 0.5)

    def test_surprise_only_fits_signed_slope_on_train_only(self) -> None:
        train = [
            {"scheduled": True, "event": "CPI (Jan)", "event_key": "CPI", "surprise_z": -1.0, "excess_30": 0.005, "excess_5": 0.002, "excess_60": 0.006, "gap_excess": 0.008, "vol_bucket": "mid"},
            {"scheduled": True, "event": "CPI (Feb)", "event_key": "CPI", "surprise_z": 1.0, "excess_30": -0.005, "excess_5": -0.002, "excess_60": -0.006, "gap_excess": -0.008, "vol_bucket": "mid"},
            {"scheduled": True, "event": "CPI (Mar)", "event_key": "CPI", "surprise_z": 2.0, "excess_30": -0.010, "excess_5": -0.004, "excess_60": -0.012, "gap_excess": -0.016, "vol_bucket": "high"},
            {"scheduled": True, "event": "Retail Sales (Jan)", "event_key": "Retail Sales", "surprise_z": -1.0, "excess_30": -0.004, "excess_5": -0.002, "excess_60": -0.005, "gap_excess": -0.006, "vol_bucket": "low"},
            {"scheduled": True, "event": "Retail Sales (Feb)", "event_key": "Retail Sales", "surprise_z": 1.0, "excess_30": 0.004, "excess_5": 0.002, "excess_60": 0.005, "gap_excess": 0.006, "vol_bucket": "mid"},
            {"scheduled": True, "event": "Retail Sales (Mar)", "event_key": "Retail Sales", "surprise_z": 2.0, "excess_30": 0.008, "excess_5": 0.004, "excess_60": 0.010, "gap_excess": 0.012, "vol_bucket": "high"},
        ]
        thresholds = {
            "gap": {"flat": 0.001, "big": 0.005, "scale": 0.005},
            "5": {"flat": 0.0005, "big": 0.003, "scale": 0.003},
            "30": {"flat": 0.001, "big": 0.005, "scale": 0.005},
            "60": {"flat": 0.001, "big": 0.005, "scale": 0.005},
        }
        model = SurpriseOnlyBaseline().fit(train, "next_open", thresholds)
        self.assertLess(model.betas["gap"]["CPI"], 0.0)
        self.assertGreater(model.betas["gap"]["Retail Sales"], 0.0)

        # Val outlier does not retroactively alter train beta.
        val = [
            {"scheduled": True, "event": "CPI (Apr)", "event_key": "CPI", "surprise_z": 1.0},
            {"scheduled": True, "event": "Retail Sales (Apr)", "event_key": "Retail Sales", "surprise_z": 1.0},
        ]
        preds, meta = model.predict(val)
        self.assertEqual(meta["status"], "ok")
        self.assertAlmostEqual(meta["coverage"], 1.0)
        self.assertEqual(preds[0]["gap_bucket"], "down_big")
        self.assertEqual(preds[1]["gap_bucket"], "up_big")

    def test_surprise_only_handles_missing_surprises_gracefully(self) -> None:
        train = [{"scheduled": True, "event": "CPI (Jan)", "surprise_z": None, "vol_bucket": "mid"}]
        thresholds = {k: {"flat": 0.001, "big": 0.005, "scale": 0.005} for k in ("gap", "5", "30", "60")}
        model = SurpriseOnlyBaseline().fit(train, "next_open", thresholds)
        preds, meta = model.predict([{"scheduled": True, "event": "CPI (Feb)", "surprise_z": None}])
        self.assertEqual(meta["status"], "no_surprise_data")
        self.assertEqual(meta["coverage"], 0.0)
        self.assertEqual(preds[0]["gap_bucket"], "flat")
        self.assertEqual(preds[0]["bucket_30"], "flat")


class ParsingAndCostTests(unittest.TestCase):
    def test_parse_model_response_strips_thinking_for_rth_and_next_open(self) -> None:
        rth_raw = (
            "<|content_thinking|>Reasoning here.\nmove_30: wrong<|/content_thinking|>\n"
            "direction: up\n"
            "move_5: flat\n"
            "move_30: up\n"
            "move_60: up_big\n"
            "vol_30: high\n"
        )
        rth = parse_model_response(rth_raw, label_kind="rth")
        self.assertIsNotNone(rth)
        assert rth is not None
        self.assertEqual(rth["direction"], "up")
        self.assertEqual(rth["bucket_60"], "up_big")
        self.assertEqual(rth["excess_60"], 2.0)
        self.assertEqual(rth["vol_bucket"], "high")

        no_raw = (
            "<think>pre-open</think>\n"
            "gap_direction: down\n"
            "gap: down_big\n"
            "direction: up\n"
            "move_5: flat\n"
            "move_30: up\n"
            "move_60: up\n"
            "vol_30: mid\n"
        )
        no = parse_model_response(no_raw, label_kind="next_open")
        self.assertIsNotNone(no)
        assert no is not None
        self.assertEqual(no["gap_direction"], "down")
        self.assertEqual(no["gap_bucket"], "down_big")
        self.assertEqual(no["gap_excess"], -2.0)

        # Inkling2 real token format closes thinking with <|end_message|>.
        inkling2_raw = (
            "<|message_model|><|content_thinking|>Reasoning.\nmove_30: down_big<|end_message|>"
            "<|message_model|><|content_text|>direction: up\nmove_5: flat\nmove_30: up\n"
            "move_60: up_big\nvol_30: low<|end_message|><|content_model_end_sampling|>"
        )
        parsed_ink = parse_model_response(inkling2_raw, label_kind="rth")
        self.assertIsNotNone(parsed_ink)
        assert parsed_ink is not None
        self.assertEqual(parsed_ink["bucket_30"], "up")
        self.assertEqual(parsed_ink["vol_bucket"], "low")

        # Missing gap keys for next_open or invalid bucket name must fail cleanly.
        self.assertIsNone(parse_model_response(rth_raw, label_kind="next_open"))
        self.assertIsNone(parse_model_response(rth_raw.replace("vol_30: high", "vol_30: extreme"), label_kind="rth"))

    def test_estimate_eval_tokens_free_and_paid_costs(self) -> None:
        rows = [{"messages": [{"role": "user", "content": "x" * 200}]} for _ in range(100)]
        est = estimate_eval_tokens(rows, max_completion_tokens=256, expected_completion_tokens=120)
        self.assertEqual(est["rows"], 100)
        self.assertEqual(est["costs_usd"][DEFAULT_MODEL_ID]["max_usd"], 0.0)
        paid = est["costs_usd"]["thinkingmachines/Inkling-2-Mini"]
        self.assertGreater(paid["expected_usd"], 0.0)
        self.assertGreater(paid["max_usd"], paid["expected_usd"])


if __name__ == "__main__":
    unittest.main()

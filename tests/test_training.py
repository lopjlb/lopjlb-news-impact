"""Unit tests for v2 causal features, proper scoring rules, purged CV, and SFT training helpers."""

from __future__ import annotations

import math
import unittest
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

from news_impact.baselines import MOVE_BUCKETS, VOL_BUCKETS
from news_impact.features import (
    compute_bundle_map,
    compute_prior_bar_features,
    enriched_user_text,
)
from news_impact.labels import NYSE_HOLIDAYS, Bar, BarBook
from news_impact.stats_eval import (
    EconTabularBaseline,
    cluster_bootstrap_ci,
    multiclass_brier,
    multiclass_log_loss,
    paired_cluster_bootstrap_delta,
    ranked_probability_score,
)
from news_impact.train_sft import (
    _compute_field_nll,
    build_sft_datum,
    cluster_grouped_batches,
    cosine_lr,
    label_token_mask,
    nominal_weight_denom,
)

ET = ZoneInfo("America/New_York")


def _trading_days(end_inclusive: date, count: int) -> list[date]:
    days: list[date] = []
    cur = end_inclusive
    while len(days) < count:
        if cur.weekday() < 5 and cur not in NYSE_HOLIDAYS:
            days.append(cur)
        cur -= timedelta(days=1)
    days.reverse()
    return days


def _make_session(
    day: date,
    open_p: float = 100.0,
    first_close: float = 100.2,
    rest_close: float = 100.5,
) -> list[Bar]:
    bars: list[Bar] = []
    start = datetime(day.year, day.month, day.day, 9, 30, tzinfo=ET)
    for step in range(60):
        local = start + timedelta(minutes=step)
        if step == 0:
            bars.append(Bar(start=local.astimezone(timezone.utc), open=open_p, close=first_close))
        else:
            bars.append(Bar(start=local.astimezone(timezone.utc), open=rest_close, close=rest_close))
    bars.append(
        Bar(
            start=datetime(day.year, day.month, day.day, 15, 59, tzinfo=ET).astimezone(timezone.utc),
            open=rest_close,
            close=rest_close,
        )
    )
    return bars


class FeatureV2Tests(unittest.TestCase):
    def test_v2_features_no_future_bar_leakage(self) -> None:
        event_day = date(2024, 5, 15)
        days = _trading_days(date(2024, 5, 14), 22)
        base_bars: list[Bar] = []
        for idx, d in enumerate(days):
            p = 100.0 + 0.2 * idx
            base_bars.extend(_make_session(d, open_p=p, first_close=p + 0.1, rest_close=p + 0.2))

        calm_bars = base_bars + _make_session(event_day, open_p=105.0, first_close=105.0, rest_close=105.0)
        spiked_bars = base_bars + [
            Bar(
                start=datetime(event_day.year, event_day.month, event_day.day, 8, 30, tzinfo=ET).astimezone(
                    timezone.utc
                ),
                open=999.0,
                close=999.0,
            ),
            *_make_session(event_day, open_p=500.0, first_close=600.0, rest_close=700.0),
        ]

        vol_t = {"low": 0.001, "high": 0.003}
        moment = datetime(event_day.year, event_day.month, event_day.day, 8, 30, tzinfo=ET)
        f_calm = compute_prior_bar_features(BarBook(calm_bars), moment, "next_open", vol_t, event_day)
        f_spike = compute_prior_bar_features(BarBook(spiked_bars), moment, "next_open", vol_t, event_day)
        self.assertEqual(f_calm, f_spike)
        self.assertIsNone(f_calm["prior_30m_return"])
        self.assertIsNotNone(f_calm["prior_open_rv_1d"])
        self.assertIsNotNone(f_calm["prior_open_rv_5d"])
        self.assertIsNotNone(f_calm["prior_open_rv_20d"])

        row = {
            "label_kind": "next_open",
            "available_at": moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "title": "Inflation Rate MoM (Apr)",
            "scheduled": True,
            "event": "Inflation Rate MoM (Apr)",
            "surprise": 0.1,
            "surprise_z": 1.0,
        }
        f_calm_full = {**f_calm, "event_family": "inflation", "bundle_count": 1, "concurrent": []}
        f_spike_full = {**f_spike, "event_family": "inflation", "bundle_count": 1, "concurrent": []}
        self.assertEqual(enriched_user_text(row, f_calm_full), enriched_user_text(row, f_spike_full))
        self.assertNotIn("prior 30m", enriched_user_text(row, f_calm_full))

    def test_v2_concurrent_bundle_exact_timestamp_only(self) -> None:
        rows = [
            {
                "available_at": "2024-05-15T12:30:00Z",
                "scheduled": True,
                "event": "CPI (Apr)",
                "event_key": "CPI",
                "surprise_z": 1.2,
            },
            {
                "available_at": "2024-05-15T12:30:00Z",
                "scheduled": True,
                "event": "Core CPI (Apr)",
                "event_key": "Core CPI",
                "surprise_z": 2.0,
            },
            {
                "available_at": "2024-05-15T12:31:00Z",
                "scheduled": True,
                "event": "Later Release (Apr)",
                "event_key": "Later Release",
                "surprise_z": -3.0,
            },
        ]
        bmap = compute_bundle_map(rows, {})
        self.assertEqual(bmap[0]["bundle_count"], 2)
        self.assertAlmostEqual(bmap[0]["max_abs_bundle_z"], 2.0)
        self.assertAlmostEqual(bmap[0]["inflation_bundle_z"], 1.6)
        self.assertEqual([p["event"] for p in bmap[0]["concurrent"]], ["Core CPI (Apr)"])
        self.assertEqual(bmap[2]["bundle_count"], 1)

    def test_v2_rth_trailing_vol_excludes_current_minute_bar(self) -> None:
        day = date(2024, 6, 3)
        bars_base: list[Bar] = []
        start = datetime(day.year, day.month, day.day, 9, 30, tzinfo=ET)
        for step in range(90):
            local = start + timedelta(minutes=step)
            # Current minute at 10:15 starts at 10:15 and closes at 10:16.
            bars_base.append(Bar(start=local.astimezone(timezone.utc), open=100.0, close=100.0 + 0.01 * step))
        bars_base.append(Bar(start=datetime(day.year, day.month, day.day, 15, 59, tzinfo=ET).astimezone(timezone.utc), open=101.0, close=101.0))

        bars_spiked = [
            Bar(start=b.start, open=999.0, close=999.0)
            if b.start.astimezone(ET).time() >= time(10, 15) and b.start.astimezone(ET).time() < time(15, 59)
            else b
            for b in bars_base
        ]
        moment = datetime(day.year, day.month, day.day, 10, 15, 20, tzinfo=ET)
        vol_t = {"low": 0.001, "high": 0.003}
        f1 = compute_prior_bar_features(BarBook(bars_base), moment, "rth", vol_t, day)
        f2 = compute_prior_bar_features(BarBook(bars_spiked), moment, "rth", vol_t, day)
        self.assertIsNotNone(f1["trailing_30m_rv"])
        self.assertAlmostEqual(f1["trailing_30m_rv"], f2["trailing_30m_rv"])

    def test_v2_prior_5d_return_rejects_archive_gap(self) -> None:
        # 5 sessions before a 35-day missing gap + 1 session right before target.
        bars: list[Bar] = []
        for d in _trading_days(date(2026, 7, 13), 6):
            bars.extend(_make_session(d, open_p=100.0, first_close=100.0, rest_close=100.0))
        target = date(2026, 8, 18)
        bars.extend(_make_session(date(2026, 8, 17), open_p=110.0, first_close=110.0, rest_close=110.0))
        bars.extend(_make_session(target, open_p=110.0, first_close=110.0, rest_close=110.0))
        feats = compute_prior_bar_features(
            BarBook(bars),
            datetime(2026, 8, 18, 8, 30, tzinfo=ET),
            "next_open",
            {"low": 0.001, "high": 0.003},
            target,
        )
        self.assertIsNone(feats["prior_5d_return"])


class StatsEvalTests(unittest.TestCase):
    def test_rps_proper_ordinal_ordering(self) -> None:
        p_perfect = [{"down_big": 1.0, "down": 0.0, "flat": 0.0, "up": 0.0, "up_big": 0.0}]
        p_adjacent = [{"down_big": 0.0, "down": 1.0, "flat": 0.0, "up": 0.0, "up_big": 0.0}]
        p_extreme = [{"down_big": 0.0, "down": 0.0, "flat": 0.0, "up": 0.0, "up_big": 1.0}]
        y = ["down_big"]
        self.assertAlmostEqual(ranked_probability_score(y, p_perfect, MOVE_BUCKETS), 0.0)
        self.assertAlmostEqual(ranked_probability_score(y, p_adjacent, MOVE_BUCKETS), 0.25)
        self.assertAlmostEqual(ranked_probability_score(y, p_extreme, MOVE_BUCKETS), 1.0)

    def test_multiclass_log_loss_and_brier_exact(self) -> None:
        y = ["low", "high"]
        probs = [
            {"low": 0.5, "mid": 0.5, "high": 0.0},
            {"low": 0.0, "mid": 0.25, "high": 0.75},
        ]
        expected_nll = 0.5 * (-math.log(0.5) - math.log(0.75))
        expected_brier = 0.5 * ((0.5**2 + 0.5**2) + (0.25**2 + 0.25**2))
        self.assertAlmostEqual(multiclass_log_loss(y, probs, VOL_BUCKETS), expected_nll)
        self.assertAlmostEqual(multiclass_brier(y, probs, VOL_BUCKETS), expected_brier)

    def test_cluster_bootstrap_deterministic_and_bounds(self) -> None:
        rows = [{"cluster_id": i // 2, "val": 1.0 if i < 6 else 0.0} for i in range(10)]
        fn = lambda idxs: sum(rows[i]["val"] for i in idxs) / len(idxs)
        r1 = cluster_bootstrap_ci(rows, fn, n_boot=300, seed=42)
        r2 = cluster_bootstrap_ci(rows, fn, n_boot=300, seed=42)
        self.assertEqual(r1, r2)
        self.assertLessEqual(r1["ci_low"], r1["point"])
        self.assertLessEqual(r1["point"], r1["ci_high"])
        delta = paired_cluster_bootstrap_delta(rows, fn, lambda idxs: 0.0, n_boot=300, seed=42)
        self.assertAlmostEqual(delta["delta"], r1["point"])
        self.assertIsNotNone(delta["p_two_sided"])

    def test_econ_tabular_baseline_train_only_har_rv_and_surprise(self) -> None:
        train: list[dict] = []
        base_day = date(2024, 1, 2)
        for i in range(24):
            d_str = (base_day + timedelta(days=i)).isoformat()
            z = -1.5 + 0.13 * i
            ev = "CPI" if i % 2 == 0 else "Retail Sales"
            gap_ex = (-0.004 * z) if ev == "CPI" else (0.004 * z)
            rv_prev = 0.0008 if i % 3 == 0 else (0.0020 if i % 3 == 1 else 0.0045)
            vb = "low" if i % 3 == 0 else ("mid" if i % 3 == 1 else "high")
            train.append(
                {
                    "session": d_str,
                    "cluster_id": i,
                    "scheduled": True,
                    "event": ev,
                    "event_key": ev,
                    "surprise_z": z,
                    "gap_excess": gap_ex,
                    "excess_5": gap_ex * 0.5,
                    "excess_30": gap_ex,
                    "excess_60": gap_ex,
                    "vol_bucket": vb,
                    "features": {
                        "event_family": "inflation" if ev == "CPI" else "growth_activity",
                        "prior_open_rv_1d": rv_prev,
                        "prior_open_rv_5d": rv_prev,
                        "prior_open_rv_20d": rv_prev,
                        "rv_ratio_1_20": 1.0,
                        "prior_day_return": 0.0,
                        "prior_open_gap": 0.0,
                        "inflation_bundle_z": z if ev == "CPI" else 0.0,
                        "labor_bundle_z": 0.0,
                        "growth_bundle_z": z if ev == "Retail Sales" else 0.0,
                        "max_abs_bundle_z": abs(z),
                    },
                }
            )
        thresholds = {k: {"flat": 0.001, "big": 0.004, "scale": 0.004} for k in ("gap", "5", "30", "60")}
        model = EconTabularBaseline().fit(train, "next_open", thresholds)
        val = [
            {
                "scheduled": True,
                "event": "CPI",
                "event_key": "CPI",
                "surprise_z": 2.0,
                "features": {**train[0]["features"], "prior_open_rv_1d": 0.0008, "prior_open_rv_5d": 0.0008, "prior_open_rv_20d": 0.0008, "inflation_bundle_z": 2.0, "growth_bundle_z": 0.0},
            },
            {
                "scheduled": True,
                "event": "Retail Sales",
                "event_key": "Retail Sales",
                "surprise_z": 2.0,
                "features": {**train[2]["features"], "prior_open_rv_1d": 0.0045, "prior_open_rv_5d": 0.0045, "prior_open_rv_20d": 0.0045, "inflation_bundle_z": 0.0, "growth_bundle_z": 2.0},
            },
        ]
        preds, _ = model.predict(val)
        self.assertLess(preds[0]["gap_excess"], 0.0)
        self.assertGreater(preds[1]["gap_excess"], 0.0)
        self.assertEqual(preds[0]["vol_bucket"], "low")
        self.assertEqual(preds[1]["vol_bucket"], "high")
        self.assertAlmostEqual(sum(preds[0]["probs_gap"].values()), 1.0)


class TrainingHelperTests(unittest.TestCase):
    def test_cosine_lr_warmup_and_decay(self) -> None:
        self.assertAlmostEqual(cosine_lr(0, 20, 1e-4, warmup_frac=0.1, min_ratio=0.1), 5e-5)
        self.assertAlmostEqual(cosine_lr(1, 20, 1e-4, warmup_frac=0.1, min_ratio=0.1), 1e-4)
        self.assertAlmostEqual(cosine_lr(19, 20, 1e-4, warmup_frac=0.1, min_ratio=0.1), 1.06725e-5, places=6)

    def test_label_token_mask_on_real_inkling2_tokenizer(self) -> None:
        from tml_renderers import chat, tinker as tml_tinker
        from tml_renderers.renderers import Inkling2

        renderer = Inkling2(effort=0)
        msgs = [
            chat.OpenAIMessage.from_openai_chat_dict({"role": "user", "content": "Prompt."}),
            chat.OpenAIMessage.from_openai_chat_dict(
                {
                    "role": "assistant",
                    "content": "gap_direction: up\ngap: up_big\ndirection: down\nmove_5: flat\nmove_30: down_big\nmove_60: up\nvol_30: high",
                }
            ),
        ]
        ex = renderer.render_for_sft(msgs)[0]
        mi, raw_wts = tml_tinker.training_example_to_tinker_model_input_and_weights(ex)
        toks = mi.to_ints()
        lmask = label_token_mask(toks, [float(w) for w in raw_wts], renderer.tokenizer)
        masked_tokens = [t for t, m in zip(toks, lmask) if m > 0.0]
        masked_text = "".join(renderer.tokenizer.decode([t]) for t in masked_tokens)
        # Every class value appears cleanly, along with exact per-field terminators.
        for val in ("up", "up_big", "down", "flat", "down_big", "high"):
            self.assertIn(val, masked_text)
        newline_id = renderer.tokenizer.encode_ordinary("\n")[0]
        end_msg_id = renderer.tokenizer.encode_special("end_message")
        self.assertEqual(sum(1 for t in masked_tokens if t == newline_id), 6)
        self.assertEqual(sum(1 for t in masked_tokens if t == end_msg_id), 1)
        for spec in ("message_model", "content_text", "content_model_end_sampling"):
            spec_id = renderer.tokenizer.encode_special(spec)
            self.assertNotIn(spec_id, masked_tokens)
        for forbidden in ("gap_direction", "move_30", "vol_30", ":"):
            self.assertNotIn(forbidden, masked_text)

    def test_prefix_free_weighting_unbiased_between_up_and_up_big(self) -> None:
        from tml_renderers.renderers import Inkling2

        renderer = Inkling2(effort=0)
        denom = nominal_weight_denom("next_open", renderer, 0.25)
        row_up = {
            "label_kind": "next_open",
            "messages": [
                {"role": "user", "content": "Macro print."},
                {
                    "role": "assistant",
                    "content": "gap_direction: up\ngap: up\ndirection: flat\nmove_5: flat\nmove_30: flat\nmove_60: flat\nvol_30: high",
                },
            ],
        }
        row_up_big = {
            "label_kind": "next_open",
            "messages": [
                {"role": "user", "content": "Macro print."},
                {
                    "role": "assistant",
                    "content": "gap_direction: up\ngap: up_big\ndirection: flat\nmove_5: flat\nmove_30: flat\nmove_60: flat\nvol_30: high",
                },
            ],
        }
        d_up, _, _, _, fw_up = build_sft_datum(row_up, renderer, sample_weight=1.0, format_weight=0.25, norm_denom=denom)
        d_big, _, _, _, fw_big = build_sft_datum(
            row_up_big, renderer, sample_weight=1.0, format_weight=0.25, norm_denom=denom
        )
        self.assertEqual(fw_up, 7.0)
        self.assertEqual(fw_big, 7.0)

        t_up = d_up.loss_fn_inputs["target_tokens"].data
        w_up = d_up.loss_fn_inputs["weights"].data
        t_big = d_big.loss_fn_inputs["target_tokens"].data
        w_big = d_big.loss_fn_inputs["weights"].data
        branch_idx = next(i for i, (a, b) in enumerate(zip(t_up, t_big)) if a != b)
        self.assertEqual(renderer.tokenizer.decode([t_up[branch_idx - 1]]), " up")
        self.assertEqual(renderer.tokenizer.decode([t_up[branch_idx]]), "\n")
        self.assertEqual(renderer.tokenizer.decode([t_big[branch_idx]]), "_")
        self.assertAlmostEqual(w_up[branch_idx], 1.0 / denom, places=6)
        self.assertAlmostEqual(w_big[branch_idx], 1.0 / denom, places=6)

        high_id = renderer.tokenizer.encode_ordinary(" high")[0]
        idx_high_up = len(t_up) - 1 - list(reversed(t_up)).index(high_id)
        idx_high_big = len(t_big) - 1 - list(reversed(t_big)).index(high_id)
        self.assertAlmostEqual(w_up[idx_high_up], w_big[idx_high_big], places=6)
        self.assertAlmostEqual(w_up[idx_high_up], 1.0 / denom, places=6)

    def test_field_nll_proper_for_variable_length_labels(self) -> None:
        outputs_short = [{"logprobs": [math.log(0.5), math.log(0.5)]}]
        weights_short = [[1.0, 1.0]]
        outputs_long = [{"logprobs": [math.log(0.5), math.log(0.5), math.log(1.0), math.log(1.0)]}]
        weights_long = [[1.0, 1.0, 1.0, 1.0]]
        nll_short = _compute_field_nll(outputs_short, weights_short, [1.0])
        nll_long = _compute_field_nll(outputs_long, weights_long, [1.0])
        self.assertAlmostEqual(nll_short, -math.log(0.25))
        self.assertAlmostEqual(nll_short, nll_long)

    def test_cluster_grouped_batches_deterministic_and_complete(self) -> None:
        rows = [{"cluster_id": c} for c in (1, 1, 2, 3, 3, 3, 4, 5)]
        b1 = cluster_grouped_batches(rows, batch_size=3, seed=42, epoch=0)
        b2 = cluster_grouped_batches(rows, batch_size=3, seed=42, epoch=0)
        b3 = cluster_grouped_batches(rows, batch_size=3, seed=42, epoch=1)
        self.assertEqual(b1, b2)
        self.assertNotEqual(b1, b3)
        flat = [i for batch in b1 for i in batch]
        self.assertEqual(sorted(flat), list(range(len(rows))))


if __name__ == "__main__":
    unittest.main()

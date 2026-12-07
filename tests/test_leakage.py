"""Leakage rules for headline and next-open labels. These tests use synthetic bars, not the archive."""

from __future__ import annotations

import math
import unittest
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

from news_impact.clock import calendar_time_utc, headline_time_utc, parse_naive, utc_iso_to_utc
from news_impact.labels import (
    EMBARGO_DAYS,
    NYSE_HOLIDAYS,
    Bar,
    BarBook,
    assign_clusters,
    assign_split,
    assistant_text,
    dedupe_rows,
    drop_headlines_near_releases,
    fit_move_thresholds,
    fit_surprise_stats,
    label_next_open,
    label_returns,
    label_window_reason,
    move_bucket,
    user_text,
)

ET = ZoneInfo("America/New_York")


def make_day(day: date, price: float, jump_at: time | None = None, jump: float = 0.0) -> list[Bar]:
    start = datetime(day.year, day.month, day.day, 9, 29, tzinfo=ET)
    bars: list[Bar] = []
    for step in range(100):
        local = start + timedelta(minutes=step)
        close = price + jump if jump_at is not None and local.time() >= jump_at else price
        bars.append(Bar(start=local.astimezone(timezone.utc), close=close))
    close_bar = datetime(day.year, day.month, day.day, 15, 30, tzinfo=ET)
    bars.append(Bar(start=close_bar.astimezone(timezone.utc), close=price))
    return bars


def make_rth_open_day(
    day: date,
    open_price: float = 100.0,
    close_price: float = 100.0,
    first_bar_close: float | None = None,
    end_clock: time = time(15, 59),
) -> list[Bar]:
    """Synthetic RTH session with explicit 09:30 open, 09:30..10:29 bars, and closing bar."""
    bars: list[Bar] = []
    open_dt = datetime(day.year, day.month, day.day, 9, 30, tzinfo=ET)
    first_close = open_price if first_bar_close is None else first_bar_close
    for step in range(60):
        local = open_dt + timedelta(minutes=step)
        if step == 0:
            bars.append(Bar(start=local.astimezone(timezone.utc), open=open_price, close=first_close))
        else:
            bars.append(Bar(start=local.astimezone(timezone.utc), open=close_price, close=close_price))
    end_dt = datetime.combine(day, end_clock, tzinfo=ET)
    if end_dt > open_dt + timedelta(minutes=59):
        bars.append(Bar(start=end_dt.astimezone(timezone.utc), open=close_price, close=close_price))
    return bars


def trading_days_before(target: date, count: int) -> list[date]:
    days: list[date] = []
    cursor = target - timedelta(days=1)
    while len(days) < count:
        if cursor.weekday() < 5 and cursor not in NYSE_HOLIDAYS:
            days.append(cursor)
        cursor -= timedelta(days=1)
    days.reverse()
    return days


class ClockTests(unittest.TestCase):
    def test_calendar_cpi_is_utc(self) -> None:
        winter = calendar_time_utc("2024-01-11 13:30:00")
        summer = calendar_time_utc("2026-09-11 12:30:00")
        self.assertEqual(winter.astimezone(ET).strftime("%H:%M"), "08:30")
        self.assertEqual(summer.astimezone(ET).strftime("%H:%M"), "08:30")

    def test_headline_clock_is_eastern(self) -> None:
        moment = headline_time_utc("2026-12-06 13:12:02")
        self.assertEqual(moment.astimezone(ET).strftime("%H:%M"), "13:12")
        self.assertEqual(moment.astimezone(timezone.utc).strftime("%H:%M"), "18:12")

    def test_date_only_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            parse_naive("2024-01-11")

    def test_utc_iso_requires_timezone(self) -> None:
        parsed = utc_iso_to_utc("2026-11-02T13:32:30Z")
        self.assertEqual(parsed.tzinfo, timezone.utc)
        self.assertEqual(parsed.astimezone(ET).strftime("%H:%M:%S"), "08:32:30")
        with self.assertRaises(ValueError):
            utc_iso_to_utc("2026-11-02 13:32:30")
        with self.assertRaises(ValueError):
            utc_iso_to_utc("2026-11-02")


class LabelTests(unittest.TestCase):
    def test_future_session_does_not_enter_the_baseline(self) -> None:
        bars: list[Bar] = []
        start = date(2024, 1, 2)
        for offset in range(20):
            bars.extend(make_day(start + timedelta(days=offset), 100))
        event = start + timedelta(days=20)
        bars.extend(make_day(event, 100, jump_at=time(10, 0), jump=10))
        bars.extend(make_day(event + timedelta(days=1), 100, jump_at=time(10, 0), jump=50))
        labeled = label_returns(
            BarBook(bars),
            datetime(event.year, event.month, event.day, 10, 0, 10, tzinfo=ET),
        )
        self.assertIsInstance(labeled, dict)
        assert isinstance(labeled, dict)
        self.assertAlmostEqual(labeled["baseline_5"], 0.0)
        self.assertAlmostEqual(labeled["raw_5"], 0.1)
        self.assertAlmostEqual(labeled["excess_5"], 0.1)
        self.assertLess(labeled["base_at"], datetime(event.year, event.month, event.day, 10, 0, 10, tzinfo=ET))

    def test_half_day_and_late_headline_are_skipped(self) -> None:
        day = date(2024, 3, 4)
        early = datetime(day.year, day.month, day.day, 9, 30, tzinfo=ET)
        bars = [
            Bar(start=early.astimezone(timezone.utc), close=100),
            Bar(start=(early + timedelta(hours=3)).astimezone(timezone.utc), close=100),
        ]
        self.assertEqual(
            label_returns(BarBook(bars), datetime(day.year, day.month, day.day, 10, 0, tzinfo=ET)),
            "half_day",
        )
        self.assertEqual(
            label_window_reason(datetime(day.year, day.month, day.day, 15, 1, tzinfo=ET)),
            "window_outside_session",
        )
        self.assertEqual(
            label_window_reason(datetime(day.year, day.month, day.day, 8, 0, tzinfo=ET)),
            "outside_rth",
        )

    def test_dedupe_keeps_the_earliest_copy(self) -> None:
        first = datetime(2024, 6, 3, 15, 0, tzinfo=timezone.utc)
        rows = dedupe_rows(
            [
                {"available_at": first + timedelta(minutes=2), "title": "SPY rises!", "url": "https://a.example/1"},
                {"available_at": first, "title": "SPY rises", "url": "https://b.example/2"},
            ]
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["url"], "https://b.example/2")

    def test_nearby_headlines_share_a_cluster(self) -> None:
        start = datetime(2024, 6, 3, 15, 0, tzinfo=timezone.utc)
        rows = [
            {"available_at": start},
            {"available_at": start + timedelta(minutes=3)},
            {"available_at": start + timedelta(minutes=12)},
        ]
        assign_clusters(rows)
        self.assertEqual(rows[0]["cluster_id"], rows[1]["cluster_id"])
        self.assertNotEqual(rows[0]["cluster_id"], rows[2]["cluster_id"])
        self.assertEqual(rows[0]["cluster_size"], 2)

    def test_release_replaces_a_headline_in_the_same_minute(self) -> None:
        moment = datetime(2024, 6, 3, 15, 0, tzinfo=timezone.utc)
        kept = drop_headlines_near_releases(
            [{"available_at": moment + timedelta(seconds=30), "title": "CPI beats"}],
            [{"available_at": moment, "event": "CPI"}],
        )
        self.assertEqual(kept, [])

    def test_splits_leave_a_one_day_embargo(self) -> None:
        self.assertEqual(assign_split(date(2025, 12, 30)), "train")
        self.assertIsNone(assign_split(date(2025, 12, 31)))
        self.assertIsNone(assign_split(date(2026, 1, 1)))
        self.assertEqual(assign_split(date(2026, 1, 2)), "val")
        self.assertIsNone(assign_split(date(2026, 5, 31)))
        self.assertIsNone(assign_split(date(2026, 6, 1)))
        self.assertEqual(assign_split(date(2026, 6, 2)), "test")
        self.assertIsNone(assign_split(date(2026, 12, 1)))
        self.assertIn(date(2025, 12, 31), EMBARGO_DAYS)

    def test_buckets_are_fit_on_train_only(self) -> None:
        thresholds = fit_move_thresholds([0.0, 0.01, -0.01, 0.02])
        refit = fit_move_thresholds([0.0, 0.01, -0.01, 0.02, 10.0])
        self.assertNotEqual(thresholds["big"], refit["big"])
        self.assertEqual(move_bucket(0.0, thresholds), "flat")
        stats = fit_surprise_stats(
            [
                {"split": "train", "event": "CPI", "surprise": 1.0},
                {"split": "train", "event": "CPI", "surprise": 3.0},
                {"split": "test", "event": "CPI", "surprise": 100.0},
            ]
        )
        self.assertEqual(stats["CPI"][0], 2.0)

    def test_prompt_does_not_contain_the_forward_move(self) -> None:
        text = user_text(
            {
                "available_at": datetime(2024, 6, 3, 15, 0, tzinfo=timezone.utc),
                "title": "SPY headline",
                "prior_30m_return": 0.001,
                "scheduled": False,
                "excess_5": 12345.6789,
            }
        )
        self.assertNotIn("12345.6789", text)
        self.assertIn("prior 30 minutes", text)
        self.assertIn("SPY headline", text)


class NextOpenTests(unittest.TestCase):
    def test_open_price_is_first_regular_hours_bar_open(self) -> None:
        event_day = date(2024, 3, 12)
        bars: list[Bar] = []
        for day in trading_days_before(event_day, 21):
            bars.extend(make_rth_open_day(day, open_price=100.0, close_price=100.0))
        # Spiked pre-market bars at 08:29..08:31 must be ignored in favor of 09:30 ET open.
        for minute in (29, 30, 31):
            bars.append(
                Bar(
                    start=datetime(event_day.year, event_day.month, event_day.day, 8, minute, tzinfo=ET).astimezone(
                        timezone.utc
                    ),
                    open=999.0,
                    close=999.0,
                )
            )
        bars.extend(make_rth_open_day(event_day, open_price=105.0, close_price=107.0, first_bar_close=107.0))

        release_at = datetime(event_day.year, event_day.month, event_day.day, 8, 30, tzinfo=ET)
        labeled = label_next_open(BarBook(bars), release_at, event="Inflation Rate MoM (Feb)")
        self.assertIsInstance(labeled, dict)
        assert isinstance(labeled, dict)
        self.assertEqual(labeled["open_at"], datetime(event_day.year, event_day.month, event_day.day, 9, 30, tzinfo=ET))
        self.assertAlmostEqual(labeled["gap_raw"], 105.0 / 100.0 - 1.0)
        self.assertAlmostEqual(labeled["raw_5"], 107.0 / 105.0 - 1.0)
        self.assertAlmostEqual(labeled["rv_30"], abs(math.log(107.0 / 105.0)))

    def test_pre_open_headline_gets_no_print_minute_price(self) -> None:
        event_day = date(2024, 4, 10)
        bars: list[Bar] = []
        for day in trading_days_before(event_day, 21):
            bars.extend(make_rth_open_day(day, open_price=100.0, close_price=100.0))
        bars.append(
            Bar(
                start=datetime(event_day.year, event_day.month, event_day.day, 8, 30, tzinfo=ET).astimezone(
                    timezone.utc
                ),
                open=999.0,
                close=999.0,
            )
        )
        bars.extend(make_rth_open_day(event_day, open_price=102.0, close_price=102.0))
        book = BarBook(bars)
        release_at = datetime(event_day.year, event_day.month, event_day.day, 8, 30, 15, tzinfo=ET)

        self.assertEqual(label_returns(book, release_at), "outside_rth")
        self.assertIsNone(book.base_bar(release_at))

        labeled = label_next_open(book, release_at, event="Core Inflation Rate YoY (Mar)")
        self.assertIsInstance(labeled, dict)
        assert isinstance(labeled, dict)
        self.assertIsNone(labeled["prior_30m_return"])
        self.assertLess(labeled["base_at"], datetime(event_day.year, event_day.month, event_day.day, 0, 0, tzinfo=ET))
        self.assertAlmostEqual(labeled["gap_raw"], 0.02)

        prompt = user_text(
            {
                "label_kind": "next_open",
                "available_at": release_at,
                "title": "Core Inflation Rate YoY (Mar)",
                "prior_30m_return": 0.123456,
                "scheduled": True,
                "event": "Core Inflation Rate YoY (Mar)",
            }
        )
        self.assertNotIn("prior 30 minutes", prompt)
        self.assertNotIn("0.123456", prompt)

    def test_next_open_future_session_excluded_from_baselines(self) -> None:
        event_day = date(2024, 5, 15)
        bars: list[Bar] = []
        for day in trading_days_before(event_day, 21):
            bars.extend(make_rth_open_day(day, open_price=100.0, close_price=100.0))
        bars.extend(make_rth_open_day(event_day, open_price=110.0, close_price=115.5, first_bar_close=115.5))
        next_day = date(2024, 5, 16)
        bars.extend(make_rth_open_day(next_day, open_price=200.0, close_price=250.0, first_bar_close=250.0))

        labeled = label_next_open(
            BarBook(bars),
            datetime(event_day.year, event_day.month, event_day.day, 8, 30, tzinfo=ET),
            event="Inflation Rate MoM (Apr)",
        )
        self.assertIsInstance(labeled, dict)
        assert isinstance(labeled, dict)
        self.assertAlmostEqual(labeled["gap_baseline"], 0.0)
        self.assertAlmostEqual(labeled["baseline_5"], 0.0)
        self.assertAlmostEqual(labeled["gap_excess"], 0.10)
        self.assertAlmostEqual(labeled["excess_5"], 0.05)

    def test_prior_close_uses_half_day_and_skips_half_day_target(self) -> None:
        half_day = date(2024, 7, 3)
        nfp_day = date(2024, 7, 5)  # Follows July 4 holiday and July 3 early close.
        bars: list[Bar] = []
        for day in trading_days_before(half_day, 21):
            bars.extend(make_rth_open_day(day, open_price=100.0, close_price=100.0))
        bars.extend(
            make_rth_open_day(
                half_day,
                open_price=100.0,
                close_price=120.0,
                first_bar_close=100.0,
                end_clock=time(12, 59),
            )
        )
        bars.extend(make_rth_open_day(nfp_day, open_price=126.0, close_price=126.0))
        book = BarBook(bars)

        self.assertEqual(
            label_next_open(book, datetime(2024, 7, 3, 8, 30, tzinfo=ET), event="Initial Jobless Claims"),
            "half_day",
        )
        labeled = label_next_open(book, datetime(2024, 7, 5, 8, 30, tzinfo=ET), event="Non Farm Payrolls (Jun)")
        self.assertIsInstance(labeled, dict)
        assert isinstance(labeled, dict)
        self.assertEqual(labeled["prior_session"], half_day)
        self.assertEqual(labeled["base_at"], datetime(2024, 7, 3, 13, 0, tzinfo=ET))
        self.assertAlmostEqual(labeled["gap_raw"], 126.0 / 120.0 - 1.0)

    def test_missing_intervening_nyse_session_is_rejected(self) -> None:
        # Case A: missing normal trading day 2026-09-10 invalidates 2026-09-11 gap and excludes it from baselines.
        target = date(2026, 9, 11)
        bars: list[Bar] = []
        prior_21 = trading_days_before(date(2026, 9, 10), 21)
        for day in prior_21:
            bars.extend(make_rth_open_day(day, open_price=100.0, close_price=100.0))
        # Omit 2026-09-10; give 2026-09-11 a big jump and test 2026-09-14 baseline remains 0.0.
        bars.extend(make_rth_open_day(target, open_price=150.0, close_price=150.0))
        later_day = date(2026, 9, 14)
        bars.extend(make_rth_open_day(later_day, open_price=150.0, close_price=150.0))
        book = BarBook(bars)

        self.assertEqual(
            label_next_open(book, datetime(2026, 9, 11, 8, 30, tzinfo=ET), event="CPI (Aug)"),
            "missing_prior_session",
        )
        self.assertAlmostEqual(book.gap_baseline(later_day), 0.0)

        # Case B: 2025-01-09 National Day of Mourning is an NYSE closure, so 2025-01-10 connects to 2025-01-08.
        nfp_2025 = date(2025, 1, 10)
        mourning_bars: list[Bar] = []
        for day in trading_days_before(nfp_2025, 21):
            mourning_bars.extend(make_rth_open_day(day, open_price=100.0, close_price=100.0))
        mourning_bars.extend(make_rth_open_day(nfp_2025, open_price=102.0, close_price=102.0))
        ok = label_next_open(
            BarBook(mourning_bars),
            datetime(2025, 1, 10, 8, 30, tzinfo=ET),
            event="Non Farm Payrolls (Dec)",
        )
        self.assertIsInstance(ok, dict)
        assert isinstance(ok, dict)
        self.assertEqual(ok["prior_session"], date(2025, 1, 8))
        self.assertAlmostEqual(ok["gap_raw"], 0.02)

    def test_misstamped_rth_and_early_morning_releases_rejected(self) -> None:
        day = date(2024, 5, 1)
        bars: list[Bar] = []
        for prior in trading_days_before(day, 21):
            bars.extend(make_rth_open_day(prior))
        bars.extend(make_rth_open_day(day))
        book = BarBook(bars)

        self.assertEqual(
            label_next_open(book, datetime(2024, 5, 1, 7, 0, tzinfo=ET), event="FOMC Statement"),
            "misstamped_rth_release",
        )
        self.assertEqual(
            label_next_open(book, datetime(2024, 5, 1, 8, 45, tzinfo=ET), event="S&P Global Manufacturing PMI (Mar)"),
            "misstamped_rth_release",
        )
        self.assertEqual(
            label_next_open(book, datetime(2024, 5, 1, 3, 0, tzinfo=ET), event="CB Consumer Confidence (Apr)"),
            "suspicious_preopen_clock",
        )

    def test_event_name_normalization_groups_monthly_and_weekly_series(self) -> None:
        stats = fit_surprise_stats(
            [
                {"split": "train", "event": "Inflation Rate MoM (Jan)", "surprise": 0.1},
                {"split": "train", "event": "Inflation Rate MoM (Feb)", "surprise": 0.3},
                {"split": "val", "event": "Inflation Rate MoM (Mar)", "surprise": 10.0},
                {"split": "test", "event": "Inflation Rate MoM (Jul)", "surprise": -10.0},
                {"split": "train", "event": "GDP Growth Rate QoQ (Q1)", "surprise": 0.2},
                {"split": "train", "event": "GDP Growth Rate QoQ (Q2)", "surprise": 0.6},
                {"split": "train", "event": "Initial Jobless Claims (Sep/19)", "surprise": -5.0},
                {"split": "train", "event": "Initial Jobless Claims (Sep/26)", "surprise": 5.0},
            ]
        )
        self.assertAlmostEqual(stats["Inflation Rate MoM"][0], 0.2)
        self.assertAlmostEqual(stats["GDP Growth Rate QoQ"][0], 0.4)
        self.assertAlmostEqual(stats["Initial Jobless Claims"][0], 0.0)

    def test_next_open_prompt_excludes_forward_fields_and_clusters_same_minute(self) -> None:
        release_at = datetime(2024, 6, 7, 8, 30, tzinfo=ET)
        row_a = {
            "label_kind": "next_open",
            "available_at": release_at,
            "title": "Non Farm Payrolls (May)",
            "scheduled": True,
            "event": "Non Farm Payrolls (May)",
            "surprise_z": 1.25,
            "gap_raw": 9876.5432,
            "gap_excess": 8765.4321,
            "excess_30": 7654.321,
            "gap_direction": "up",
            "gap_bucket": "up_big",
            "direction": "up",
            "bucket_5": "up",
            "bucket_30": "up_big",
            "bucket_60": "up",
            "vol_bucket": "high",
        }
        row_b = {
            "label_kind": "next_open",
            "available_at": release_at,
            "title": "Unemployment Rate (May)",
            "scheduled": True,
            "event": "Unemployment Rate (May)",
        }
        assign_clusters([row_a, row_b])
        self.assertEqual(row_a["cluster_id"], row_b["cluster_id"])
        self.assertEqual(row_a["cluster_size"], 2)

        prompt = user_text(row_a)
        self.assertIn("Window: next regular-hours open (09:30 ET)", prompt)
        self.assertIn("Surprise z-score: 1.2500", prompt)
        self.assertNotIn("9876.5432", prompt)
        self.assertNotIn("8765.4321", prompt)
        self.assertNotIn("7654.321", prompt)

        target = assistant_text(row_a)
        self.assertIn("gap_direction: up", target)
        self.assertIn("gap: up_big", target)
        self.assertIn("direction: up", target)
        self.assertIsNone(assign_split(date(2025, 12, 31)))
        self.assertIsNone(assign_split(date(2026, 6, 1)))


if __name__ == "__main__":
    unittest.main()

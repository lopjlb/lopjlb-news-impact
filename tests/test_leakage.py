"""Leakage rules for headline labels. These tests use synthetic bars, not the archive."""

from __future__ import annotations

import unittest
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

from news_impact.clock import calendar_time_utc, headline_time_utc, parse_naive
from news_impact.labels import (
    EMBARGO_DAYS,
    Bar,
    BarBook,
    assign_clusters,
    assign_split,
    dedupe_rows,
    drop_headlines_near_releases,
    fit_move_thresholds,
    fit_surprise_stats,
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


if __name__ == "__main__":
    unittest.main()

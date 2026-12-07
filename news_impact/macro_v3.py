"""Build the 12-year causal macro release dataset (2014-2026) using daily cross-asset bars."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from bisect import bisect_left
from collections import Counter, defaultdict
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from news_impact.build import bars_for
from news_impact.clock import calendar_time_utc
from news_impact.features import FED_KEYWORDS
from news_impact.labels import (
    BASELINE_SESSIONS,
    EMBARGO_DAYS,
    ET,
    PRE_OPEN_START,
    RTH_OPEN,
    RTH_ONLY_EVENTS,
    BarBook,
    direction_from_bucket,
    fit_move_thresholds,
    fit_vol_thresholds,
    median,
    move_bucket,
    normalize_event_name,
    vol_bucket,
)

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "labels_macro_v3"
V2_VAL_PATH = ROOT / "data" / "labels_v2" / "next_open_val.jsonl"

INFLATION_V3_KEYWORDS = (
    "Inflation",
    "CPI",
    "Producer Price",
    "PPI",
    "PCE",
    "Import Prices",
    "Export Prices",
    "GDP Price",
    "Employment Cost",
    "Unit Labor Costs",
)
LABOR_V3_KEYWORDS = (
    "Payroll",
    "Unemployment",
    "Jobless",
    "ADP",
    "Hourly Earnings",
    "Participation Rate",
    "Challenger",
    "Average Weekly Hours",
)
HOUSING_V3_KEYWORDS = ("Housing Starts", "Building Permits")
REGIONAL_FED_SERIES = ("Philadelphia Fed", "Dallas Fed", "Richmond Fed", "Kansas Fed", "Chicago Fed")
COUNTER_CYCLICAL_KEYWORDS = ("Unemployment", "Jobless", "Layoffs", "Challenger")

RTH_ONLY_SUBSTRINGS = (
    "ISM Manufacturing",
    "ISM Services",
    "ISM Non-Manufacturing",
    "JOLTs",
    "Existing Home Sales",
    "New Home Sales",
    "Pending Home Sales",
    "Michigan Consumer",
    "Michigan Inflation",
    "Michigan 1 Year",
    "Michigan 5 Year",
    "Factory Orders",
    "Wholesale Inventories",
    "Business Inventories",
    "Construction Spending",
    "CB Consumer Confidence",
    "S&P Global",
    "Markit",
    "FOMC",
    "Fed Interest Rate",
    "Press Conference",
    "Beige Book",
    "Fed Chair",
)
FAMILY_PRIORITY = ("inflation", "labor", "growth_activity", "housing", "fed")


def _observed_fixed_holiday(year: int, month: int, day: int) -> date:
    d = date(year, month, day)
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    if month == 12:
        last = date(year, 12, 31)
    else:
        last = date(year, month + 1, 1) - timedelta(days=1)
    offset = (last.weekday() - weekday) % 7
    return last - timedelta(days=offset)


def _good_friday(year: int) -> date:
    # Anonymous Gregorian Easter algorithm, minus 2 days.
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day) - timedelta(days=2)


def build_nyse_holidays(start_year: int = 2012, end_year: int = 2026) -> frozenset[date]:
    holidays: set[date] = {
        date(2012, 10, 29),  # Hurricane Sandy
        date(2012, 10, 30),  # Hurricane Sandy
        date(2018, 12, 5),   # National Day of Mourning: George H.W. Bush
        date(2025, 1, 9),    # National Day of Mourning: Jimmy Carter
    }
    for yr in range(start_year, end_year + 1):
        # Note: Under NYSE Rule 7.2, when Jan 1 falls on a Saturday (e.g., 2022), Dec 31 Fri stays open.
        jan1 = date(yr, 1, 1)
        if jan1.weekday() == 6:
            holidays.add(date(yr, 1, 2))
        elif jan1.weekday() < 5:
            holidays.add(jan1)
        holidays.add(_nth_weekday(yr, 1, 0, 3))   # MLK
        holidays.add(_nth_weekday(yr, 2, 0, 3))   # Presidents Day
        holidays.add(_good_friday(yr))
        holidays.add(_last_weekday(yr, 5, 0))     # Memorial Day
        if yr >= 2022:
            holidays.add(_observed_fixed_holiday(yr, 6, 19))  # Juneteenth
        holidays.add(_observed_fixed_holiday(yr, 7, 4))       # Independence Day
        holidays.add(_nth_weekday(yr, 9, 0, 1))               # Labor Day
        holidays.add(_nth_weekday(yr, 11, 3, 4))              # Thanksgiving
        holidays.add(_observed_fixed_holiday(yr, 12, 25))     # Christmas
    return frozenset(holidays)


def build_nyse_half_days(holidays: frozenset[date], start_year: int = 2012, end_year: int = 2026) -> frozenset[date]:
    halves: set[date] = set()
    for yr in range(start_year, end_year + 1):
        thanksgiving = _nth_weekday(yr, 11, 3, 4)
        halves.add(thanksgiving + timedelta(days=1))
        jul3 = date(yr, 7, 3)
        if jul3.weekday() in (0, 1, 2, 3) and jul3 not in holidays and date(yr, 7, 4) in holidays:
            halves.add(jul3)
        dec24 = date(yr, 12, 24)
        if dec24.weekday() in (0, 1, 2, 3) and dec24 not in holidays:
            halves.add(dec24)
    return frozenset(halves)


NYSE_HOLIDAYS_EXT = build_nyse_holidays(2012, 2026)
NYSE_HALF_DAYS_EXT = build_nyse_half_days(NYSE_HOLIDAYS_EXT, 2012, 2026)


def is_consecutive_nyse_day(prior_day: date, day: date) -> bool:
    delta = (day - prior_day).days
    if delta <= 0 or delta > 5:
        return False
    cur = prior_day + timedelta(days=1)
    while cur < day:
        if cur.weekday() < 5 and cur not in NYSE_HOLIDAYS_EXT:
            return False
        cur += timedelta(days=1)
    return True


def is_rth_only_event(event_key: str) -> bool:
    if event_key in RTH_ONLY_EVENTS:
        return True
    if any(sub in event_key for sub in RTH_ONLY_SUBSTRINGS):
        # Regional Fed manufacturing surveys can release pre-open (e.g. Philly Fed 08:30, NY Empire 08:30).
        if any(reg in event_key for reg in REGIONAL_FED_SERIES):
            return False
        return True
    return False


def preopen_reason(moment: datetime, event_key: str) -> str | None:
    local_time = moment.astimezone(ET).timetz().replace(tzinfo=None)
    if local_time >= time(16, 0):
        return "after_hours"
    if local_time >= RTH_OPEN:
        return "in_rth"
    if local_time < PRE_OPEN_START:
        return "suspicious_preopen_clock"
    if is_rth_only_event(event_key):
        return "misstamped_rth_release"
    return None


def classify_macro_family(event_key: str) -> str:
    if any(kw in event_key for kw in INFLATION_V3_KEYWORDS):
        return "inflation"
    if any(kw in event_key for kw in LABOR_V3_KEYWORDS):
        return "labor"
    if any(kw in event_key for kw in HOUSING_V3_KEYWORDS):
        return "housing"
    if not any(reg in event_key for reg in REGIONAL_FED_SERIES) and any(kw in event_key for kw in FED_KEYWORDS):
        return "fed"
    return "growth_activity"


def economic_sign(event_key: str) -> float:
    return -1.0 if any(kw in event_key for kw in COUNTER_CYCLICAL_KEYWORDS) else 1.0


def assign_split_v3(day: date) -> str | None:
    if day in EMBARGO_DAYS:
        return None
    if date(2014, 1, 1) <= day <= date(2025, 12, 30):
        return "train"
    if date(2026, 1, 2) <= day <= date(2026, 5, 30):
        return "val"
    if date(2026, 6, 2) <= day <= date(2026, 11, 30):
        return "test"
    return None


class DailyAssetSeries:
    """Ordered daily OHLC + total-return arrays for one cross-asset symbol."""

    def __init__(self, symbol: str, df: pd.DataFrame) -> None:
        sub = df[df["symbol"] == symbol].sort_values("date").reset_index(drop=True)
        self.symbol = symbol
        self.dates: list[date] = [date.fromisoformat(str(d)[:10]) for d in sub["date"]]
        self.date_to_idx: dict[date, int] = {d: i for i, d in enumerate(self.dates)}
        self.open = sub["open"].to_numpy(dtype=np.float64)
        self.high = sub["high"].to_numpy(dtype=np.float64)
        self.low = sub["low"].to_numpy(dtype=np.float64)
        self.close = sub["close"].to_numpy(dtype=np.float64)
        self.div = sub["dividend"].to_numpy(dtype=np.float64)

        n = len(self.dates)
        self.tr_close = np.empty(n, dtype=np.float64)
        self.gk_rv = np.full(n, np.nan, dtype=np.float64)
        if n > 0:
            self.tr_close[0] = self.close[0]
            for i in range(1, n):
                prev_c = self.close[i - 1]
                self.tr_close[i] = (
                    self.tr_close[i - 1] * (self.close[i] + self.div[i]) / prev_c
                    if prev_c > 0
                    else self.tr_close[i - 1]
                )
            for i in range(n):
                o, h, l, c = self.open[i], self.high[i], self.low[i], self.close[i]
                if o > 0 and h > 0 and l > 0 and c > 0 and h >= l:
                    var_gk = 0.5 * math.log(h / l) ** 2 - (2.0 * math.log(2.0) - 1.0) * math.log(c / o) ** 2
                    self.gk_rv[i] = math.sqrt(max(1e-10, var_gk))

        self.daily_log_tr = np.full(n, np.nan, dtype=np.float64)
        for i in range(1, n):
            if self.tr_close[i] > 0 and self.tr_close[i - 1] > 0:
                self.daily_log_tr[i] = math.log(self.tr_close[i] / self.tr_close[i - 1])

    def tr_gap_at(self, day: date) -> float | None:
        idx = self.date_to_idx.get(day)
        if idx is None or idx == 0:
            return None
        if not is_consecutive_nyse_day(self.dates[idx - 1], day):
            return None
        prev_c = self.close[idx - 1]
        if prev_c <= 0 or self.open[idx] <= 0:
            return None
        return float((self.open[idx] + self.div[idx]) / prev_c - 1.0)

    def unadj_gap_at(self, day: date) -> float | None:
        idx = self.date_to_idx.get(day)
        if idx is None or idx == 0:
            return None
        if not is_consecutive_nyse_day(self.dates[idx - 1], day):
            return None
        prev_c = self.close[idx - 1]
        if prev_c <= 0 or self.open[idx] <= 0:
            return None
        return float(self.open[idx] / prev_c - 1.0)

    def o2c_at(self, day: date) -> float | None:
        idx = self.date_to_idx.get(day)
        if idx is None or self.open[idx] <= 0 or self.close[idx] <= 0:
            return None
        return float(self.close[idx] / self.open[idx] - 1.0)

    def trailing_tr_gap_median(self, day: date, window: int = BASELINE_SESSIONS) -> float | None:
        pos = bisect_left(self.dates, day)
        samples: list[float] = []
        for idx in range(pos - 1, 0, -1):
            d_i = self.dates[idx]
            if d_i in NYSE_HALF_DAYS_EXT:
                continue
            g = self.tr_gap_at(d_i)
            if g is not None:
                samples.append(g)
                if len(samples) == window:
                    break
        return median(samples) if len(samples) == window else None

    def trailing_o2c_median(self, day: date, window: int = BASELINE_SESSIONS) -> float | None:
        pos = bisect_left(self.dates, day)
        samples: list[float] = []
        for idx in range(pos - 1, -1, -1):
            d_i = self.dates[idx]
            if d_i in NYSE_HALF_DAYS_EXT:
                continue
            r = self.o2c_at(d_i)
            if r is not None:
                samples.append(r)
                if len(samples) == window:
                    break
        return median(samples) if len(samples) == window else None

    def causal_prior_index(self, day: date) -> int | None:
        pos = bisect_left(self.dates, day)
        return (pos - 1) if pos > 0 else None

    def trailing_tr_return(self, day: date, lookback: int) -> float | None:
        p = self.causal_prior_index(day)
        if p is None or p - lookback < 0:
            return None
        c1, c0 = self.tr_close[p], self.tr_close[p - lookback]
        if c1 <= 0 or c0 <= 0 or np.isnan(c1) or np.isnan(c0):
            return None
        return float(c1 / c0 - 1.0)

    def trailing_close_rv(self, day: date, window: int = 20) -> float | None:
        p = self.causal_prior_index(day)
        if p is None or p - window + 1 < 1:
            return None
        arr = self.daily_log_tr[p - window + 1 : p + 1]
        if np.any(np.isnan(arr)):
            return None
        return float(np.std(arr, ddof=1))

    def trailing_gk_stats(self, day: date) -> tuple[float | None, float | None, float | None]:
        p = self.causal_prior_index(day)
        if p is None:
            return None, None, None
        rv1 = float(self.gk_rv[p]) if not np.isnan(self.gk_rv[p]) else None
        rv5 = float(np.nanmean(self.gk_rv[max(0, p - 4) : p + 1])) if p >= 4 else None
        rv20 = float(np.nanmean(self.gk_rv[max(0, p - 19) : p + 1])) if p >= 19 else None
        return rv1, rv5, rv20


def _causal_aligned_corr(a: DailyAssetSeries, b: DailyAssetSeries, day: date, window: int = 60) -> float | None:
    pa = a.causal_prior_index(day)
    if pa is None or pa - window + 1 < 1:
        return None
    xs: list[float] = []
    ys: list[float] = []
    for idx in range(pa - window + 1, pa + 1):
        d = a.dates[idx]
        j = b.date_to_idx.get(d)
        if j is None or j == 0:
            return None
        va, vb = a.daily_log_tr[idx], b.daily_log_tr[j]
        if np.isnan(va) or np.isnan(vb):
            return None
        xs.append(float(va))
        ys.append(float(vb))
    ax = np.asarray(xs, dtype=np.float64)
    ay = np.asarray(ys, dtype=np.float64)
    if np.std(ax) <= 1e-12 or np.std(ay) <= 1e-12:
        return None
    return float(np.corrcoef(ax, ay)[0, 1])


def _extract_named_z(items: list[dict]) -> dict[str, float | None]:
    by_ek = {it["event_key"]: it["surprise_z"] for it in items if it.get("surprise_z") is not None}

    def pick(*names: str) -> float | None:
        for nm in names:
            if nm in by_ek:
                return float(by_ek[nm])
        return None

    return {
        "core_cpi_mom_z": pick("Core Inflation Rate MoM"),
        "core_cpi_yoy_z": pick("Core Inflation Rate YoY"),
        "cpi_mom_z": pick("Inflation Rate MoM"),
        "cpi_yoy_z": pick("Inflation Rate YoY"),
        "nfp_z": pick("Non Farm Payrolls"),
        "unemp_z": pick("Unemployment Rate"),
        "ahe_mom_z": pick("Average Hourly Earnings MoM"),
        "core_pce_mom_z": pick("Core PCE Price Index MoM"),
        "ppi_mom_z": pick("PPI MoM", "Core PPI MoM"),
        "retail_mom_z": pick("Retail Sales MoM"),
        "gdp_z": pick("GDP Growth Rate QoQ"),
        "durable_z": pick("Durable Goods Orders MoM"),
        "claims_z": pick("Initial Jobless Claims"),
    }


def _weighted_family_z(items: list[dict], family: str) -> tuple[float, bool]:
    num = 0.0
    den = 0.0
    for it in items:
        if it["family"] != family or it["surprise_z"] is None:
            continue
        w = 1.0 if it["impact"] == "High" else 0.5
        num += w * float(it["economic_sign"]) * float(it["surprise_z"])
        den += w
    if den <= 0.0:
        return 0.0, False
    return num / den, True


def _format_num(val: float | None, digits: int = 4, signed: bool = False) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "na"
    fmt = f"{{:{'+' if signed else ''}.{digits}f}}"
    return fmt.format(val)


def _format_print_val(val: float | None, unit: str | None) -> str:
    if val is None:
        return "na"
    txt = f"{val:g}"
    if unit:
        return f"{txt}{unit}" if unit == "%" else f"{txt} {unit}"
    return txt


def macro_v3_user_text(row: dict) -> str:
    f = row["features"]
    ts_utc = row["available_at"].replace("T", " ").rstrip("Z")
    lines = [
        "Research signal only. Not a trade and not investment advice.",
        f"Available at (UTC): {ts_utc} ({f['et_clock']} ET, {f['weekday']})",
        "Window: next regular-hours open (09:30 ET)",
        f"Primary family: {row['primary_family']} ({len(row['items'])} concurrent prints)",
        "Scheduled macro bundle:",
    ]
    for it in row["items"]:
        z_str = _format_num(it.get("surprise_z"), 3, signed=True)
        act = _format_print_val(it.get("actual"), it.get("unit"))
        est = _format_print_val(it.get("estimate"), it.get("unit"))
        prev = _format_print_val(it.get("previous"), it.get("unit"))
        lines.append(
            f"- [{it['impact']}/{it['family']}] {it['event']}: "
            f"actual={act}, estimate={est}, prev={prev}, z={z_str}"
        )
    lines.append(
        "Causal bundle signed z: "
        f"inf={_format_num(f['inf_z'], 3, signed=True)}, "
        f"lab={_format_num(f['lab_z'], 3, signed=True)}, "
        f"gro={_format_num(f['gro_z'], 3, signed=True)}, "
        f"hou={_format_num(f['hou_z'], 3, signed=True)}"
    )
    lines.append(
        "Prior market/macro regime (t-1): "
        f"VIX={_format_num(f.get('vix_close'), 2)} (pct252={_format_num(f.get('vix_pctile_252d'), 2)}), "
        f"TNX={_format_num(f.get('tnx_close'), 2)} (20d_bps={_format_num(f.get('tnx_chg_20d_bps'), 1, signed=True)}), "
        f"SPY_TLT_corr60d={_format_num(f.get('spy_tlt_corr_60d'), 3, signed=True)}, "
        f"prior_CPI_YoY={_format_num(f.get('prior_cpi_yoy'), 2)}"
    )
    lines.append(
        "SPY prior state: "
        f"1d={_format_num(f.get('spy_ret_1d'), 4, signed=True)}, "
        f"20d={_format_num(f.get('spy_ret_20d'), 4, signed=True)}, "
        f"gk_rv5d={_format_num(f.get('spy_gk_rv_5d'), 5)}, "
        f"gk_rv20d={_format_num(f.get('spy_gk_rv_20d'), 5)}"
    )
    lines.append("Predict the SPY and TLT excess open-gap buckets and the SPY daily Garman-Klass volatility bucket.")
    return "\n".join(lines)


def macro_v3_assistant_text(row: dict) -> str:
    return "\n".join(
        [
            f"gap_direction: {row['spy_gap_direction']}",
            f"gap: {row['spy_gap_bucket']}",
            f"tlt_direction: {row['tlt_gap_direction']}",
            f"tlt_gap: {row['tlt_gap_bucket']}",
            f"day_vol: {row['spy_day_vol_bucket']}",
        ]
    )


def _assert_v3_no_leakage(row: dict, prompt: str) -> None:
    if "prior 30m" in prompt:
        raise ValueError("macro_v3 prompt cannot include intraday prior 30m")
    non_prior = "\n".join(
        ln
        for ln in prompt.splitlines()
        if not ln.startswith(("SPY prior state:", "Prior market/macro regime (t-1):"))
    )
    for key in ("spy_gap_tr", "spy_gap_excess", "spy_o2c_excess", "tlt_gap_tr", "tlt_gap_excess", "spy_day_gk_rv"):
        val = row.get(key)
        if val is None:
            continue
        needle = f"{float(val):.5f}"
        if needle in non_prior:
            raise ValueError(f"forward value {key}={needle} appeared in non-prior macro_v3 prompt")


def compute_causal_surprises(
    events: Iterable[dict],
    spy_series: DailyAssetSeries,
    skip_counter: Counter[str],
    skipped_rth_events: Counter[str],
) -> tuple[dict[tuple[date, datetime], list[dict]], dict[tuple[date, datetime], dict[str, float | None]]]:
    """Process all US High/Medium pre-open events chronologically with strictly causal expanding z-scores."""
    parsed: list[dict] = []
    for raw in events:
        if raw.get("country") not in (None, "US"):
            continue
        impact = str(raw.get("impact") or "")
        if impact not in ("High", "Medium"):
            continue
        raw_dt = raw.get("date")
        raw_ev = raw.get("event")
        if not raw_dt or not raw_ev:
            continue
        try:
            moment = calendar_time_utc(str(raw_dt))
        except ValueError:
            skip_counter["bad_calendar_ts"] += 1
            continue
        event_str = str(raw_ev).strip()
        ek = normalize_event_name(event_str)
        reason = preopen_reason(moment, ek)
        if reason is not None:
            if impact == "High":
                skip_counter[reason] += 1
                if reason == "misstamped_rth_release":
                    skipped_rth_events[ek] += 1
            continue
        session = moment.astimezone(ET).date()
        if session in NYSE_HALF_DAYS_EXT:
            if impact == "High":
                skip_counter["half_day"] += 1
            continue
        if session not in spy_series.date_to_idx:
            if impact == "High":
                skip_counter["no_session"] += 1
            continue
        parsed.append(
            {
                "available_at": moment.astimezone(timezone.utc),
                "session": session,
                "event": event_str,
                "event_key": ek,
                "impact": impact,
                "family": classify_macro_family(ek),
                "economic_sign": economic_sign(ek),
                "actual": float(raw["actual"]) if raw.get("actual") is not None else None,
                "estimate": float(raw["estimate"]) if raw.get("estimate") is not None else None,
                "previous": float(raw["previous"]) if raw.get("previous") is not None else None,
                "unit": raw.get("unit") or None,
            }
        )

    # Group by exact (session, available_at) timestamp and dedup event_key preferring High + actual+estimate.
    by_ts: dict[tuple[date, datetime], list[dict]] = defaultdict(list)
    for row in parsed:
        by_ts[(row["session"], row["available_at"])].append(row)

    deduped_by_ts: dict[tuple[date, datetime], list[dict]] = {}
    for ts_key, grp in by_ts.items():
        best_by_ek: dict[str, dict] = {}
        for item in grp:
            ek = item["event_key"]
            cur = best_by_ek.get(ek)
            score = (
                1 if item["impact"] == "High" else 0,
                1 if (item["actual"] is not None and item["estimate"] is not None) else 0,
                1 if item["previous"] is not None else 0,
            )
            if cur is None:
                best_by_ek[ek] = {**item, "_score": score}
            elif score > cur["_score"]:
                best_by_ek[ek] = {**item, "_score": score}
        clean = [{k: v for k, v in it.items() if k != "_score"} for it in best_by_ek.values()]
        deduped_by_ts[ts_key] = clean

    past_surprises: dict[str, list[float]] = defaultdict(list)
    last_cpi_yoy: float | None = None
    last_core_cpi_yoy: float | None = None
    cpi_snapshot: dict[tuple[date, datetime], dict[str, float | None]] = {}

    for ts_key in sorted(deduped_by_ts, key=lambda x: (x[1], x[0])):
        cpi_snapshot[ts_key] = {
            "prior_cpi_yoy": last_cpi_yoy,
            "prior_core_cpi_yoy": last_core_cpi_yoy,
        }
        items = deduped_by_ts[ts_key]
        updates: list[tuple[str, float, float | None]] = []
        for item in items:
            act, est = item["actual"], item["estimate"]
            if act is not None and est is not None:
                surp = act - est
                item["surprise"] = surp
                hist = past_surprises[item["event_key"]]
                if len(hist) >= 6:
                    mu = statistics.fmean(hist)
                    sd = statistics.stdev(hist)
                    if sd > 1e-12:
                        z_raw = (surp - mu) / sd
                        item["surprise_z_raw"] = z_raw
                        item["surprise_z"] = max(-5.0, min(5.0, z_raw))
                    else:
                        item["surprise_z_raw"] = None
                        item["surprise_z"] = None
                else:
                    item["surprise_z_raw"] = None
                    item["surprise_z"] = None
                updates.append((item["event_key"], surp, act))
            else:
                item["surprise"] = None
                item["surprise_z_raw"] = None
                item["surprise_z"] = None
                if act is not None:
                    updates.append((item["event_key"], float("nan"), act))

        # Sort concurrent items deterministically by High first, |z| desc, event_key.
        items.sort(
            key=lambda it: (
                0 if it["impact"] == "High" else 1,
                -abs(it["surprise_z"]) if it["surprise_z"] is not None else 0.0,
                it["event_key"],
            )
        )
        # Append AFTER all simultaneous items at ts_key are scored.
        for ek, surp, act in updates:
            if not math.isnan(surp):
                past_surprises[ek].append(surp)
            if ek == "Inflation Rate YoY" and act is not None:
                last_cpi_yoy = act
            elif ek == "Core Inflation Rate YoY" and act is not None:
                last_core_cpi_yoy = act

    return deduped_by_ts, cpi_snapshot


def _attach_1m_book(bars_1m_path: Path) -> BarBook | None:
    if not bars_1m_path.exists():
        return None
    df_1m = pd.read_parquet(bars_1m_path)
    return BarBook(bars_for(df_1m, "SPY"))


def build_macro_v3(
    calendar_path: Path = RAW_DIR / "fmp_calendar_2014_2026.json",
    daily_parquet_path: Path = RAW_DIR / "macro_daily_2013_2026.parquet",
    bars_1m_path: Path = RAW_DIR / "spy_qqq_1min.parquet",
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict:
    daily_df = pd.read_parquet(daily_parquet_path)
    assets: dict[str, DailyAssetSeries] = {
        sym: DailyAssetSeries(sym, daily_df)
        for sym in ("SPY", "QQQ", "IWM", "TLT", "IEF", "SHY", "HYG", "UUP", "GLD", "VIX", "VVIX", "TNX")
    }
    spy = assets["SPY"]
    tlt = assets["TLT"]
    qqq = assets["QQQ"]
    vix = assets["VIX"]
    vvix = assets["VVIX"]
    tnx = assets["TNX"]
    ief = assets["IEF"]
    shy = assets["SHY"]
    hyg = assets["HYG"]
    uup = assets["UUP"]
    iwm = assets["IWM"]
    gld = assets["GLD"]
    book_1m = _attach_1m_book(bars_1m_path)

    cal_rows = json.loads(calendar_path.read_text())
    skip_counts: Counter[str] = Counter()
    skipped_rth_events: Counter[str] = Counter()
    deduped_by_ts, cpi_snapshot = compute_causal_surprises(cal_rows, spy, skip_counts, skipped_rth_events)

    clusters: list[dict] = []
    cluster_id = 0
    for ts_key in sorted(deduped_by_ts, key=lambda x: (x[1], x[0])):
        session, moment = ts_key
        items = deduped_by_ts[ts_key]
        high_items = [it for it in items if it["impact"] == "High"]
        if not high_items:
            continue

        split = assign_split_v3(session)
        if split is None:
            skip_counts["out_of_split_or_embargo"] += 1
            continue

        spy_idx = spy.date_to_idx[session]
        if spy_idx == 0 or not is_consecutive_nyse_day(spy.dates[spy_idx - 1], session):
            skip_counts["missing_prior_session"] += 1
            continue
        prior_session = spy.dates[spy_idx - 1]

        spy_gap_tr = spy.tr_gap_at(session)
        spy_gap_unadj = spy.unadj_gap_at(session)
        spy_gap_base = spy.trailing_tr_gap_median(session, BASELINE_SESSIONS)
        spy_o2c = spy.o2c_at(session)
        spy_o2c_base = spy.trailing_o2c_median(session, BASELINE_SESSIONS)
        tlt_gap_tr = tlt.tr_gap_at(session)
        tlt_gap_base = tlt.trailing_tr_gap_median(session, BASELINE_SESSIONS)
        if None in (spy_gap_tr, spy_gap_unadj, spy_gap_base, spy_o2c, spy_o2c_base, tlt_gap_tr, tlt_gap_base):
            skip_counts["missing_gap_or_baseline"] += 1
            continue

        day_gk_rv = float(spy.gk_rv[spy_idx]) if not np.isnan(spy.gk_rv[spy_idx]) else None
        if day_gk_rv is None:
            skip_counts["missing_gk_rv"] += 1
            continue

        vix_p = vix.causal_prior_index(session)
        if vix_p is None or vix_p < 252:
            skip_counts["missing_vix_history"] += 1
            continue
        vix_close = float(vix.close[vix_p])
        vix_daily_sigma = vix_close / (100.0 * math.sqrt(252.0))
        tlt_rv_20d = tlt.trailing_close_rv(session, 20)
        if tlt_rv_20d is None:
            skip_counts["missing_tlt_rv"] += 1
            continue

        vix_win = vix.close[vix_p - 251 : vix_p + 1]
        vix_pctile = float(np.mean(vix_win <= vix_close))
        vix_chg_5d = float(vix.close[vix_p] - vix.close[vix_p - 5]) if vix_p >= 5 else None
        vix_chg_20d = float(vix.close[vix_p] - vix.close[vix_p - 20]) if vix_p >= 20 else None
        vvix_p = vvix.causal_prior_index(session)
        vvix_close = float(vvix.close[vvix_p]) if vvix_p is not None else None

        spy_gk1, spy_gk5, spy_gk20 = spy.trailing_gk_stats(session)
        vrp_ratio = (vix_daily_sigma / max(spy_gk20, 1e-6)) if spy_gk20 is not None else None
        spy_gk_ratio = (spy_gk1 / max(spy_gk20, 1e-6)) if (spy_gk1 is not None and spy_gk20 is not None) else None

        spy_p = spy.causal_prior_index(session)
        assert spy_p is not None
        spy_dist_200 = (
            float(spy.tr_close[spy_p] / np.mean(spy.tr_close[spy_p - 199 : spy_p + 1]) - 1.0)
            if spy_p >= 199
            else None
        )
        spy_dd_252 = (
            float(spy.tr_close[spy_p] / np.max(spy.tr_close[spy_p - 251 : spy_p + 1]) - 1.0)
            if spy_p >= 251
            else None
        )

        tnx_p = tnx.causal_prior_index(session)
        tnx_close = float(tnx.close[tnx_p]) if tnx_p is not None else None
        tnx_5 = float((tnx.close[tnx_p] - tnx.close[tnx_p - 5]) * 100.0) if (tnx_p is not None and tnx_p >= 5) else None
        tnx_20 = float((tnx.close[tnx_p] - tnx.close[tnx_p - 20]) * 100.0) if (tnx_p is not None and tnx_p >= 20) else None
        tnx_60 = float((tnx.close[tnx_p] - tnx.close[tnx_p - 60]) * 100.0) if (tnx_p is not None and tnx_p >= 60) else None

        tlt_20 = tlt.trailing_tr_return(session, 20)
        shy_20 = shy.trailing_tr_return(session, 20)
        hyg_20 = hyg.trailing_tr_return(session, 20)
        ief_20 = ief.trailing_tr_return(session, 20)
        qqq_20 = qqq.trailing_tr_return(session, 20)
        iwm_20 = iwm.trailing_tr_return(session, 20)

        inf_z, has_inf = _weighted_family_z(items, "inflation")
        lab_z, has_lab = _weighted_family_z(items, "labor")
        gro_z, has_gro = _weighted_family_z(items, "growth_activity")
        hou_z, has_hou = _weighted_family_z(items, "housing")
        abs_zs = [abs(float(it["surprise_z"])) for it in items if it["surprise_z"] is not None]
        has_any_z = len(abs_zs) > 0

        high_fams = {it["family"] for it in high_items}
        primary_fam = next((f for f in FAMILY_PRIORITY if f in high_fams), high_items[0]["family"])
        primary_item = next((it for it in high_items if it["family"] == primary_fam), high_items[0])
        eks = {it["event_key"] for it in items}

        # Causal 1-minute open-30m features/outcomes (strictly for 2024-2026 overlap checks).
        open_rv_1d = open_rv_5d = open_rv_20d = None
        has_1m_bars = False
        gap_raw_1m = gap_excess_1m = excess_5 = excess_30 = excess_60 = rv_30_1m = None
        if book_1m is not None:
            prior_full = book_1m.full_days[: bisect_left(book_1m.full_days, session)]
            rvs: list[float] = []
            for d_p in reversed(prior_full):
                rv = book_1m.open_realized_vol(d_p, 30)
                if rv is not None:
                    rvs.append(rv)
                    if len(rvs) == 20:
                        break
            if len(rvs) >= 1:
                open_rv_1d = rvs[0]
            if len(rvs) >= 5:
                open_rv_5d = sum(rvs[:5]) / 5.0
            if len(rvs) >= 20:
                open_rv_20d = sum(rvs[:20]) / 20.0
            if session in book_1m.by_clock:
                g1m = book_1m.gap_return(session)
                gb1m = book_1m.gap_baseline(session)
                e5 = book_1m.open_forward_return(session, 5)
                b5 = book_1m.open_baseline(session, 5)
                e30 = book_1m.open_forward_return(session, 30)
                b30 = book_1m.open_baseline(session, 30)
                e60 = book_1m.open_forward_return(session, 60)
                b60 = book_1m.open_baseline(session, 60)
                rv30 = book_1m.open_realized_vol(session, 30)
                if None not in (g1m, gb1m, e5, b5, e30, b30, e60, b60, rv30):
                    has_1m_bars = True
                    gap_raw_1m = g1m
                    gap_excess_1m = g1m - gb1m
                    excess_5 = e5 - b5
                    excess_30 = e30 - b30
                    excess_60 = e60 - b60
                    rv_30_1m = rv30

        qqq_gap_tr = qqq.tr_gap_at(session)
        qqq_gap_base = qqq.trailing_tr_gap_median(session, BASELINE_SESSIONS)
        qqq_gap_excess = (qqq_gap_tr - qqq_gap_base) if (qqq_gap_tr is not None and qqq_gap_base is not None) else None

        spy_gap_excess = float(spy_gap_tr - spy_gap_base)
        spy_gap_z = float(spy_gap_excess / max(vix_daily_sigma, 0.0025))
        tlt_gap_excess = float(tlt_gap_tr - tlt_gap_base)
        tlt_gap_z = float(tlt_gap_excess / max(tlt_rv_20d, 0.002))
        spy_o2c_excess = float(spy_o2c - spy_o2c_base)

        local_dt = moment.astimezone(ET)
        cpi_snap = cpi_snapshot[ts_key]
        named_z = _extract_named_z(items)
        cluster_id += 1

        features = {
            "event_family": primary_fam,
            "bundle_count": len(items),
            "inf_z": inf_z,
            "lab_z": lab_z,
            "gro_z": gro_z,
            "hou_z": hou_z,
            "has_inf_z": has_inf,
            "has_lab_z": has_lab,
            "has_gro_z": has_gro,
            "has_hou_z": has_hou,
            "max_abs_z": max(abs_zs) if abs_zs else 0.0,
            **named_z,
            "spy_gk_rv_1d": spy_gk1,
            "spy_gk_rv_5d": spy_gk5,
            "spy_gk_rv_20d": spy_gk20,
            "spy_gk_rv_ratio_1_20": spy_gk_ratio,
            "spy_ret_1d": spy.trailing_tr_return(session, 1),
            "spy_ret_5d": spy.trailing_tr_return(session, 5),
            "spy_ret_20d": spy.trailing_tr_return(session, 20),
            "spy_ret_60d": spy.trailing_tr_return(session, 60),
            "spy_prior_gap": spy.tr_gap_at(prior_session),
            "spy_dist_200ma": spy_dist_200,
            "spy_dd_252d": spy_dd_252,
            "vix_close": vix_close,
            "vix_daily_sigma": vix_daily_sigma,
            "vix_chg_5d": vix_chg_5d,
            "vix_chg_20d": vix_chg_20d,
            "vix_pctile_252d": vix_pctile,
            "vvix_close": vvix_close,
            "vrp_ratio": vrp_ratio,
            "tnx_close": tnx_close,
            "tnx_chg_5d_bps": tnx_5,
            "tnx_chg_20d_bps": tnx_20,
            "tnx_chg_60d_bps": tnx_60,
            "tlt_ret_5d": tlt.trailing_tr_return(session, 5),
            "tlt_ret_20d": tlt_20,
            "tlt_rv_20d": tlt_rv_20d,
            "shy_ret_20d": shy_20,
            "tlt_shy_spread_20d": (tlt_20 - shy_20) if (tlt_20 is not None and shy_20 is not None) else None,
            "spy_tlt_corr_60d": _causal_aligned_corr(spy, tlt, session, 60),
            "hyg_ief_ret_20d": (hyg_20 - ief_20) if (hyg_20 is not None and ief_20 is not None) else None,
            "uup_ret_20d": uup.trailing_tr_return(session, 20),
            "qqq_iwm_ret_20d": (qqq_20 - iwm_20) if (qqq_20 is not None and iwm_20 is not None) else None,
            "gld_ret_20d": gld.trailing_tr_return(session, 20),
            "prior_cpi_yoy": cpi_snap["prior_cpi_yoy"],
            "prior_core_cpi_yoy": cpi_snap["prior_core_cpi_yoy"],
            "weekday": local_dt.strftime("%a"),
            "et_clock": local_dt.strftime("%H:%M"),
            "is_cpi_day": int(any("Inflation Rate" in ek or "CPI" in ek for ek in eks)),
            "is_nfp_day": int("Non Farm Payrolls" in eks or "Unemployment Rate" in eks),
            "is_pce_day": int(any("PCE" in ek for ek in eks)),
            "is_ppi_day": int(any("PPI" in ek or "Producer Price" in ek for ek in eks)),
            "is_gdp_day": int(any("GDP" in ek for ek in eks)),
            "is_retail_day": int(any("Retail Sales" in ek for ek in eks)),
            "is_jobless_day": int("Initial Jobless Claims" in eks),
            "prior_open_rv_30_1d": open_rv_1d,
            "prior_open_rv_30_5d": open_rv_5d,
            "prior_open_rv_30_20d": open_rv_20d,
        }

        clusters.append(
            {
                "label_kind": "macro_v3",
                "session": session.isoformat(),
                "prior_session": prior_session.isoformat(),
                "available_at": moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "et_clock": local_dt.strftime("%H:%M"),
                "weekday": local_dt.strftime("%a"),
                "split": split,
                "burn_in": bool(session < date(2015, 1, 1) or not has_any_z),
                "cluster_id": cluster_id,
                "has_surprise": has_any_z,
                "has_any_z": has_any_z,
                "primary_family": primary_fam,
                "primary_event": primary_item["event"],
                "primary_event_key": primary_item["event_key"],
                "bundle_count": len(items),
                "items": [
                    {
                        **it,
                        "available_at": it["available_at"].astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "session": it["session"].isoformat(),
                    }
                    for it in items
                ],
                "features": features,
                "spy_gap_tr": spy_gap_tr,
                "spy_gap_unadj": spy_gap_unadj,
                "spy_gap_excess": spy_gap_excess,
                "spy_gap_z": spy_gap_z,
                "spy_o2c_excess": spy_o2c_excess,
                "spy_day_gk_rv": day_gk_rv,
                "spy_log_day_gk_rv": math.log(max(day_gk_rv, 1e-8)),
                "tlt_gap_tr": tlt_gap_tr,
                "tlt_gap_excess": tlt_gap_excess,
                "tlt_gap_z": tlt_gap_z,
                "qqq_gap_excess": qqq_gap_excess,
                "has_1m_bars": has_1m_bars,
                "gap_raw_1m": gap_raw_1m,
                "gap_excess_1m": gap_excess_1m,
                "excess_5": excess_5,
                "excess_30": excess_30,
                "excess_60": excess_60,
                "rv_30_1m": rv_30_1m,
            }
        )

    # Fit thresholds strictly on non-burn-in train clusters with surprises.
    train_fit = [r for r in clusters if r["split"] == "train" and not r["burn_in"]]
    if len(train_fit) < 20:
        raise RuntimeError(f"Insufficient train_fit clusters for macro_v3: {len(train_fit)}")

    thresholds = {
        "spy_gap_excess": fit_move_thresholds([r["spy_gap_excess"] for r in train_fit]),
        "spy_gap_z": fit_move_thresholds([r["spy_gap_z"] for r in train_fit]),
        "tlt_gap_excess": fit_move_thresholds([r["tlt_gap_excess"] for r in train_fit]),
        "spy_o2c_excess": fit_move_thresholds([r["spy_o2c_excess"] for r in train_fit]),
    }
    vol_thresholds = {
        "spy_day_gk_rv": fit_vol_thresholds([r["spy_day_gk_rv"] for r in train_fit]),
    }
    rv30_train = [r["rv_30_1m"] for r in clusters if r["split"] == "train" and r["rv_30_1m"] is not None]
    if len(rv30_train) >= 10:
        vol_thresholds["rv_30_1m"] = fit_vol_thresholds(rv30_train)

    for row in clusters:
        row["spy_gap_bucket"] = move_bucket(row["spy_gap_excess"], thresholds["spy_gap_excess"])
        row["spy_gap_direction"] = direction_from_bucket(row["spy_gap_bucket"])
        row["spy_gap_z_bucket"] = move_bucket(row["spy_gap_z"], thresholds["spy_gap_z"])
        row["spy_gap_z_direction"] = direction_from_bucket(row["spy_gap_z_bucket"])
        row["tlt_gap_bucket"] = move_bucket(row["tlt_gap_excess"], thresholds["tlt_gap_excess"])
        row["tlt_gap_direction"] = direction_from_bucket(row["tlt_gap_bucket"])
        row["spy_o2c_bucket"] = move_bucket(row["spy_o2c_excess"], thresholds["spy_o2c_excess"])
        row["spy_o2c_direction"] = direction_from_bucket(row["spy_o2c_bucket"])
        row["spy_day_vol_bucket"] = vol_bucket(row["spy_day_gk_rv"], vol_thresholds["spy_day_gk_rv"])
        if row["rv_30_1m"] is not None and "rv_30_1m" in vol_thresholds:
            row["rv_30_1m_bucket"] = vol_bucket(row["rv_30_1m"], vol_thresholds["rv_30_1m"])
        else:
            row["rv_30_1m_bucket"] = None

        prompt = macro_v3_user_text(row)
        _assert_v3_no_leakage(row, prompt)
        row["messages"] = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": macro_v3_assistant_text(row)},
        ]

    output_dir.mkdir(parents=True, exist_ok=True)
    split_counts: dict[str, int] = {}
    for split_name in ("train", "val", "test"):
        sub = [r for r in clusters if r["split"] == split_name]
        split_counts[split_name] = len(sub)
        (output_dir / f"{split_name}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in sub)
        )

    # Crosswalk check against v2 next_open_val sessions (dates and counts, non-test only).
    v2_val_sessions: set[str] = set()
    if V2_VAL_PATH.exists():
        v2_val_sessions = {
            json.loads(line)["session"]
            for line in V2_VAL_PATH.read_text().splitlines()
            if line.strip()
        }
    v3_val_sessions = {r["session"] for r in clusters if r["split"] == "val"}
    matched_val = sorted(v2_val_sessions & v3_val_sessions)
    missed_val = sorted(v2_val_sessions - v3_val_sessions)

    by_year = Counter(r["session"][:4] for r in clusters if not r["burn_in"])
    all_by_year = Counter(r["session"][:4] for r in clusters)
    ev_counts = Counter(
        it["event_key"]
        for r in clusters
        if not r["burn_in"]
        for it in r["items"]
        if it["surprise_z"] is not None
    )

    report = {
        "version": "macro_v3",
        "splits": split_counts,
        "train_fit_count": len(train_fit),
        "burn_in_count": sum(1 for r in clusters if r["burn_in"]),
        "non_burn_in_by_year": dict(sorted(by_year.items())),
        "all_clusters_by_year": dict(sorted(all_by_year.items())),
        "family_counts_non_burn_in": dict(Counter(r["primary_family"] for r in clusters if not r["burn_in"])),
        "thresholds": thresholds,
        "vol_thresholds": vol_thresholds,
        "val_crosswalk_v2": {
            "v2_val_sessions": len(v2_val_sessions),
            "v3_val_sessions": len(v3_val_sessions),
            "matched_sessions": len(matched_val),
            "missed_v2_sessions": missed_val,
        },
        "skip_counts": dict(skip_counts.most_common()),
        "top_skipped_rth_events": dict(skipped_rth_events.most_common(25)),
        "top_40_z_event_keys": dict(ev_counts.most_common(40)),
    }
    (output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build 12-year causal macro_v3 dataset.")
    parser.add_argument("--calendar", type=Path, default=RAW_DIR / "fmp_calendar_2014_2026.json")
    parser.add_argument("--daily-parquet", type=Path, default=RAW_DIR / "macro_daily_2013_2026.parquet")
    parser.add_argument("--bars-1m", type=Path, default=RAW_DIR / "spy_qqq_1min.parquet")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)

    report = build_macro_v3(
        calendar_path=args.calendar,
        daily_parquet_path=args.daily_parquet,
        bars_1m_path=args.bars_1m,
        output_dir=args.out,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

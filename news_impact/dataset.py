"""Causal macro release dataset helpers, gap/volatility targets, and calendar filters."""

from __future__ import annotations

import json
import math
import re
import statistics
from bisect import bisect_left
from collections import Counter, defaultdict
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
V3_DIR = ROOT / "data" / "labels_macro_v3"
EVALS_DIR = ROOT / "data" / "evals"
ET = ZoneInfo("America/New_York")

MOVE_BUCKETS = ("down_big", "down", "flat", "up", "up_big")
VOL_BUCKETS = ("low", "mid", "high")
BUCKET_ORDINAL = {"down_big": -2, "down": -1, "flat": 0, "up": 1, "up_big": 2}
DIRECTIONS = ("down", "flat", "up")
BASELINE_SESSIONS = 20
PRE_OPEN_START, RTH_OPEN, RTH_CLOSE = time(6, 0), time(9, 30), time(16, 0)
EMBARGO_DAYS = {date(2025, 12, 31), date(2026, 1, 1), date(2026, 5, 31), date(2026, 6, 1)}

FAMILY_PRIORITY = ("inflation", "labor", "growth_activity", "housing", "fed")
INFLATION_KW = ("Inflation", "CPI", "Producer Price", "PCE", "Import Prices", "Export Prices", "GDP Price", "Employment Cost", "Unit Labor Costs")
LABOR_KW = ("Payroll", "Unemployment", "Jobless", "ADP", "Hourly Earnings", "Participation Rate", "Challenger", "Average Weekly Hours")
HOUSING_KW = ("Housing Starts", "Building Permits")
FED_KW = ("FOMC", "Fed ", "Interest Rate", "Press Conference", "Monetary Policy", "Powell", "Yellen", "Jackson Hole")
REGIONAL_FED = ("Philadelphia Fed", "Dallas Fed", "Richmond Fed", "Kansas Fed", "Chicago Fed")
COUNTER_CYCLICAL_KW = ("Unemployment", "Jobless", "Layoffs", "Challenger")
RTH_ONLY_SUBS = (
    "ISM Manufacturing", "ISM Services", "ISM Non-Manufacturing", "JOLTs", "Existing Home Sales",
    "New Home Sales", "Pending Home Sales", "Michigan Consumer", "Michigan Inflation", "Michigan 1 Year",
    "Michigan 5 Year", "Factory Orders", "Wholesale Inventories", "Business Inventories", "Construction Spending",
    "CB Consumer Confidence", "S&P Global", "Markit", "FOMC", "Fed Interest Rate", "Press Conference",
    "Beige Book", "Fed Chair", "Monetary Policy Report",
)
_PERIOD_RE = re.compile(r"\s*\((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Q[1-4])(?:/\d{1,2})?\)\s*$")


def load_jsonl(path: Path, *, allow_test: bool = False) -> list[dict]:
    if not allow_test and "test" in path.name:
        raise RuntimeError(f"Refusing to open sealed test split: {path}")
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def median(values: list[float]) -> float:
    s = sorted(values)
    m = len(s) // 2
    return s[m] if len(s) % 2 else 0.5 * (s[m - 1] + s[m])


def normalize_event_name(event: str) -> str:
    return _PERIOD_RE.sub("", event).strip()


def classify_macro_family(event_key: str) -> str:
    if any(k in event_key for k in INFLATION_KW):
        return "inflation"
    if any(k in event_key for k in LABOR_KW):
        return "labor"
    if any(k in event_key for k in HOUSING_KW):
        return "housing"
    if not any(r in event_key for r in REGIONAL_FED) and any(k in event_key for k in FED_KW):
        return "fed"
    return "growth_activity"


def economic_sign(event_key: str) -> float:
    return -1.0 if any(k in event_key for k in COUNTER_CYCLICAL_KW) else 1.0


def direction_from_bucket(bucket: str) -> str:
    return "flat" if bucket == "flat" else ("down" if bucket.startswith("down") else "up")


def fit_move_thresholds(values: list[float]) -> dict[str, float]:
    if len(values) < 2:
        raise ValueError("need at least two excess moves")
    scale = statistics.stdev(values)
    return {"flat": 0.25 * scale, "big": scale, "scale": scale}


def move_bucket(value: float, thresholds: dict[str, float]) -> str:
    mag = abs(value)
    if mag < thresholds["flat"]:
        return "flat"
    name = "down" if value < 0 else "up"
    return f"{name}_big" if mag >= thresholds["big"] else name


def fit_vol_thresholds(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    if len(ordered) < 3:
        raise ValueError("need at least three volatility values")
    return {"low": ordered[round((len(ordered) - 1) / 3)], "high": ordered[round(2 * (len(ordered) - 1) / 3)]}


def vol_bucket(value: float, thresholds: dict[str, float]) -> str:
    return "low" if value < thresholds["low"] else ("high" if value >= thresholds["high"] else "mid")


def calendar_time_utc(value: str) -> datetime:
    """Parse FMP calendar timestamp (stored as naive UTC) into UTC datetime."""
    t = value.strip().replace("T", " ").rstrip("Z")
    if "+" in t[10:]:
        t = t[: t.find("+", 10)]
    if len(t) <= 10:
        raise ValueError(f"date-only timestamp: {value}")
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(t.strip(), fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    raise ValueError(f"unparsed timestamp: {value}")


def _obs_holiday(y: int, m: int, d: int) -> date:
    dt = date(y, m, d)
    return dt - timedelta(days=1) if dt.weekday() == 5 else (dt + timedelta(days=1) if dt.weekday() == 6 else dt)


def _nth_wd(y: int, m: int, wd: int, n: int) -> date:
    f = date(y, m, 1)
    return f + timedelta(days=(wd - f.weekday()) % 7 + 7 * (n - 1))


def _last_wd(y: int, m: int, wd: int) -> date:
    last = date(y, 12, 31) if m == 12 else date(y, m + 1, 1) - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - wd) % 7)


def _good_friday(y: int) -> date:
    a, b, c = y % 19, y // 100, y % 100
    d, e, f = b // 4, b % 4, (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    return date(y, (h + l - 7 * m + 114) // 31, ((h + l - 7 * m + 114) % 31) + 1) - timedelta(days=2)


def build_nyse_holidays(start_y: int = 2012, end_y: int = 2026) -> frozenset[date]:
    hol = {date(2012, 10, 29), date(2012, 10, 30), date(2018, 12, 5), date(2025, 1, 9)}
    for y in range(start_y, end_y + 1):
        j1 = date(y, 1, 1)
        if j1.weekday() in (5, 6):
            if j1.weekday() == 6:
                hol.add(date(y, 1, 2))
        else:
            hol.add(j1)
        hol.update({_nth_wd(y, 1, 0, 3), _nth_wd(y, 2, 0, 3), _good_friday(y), _last_wd(y, 5, 0),
                    _obs_holiday(y, 7, 4), _nth_wd(y, 9, 0, 1), _nth_wd(y, 11, 3, 4), _obs_holiday(y, 12, 25)})
        if y >= 2022:
            hol.add(_obs_holiday(y, 6, 19))
    return frozenset(hol)


NYSE_HOLIDAYS = build_nyse_holidays()
NYSE_HALF_DAYS = frozenset(
    d for y in range(2012, 2027) for d in (
        _nth_wd(y, 11, 3, 4) + timedelta(days=1),
        date(y, 7, 3) if date(y, 7, 3).weekday() < 4 and date(y, 7, 4) in NYSE_HOLIDAYS else None,
        date(y, 12, 24) if date(y, 12, 24).weekday() < 4 and date(y, 12, 24) not in NYSE_HOLIDAYS else None,
    ) if d is not None
)


def is_consecutive_nyse_day(prior_day: date, day: date) -> bool:
    delta = (day - prior_day).days
    if delta <= 0 or delta > 5:
        return False
    cur = prior_day + timedelta(days=1)
    while cur < day:
        if cur.weekday() < 5 and cur not in NYSE_HOLIDAYS:
            return False
        cur += timedelta(days=1)
    return True


def preopen_reason(moment: datetime, event_key: str) -> str | None:
    lt = moment.astimezone(ET).timetz().replace(tzinfo=None)
    if lt >= RTH_CLOSE:
        return "after_hours"
    if lt >= RTH_OPEN:
        return "in_rth"
    if lt < PRE_OPEN_START:
        return "suspicious_preopen_clock"
    if any(s in event_key for s in RTH_ONLY_SUBS) and not any(r in event_key for r in REGIONAL_FED):
        return "misstamped_rth_release"
    return None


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
    """Dividend-adjusted daily OHLC gaps and Garman-Klass volatility for one symbol."""

    def __init__(self, symbol: str, df: pd.DataFrame) -> None:
        sub = df[df["symbol"] == symbol].sort_values("date").reset_index(drop=True)
        self.dates = [date.fromisoformat(str(d)[:10]) for d in sub["date"]]
        self.date_to_idx = {d: i for i, d in enumerate(self.dates)}
        self.open = sub["open"].to_numpy(dtype=np.float64)
        self.high = sub["high"].to_numpy(dtype=np.float64)
        self.low = sub["low"].to_numpy(dtype=np.float64)
        self.close = sub["close"].to_numpy(dtype=np.float64)
        self.div = sub["dividend"].to_numpy(dtype=np.float64)
        n = len(self.dates)
        self.gk_rv = np.full(n, np.nan, dtype=np.float64)
        for i in range(n):
            o, h, l, c = self.open[i], self.high[i], self.low[i], self.close[i]
            if o > 0 and h > 0 and l > 0 and c > 0 and h >= l:
                self.gk_rv[i] = math.sqrt(max(1e-10, 0.5 * math.log(h / l) ** 2 - (2.0 * math.log(2.0) - 1.0) * math.log(c / o) ** 2))

    def tr_gap_at(self, day: date) -> float | None:
        idx = self.date_to_idx.get(day)
        if not idx or not is_consecutive_nyse_day(self.dates[idx - 1], day):
            return None
        pc = self.close[idx - 1]
        return float((self.open[idx] + self.div[idx]) / pc - 1.0) if (pc > 0 and self.open[idx] > 0) else None

    def trailing_tr_gap_median(self, day: date, window: int = BASELINE_SESSIONS) -> float | None:
        pos = bisect_left(self.dates, day)
        samples: list[float] = []
        for idx in range(pos - 1, 0, -1):
            if self.dates[idx] in NYSE_HALF_DAYS:
                continue
            g = self.tr_gap_at(self.dates[idx])
            if g is not None:
                samples.append(g)
                if len(samples) == window:
                    return median(samples)
        return None


def compute_causal_surprises(cal_rows: list[dict], valid_dates: set[date] | DailyAssetSeries) -> dict[tuple[date, datetime], list[dict]]:
    """Standardize surprises strictly against earlier prints of the same event_key (min_hist=6)."""
    dset = valid_dates.date_to_idx if isinstance(valid_dates, DailyAssetSeries) else valid_dates
    by_ts: dict[tuple[date, datetime], list[dict]] = defaultdict(list)
    for raw in cal_rows:
        imp = str(raw.get("impact") or "").strip()
        if str(raw.get("country") or "").upper() != "US" or imp not in ("High", "Medium"):
            continue
        if not raw.get("date") or not raw.get("event"):
            continue
        moment = calendar_time_utc(str(raw["date"]))
        ek = normalize_event_name(str(raw["event"]))
        if preopen_reason(moment, ek) is not None:
            continue
        sess = moment.astimezone(ET).date()
        if sess in NYSE_HALF_DAYS or sess not in dset:
            continue
        by_ts[(sess, moment)].append({
            "available_at": moment, "session": sess, "event": str(raw["event"]).strip(), "event_key": ek,
            "impact": imp, "family": classify_macro_family(ek), "economic_sign": economic_sign(ek),
            "actual": float(raw["actual"]) if raw.get("actual") is not None else None,
            "estimate": float(raw["estimate"]) if raw.get("estimate") is not None else None,
            "previous": float(raw["previous"]) if raw.get("previous") is not None else None,
            "unit": raw.get("unit") or None,
        })

    past: dict[str, list[float]] = defaultdict(list)
    out: dict[tuple[date, datetime], list[dict]] = {}
    for ts_key in sorted(by_ts, key=lambda x: (x[1], x[0])):
        best: dict[str, dict] = {}
        for it in by_ts[ts_key]:
            sc = (int(it["impact"] == "High"), int(it["actual"] is not None and it["estimate"] is not None), int(it["previous"] is not None))
            cur = best.get(it["event_key"])
            if cur is None or sc > cur["_sc"]:
                best[it["event_key"]] = {**it, "_sc": sc}
        items = [{k: v for k, v in v.items() if k != "_sc"} for v in best.values()]
        updates: list[tuple[str, float]] = []
        for it in items:
            act, est = it["actual"], it["estimate"]
            if act is not None and est is not None:
                surp = act - est
                it["surprise"] = surp
                hist = past[it["event_key"]]
                sd = statistics.stdev(hist) if len(hist) >= 6 else 0.0
                it["surprise_z"] = max(-5.0, min(5.0, (surp - statistics.fmean(hist)) / sd)) if sd > 1e-12 else None
                updates.append((it["event_key"], surp))
            else:
                it["surprise"] = it["surprise_z"] = None
        items.sort(key=lambda x: (0 if x["impact"] == "High" else 1, -(abs(x["surprise_z"]) if x["surprise_z"] is not None else 0.0), x["event_key"]))
        for ek, surp in updates:
            past[ek].append(surp)
        out[ts_key] = items
    return out

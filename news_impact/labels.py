"""Label SPY excess moves without using a price from before the headline as the outcome.

Regular-hours labels anchor to the last fully closed 1-minute bar at or before
the headline, and compute forward excess moves at +5, +30, and +60 minutes.

Next-open labels handle pre-open high-impact releases (06:00 to 09:29 ET): the
gap is from the prior trading session's close to the 09:30 ET open, and +5, +30,
and +60 minute excess moves are measured from that 09:30 ET open.
"""

from __future__ import annotations

import math
import re
import statistics
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
HORIZONS = (5, 30, 60)
BASELINE_SESSIONS = 20
CLUSTER_GAP = timedelta(minutes=5)
RELEASE_MATCH = timedelta(minutes=2)
RTH_OPEN = time(9, 30)
RTH_CLOSE = time(16, 0)
PRE_OPEN_START = time(6, 0)
MAX_GAP_CALENDAR_DAYS = 4
EMBARGO_DAYS = {
    date(2025, 12, 31),
    date(2026, 1, 1),
    date(2026, 5, 31),
    date(2026, 6, 1),
}
NYSE_HOLIDAYS: frozenset[date] = frozenset(
    {
        # 2024
        date(2024, 1, 1),
        date(2024, 1, 15),
        date(2024, 2, 19),
        date(2024, 3, 29),
        date(2024, 5, 27),
        date(2024, 6, 19),
        date(2024, 7, 4),
        date(2024, 9, 2),
        date(2024, 11, 28),
        date(2024, 12, 25),
        # 2025 (2025-01-09: National Day of Mourning for Jimmy Carter)
        date(2025, 1, 1),
        date(2025, 1, 9),
        date(2025, 1, 20),
        date(2025, 2, 17),
        date(2025, 4, 18),
        date(2025, 5, 26),
        date(2025, 6, 19),
        date(2025, 7, 4),
        date(2025, 9, 1),
        date(2025, 11, 27),
        date(2025, 12, 25),
        # 2026
        date(2026, 1, 1),
        date(2026, 1, 19),
        date(2026, 2, 16),
        date(2026, 4, 3),
        date(2026, 5, 25),
        date(2026, 6, 19),
        date(2026, 7, 3),
        date(2026, 9, 7),
        date(2026, 11, 26),
        date(2026, 12, 25),
    }
)
RTH_ONLY_EVENTS: frozenset[str] = frozenset(
    {
        "FOMC Statement",
        "FOMC Minutes",
        "FOMC Economic Projections",
        "Fed Interest Rate Decision",
        "Press Conference",
        "CB Consumer Confidence",
        "S&P Global Manufacturing PMI",
        "S&P Global Services PMI",
        "ISM Manufacturing PMI",
        "ISM Services PMI",
        "JOLTs Job Openings",
        "Michigan Consumer Sentiment",
        "Existing Home Sales",
        "Existing Home Sales MoM",
        "New Home Sales",
        "New Home Sales MoM",
        "Monetary Policy Report",
    }
)
EVENT_PERIOD_RE = re.compile(
    r"\s*\((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Q[1-4])(?:/\d{1,2})?\)\s*$"
)


@dataclass(frozen=True)
class Bar:
    start: datetime
    close: float
    open: float | None = None

    def __post_init__(self) -> None:
        if self.start.tzinfo is None:
            raise ValueError("bar start must be timezone-aware")

    @property
    def end(self) -> datetime:
        return self.start + timedelta(minutes=1)

    @property
    def session(self) -> date:
        return self.start.astimezone(ET).date()

    @property
    def clock(self) -> time:
        return self.start.astimezone(ET).timetz().replace(tzinfo=None)


def median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def normalize_title(title: str) -> str:
    return "".join(character.lower() for character in title if character.isalnum())


def normalize_event_name(event: str) -> str:
    return EVENT_PERIOD_RE.sub("", event).strip()


def is_consecutive_nyse_session(prior_day: date, day: date) -> bool:
    """True when no scheduled NYSE weekday session lies strictly between prior_day and day."""
    delta = (day - prior_day).days
    if delta <= 0 or delta > MAX_GAP_CALENDAR_DAYS:
        return False
    cursor = prior_day + timedelta(days=1)
    while cursor < day:
        if cursor.weekday() < 5 and cursor not in NYSE_HOLIDAYS:
            return False
        cursor += timedelta(days=1)
    return True


def session_is_full(bars: list[Bar]) -> bool:
    """A full session still has a bar at or after 15:00 ET. Early closes do not."""
    last = max(bars, key=lambda bar: bar.start)
    local = last.start.astimezone(ET)
    return (local.hour, local.minute) >= (15, 0)


class BarBook:
    """Regular-hours bars for one symbol, keyed by session and by Eastern clock time."""

    def __init__(self, bars: list[Bar]) -> None:
        grouped: dict[date, list[Bar]] = defaultdict(list)
        for bar in bars:
            if RTH_OPEN <= bar.clock < RTH_CLOSE:
                grouped[bar.session].append(bar)
        self.by_clock: dict[date, dict[time, Bar]] = {}
        self.session_close: dict[date, Bar] = {}
        self.full_days: list[date] = []
        self.half_days: list[date] = []
        for day, day_bars in grouped.items():
            self.session_close[day] = max(day_bars, key=lambda bar: bar.start)
            if session_is_full(day_bars):
                self.by_clock[day] = {bar.clock: bar for bar in day_bars}
                self.full_days.append(day)
            else:
                self.half_days.append(day)
        self.full_days.sort()
        self.half_days.sort()
        self._half_day_set: set[date] = set(self.half_days)
        self.all_days: list[date] = sorted(self.session_close)
        self._baseline_cache: dict[tuple[date, time, int], float | None] = {}
        self._open_baseline_cache: dict[tuple[date, int], float | None] = {}
        self._gap_baseline_cache: dict[date, float | None] = {}

    def base_bar(self, moment: datetime) -> Bar | None:
        local = moment.astimezone(ET)
        day = local.date()
        clocks = self.by_clock.get(day)
        if not clocks:
            return None
        target_start = local.replace(second=0, microsecond=0) - timedelta(minutes=1)
        if target_start.date() != day:
            return None
        base = clocks.get(target_start.time())
        if base is None:
            return None
        if base.end <= moment and moment - base.end < timedelta(minutes=1):
            return base
        return None

    def open_bar(self, day: date) -> Bar | None:
        bar = self.by_clock.get(day, {}).get(RTH_OPEN)
        if bar is None or bar.open is None or bar.open <= 0:
            return None
        return bar

    def prior_close_bar(self, day: date) -> Bar | None:
        idx = bisect_left(self.all_days, day)
        if idx == 0:
            return None
        prior_day = self.all_days[idx - 1]
        if not is_consecutive_nyse_session(prior_day, day):
            return None
        bar = self.session_close.get(prior_day)
        if bar is None or bar.close <= 0:
            return None
        return bar

    def gap_return(self, day: date) -> float | None:
        op = self.open_bar(day)
        prev = self.prior_close_bar(day)
        if op is None or op.open is None or prev is None or prev.close <= 0:
            return None
        return op.open / prev.close - 1.0

    def forward_return(self, day: date, base: Bar, minutes: int) -> float | None:
        # Clock arithmetic stays on the Eastern session clock, including DST days.
        target_clock = (datetime.combine(day, base.clock) + timedelta(minutes=minutes)).time()
        target = self.by_clock[day].get(target_clock)
        if target is None or base.close <= 0 or target.close <= 0:
            return None
        return target.close / base.close - 1.0

    def open_forward_return(self, day: date, minutes: int) -> float | None:
        if minutes < 1:
            raise ValueError("minutes must be positive")
        op = self.open_bar(day)
        if op is None or op.open is None or op.open <= 0:
            return None
        target_clock = (datetime.combine(day, RTH_OPEN) + timedelta(minutes=minutes - 1)).time()
        target = self.by_clock[day].get(target_clock)
        if target is None or target.close <= 0:
            return None
        return target.close / op.open - 1.0

    def prior_return(self, day: date, base: Bar, minutes: int = 30) -> float | None:
        earlier_clock = (datetime.combine(day, base.clock) - timedelta(minutes=minutes)).time()
        earlier = self.by_clock[day].get(earlier_clock)
        if earlier is None or earlier.close <= 0 or base.close <= 0:
            return None
        return base.close / earlier.close - 1.0

    def realized_vol(self, day: date, base: Bar, minutes: int = 30) -> float | None:
        squares: list[float] = []
        previous = base
        for step in range(1, minutes + 1):
            clock = (datetime.combine(day, base.clock) + timedelta(minutes=step)).time()
            nxt = self.by_clock[day].get(clock)
            if nxt is None or previous.close <= 0 or nxt.close <= 0:
                return None
            squares.append(math.log(nxt.close / previous.close) ** 2)
            previous = nxt
        return math.sqrt(sum(squares))

    def open_realized_vol(self, day: date, minutes: int = 30) -> float | None:
        op = self.open_bar(day)
        if op is None or op.open is None or op.open <= 0 or op.close <= 0:
            return None
        squares = [math.log(op.close / op.open) ** 2]
        previous = op
        for step in range(1, minutes):
            clock = (datetime.combine(day, RTH_OPEN) + timedelta(minutes=step)).time()
            nxt = self.by_clock[day].get(clock)
            if nxt is None or previous.close <= 0 or nxt.close <= 0:
                return None
            squares.append(math.log(nxt.close / previous.close) ** 2)
            previous = nxt
        return math.sqrt(sum(squares))

    def baseline(self, day: date, base: Bar, minutes: int) -> float | None:
        key = (day, base.clock, minutes)
        if key in self._baseline_cache:
            return self._baseline_cache[key]
        samples: list[float] = []
        end_idx = bisect_left(self.full_days, day)
        for idx in range(end_idx - 1, -1, -1):
            prior = self.full_days[idx]
            match = self.by_clock[prior].get(base.clock)
            if match is None:
                continue
            value = self.forward_return(prior, match, minutes)
            if value is None:
                continue
            samples.append(value)
            if len(samples) == BASELINE_SESSIONS:
                break
        result = median(samples) if len(samples) == BASELINE_SESSIONS else None
        self._baseline_cache[key] = result
        return result

    def gap_baseline(self, day: date) -> float | None:
        if day in self._gap_baseline_cache:
            return self._gap_baseline_cache[day]
        samples: list[float] = []
        end_idx = bisect_left(self.full_days, day)
        for idx in range(end_idx - 1, -1, -1):
            prior = self.full_days[idx]
            value = self.gap_return(prior)
            if value is None:
                continue
            samples.append(value)
            if len(samples) == BASELINE_SESSIONS:
                break
        result = median(samples) if len(samples) == BASELINE_SESSIONS else None
        self._gap_baseline_cache[day] = result
        return result

    def open_baseline(self, day: date, minutes: int) -> float | None:
        key = (day, minutes)
        if key in self._open_baseline_cache:
            return self._open_baseline_cache[key]
        samples: list[float] = []
        end_idx = bisect_left(self.full_days, day)
        for idx in range(end_idx - 1, -1, -1):
            prior = self.full_days[idx]
            value = self.open_forward_return(prior, minutes)
            if value is None:
                continue
            samples.append(value)
            if len(samples) == BASELINE_SESSIONS:
                break
        result = median(samples) if len(samples) == BASELINE_SESSIONS else None
        self._open_baseline_cache[key] = result
        return result


def label_window_reason(moment: datetime) -> str | None:
    """None when a +60 minute window fits inside 09:30-16:00 ET."""
    local = moment.astimezone(ET)
    open_at = local.replace(hour=9, minute=30, second=0, microsecond=0)
    close_at = local.replace(hour=16, minute=0, second=0, microsecond=0)
    if local < open_at or local >= close_at:
        return "outside_rth"
    if local + timedelta(minutes=60) > close_at:
        return "window_outside_session"
    return None


def next_open_window_reason(moment: datetime, event: str | None = None) -> str | None:
    """None when moment is a valid pre-open US release (06:00-09:29 ET)."""
    local_time = moment.astimezone(ET).timetz().replace(tzinfo=None)
    if local_time >= RTH_CLOSE:
        return "after_hours"
    if local_time >= RTH_OPEN:
        return "in_rth"
    if local_time < PRE_OPEN_START:
        return "suspicious_preopen_clock"
    if event is not None and normalize_event_name(event) in RTH_ONLY_EVENTS:
        return "misstamped_rth_release"
    return None


def dedupe_rows(rows: list[dict]) -> list[dict]:
    """Keep the earliest row for each URL and for each normalized title."""
    ordered = sorted(rows, key=lambda row: row["available_at"])
    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    kept: list[dict] = []
    for row in ordered:
        url = (row.get("url") or "").strip()
        title_key = normalize_title(row.get("title") or "")
        if url and url in seen_urls:
            continue
        if title_key and title_key in seen_titles:
            continue
        if url:
            seen_urls.add(url)
        if title_key:
            seen_titles.add(title_key)
        kept.append(row)
    return kept


def assign_clusters(rows: list[dict]) -> None:
    ordered = sorted(rows, key=lambda row: row["available_at"])
    cluster_id = 0
    previous: datetime | None = None
    for row in ordered:
        moment = row["available_at"]
        if previous is None or moment - previous > CLUSTER_GAP:
            cluster_id += 1
        row["cluster_id"] = cluster_id
        previous = moment
    counts = Counter(row["cluster_id"] for row in ordered)
    for row in ordered:
        row["cluster_size"] = counts[row["cluster_id"]]


def drop_headlines_near_releases(headlines: list[dict], releases: list[dict]) -> list[dict]:
    """A high-impact release owns its minute. A nearby headline is the same event."""
    release_times = [row["available_at"] for row in releases]
    kept: list[dict] = []
    for headline in headlines:
        moment = headline["available_at"]
        if any(abs(moment - release) <= RELEASE_MATCH for release in release_times):
            continue
        kept.append(headline)
    return kept


def assign_split(day: date) -> str | None:
    if day in EMBARGO_DAYS:
        return None
    if date(2024, 1, 1) <= day <= date(2025, 12, 30):
        return "train"
    if date(2026, 1, 2) <= day <= date(2026, 5, 30):
        return "val"
    if date(2026, 6, 2) <= day <= date(2026, 11, 30):
        return "test"
    return None


def fit_move_thresholds(values: list[float]) -> dict[str, float]:
    if len(values) < 2:
        raise ValueError("need at least two train excess moves")
    scale = statistics.stdev(values)
    return {"flat": 0.25 * scale, "big": scale, "scale": scale}


def move_bucket(value: float, thresholds: dict[str, float]) -> str:
    magnitude = abs(value)
    if magnitude < thresholds["flat"]:
        return "flat"
    name = "down" if value < 0 else "up"
    if magnitude >= thresholds["big"]:
        return f"{name}_big"
    return name


def direction_from_bucket(bucket: str) -> str:
    if bucket == "flat":
        return "flat"
    if bucket.startswith("down"):
        return "down"
    return "up"


def fit_vol_thresholds(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    if len(ordered) < 3:
        raise ValueError("need at least three train volatility values")

    def quantile(fraction: float) -> float:
        index = int(round(fraction * (len(ordered) - 1)))
        return ordered[index]

    return {"low": quantile(1 / 3), "high": quantile(2 / 3)}


def vol_bucket(value: float, thresholds: dict[str, float]) -> str:
    if value < thresholds["low"]:
        return "low"
    if value >= thresholds["high"]:
        return "high"
    return "mid"


def fit_surprise_stats(rows: list[dict]) -> dict[str, tuple[float, float]]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row.get("split") != "train" or row.get("surprise") is None or not row.get("event"):
            continue
        event_key = normalize_event_name(str(row["event"]))
        grouped[event_key].append(float(row["surprise"]))
    stats: dict[str, tuple[float, float]] = {}
    for event_key, values in grouped.items():
        if len(values) < 2:
            continue
        scale = statistics.stdev(values)
        if scale == 0:
            continue
        stats[event_key] = (statistics.fmean(values), scale)
    return stats


def label_returns(book: BarBook, moment: datetime) -> dict | str:
    """Excess returns for one timestamp, or a short skip reason."""
    reason = label_window_reason(moment)
    if reason:
        return reason
    day = moment.astimezone(ET).date()
    if day in book._half_day_set:
        return "half_day"
    if day not in book.by_clock:
        return "no_session"
    base = book.base_bar(moment)
    if base is None:
        return "no_base_bar"
    labeled: dict = {
        "session": day,
        "base_at": base.end,
        "prior_30m_return": book.prior_return(day, base),
    }
    for minutes in HORIZONS:
        raw = book.forward_return(day, base, minutes)
        usual = book.baseline(day, base, minutes)
        if raw is None or usual is None:
            return f"no_{minutes}m_baseline"
        labeled[f"raw_{minutes}"] = raw
        labeled[f"baseline_{minutes}"] = usual
        labeled[f"excess_{minutes}"] = raw - usual
    vol = book.realized_vol(day, base)
    if vol is None:
        return "no_vol"
    labeled["rv_30"] = vol
    return labeled


def label_next_open(book: BarBook, moment: datetime, event: str | None = None) -> dict | str:
    """Gap and post-open excess returns for one pre-open timestamp, or a short skip reason."""
    reason = next_open_window_reason(moment, event=event)
    if reason:
        return reason
    day = moment.astimezone(ET).date()
    if day in book._half_day_set:
        return "half_day"
    if day not in book.by_clock:
        return "no_session"
    op = book.open_bar(day)
    if op is None:
        return "no_open_bar"
    prev = book.prior_close_bar(day)
    if prev is None:
        return "missing_prior_session"
    if prev.session >= day or prev.end > moment or op.clock != RTH_OPEN or op.start <= moment:
        raise ValueError("invalid next-open anchor relative to release timestamp")
    gap_raw = book.gap_return(day)
    gap_usual = book.gap_baseline(day)
    if gap_raw is None or gap_usual is None:
        return "no_gap_baseline"
    labeled: dict = {
        "label_kind": "next_open",
        "session": day,
        "prior_session": prev.session,
        "base_at": prev.end,
        "open_at": op.start,
        "prior_30m_return": None,
        "gap_raw": gap_raw,
        "gap_baseline": gap_usual,
        "gap_excess": gap_raw - gap_usual,
    }
    for minutes in HORIZONS:
        raw = book.open_forward_return(day, minutes)
        usual = book.open_baseline(day, minutes)
        if raw is None or usual is None:
            return f"no_{minutes}m_open_baseline"
        labeled[f"raw_{minutes}"] = raw
        labeled[f"baseline_{minutes}"] = usual
        labeled[f"excess_{minutes}"] = raw - usual
    vol = book.open_realized_vol(day)
    if vol is None:
        return "no_open_vol"
    labeled["rv_30"] = vol
    return labeled


def user_text(row: dict) -> str:
    """Prompt text. Only fields known at the headline. No forward prices."""
    is_next_open = row.get("label_kind") == "next_open"
    lines = [
        "Research signal only. Not a trade and not investment advice.",
        f"Available at (UTC): {row['available_at'].astimezone(ZoneInfo('UTC')).strftime('%Y-%m-%d %H:%M:%S')}",
    ]
    if is_next_open:
        lines.append("Window: next regular-hours open (09:30 ET)")
    lines.append(f"Headline: {row['title']}")
    if not is_next_open:
        prior = row.get("prior_30m_return")
        if prior is not None:
            lines.append(f"SPY return over the prior 30 minutes: {prior:.6f}")
    if row.get("scheduled"):
        lines.append(f"Scheduled release: {row.get('event')}")
        if row.get("surprise_z") is not None:
            lines.append(f"Surprise z-score: {row['surprise_z']:.4f}")
        elif row.get("surprise") is not None:
            lines.append(f"Surprise (actual minus estimate): {row['surprise']:.6f}")
    if is_next_open:
        lines.append(
            "Predict the prior-close-to-open excess gap bucket, the excess-move buckets at +5, +30 and +60 minutes from the 09:30 ET open, and the first 30-minute realized-volatility bucket."
        )
    else:
        lines.append(
            "Predict the excess-move bucket at +5, +30 and +60 minutes, and the 30-minute realized-volatility bucket."
        )
    return "\n".join(lines)


def assistant_text(row: dict) -> str:
    lines: list[str] = []
    if row.get("label_kind") == "next_open":
        lines.extend(
            [
                f"gap_direction: {row['gap_direction']}",
                f"gap: {row['gap_bucket']}",
            ]
        )
    lines.extend(
        [
            f"direction: {row['direction']}",
            f"move_5: {row['bucket_5']}",
            f"move_30: {row['bucket_30']}",
            f"move_60: {row['bucket_60']}",
            f"vol_30: {row['vol_bucket']}",
        ]
    )
    return "\n".join(lines)

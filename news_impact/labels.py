"""Label SPY excess moves without using a price from before the headline as the outcome.

The reference price is the last fully closed 1-minute bar at or before the
headline. Forward prices are closes of bars that start an exact number of
minutes later. A missing minute drops the example.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
HORIZONS = (5, 30, 60)
BASELINE_SESSIONS = 20
CLUSTER_GAP = timedelta(minutes=5)
RELEASE_MATCH = timedelta(minutes=2)
EMBARGO_DAYS = {
    date(2025, 12, 31),
    date(2026, 1, 1),
    date(2026, 5, 31),
    date(2026, 6, 1),
}


@dataclass(frozen=True)
class Bar:
    start: datetime
    close: float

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


def session_is_full(bars: list[Bar]) -> bool:
    """A full session still has a bar at or after 15:00 ET. Early closes do not."""
    last = max(bars, key=lambda bar: bar.start)
    local = last.start.astimezone(ET)
    return (local.hour, local.minute) >= (15, 0)


class BarBook:
    """Full-session bars for one symbol, keyed by session and by Eastern clock time."""

    def __init__(self, bars: list[Bar]) -> None:
        grouped: dict[date, list[Bar]] = defaultdict(list)
        for bar in bars:
            grouped[bar.session].append(bar)
        self.by_clock: dict[date, dict[time, Bar]] = {}
        self.full_days: list[date] = []
        self.half_days: list[date] = []
        for day, day_bars in grouped.items():
            if session_is_full(day_bars):
                self.by_clock[day] = {bar.clock: bar for bar in day_bars}
                self.full_days.append(day)
            else:
                self.half_days.append(day)
        self.full_days.sort()
        self.half_days.sort()

    def base_bar(self, moment: datetime) -> Bar | None:
        day = moment.astimezone(ET).date()
        clocks = self.by_clock.get(day)
        if not clocks:
            return None
        closed = [bar for bar in clocks.values() if bar.end <= moment]
        if not closed:
            return None
        base = max(closed, key=lambda bar: bar.start)
        if moment - base.end >= timedelta(minutes=1):
            return None
        return base

    def forward_return(self, day: date, base: Bar, minutes: int) -> float | None:
        # Clock arithmetic stays on the Eastern session clock, including DST days.
        target_clock = (datetime.combine(day, base.clock) + timedelta(minutes=minutes)).time()
        target = self.by_clock[day].get(target_clock)
        if target is None or base.close <= 0 or target.close <= 0:
            return None
        return target.close / base.close - 1.0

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

    def baseline(self, day: date, base: Bar, minutes: int) -> float | None:
        samples: list[float] = []
        for prior in reversed([item for item in self.full_days if item < day]):
            match = self.by_clock[prior].get(base.clock)
            if match is None:
                continue
            value = self.forward_return(prior, match, minutes)
            if value is None:
                continue
            samples.append(value)
            if len(samples) == BASELINE_SESSIONS:
                break
        if len(samples) < BASELINE_SESSIONS:
            return None
        return median(samples)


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
        grouped[row["event"]].append(float(row["surprise"]))
    stats: dict[str, tuple[float, float]] = {}
    for event, values in grouped.items():
        if len(values) < 2:
            continue
        scale = statistics.stdev(values)
        if scale == 0:
            continue
        stats[event] = (statistics.fmean(values), scale)
    return stats


def label_returns(book: BarBook, moment: datetime) -> dict | str:
    """Excess returns for one timestamp, or a short skip reason."""
    reason = label_window_reason(moment)
    if reason:
        return reason
    day = moment.astimezone(ET).date()
    if day in book.half_days:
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


def user_text(row: dict) -> str:
    """Prompt text. Only fields known at the headline. No forward prices."""
    lines = [
        "Research signal only. Not a trade and not investment advice.",
        f"Available at (UTC): {row['available_at'].astimezone(ZoneInfo('UTC')).strftime('%Y-%m-%d %H:%M:%S')}",
        f"Headline: {row['title']}",
    ]
    prior = row.get("prior_30m_return")
    if prior is not None:
        lines.append(f"SPY return over the prior 30 minutes: {prior:.6f}")
    if row.get("scheduled"):
        lines.append(f"Scheduled release: {row.get('event')}")
        if row.get("surprise_z") is not None:
            lines.append(f"Surprise z-score: {row['surprise_z']:.4f}")
        elif row.get("surprise") is not None:
            lines.append(f"Surprise (actual minus estimate): {row['surprise']:.6f}")
    lines.append(
        "Predict the excess-move bucket at +5, +30 and +60 minutes, and the 30-minute realized-volatility bucket."
    )
    return "\n".join(lines)


def assistant_text(row: dict) -> str:
    return "\n".join(
        [
            f"direction: {row['direction']}",
            f"move_5: {row['bucket_5']}",
            f"move_30: {row['bucket_30']}",
            f"move_60: {row['bucket_60']}",
            f"vol_30: {row['vol_bucket']}",
        ]
    )

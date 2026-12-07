"""Turn vendor timestamps into UTC.

The FMP economic calendar stores a naive time that matches UTC. A US CPI row
at 13:30 is the 08:30 America/New_York release.

FMP news `publishedDate` is also naive, and it is not UTC. A 2026-12-06 Fox
Business timestamp audit logged `publishedDate` 35 minutes after the Eastern
byline, not five hours away. Headline times are read as America/New_York.
"""

from __future__ import annotations

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")


def parse_naive(value: str) -> datetime:
    """Parse a vendor timestamp. Date-only values are refused."""
    text = value.strip().replace("T", " ")
    if text.endswith("Z"):
        text = text[:-1]
    if "+" in text[10:]:
        text = text[: text.find("+", 10)]
    text = text.strip()
    if len(text) <= 10:
        raise ValueError(f"date-only timestamp: {value}")
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    raise ValueError(f"unparsed timestamp: {value}")


def calendar_time_utc(value: str) -> datetime:
    naive = parse_naive(value)
    return naive.replace(tzinfo=timezone.utc)


def headline_time_utc(value: str) -> datetime:
    naive = parse_naive(value)
    return naive.replace(tzinfo=ET).astimezone(timezone.utc)


def utc_iso_to_utc(value: str) -> datetime:
    """Parse an explicit timezone-aware ISO timestamp into UTC."""
    text = value.strip()
    if len(text) <= 10:
        raise ValueError(f"date-only timestamp: {value}")
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        raise ValueError(f"timezone offset required: {value}")
    return parsed.astimezone(timezone.utc)

"""Pull SPY headlines and the US economic calendar via the FMP API.

Reads FMP_API_KEY from the environment or FMP_ENV_PATH (defaults to .env).
Does not print credentials.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from calendar import monthrange
from datetime import date, timedelta
from pathlib import Path

ENV_PATH = Path(os.environ.get("FMP_ENV_PATH", ".env"))
BASE_URL = "https://financialmodelingprep.com/stable"
HEADLINES_PATH = Path("/tmp/fmp_headlines.json")
CALENDAR_PATH = Path("/tmp/fmp_calendar.json")
SUMMARY_PATH = Path("/tmp/fmp_pull_summary.json")
LIMIT = 250
MAX_PAGES = 8
PAUSE_SECONDS = 0.25


def load_env(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        name, value = stripped.split("=", 1)
        os.environ.setdefault(name.strip(), value.strip().strip('"').strip("'"))


def fetch(path: str, params: dict[str, str], api_key: str, attempt: int = 0) -> tuple[int, object]:
    query = dict(params)
    query["apikey"] = api_key
    url = f"{BASE_URL}/{path}?{urllib.parse.urlencode(query)}"
    request = urllib.request.Request(url, headers={"User-Agent": "lopjlb-news-impact"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            status = response.status
            raw = response.read()
    except urllib.error.HTTPError as error:
        status = error.code
        raw = error.read()
        if status == 429 and attempt < 3:
            time.sleep(2.0)
            return fetch(path, params, api_key, attempt + 1)
    text = raw.decode("utf-8", "replace").replace(api_key, "[redacted]")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = {"error": text[:300]}
    return status, payload


def month_starts() -> list[date]:
    months: list[date] = []
    year, month = 2024, 1
    while (year, month) <= (2026, 11):
        months.append(date(year, month, 1))
        month += 1
        if month == 13:
            month = 1
            year += 1
    return months


def calendar_chunks() -> list[tuple[date, date]]:
    cursor = date(2024, 1, 1)
    end = date(2026, 11, 30)
    chunks: list[tuple[date, date]] = []
    while cursor <= end:
        chunk_end = min(cursor + timedelta(days=28), end)
        chunks.append((cursor, chunk_end))
        cursor = chunk_end + timedelta(days=1)
    return chunks


def keep_headline(item: dict) -> dict:
    return {
        "publishedDate": item.get("publishedDate"),
        "title": item.get("title"),
        "url": item.get("url"),
        "site": item.get("site"),
        "publisher": item.get("publisher"),
        "symbol": item.get("symbol"),
    }


def as_number(value: object) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def keep_event(item: dict) -> dict:
    return {
        "date": item.get("date"),
        "event": item.get("event"),
        "country": item.get("country"),
        "impact": item.get("impact"),
        "actual": as_number(item.get("actual")),
        "estimate": as_number(item.get("estimate")),
        "previous": as_number(item.get("previous")),
        "unit": item.get("unit"),
    }


def main() -> None:
    load_env(ENV_PATH)
    api_key = os.environ.get("FMP_API_KEY", "")
    if not api_key:
        raise SystemExit("FMP_API_KEY missing")

    headlines: list[dict] = []
    errors: list[dict] = []
    calls = 0
    for start in month_starts():
        last_day = monthrange(start.year, start.month)[1]
        end = date(start.year, start.month, last_day)
        for page in range(MAX_PAGES):
            calls += 1
            status, payload = fetch(
                "news/stock",
                {
                    "symbols": "SPY",
                    "from": start.isoformat(),
                    "to": end.isoformat(),
                    "page": str(page),
                    "limit": str(LIMIT),
                },
                api_key,
            )
            time.sleep(PAUSE_SECONDS)
            if status != 200 or not isinstance(payload, list):
                errors.append({"kind": "news", "from": start.isoformat(), "page": page, "status": status})
                break
            headlines.extend(keep_headline(item) for item in payload if isinstance(item, dict))
            if len(payload) < LIMIT:
                break
        else:
            errors.append({"kind": "news_truncated", "from": start.isoformat()})

    events: list[dict] = []
    for start, end in calendar_chunks():
        calls += 1
        status, payload = fetch(
            "economic-calendar",
            {"from": start.isoformat(), "to": end.isoformat()},
            api_key,
        )
        time.sleep(PAUSE_SECONDS)
        if status != 200 or not isinstance(payload, list):
            errors.append({"kind": "calendar", "from": start.isoformat(), "status": status})
            continue
        for item in payload:
            if isinstance(item, dict) and item.get("country") == "US":
                events.append(keep_event(item))

    published = [row["publishedDate"] for row in headlines if row.get("publishedDate")]
    cpi_times = [
        row["date"]
        for row in events
        if row.get("impact") == "High" and "CPI" in str(row.get("event")) and row.get("date")
    ]
    summary = {
        "calls": calls,
        "headline_rows": len(headlines),
        "headline_earliest": min(published) if published else None,
        "headline_latest": max(published) if published else None,
        "us_events": len(events),
        "cpi_high_times": cpi_times[:12],
        "errors": errors,
        "calendar_chunks": len(calendar_chunks()),
        "news_months": len(month_starts()),
    }
    HEADLINES_PATH.write_text(json.dumps(headlines))
    CALENDAR_PATH.write_text(json.dumps(events))
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"calls={summary['calls']} headlines={summary['headline_rows']} "
        f"events={summary['us_events']} errors={len(errors)}"
    )


if __name__ == "__main__":
    main()

"""Probe two bounded FMP news endpoints (SPY Jan 2021 stock news and general-latest page 0).

Reads FMP_API_KEY from the environment or FMP_ENV_PATH (defaults to .env) and redacts the key.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

ENV_PATH = Path(os.environ.get("FMP_ENV_PATH", ".env"))
BASE_URL = "https://financialmodelingprep.com/stable"
OUT_PATH = Path("/tmp/fmp_news_probe.json")


def load_env(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        name, value = stripped.split("=", 1)
        os.environ.setdefault(name.strip(), value.strip().strip('"').strip("'"))


def fetch(path: str, params: dict[str, str], api_key: str) -> dict:
    query = dict(params)
    query["apikey"] = api_key
    url = f"{BASE_URL}/{path}?{urllib.parse.urlencode(query)}"
    request = urllib.request.Request(url, headers={"User-Agent": "lopjlb-news-impact-probe"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            status = response.status
            raw = response.read()
    except urllib.error.HTTPError as error:
        status = error.code
        raw = error.read()
    text = raw.decode("utf-8", "replace")
    redacted = text.replace(api_key, "[redacted]")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = None
    return {"status": status, "payload": payload, "raw_redacted": redacted[:500] if payload is None else None}


def summarize_items(payload: object) -> dict:
    if isinstance(payload, dict):
        return {
            "shape": "object",
            "keys": sorted(payload.keys()),
            "error": payload.get("Error Message") or payload.get("error") or payload.get("message"),
        }
    if not isinstance(payload, list):
        return {"shape": type(payload).__name__}
    dates: list[str] = []
    samples: list[dict] = []
    field_names: set[str] = set()
    for item in payload:
        if not isinstance(item, dict):
            continue
        field_names.update(item.keys())
        published = item.get("publishedDate") or item.get("published") or item.get("date")
        if published is not None:
            dates.append(str(published))
        if len(samples) < 3:
            samples.append(
                {
                    "title": item.get("title") or item.get("text"),
                    "published": published,
                    "site": item.get("site") or item.get("publisher"),
                    "symbol": item.get("symbol"),
                    "url": item.get("url"),
                }
            )
    day_counts = Counter(value[:10] for value in dates if len(value) >= 10)
    return {
        "shape": "list",
        "count": len(payload),
        "fields": sorted(field_names),
        "earliest": min(dates) if dates else None,
        "latest": max(dates) if dates else None,
        "distinct_days": len(day_counts),
        "items_per_day_min": min(day_counts.values()) if day_counts else None,
        "items_per_day_max": max(day_counts.values()) if day_counts else None,
        "samples": samples,
    }


def main() -> None:
    load_env(ENV_PATH)
    api_key = os.environ.get("FMP_API_KEY", "")
    if not api_key:
        raise SystemExit("FMP_API_KEY missing")
    calls = {
        "stock_spy_2021_01": fetch(
            "news/stock",
            {
                "symbols": "SPY",
                "from": "2021-01-01",
                "to": "2021-01-31",
                "page": "0",
                "limit": "250",
            },
            api_key,
        ),
        "general_latest": fetch(
            "news/general-latest",
            {"page": "0", "from": "2021-01-01", "limit": "20"},
            api_key,
        ),
    }
    summary = {
        name: {"status": result["status"], "items": summarize_items(result["payload"]), "raw_redacted": result["raw_redacted"]}
        for name, result in calls.items()
    }
    OUT_PATH.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()

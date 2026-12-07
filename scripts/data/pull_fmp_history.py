"""Pull historical US economic calendar (2014-2023) and stage local cross-asset caches.

Reads FMP_API_KEY from the environment or FMP_ENV_PATH and MARKET_CACHE_DIR for local caches.
Stages calendar JSON atomically before moving to data/raw/. Never prints credentials.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import shutil
import sys
import time
import urllib.error
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import pull_fmp  # noqa: E402

CACHE_DIR = Path(os.environ.get("MARKET_CACHE_DIR", str(ROOT / "data" / "cache")))
RAW_DIR = ROOT / "data" / "raw"
TMP_CALENDAR_PATH = Path("/tmp/fmp_calendar_2014_2023.json")
HIST_CALENDAR_PATH = RAW_DIR / "fmp_calendar_2014_2023.json"
EXISTING_CALENDAR_PATH = RAW_DIR / "fmp_calendar.json"
MERGED_CALENDAR_PATH = RAW_DIR / "fmp_calendar_2014_2026.json"
MACRO_PARQUET_PATH = RAW_DIR / "macro_daily_2013_2026.parquet"

SYMBOLS = ("SPY", "QQQ", "IWM", "TLT", "IEF", "SHY", "HYG", "UUP", "GLD", "VIX", "VVIX", "TNX")
PAUSE_SECONDS = 0.20
MAX_RETRIES = 5


def calendar_chunks(start: date, end: date, span_days: int = 28) -> list[tuple[date, date]]:
    chunks: list[tuple[date, date]] = []
    cursor = start
    while cursor <= end:
        chunk_end = min(cursor + timedelta(days=span_days), end)
        chunks.append((cursor, chunk_end))
        cursor = chunk_end + timedelta(days=1)
    return chunks


def fetch_with_retry(path: str, params: dict[str, str], api_key: str) -> tuple[int, object]:
    last_status = 0
    last_payload: object = {"error": "unknown"}
    for attempt in range(MAX_RETRIES):
        try:
            status, payload = pull_fmp.fetch(path, params, api_key, attempt=3)
            last_status, last_payload = status, payload
            if status == 200 and isinstance(payload, list):
                return status, payload
            if status not in (429, 500, 502, 503, 504):
                return status, payload
        except (urllib.error.URLError, TimeoutError) as exc:
            msg = str(exc).replace(api_key, "[redacted]")
            last_status, last_payload = 0, {"error": msg[:200]}
        delay = min(20.0, 1.0 * (2**attempt)) + random.uniform(0.0, 0.5)
        time.sleep(delay)
    return last_status, last_payload


def pull_historical_calendar(start: date, end: date) -> list[dict]:
    pull_fmp.load_env(pull_fmp.ENV_PATH)
    api_key = os.environ.get("FMP_API_KEY", "")
    if not api_key:
        raise SystemExit("FMP_API_KEY not set in environment or FMP_ENV_PATH")

    chunks = calendar_chunks(start, end)
    events: list[dict] = []
    errors: list[dict] = []
    for c_start, c_end in chunks:
        status, payload = fetch_with_retry(
            "economic-calendar",
            {"from": c_start.isoformat(), "to": c_end.isoformat()},
            api_key,
        )
        time.sleep(PAUSE_SECONDS)
        if status != 200 or not isinstance(payload, list):
            errors.append({"from": c_start.isoformat(), "to": c_end.isoformat(), "status": status})
            continue
        for item in payload:
            if isinstance(item, dict) and item.get("country") == "US":
                events.append(pull_fmp.keep_event(item))

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    TMP_CALENDAR_PATH.write_text(json.dumps(events))
    shutil.move(str(TMP_CALENDAR_PATH), str(HIST_CALENDAR_PATH))
    if TMP_CALENDAR_PATH.exists():
        TMP_CALENDAR_PATH.unlink()

    print(f"FMP calendar pull {start}..{end}: chunks={len(chunks)}, us_events={len(events)}, errors={len(errors)}")
    if errors:
        print(f"  errors sample: {errors[:5]}")
    return events


def merge_calendars() -> list[dict]:
    hist = json.loads(HIST_CALENDAR_PATH.read_text()) if HIST_CALENDAR_PATH.exists() else []
    recent = json.loads(EXISTING_CALENDAR_PATH.read_text()) if EXISTING_CALENDAR_PATH.exists() else []
    merged: dict[tuple[str, str, str], dict] = {}
    for row in hist:
        key = (str(row.get("date") or ""), str(row.get("event") or ""), str(row.get("impact") or ""))
        merged[key] = row
    # Prefer existing 2024-2026 rows on exact collision.
    for row in recent:
        key = (str(row.get("date") or ""), str(row.get("event") or ""), str(row.get("impact") or ""))
        merged[key] = row
    ordered = sorted(merged.values(), key=lambda r: (str(r.get("date") or ""), str(r.get("event") or ""), str(r.get("impact") or "")))
    MERGED_CALENDAR_PATH.write_text(json.dumps(ordered))

    by_year: dict[str, dict[str, int]] = defaultdict(lambda: {"us_total": 0, "high": 0, "high_act_est": 0, "med_act_est": 0})
    for row in ordered:
        yr = str(row.get("date") or "")[:4]
        imp = str(row.get("impact") or "")
        has_ae = pull_fmp.as_number(row.get("actual")) is not None and pull_fmp.as_number(row.get("estimate")) is not None
        by_year[yr]["us_total"] += 1
        if imp == "High":
            by_year[yr]["high"] += 1
            if has_ae:
                by_year[yr]["high_act_est"] += 1
        elif imp == "Medium" and has_ae:
            by_year[yr]["med_act_est"] += 1

    print(f"\nMerged US calendar -> {MERGED_CALENDAR_PATH} ({len(ordered):,d} rows)")
    print(f"{'year':>6} {'us_total':>9} {'high':>6} {'high_act_est':>13} {'med_act_est':>12}")
    for yr in sorted(by_year):
        s = by_year[yr]
        print(f"{yr:>6} {s['us_total']:9d} {s['high']:6d} {s['high_act_est']:13d} {s['med_act_est']:12d}")
    return ordered


def _load_dividend_map(symbol: str) -> dict[str, float]:
    div_path = CACHE_DIR / "dividends" / f"{symbol}.json"
    if not div_path.exists():
        return {}
    payload = json.loads(div_path.read_text())
    rows = payload.get("rows", []) if isinstance(payload, dict) else []
    out: dict[str, float] = {}
    for item in rows:
        if not isinstance(item, dict):
            continue
        dt = str(item.get("date") or "")[:10]
        if not dt:
            continue
        raw_val = item.get("adjDividend")
        if raw_val is None or raw_val == "":
            raw_val = item.get("dividend")
        if raw_val is None or raw_val == "":
            continue
        try:
            out[dt] = out.get(dt, 0.0) + float(raw_val)
        except (TypeError, ValueError):
            continue
    return out


def stage_daily_macro_parquet(min_date: str = "2012-06-01") -> None:
    frames: list[pd.DataFrame] = []
    print("\nStaging daily cross-asset caches (read-only):")
    for sym in SYMBOLS:
        pkl_path = CACHE_DIR / f"{sym}_historical.pkl"
        if not pkl_path.exists():
            raise FileNotFoundError(f"Missing cache file: {pkl_path}")
        with pkl_path.open("rb") as handle:
            df = pickle.load(handle)
        sub = pd.DataFrame(
            {
                "symbol": sym,
                "date": pd.to_datetime(df["time"]).dt.strftime("%Y-%m-%d"),
                "open": pd.to_numeric(df["open"], errors="coerce").astype("float64"),
                "high": pd.to_numeric(df["high"], errors="coerce").astype("float64"),
                "low": pd.to_numeric(df["low"], errors="coerce").astype("float64"),
                "close": pd.to_numeric(df["close"], errors="coerce").astype("float64"),
                "volume": pd.to_numeric(df.get("volume", 0.0), errors="coerce").fillna(0.0).astype("float64"),
            }
        )
        sub = sub[sub["date"] >= min_date].drop_duplicates(subset=["symbol", "date"], keep="last")
        div_map = _load_dividend_map(sym)
        sub["dividend"] = sub["date"].map(lambda d: float(div_map.get(d, 0.0))).astype("float64")
        sub = sub.sort_values("date").reset_index(drop=True)
        n_div = int((sub["dividend"] > 0.0).sum())
        print(f"  {sym:5s}: rows={len(sub):4d}  {sub['date'].iloc[0]} .. {sub['date'].iloc[-1]}  div_days={n_div}")
        frames.append(sub)

    full = pd.concat(frames, ignore_index=True).sort_values(["symbol", "date"]).reset_index(drop=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    full.to_parquet(MACRO_PARQUET_PATH, index=False)
    print(f"Wrote {MACRO_PARQUET_PATH} ({len(full):,d} rows)")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Pull 2014-2023 FMP US calendar & stage daily macro caches.")
    parser.add_argument("--skip-pull", action="store_true", help="Skip FMP HTTP pull; only merge & stage caches.")
    parser.add_argument("--start", default="2014-01-01")
    parser.add_argument("--end", default="2023-12-31")
    args = parser.parse_args(argv)

    if not args.skip_pull:
        pull_historical_calendar(date.fromisoformat(args.start), date.fromisoformat(args.end))
    if HIST_CALENDAR_PATH.exists():
        merge_calendars()
    stage_daily_macro_parquet()


if __name__ == "__main__":
    main()

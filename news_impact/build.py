"""Build labeled JSONL splits from the local Parquet and the FMP pulls."""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from news_impact.clock import calendar_time_utc, headline_time_utc
from news_impact.labels import (
    HORIZONS,
    Bar,
    BarBook,
    assistant_text,
    assign_clusters,
    assign_split,
    dedupe_rows,
    direction_from_bucket,
    drop_headlines_near_releases,
    fit_move_thresholds,
    fit_surprise_stats,
    fit_vol_thresholds,
    label_returns,
    move_bucket,
    user_text,
    vol_bucket,
)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "labels"


def bars_for(frame: pd.DataFrame, symbol: str) -> list[Bar]:
    subset = frame.loc[frame["symbol"] == symbol, ["bar_ts_utc", "close"]]
    bars: list[Bar] = []
    for ts, close in subset.itertuples(index=False):
        moment = ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        bars.append(Bar(start=moment.astimezone(timezone.utc), close=float(close)))
    return bars


def headline_rows(payload: list[dict]) -> list[dict]:
    rows: list[dict] = []
    for item in payload:
        published = item.get("publishedDate")
        title = item.get("title")
        if not published or not title:
            continue
        try:
            moment = headline_time_utc(str(published))
        except ValueError:
            continue
        rows.append(
            {
                "available_at": moment,
                "title": title,
                "url": item.get("url"),
                "site": item.get("site"),
                "scheduled": False,
                "event": None,
                "surprise": None,
                "kind": "headline",
            }
        )
    return dedupe_rows(rows)


def release_rows(payload: list[dict]) -> list[dict]:
    rows: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for item in payload:
        if item.get("country") not in (None, "US") or item.get("impact") != "High":
            continue
        event = item.get("event")
        raw_time = item.get("date")
        if not event or not raw_time:
            continue
        key = (str(event), str(raw_time))
        if key in seen:
            continue
        seen.add(key)
        try:
            moment = calendar_time_utc(str(raw_time))
        except ValueError:
            continue
        actual = item.get("actual")
        estimate = item.get("estimate")
        surprise = None
        if actual is not None and estimate is not None:
            surprise = float(actual) - float(estimate)
        rows.append(
            {
                "available_at": moment,
                "title": str(event),
                "url": None,
                "site": "economic-calendar",
                "scheduled": True,
                "event": str(event),
                "surprise": surprise,
                "kind": "release",
            }
        )
    return rows


def assert_calendar_clock(payload: list[dict]) -> None:
    matched = [
        item.get("date")
        for item in payload
        if item.get("impact") == "High" and "CPI" in str(item.get("event")) and "13:30" in str(item.get("date"))
    ]
    if not matched:
        raise SystemExit("calendar clock check failed: no high-impact CPI at 13:30 UTC")


def assert_bar_open(bars: list[Bar]) -> None:
    """The first bar of a winter session is 09:30 ET, so bar_ts_utc is the bar start."""
    book = BarBook(bars)
    winter = [day for day in book.full_days if day.month == 1 and day.year == 2024]
    if not winter:
        raise SystemExit("no January 2024 SPY session in the extract")
    first = min(book.by_clock[winter[0]].values(), key=lambda bar: bar.start)
    local = first.start.astimezone(ZoneInfo("America/New_York"))
    if (local.hour, local.minute) != (9, 30):
        raise SystemExit(f"expected the session to open at 09:30 ET, found {local.isoformat()}")


def qqq_excess(book: BarBook, moment: datetime) -> dict[str, float | None]:
    labeled = label_returns(book, moment)
    if not isinstance(labeled, dict):
        return {f"qqq_excess_{minutes}": None for minutes in HORIZONS}
    return {f"qqq_excess_{minutes}": labeled[f"excess_{minutes}"] for minutes in HORIZONS}


def build() -> dict:
    frame = pd.read_parquet(RAW / "spy_qqq_1min.parquet")
    spy_bars = bars_for(frame, "SPY")
    qqq_bars = bars_for(frame, "QQQ")
    assert_bar_open(spy_bars)
    spy = BarBook(spy_bars)
    qqq = BarBook(qqq_bars) if qqq_bars else None

    headlines_payload = json.loads((RAW / "fmp_headlines.json").read_text())
    calendar_payload = json.loads((RAW / "fmp_calendar.json").read_text())
    assert_calendar_clock(calendar_payload)

    releases = release_rows(calendar_payload)
    headlines = drop_headlines_near_releases(headline_rows(headlines_payload), releases)
    candidates = releases + headlines
    assign_clusters(candidates)

    skip_counts: Counter[str] = Counter()
    labeled_rows: list[dict] = []
    for row in candidates:
        labeled = label_returns(spy, row["available_at"])
        if isinstance(labeled, str):
            skip_counts[f"{row['kind']}:{labeled}"] += 1
            continue
        if labeled["base_at"] > row["available_at"]:
            raise SystemExit("base bar closes after the headline")
        split = assign_split(labeled["session"])
        if split is None:
            skip_counts["outside_split"] += 1
            continue
        labeled_rows.append({**row, **labeled, "split": split, **(qqq_excess(qqq, row["available_at"]) if qqq else {})})

    move_thresholds = {
        str(minutes): fit_move_thresholds([row[f"excess_{minutes}"] for row in labeled_rows if row["split"] == "train"])
        for minutes in HORIZONS
    }
    vol_thresholds = fit_vol_thresholds([row["rv_30"] for row in labeled_rows if row["split"] == "train"])
    for row in labeled_rows:
        for minutes in HORIZONS:
            row[f"bucket_{minutes}"] = move_bucket(row[f"excess_{minutes}"], move_thresholds[str(minutes)])
        row["direction"] = direction_from_bucket(row["bucket_30"])
        row["vol_bucket"] = vol_bucket(row["rv_30"], vol_thresholds)
    surprise_stats = fit_surprise_stats(labeled_rows)
    for row in labeled_rows:
        stats = surprise_stats.get(row["event"] or "")
        if stats is None or row.get("surprise") is None:
            row["surprise_z"] = None
        else:
            mean, scale = stats
            row["surprise_z"] = (row["surprise"] - mean) / scale

    OUT.mkdir(parents=True, exist_ok=True)
    counts: Counter[str] = Counter()
    bucket_counts: dict[str, Counter[str]] = {split: Counter() for split in ("train", "val", "test")}
    for split in ("train", "val", "test"):
        chosen = sorted(
            (row for row in labeled_rows if row["split"] == split),
            key=lambda row: row["available_at"],
        )
        counts[split] = len(chosen)
        for row in chosen:
            bucket_counts[split][row["bucket_30"]] += 1
        path = OUT / f"{split}.jsonl"
        with path.open("w") as handle:
            for row in chosen:
                handle.write(
                    json.dumps(
                        {
                            "available_at": row["available_at"].astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                            "session": row["session"].isoformat(),
                            "split": split,
                            "kind": row["kind"],
                            "title": row["title"],
                            "scheduled": row["scheduled"],
                            "event": row["event"],
                            "cluster_id": row["cluster_id"],
                            "cluster_size": row["cluster_size"],
                            "surprise_z": row["surprise_z"],
                            "direction": row["direction"],
                            "bucket_5": row["bucket_5"],
                            "bucket_30": row["bucket_30"],
                            "bucket_60": row["bucket_60"],
                            "vol_bucket": row["vol_bucket"],
                            "qqq_excess_30": row.get("qqq_excess_30"),
                            "messages": [
                                {"role": "user", "content": user_text(row)},
                                {"role": "assistant", "content": assistant_text(row)},
                            ],
                        }
                    )
                    + "\n"
                )
    report = {
        "counts": dict(counts),
        "bucket_30": {split: dict(counter) for split, counter in bucket_counts.items()},
        "skipped": dict(skip_counts),
        "full_spy_sessions": len(spy.full_days),
        "half_spy_sessions": len(spy.half_days),
        "qqq_sessions": len(qqq.full_days) if qqq else 0,
        "candidates": len(candidates),
        "labeled": len(labeled_rows),
        "scheduled_labeled": sum(1 for row in labeled_rows if row["scheduled"]),
        "qqq_labeled": sum(1 for row in labeled_rows if row.get("qqq_excess_30") is not None),
        "in_cluster": sum(1 for row in labeled_rows if row["cluster_size"] > 1),
        "move_thresholds": move_thresholds,
        "vol_thresholds": vol_thresholds,
    }
    (OUT / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    report = build()
    print(json.dumps({"counts": report["counts"], "skipped": report["skipped"], "labeled": report["labeled"]}, indent=2))


if __name__ == "__main__":
    main()

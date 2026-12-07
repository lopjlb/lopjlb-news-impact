"""Build labeled JSONL splits from local market bars, news headlines, and US releases."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from news_impact.clock import calendar_time_utc, headline_time_utc, utc_iso_to_utc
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
    label_next_open,
    label_returns,
    move_bucket,
    normalize_event_name,
    user_text,
    vol_bucket,
)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "labels"


def bars_for(frame: pd.DataFrame, symbol: str) -> list[Bar]:
    subset = frame.loc[frame["symbol"] == symbol]
    if subset.empty:
        return []
    timestamps = subset["bar_ts_utc"].tolist()
    closes = subset["close"].tolist()
    opens = subset["open"].tolist() if "open" in subset.columns else [None] * len(timestamps)
    bars: list[Bar] = []
    for ts, open_val, close_val in zip(timestamps, opens, closes):
        moment = ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        bars.append(
            Bar(
                start=moment.astimezone(timezone.utc),
                close=float(close_val),
                open=float(open_val) if open_val is not None and pd.notna(open_val) else None,
            )
        )
    return bars


def headline_rows(payload: list[dict]) -> list[dict]:
    rows: list[dict] = []
    for item in payload:
        if item.get("is_spam") == 1:
            continue
        title = item.get("title")
        if not title:
            continue
        published_iso = item.get("published_iso")
        published = item.get("publishedDate")
        try:
            if published_iso:
                moment = utc_iso_to_utc(str(published_iso))
            elif published:
                moment = headline_time_utc(str(published))
            else:
                continue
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
                "event_key": None,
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
        event_name = str(event)
        rows.append(
            {
                "available_at": moment,
                "title": event_name,
                "url": None,
                "site": "economic-calendar",
                "scheduled": True,
                "event": event_name,
                "event_key": normalize_event_name(event_name),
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


def qqq_next_open(book: BarBook, moment: datetime, event: str | None) -> dict[str, float | None]:
    labeled = label_next_open(book, moment, event=event)
    if not isinstance(labeled, dict):
        result: dict[str, float | None] = {"qqq_gap_excess": None}
        for minutes in HORIZONS:
            result[f"qqq_excess_{minutes}"] = None
        return result
    result = {"qqq_gap_excess": labeled["gap_excess"]}
    for minutes in HORIZONS:
        result[f"qqq_excess_{minutes}"] = labeled[f"excess_{minutes}"]
    return result


def _apply_surprise_z(rows: list[dict], surprise_stats: dict[str, tuple[float, float]]) -> None:
    for row in rows:
        stats = surprise_stats.get(row.get("event_key") or "")
        if stats is None or row.get("surprise") is None:
            row["surprise_z"] = None
        else:
            mean, scale = stats
            row["surprise_z"] = (row["surprise"] - mean) / scale


def build(
    bars_path: Path = RAW / "spy_qqq_1min.parquet",
    headlines_path: Path = RAW / "fmp_headlines.json",
    calendar_path: Path = RAW / "fmp_calendar.json",
    out_dir: Path = OUT,
) -> dict:
    frame = pd.read_parquet(bars_path)
    spy_bars = bars_for(frame, "SPY")
    qqq_bars = bars_for(frame, "QQQ")
    assert_bar_open(spy_bars)
    spy = BarBook(spy_bars)
    qqq = BarBook(qqq_bars) if qqq_bars else None

    headlines_payload = json.loads(headlines_path.read_text())
    calendar_payload = json.loads(calendar_path.read_text())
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
        labeled_rows.append(
            {
                **row,
                **labeled,
                "label_kind": "rth",
                "split": split,
                **(qqq_excess(qqq, row["available_at"]) if qqq else {}),
            }
        )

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
    _apply_surprise_z(labeled_rows, surprise_stats)

    # Next-open labels: scheduled high-impact pre-open releases only, written separately.
    next_open_skips: Counter[str] = Counter()
    next_open_rows: list[dict] = []
    for row in releases:
        labeled = label_next_open(spy, row["available_at"], event=row["event"])
        if isinstance(labeled, str):
            if labeled != "in_rth":
                next_open_skips[labeled] += 1
            continue
        if labeled["base_at"] > row["available_at"]:
            raise SystemExit("prior close bar closes after the release")
        if labeled["open_at"] <= row["available_at"]:
            raise SystemExit("open bar starts at or before the release")
        split = assign_split(labeled["session"])
        if split is None:
            next_open_skips["outside_split"] += 1
            continue
        next_open_rows.append(
            {
                **row,
                **labeled,
                "split": split,
                **(qqq_next_open(qqq, row["available_at"], row["event"]) if qqq else {}),
            }
        )

    no_train = [row for row in next_open_rows if row["split"] == "train"]
    if len(no_train) >= 3:
        no_gap_thresholds = fit_move_thresholds([row["gap_excess"] for row in no_train])
        no_move_thresholds = {
            str(minutes): fit_move_thresholds([row[f"excess_{minutes}"] for row in no_train])
            for minutes in HORIZONS
        }
        no_vol_thresholds = fit_vol_thresholds([row["rv_30"] for row in no_train])
        for row in next_open_rows:
            row["gap_bucket"] = move_bucket(row["gap_excess"], no_gap_thresholds)
            row["gap_direction"] = direction_from_bucket(row["gap_bucket"])
            for minutes in HORIZONS:
                row[f"bucket_{minutes}"] = move_bucket(row[f"excess_{minutes}"], no_move_thresholds[str(minutes)])
            row["direction"] = direction_from_bucket(row["bucket_30"])
            row["vol_bucket"] = vol_bucket(row["rv_30"], no_vol_thresholds)
        no_surprise_stats = fit_surprise_stats(next_open_rows)
        _apply_surprise_z(next_open_rows, no_surprise_stats)
    else:
        no_gap_thresholds = {}
        no_move_thresholds = {}
        no_vol_thresholds = {}
        no_surprise_stats = {}
        next_open_rows = []

    out_dir.mkdir(parents=True, exist_ok=True)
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
        path = out_dir / f"{split}.jsonl"
        with path.open("w") as handle:
            for row in chosen:
                handle.write(
                    json.dumps(
                        {
                            "label_kind": "rth",
                            "available_at": row["available_at"].astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                            "session": row["session"].isoformat(),
                            "split": split,
                            "kind": row["kind"],
                            "title": row["title"],
                            "scheduled": row["scheduled"],
                            "event": row["event"],
                            "event_key": row["event_key"],
                            "cluster_id": row["cluster_id"],
                            "cluster_size": row["cluster_size"],
                            "surprise": row.get("surprise"),
                            "surprise_z": row["surprise_z"],
                            "direction": row["direction"],
                            "bucket_5": row["bucket_5"],
                            "bucket_30": row["bucket_30"],
                            "bucket_60": row["bucket_60"],
                            "vol_bucket": row["vol_bucket"],
                            "excess_5": row["excess_5"],
                            "excess_30": row["excess_30"],
                            "excess_60": row["excess_60"],
                            "rv_30": row["rv_30"],
                            "qqq_excess_5": row.get("qqq_excess_5"),
                            "qqq_excess_30": row.get("qqq_excess_30"),
                            "qqq_excess_60": row.get("qqq_excess_60"),
                            "messages": [
                                {"role": "user", "content": user_text(row)},
                                {"role": "assistant", "content": assistant_text(row)},
                            ],
                        }
                    )
                    + "\n"
                )

    no_counts: Counter[str] = Counter()
    no_gap_counts: dict[str, Counter[str]] = {split: Counter() for split in ("train", "val", "test")}
    no_bucket_counts: dict[str, Counter[str]] = {split: Counter() for split in ("train", "val", "test")}
    for split in ("train", "val", "test"):
        chosen = sorted(
            (row for row in next_open_rows if row["split"] == split),
            key=lambda row: row["available_at"],
        )
        no_counts[split] = len(chosen)
        for row in chosen:
            no_gap_counts[split][row["gap_bucket"]] += 1
            no_bucket_counts[split][row["bucket_30"]] += 1
        path = out_dir / f"next_open_{split}.jsonl"
        with path.open("w") as handle:
            for row in chosen:
                handle.write(
                    json.dumps(
                        {
                            "label_kind": "next_open",
                            "available_at": row["available_at"].astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                            "session": row["session"].isoformat(),
                            "prior_session": row["prior_session"].isoformat(),
                            "split": split,
                            "kind": row["kind"],
                            "title": row["title"],
                            "scheduled": row["scheduled"],
                            "event": row["event"],
                            "event_key": row["event_key"],
                            "cluster_id": row["cluster_id"],
                            "cluster_size": row["cluster_size"],
                            "surprise": row.get("surprise"),
                            "surprise_z": row["surprise_z"],
                            "gap_direction": row["gap_direction"],
                            "gap_bucket": row["gap_bucket"],
                            "direction": row["direction"],
                            "bucket_5": row["bucket_5"],
                            "bucket_30": row["bucket_30"],
                            "bucket_60": row["bucket_60"],
                            "vol_bucket": row["vol_bucket"],
                            "gap_raw": row["gap_raw"],
                            "gap_excess": row["gap_excess"],
                            "excess_5": row["excess_5"],
                            "excess_30": row["excess_30"],
                            "excess_60": row["excess_60"],
                            "rv_30": row["rv_30"],
                            "qqq_gap_excess": row.get("qqq_gap_excess"),
                            "qqq_excess_5": row.get("qqq_excess_5"),
                            "qqq_excess_30": row.get("qqq_excess_30"),
                            "qqq_excess_60": row.get("qqq_excess_60"),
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
        "sources": {
            "bars": bars_path.name,
            "headlines": headlines_path.name,
            "calendar": calendar_path.name,
            "has_surprise_values": any(
                row.get("surprise") is not None for row in labeled_rows + next_open_rows
            ),
            "surprise_populated_rth": sum(1 for row in labeled_rows if row.get("surprise") is not None),
            "surprise_populated_next_open": sum(1 for row in next_open_rows if row.get("surprise") is not None),
        },
        "next_open": {
            "counts": dict(no_counts),
            "distinct_sessions": {
                split: len({row["session"].isoformat() for row in next_open_rows if row["split"] == split})
                for split in ("train", "val", "test")
            },
            "gap_bucket": {split: dict(counter) for split, counter in no_gap_counts.items()},
            "bucket_30": {split: dict(counter) for split, counter in no_bucket_counts.items()},
            "skipped": dict(next_open_skips),
            "labeled": len(next_open_rows),
            "in_cluster": sum(1 for row in next_open_rows if row["cluster_size"] > 1),
            "qqq_labeled": sum(1 for row in next_open_rows if row.get("qqq_gap_excess") is not None),
            "gap_thresholds": no_gap_thresholds,
            "move_thresholds": no_move_thresholds,
            "vol_thresholds": no_vol_thresholds,
            "surprise_events_fit": len(no_surprise_stats),
        },
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build RTH and next-open news-impact datasets.")
    parser.add_argument("--bars", type=Path, default=RAW / "spy_qqq_1min.parquet")
    parser.add_argument("--headlines", type=Path, default=RAW / "fmp_headlines.json")
    parser.add_argument("--calendar", type=Path, default=RAW / "fmp_calendar.json")
    parser.add_argument("--out", type=Path, default=OUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = build(
        bars_path=args.bars,
        headlines_path=args.headlines,
        calendar_path=args.calendar,
        out_dir=args.out,
    )
    print(
        json.dumps(
            {
                "counts": report["counts"],
                "skipped": report["skipped"],
                "labeled": report["labeled"],
                "next_open": {
                    "counts": report["next_open"]["counts"],
                    "distinct_sessions": report["next_open"]["distinct_sessions"],
                    "skipped": report["next_open"]["skipped"],
                    "labeled": report["next_open"]["labeled"],
                },
                "sources": report["sources"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

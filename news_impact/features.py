"""Causal feature enrichment (v2) strictly using data known at or before available_at."""

from __future__ import annotations

import argparse
import json
import math
from bisect import bisect_left
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from news_impact.build import bars_for
from news_impact.clock import calendar_time_utc, utc_iso_to_utc
from news_impact.labels import (
    ET,
    RTH_OPEN,
    Bar,
    BarBook,
    is_consecutive_nyse_session,
    normalize_event_name,
    vol_bucket,
)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
V1_DIR = ROOT / "data" / "labels"
V2_DIR = ROOT / "data" / "labels_v2"

INFLATION_KEYWORDS = ("Inflation", "CPI", "Producer Price", "PCE")
LABOR_KEYWORDS = ("Payroll", "Unemployment", "Jobless", "ADP", "JOLTs")
FED_KEYWORDS = (
    "FOMC",
    "Fed ",
    "Interest Rate",
    "Press Conference",
    "Monetary Policy",
    "Powell",
    "Yellen",
    "Jackson Hole",
)


def classify_event_family(event_key: str | None, scheduled: bool) -> str:
    if not scheduled or not event_key:
        return "headline"
    if any(kw in event_key for kw in INFLATION_KEYWORDS):
        return "inflation"
    if any(kw in event_key for kw in LABOR_KEYWORDS):
        return "labor"
    if any(kw in event_key for kw in FED_KEYWORDS):
        return "fed"
    return "growth_activity"


def build_calendar_lookup(calendar_payload: list[dict]) -> dict[tuple[str, str], dict]:
    """Map (event, available_at_iso_utc) -> raw release fields from FMP calendar."""
    lookup: dict[tuple[str, str], dict] = {}
    for item in calendar_payload:
        if item.get("country") not in (None, "US") or item.get("impact") != "High":
            continue
        event = item.get("event")
        raw_time = item.get("date")
        if not event or not raw_time:
            continue
        try:
            ts_iso = calendar_time_utc(str(raw_time)).strftime("%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            continue
        key = (str(event), ts_iso)
        if key in lookup:
            continue
        actual = item.get("actual")
        estimate = item.get("estimate")
        previous = item.get("previous")
        actual_f = float(actual) if actual is not None else None
        est_f = float(estimate) if estimate is not None else None
        prev_f = float(previous) if previous is not None else None
        delta_prev = (actual_f - prev_f) if (actual_f is not None and prev_f is not None) else None
        lookup[key] = {
            "actual": actual_f,
            "estimate": est_f,
            "previous": prev_f,
            "unit": item.get("unit") or None,
            "delta_prev": delta_prev,
        }
    return lookup


def trailing_30m_rv(book: BarBook, day: date, base: Bar) -> float | None:
    """30-minute realized volatility ending strictly at base.end (all bars <= available_at)."""
    clocks = book.by_clock.get(day)
    if not clocks:
        return None
    base_dt = datetime.combine(day, base.clock)
    squares: list[float] = []
    start_dt = base_dt - timedelta(minutes=29)
    if start_dt.time() == RTH_OPEN:
        op = clocks.get(RTH_OPEN)
        if op is None or op.open is None or op.open <= 0 or op.close <= 0:
            return None
        squares.append(math.log(op.close / op.open) ** 2)
        prev = op
        for step in range(1, 30):
            nxt = clocks.get((start_dt + timedelta(minutes=step)).time())
            if nxt is None or prev.close <= 0 or nxt.close <= 0:
                return None
            squares.append(math.log(nxt.close / prev.close) ** 2)
            prev = nxt
        return math.sqrt(sum(squares))

    earlier_dt = base_dt - timedelta(minutes=30)
    if earlier_dt.date() != day:
        return None
    prev = clocks.get(earlier_dt.time())
    if prev is None or prev.close <= 0:
        return None
    for step in range(1, 31):
        nxt = clocks.get((earlier_dt + timedelta(minutes=step)).time())
        if nxt is None or prev.close <= 0 or nxt.close <= 0:
            return None
        squares.append(math.log(nxt.close / prev.close) ** 2)
        prev = nxt
    return math.sqrt(sum(squares))


def compute_prior_bar_features(
    book: BarBook,
    moment: datetime,
    label_kind: str,
    vol_thresholds: dict[str, float],
    session_override: date | None = None,
) -> dict:
    """Compute strictly causal HAR-RV, prior returns, and RTH trailing metrics."""
    session = session_override or moment.astimezone(ET).date()
    prior_full = book.full_days[: bisect_left(book.full_days, session)]

    open_rvs: list[float] = []
    for day in reversed(prior_full):
        rv = book.open_realized_vol(day, 30)
        if rv is None:
            continue
        open_rvs.append(rv)
        if len(open_rvs) == 20:
            break

    rv_1d = open_rvs[0] if len(open_rvs) >= 1 else None
    rv_5d = (sum(open_rvs[:5]) / 5.0) if len(open_rvs) >= 5 else None
    rv_20d = (sum(open_rvs[:20]) / 20.0) if len(open_rvs) >= 20 else None
    rv_ratio = (rv_1d / rv_20d) if (rv_1d is not None and rv_20d is not None and rv_20d > 0.0) else None
    rv_regime = vol_bucket(rv_1d, vol_thresholds) if rv_1d is not None else None

    all_idx = bisect_left(book.all_days, session)
    prior_day_ret = None
    if all_idx >= 2:
        d1 = book.all_days[all_idx - 1]
        d2 = book.all_days[all_idx - 2]
        if is_consecutive_nyse_session(d2, d1):
            c1 = book.session_close[d1].close
            c2 = book.session_close[d2].close
            if c1 > 0 and c2 > 0:
                prior_day_ret = c1 / c2 - 1.0

    prior_5d_ret = None
    if all_idx >= 6:
        d1 = book.all_days[all_idx - 1]
        d6 = book.all_days[all_idx - 6]
        if (d1 - d6).days <= 12:
            c1 = book.session_close[d1].close
            c6 = book.session_close[d6].close
            if c1 > 0 and c6 > 0:
                prior_5d_ret = c1 / c6 - 1.0

    prior_open_gap = None
    if all_idx >= 1:
        prior_open_gap = book.gap_return(book.all_days[all_idx - 1])

    prior_30m_ret = None
    trail_30m_rv = None
    if label_kind == "rth":
        base = book.base_bar(moment)
        if base is not None:
            prior_30m_ret = book.prior_return(session, base, 30)
            trail_30m_rv = trailing_30m_rv(book, session, base)

    local = moment.astimezone(ET)
    return {
        "prior_open_rv_1d": rv_1d,
        "prior_open_rv_5d": rv_5d,
        "prior_open_rv_20d": rv_20d,
        "rv_ratio_1_20": rv_ratio,
        "prior_rv_regime": rv_regime,
        "prior_day_return": prior_day_ret,
        "prior_5d_return": prior_5d_ret,
        "prior_open_gap": prior_open_gap,
        "prior_30m_return": prior_30m_ret,
        "trailing_30m_rv": trail_30m_rv,
        "day_of_week": local.strftime("%a"),
        "et_clock": local.strftime("%H:%M"),
    }


def _fmt_num_short(val: float | None, digits: int = 4, signed: bool = False) -> str:
    if val is None:
        return "na"
    fmt = f"{{:{'+' if signed else ''}.{digits}f}}"
    return fmt.format(val)


def _format_release_value(val: float | None, unit: str | None) -> str:
    if val is None:
        return "na"
    text = f"{val:g}"
    if unit:
        return f"{text}{unit}" if unit == "%" else f"{text} {unit}"
    return text


def compute_bundle_map(rows: list[dict], cal_lookup: dict[tuple[str, str], dict]) -> dict[int, dict]:
    """Group exact same-second scheduled releases within the split for causal bundle context."""
    by_ts: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row.get("scheduled"):
            by_ts[row["available_at"]].append(row)

    bundle_by_idx: dict[int, dict] = {}
    for idx, row in enumerate(rows):
        if not row.get("scheduled"):
            bundle_by_idx[idx] = {
                "bundle_count": 1,
                "max_abs_bundle_z": 0.0,
                "inflation_bundle_z": 0.0,
                "labor_bundle_z": 0.0,
                "growth_bundle_z": 0.0,
                "concurrent": [],
            }
            continue
        group = by_ts[row["available_at"]]
        fam_vals: dict[str, list[float]] = defaultdict(list)
        all_abs_z: list[float] = []
        peers: list[dict] = []
        for item in group:
            ek = item.get("event_key") or normalize_event_name(str(item.get("event") or ""))
            fam = classify_event_family(ek, True)
            z = item.get("surprise_z")
            if z is not None:
                zf = float(z)
                fam_vals[fam].append(zf)
                all_abs_z.append(abs(zf))
            if item.get("event") != row.get("event"):
                cal_info = cal_lookup.get((str(item.get("event") or ""), item["available_at"]), {})
                peers.append(
                    {
                        "event": item.get("event"),
                        "event_key": ek,
                        "surprise_z": float(z) if z is not None else None,
                        "actual": cal_info.get("actual"),
                        "estimate": cal_info.get("estimate"),
                        "unit": cal_info.get("unit"),
                    }
                )
        peers.sort(key=lambda p: (-abs(p["surprise_z"] or 0.0), str(p["event_key"])))
        bundle_by_idx[idx] = {
            "bundle_count": len(group),
            "max_abs_bundle_z": max(all_abs_z) if all_abs_z else 0.0,
            "inflation_bundle_z": (
                sum(fam_vals["inflation"]) / len(fam_vals["inflation"]) if fam_vals["inflation"] else 0.0
            ),
            "labor_bundle_z": sum(fam_vals["labor"]) / len(fam_vals["labor"]) if fam_vals["labor"] else 0.0,
            "growth_bundle_z": (
                sum(fam_vals["growth_activity"]) / len(fam_vals["growth_activity"])
                if fam_vals["growth_activity"]
                else 0.0
            ),
            "concurrent": peers[:6],
        }
    return bundle_by_idx


def enriched_user_text(row: dict, features: dict) -> str:
    """Strictly causal enriched prompt text for v2 datasets."""
    is_next_open = row.get("label_kind") == "next_open"
    ts_utc = row["available_at"].replace("T", " ").rstrip("Z")
    lines = [
        "Research signal only. Not a trade and not investment advice.",
        f"Available at (UTC): {ts_utc} ({features['et_clock']} ET, {features['day_of_week']})",
        f"Window: {'next regular-hours open (09:30 ET)' if is_next_open else 'regular trading hours'}",
        f"Event family: {features['event_family']}",
        f"Headline: {row['title']}",
    ]
    if row.get("scheduled"):
        lines.append(f"Scheduled release: {row.get('event')}")
        unit = features.get("unit")
        act = _format_release_value(features.get("actual"), unit)
        est = _format_release_value(features.get("estimate"), unit)
        prev = _format_release_value(features.get("previous"), unit)
        z_str = _fmt_num_short(row.get("surprise_z"), 4, signed=True)
        lines.append(
            f"Release print: actual={act}, estimate={est}, previous={prev}, "
            f"surprise={_fmt_num_short(row.get('surprise'), 4, signed=True)}, z={z_str}"
        )
        peers = features.get("concurrent") or []
        if peers:
            lines.append(f"Concurrent releases at exact timestamp ({features['bundle_count']} total):")
            for peer in peers:
                punit = peer.get("unit")
                pact = _format_release_value(peer.get("actual"), punit)
                pest = _format_release_value(peer.get("estimate"), punit)
                pz = _fmt_num_short(peer.get("surprise_z"), 4, signed=True)
                lines.append(f"- {peer['event']}: actual={pact}, estimate={pest}, z={pz}")

    lines.append(
        "SPY prior closed sessions: "
        f"1d_ret={_fmt_num_short(features.get('prior_day_return'), 5, signed=True)}, "
        f"5d_ret={_fmt_num_short(features.get('prior_5d_return'), 5, signed=True)}, "
        f"prior_open_gap={_fmt_num_short(features.get('prior_open_gap'), 5, signed=True)}"
    )
    if not is_next_open:
        lines.append(
            "SPY intraday prior 30m: "
            f"return={_fmt_num_short(features.get('prior_30m_return'), 6, signed=True)}, "
            f"trailing_30m_rv={_fmt_num_short(features.get('trailing_30m_rv'), 6)}"
        )
    lines.append(
        "SPY HAR-RV open vol: "
        f"rv_1d={_fmt_num_short(features.get('prior_open_rv_1d'), 6)}, "
        f"rv_5d={_fmt_num_short(features.get('prior_open_rv_5d'), 6)}, "
        f"rv_20d={_fmt_num_short(features.get('prior_open_rv_20d'), 6)}, "
        f"ratio={_fmt_num_short(features.get('rv_ratio_1_20'), 3)}, "
        f"regime={features.get('prior_rv_regime') or 'na'}"
    )
    if is_next_open:
        lines.append(
            "Predict the prior-close-to-open excess gap bucket, the excess-move buckets at +5, +30 and +60 minutes from the 09:30 ET open, and the first 30-minute realized-volatility bucket."
        )
    else:
        lines.append(
            "Predict the excess-move bucket at +5, +30 and +60 minutes, and the 30-minute realized-volatility bucket."
        )
    return "\n".join(lines)


def _assert_no_prompt_leakage(row: dict, prompt: str) -> None:
    if row.get("label_kind") == "next_open" and "prior 30m" in prompt:
        raise ValueError("next_open v2 prompt leaked prior 30m price context")
    for key in ("gap_raw", "gap_excess", "excess_5", "excess_30", "excess_60"):
        val = row.get(key)
        if val is not None and f"{float(val):.6f}" in prompt:
            # Verify it only occurs if an identical rounded number happened to match a prior feature.
            non_prior = "\n".join(
                ln for ln in prompt.splitlines() if not ln.startswith(("SPY prior closed", "SPY intraday", "SPY HAR-RV"))
            )
            if f"{float(val):.6f}" in non_prior:
                raise ValueError(f"forward value {key} leaked into non-prior prompt text")


def build_v2(
    bars_path: Path = RAW / "spy_qqq_1min.parquet",
    calendar_path: Path = RAW / "fmp_calendar.json",
    v1_dir: Path = V1_DIR,
    v2_dir: Path = V2_DIR,
) -> dict:
    frame = pd.read_parquet(bars_path)
    spy = BarBook(bars_for(frame, "SPY"))
    cal_lookup = build_calendar_lookup(json.loads(calendar_path.read_text()))
    v1_report = json.loads((v1_dir / "report.json").read_text())

    v2_dir.mkdir(parents=True, exist_ok=True)
    summary: dict = {"splits": {}}

    for prefix, label_kind, vol_thresh in (
        ("", "rth", v1_report["vol_thresholds"]),
        ("next_open_", "next_open", v1_report["next_open"]["vol_thresholds"]),
    ):
        split_counts: dict[str, int] = {}
        for split in ("train", "val", "test"):
            src_path = v1_dir / f"{prefix}{split}.jsonl"
            rows = [json.loads(line) for line in src_path.read_text().splitlines() if line.strip()]
            bundle_map = compute_bundle_map(rows, cal_lookup)
            dst_path = v2_dir / f"{prefix}{split}.jsonl"
            with dst_path.open("w") as handle:
                for idx, row in enumerate(rows):
                    moment = utc_iso_to_utc(row["available_at"])
                    session = date.fromisoformat(row["session"])
                    bar_feats = compute_prior_bar_features(
                        spy,
                        moment=moment,
                        label_kind=label_kind,
                        vol_thresholds=vol_thresh,
                        session_override=session,
                    )
                    cal_info = (
                        cal_lookup.get((str(row.get("event") or ""), row["available_at"]), {})
                        if row.get("scheduled")
                        else {}
                    )
                    bundle = bundle_map[idx]
                    event_key = row.get("event_key") or (
                        normalize_event_name(str(row["event"])) if row.get("event") else None
                    )
                    features = {
                        **bar_feats,
                        "event_family": classify_event_family(event_key, bool(row.get("scheduled"))),
                        "actual": cal_info.get("actual"),
                        "estimate": cal_info.get("estimate"),
                        "previous": cal_info.get("previous"),
                        "unit": cal_info.get("unit"),
                        "delta_prev": cal_info.get("delta_prev"),
                        **bundle,
                    }
                    prompt = enriched_user_text(row, features)
                    _assert_no_prompt_leakage(row, prompt)
                    enriched = {
                        **row,
                        "features": features,
                        "messages": [
                            {"role": "user", "content": prompt},
                            row["messages"][1],
                        ],
                    }
                    handle.write(json.dumps(enriched) + "\n")
            split_counts[split] = len(rows)
        summary["splits"][label_kind] = split_counts

    report_out = {
        **v1_report,
        "version": "v2",
        "v2_splits": summary["splits"],
    }
    (v2_dir / "report.json").write_text(json.dumps(report_out, indent=2) + "\n")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build causal v2 enriched datasets.")
    parser.add_argument("--bars", type=Path, default=RAW / "spy_qqq_1min.parquet")
    parser.add_argument("--calendar", type=Path, default=RAW / "fmp_calendar.json")
    parser.add_argument("--v1-dir", type=Path, default=V1_DIR)
    parser.add_argument("--v2-dir", type=Path, default=V2_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = build_v2(
        bars_path=args.bars,
        calendar_path=args.calendar,
        v1_dir=args.v1_dir,
        v2_dir=args.v2_dir,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

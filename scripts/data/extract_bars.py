"""Extract SPY and QQQ 1-minute bars from a local Hive-partitioned Parquet archive.

Set INTRADAY_BARS_GLOB and OUT_PARQUET to override defaults.
"""

from __future__ import annotations

import os
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[2]
SOURCE = os.environ.get("INTRADAY_BARS_GLOB", "data/archive/intraday/bars/interval=1min/year=*/month=*/*.parquet")
OUT = os.environ.get("OUT_PARQUET", str(ROOT / "data" / "raw" / "spy_qqq_1min.parquet"))


def main() -> None:
    con = duckdb.connect()
    con.execute(
        f"""
        COPY (
            SELECT symbol, bar_ts_utc, bar_date_et, open, high, low, close, volume
            FROM read_parquet('{SOURCE}', hive_partitioning=true)
            WHERE symbol IN ('SPY', 'QQQ')
              AND bar_date_et >= DATE '2024-01-01'
              AND bar_date_et < DATE '2026-12-01'
        ) TO '{OUT}' (FORMAT PARQUET)
        """
    )
    rows = con.execute(
        f"""
        SELECT symbol, count(*), min(bar_ts_utc), max(bar_ts_utc), count(DISTINCT bar_date_et)
        FROM read_parquet('{OUT}')
        GROUP BY 1
        ORDER BY 1
        """
    ).fetchall()
    for row in rows:
        print(f"{row[0]} rows={row[1]} min={row[2]} max={row[3]} sessions={row[4]}")


if __name__ == "__main__":
    main()

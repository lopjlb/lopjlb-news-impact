"""Copy SPY and QQQ 1-minute bars off the NUC archive into one Parquet file.

Read-only on the archive. Writes only /tmp/spy_qqq_1min.parquet.
Run with the lopjlb venv so duckdb is available.
"""

from __future__ import annotations

import duckdb

SOURCE = "/home/pierre/lopjlb/data/archive/intraday/bars/interval=1min/year=*/month=*/*.parquet"
OUT = "/tmp/spy_qqq_1min.parquet"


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

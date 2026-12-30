"""Fetch every configured series over a long window and write one long CSV (for backtests)."""

from __future__ import annotations

import argparse
from datetime import date

from usd_liquidity_monitor.data import fetch_all_series


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=date.fromisoformat, default=date(2015, 1, 1))
    parser.add_argument("--end", type=date.fromisoformat, default=date.today())
    parser.add_argument("--out", default="history.csv")
    args = parser.parse_args()
    raw, statuses = fetch_all_series(args.start, args.end)
    raw.to_csv(args.out, index=False)
    for name, st in statuses.items():
        print(f"{name}: success={st.success} rows={st.row_count} latest={st.latest_date} {st.message}")


if __name__ == "__main__":
    main()

"""Backtest ULSI on a history dump (scripts/dump_history.py) with HY or Baa credit legs.

Usage: python scripts/backtest.py history.csv
Prints, per variant, the share of days in Tight/Stress by year and the peak reading and
regime around known funding-stress dates. Nothing is fitted: all windows are trailing.
"""

from __future__ import annotations

import sys

import pandas as pd

from usd_liquidity_monitor.metrics import compute_features, compute_ulsi

EVENTS = {
    "2019-09-17 repo spike": "2019-09-17",
    "2020-03-16 COVID dash for cash": "2020-03-16",
    "2023-03-13 SVB": "2023-03-13",
    "2025-10-31 month-end, heavy SRF use": "2025-10-31",
    "2025-12-31 year-end": "2025-12-31",
}


def _variant(raw: pd.DataFrame, credit: str) -> pd.DataFrame:
    work = raw.copy()
    if credit == "baa":
        work = work[work["series_name"] != "hy_oas"]
        work.loc[work["series_name"] == "baa_10y", "series_name"] = "hy_oas"
    return compute_ulsi(compute_features(work)).set_index("date")


def main(path: str) -> None:
    raw = pd.read_csv(path, parse_dates=["date"])
    for credit in ("hy", "baa"):
        out = _variant(raw, credit).dropna(subset=["ulsi"])
        print(f"== credit={credit}: {out.index.min().date()} .. {out.index.max().date()}, {len(out)} days")
        for year, grp in out.groupby(out.index.year):
            fixed = grp["regime"].isin(["Tight", "Stress"]).mean()
            rolling = grp["regime_rolling"].isin(["Tight", "Stress"]).mean()
            print(f"  {year}: Tight/Stress fixed {fixed:.0%}, rolling {rolling:.0%}, max {grp['ulsi'].max():.2f}")
        for label, day in EVENTS.items():
            d = pd.Timestamp(day)
            win = out.reindex(pd.bdate_range(d - pd.offsets.BDay(5), d + pd.offsets.BDay(10))).dropna(subset=["ulsi"])
            if win.empty:
                print(f"  {label}: no data")
                continue
            peak = win["ulsi"].idxmax()
            print(f"  {label}: peak {win.loc[peak, 'ulsi']:.2f} on {peak.date()} -> {win.loc[peak, 'regime']}"
                  f" (rolling label {win.loc[peak, 'regime_rolling']})")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "history.csv")

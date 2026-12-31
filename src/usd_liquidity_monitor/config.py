"""Project-level constants and defaults."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class SeriesSpec:
    """Configuration for an input time series."""

    source: str
    series_id: str
    fallback_source: str | None = None
    fallback_series_id: str | None = None
    required: bool = True


DEFAULT_START_DATE = date(2010, 1, 1)

# Canonical names are used throughout feature engineering and dashboard code.
SERIES_SPECS: dict[str, SeriesSpec] = {
    "sofr": SeriesSpec(source="nyfed", series_id="SOFR", fallback_source="fred", fallback_series_id="SOFR"),
    # SOFR distribution and volume (merged in from ESI-Lite). NY Fed publishes them with the
    # daily SOFR print; FRED mirrors them as SOFR1 / SOFR99 / SOFRVOL.
    "sofr_p1": SeriesSpec(
        source="nyfed", series_id="SOFR:percentPercentile1", fallback_source="fred", fallback_series_id="SOFR1", required=False
    ),
    "sofr_p99": SeriesSpec(
        source="nyfed", series_id="SOFR:percentPercentile99", fallback_source="fred", fallback_series_id="SOFR99", required=False
    ),
    "sofr_volume": SeriesSpec(
        source="nyfed", series_id="SOFR:volumeInBillions", fallback_source="fred", fallback_series_id="SOFRVOL", required=False
    ),
    "effr": SeriesSpec(source="fred", series_id="DFF"),
    "iorb": SeriesSpec(source="fred", series_id="IORB"),
    # Interest on excess reserves, spliced in front of IORB (IORB starts 2021-07-29).
    "ioer": SeriesSpec(source="fred", series_id="IOER", required=False),
    "on_rrp": SeriesSpec(source="fred", series_id="RRPONTSYD"),
    "reserves": SeriesSpec(source="fred", series_id="WRESBAL"),
    # Fed loans to banks (discount window, BTFP, bridge banks...), H.4.1 Wednesday level, $mn.
    "fed_loans": SeriesSpec(source="fred", series_id="WLCFLL", required=False),
    "fed_assets": SeriesSpec(source="fred", series_id="WALCL"),
    "tga": SeriesSpec(source="fred", series_id="WTREGEN"),
    "t_bill_3m": SeriesSpec(source="fred", series_id="TB3MS"),
    "yield_3m": SeriesSpec(source="fred", series_id="DGS3MO"),
    "yield_2y": SeriesSpec(source="fred", series_id="DGS2"),
    "yield_10y": SeriesSpec(source="fred", series_id="DGS10"),
    "cp_3m": SeriesSpec(source="fred", series_id="CPF3M"),
    "ig_oas": SeriesSpec(source="fred", series_id="BAMLC0A0CM"),
    "hy_oas": SeriesSpec(source="fred", series_id="BAMLH0A0HYM2"),
    # Moody's Baa corporate yield minus 10Y Treasury. FRED serves ICE BofA OAS series for the
    # last 3 years only; BAA10Y goes back to 1986, so the credit factor has real history.
    "baa_10y": SeriesSpec(source="fred", series_id="BAA10Y", required=False),
    # Standing Repo Facility take-up (overnight repo operations, $bn).
    "srf_usage": SeriesSpec(source="fred", series_id="RPONTSYD", required=False),
    "dxy": SeriesSpec(source="fred", series_id="DTWEXBGS"),
    "vix": SeriesSpec(source="fred", series_id="VIXCLS"),
    "nasdaq_composite": SeriesSpec(source="fred", series_id="NASDAQCOM", required=False),
    "nasdaq100": SeriesSpec(source="fred", series_id="NASDAQ100", required=False),
    # Public proxy for rates-vol stress in place of MOVE for MVP.
    "move_proxy": SeriesSpec(source="fred", series_id="NFCI", required=False),
}

COMPONENT_WEIGHTS: dict[str, float] = {
    "funding": 0.40,
    "fiscal": 0.20,
    "reserves": 0.20,
    "credit": 0.20,
}

# Funding pillar = weighted average of policy-neutral overnight sub-factors (z-scored).
# This is where ESI-Lite was merged in: its secured/unsecured spread and its SOFR
# dispersion idea survive; its rate-level, 5D-change and 30D-average terms are dropped
# because they move one-for-one with Fed hikes (see README, "Merged from ESI-Lite").
FUNDING_SUBWEIGHTS: dict[str, float] = {
    "funding_spread": 0.50,  # SOFR - IORB (IOER before 2021-07-29)
    "funding_dispersion": 0.25,  # SOFR 99th pct - SOFR 1st pct
    "funding_secured_unsecured": 0.25,  # SOFR - EFFR (stands in for ESI-Lite's SOFR - OBFR)
}

# Series that must be observed on the as-of date for a daily reading. The panel is cut at
# the latest date on which all of them have a real observation, so no factor is computed
# from forward-filled daily data.
CORE_DAILY_SERIES: tuple[str, ...] = ("sofr", "iorb", "hy_oas")

# Forward-fill limits in business days. Weekly H.4.1 / Treasury series get a longer limit.
FFILL_LIMIT_DAILY = 5
FFILL_LIMIT_WEEKLY = 10
WEEKLY_SERIES: tuple[str, ...] = ("tga", "reserves", "fed_assets", "move_proxy", "fed_loans")

# Used by legacy fixed alert rule (`ULSI > 1.5 for 3 days`) while regime labels are now
# computed from rolling quantiles in `metrics.compute_ulsi`.
REGIME_THRESHOLDS: tuple[float, float, float] = (0.5, 1.5, 2.5)

# Regime cut-offs on the ULSI scale (a weighted sum of z-scores, so roughly sigma units):
# Normal < 0.5 <= Watch < 1.0 <= Tight < 1.5 <= Stress. Fixed rather than rolling quantiles
# of ULSI itself: a rolling q70 labels ~30% of days non-Normal by construction (17% of the
# calm, reserve-flush year 2021 came out Tight/Stress) and the bar drifts up during long
# stress. Round numbers, not fitted to episodes; see README "Backtest".
REGIME_CUTS: tuple[float, float, float] = (0.5, 1.0, 1.5)

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
FRED_API_URL = "https://api.stlouisfed.org/fred/series/observations"
NYFED_SOFR_URL = "https://markets.newyorkfed.org/api/rates/secured/sofr/search.json"

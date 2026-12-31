"""Feature engineering and ULSI calculations."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from .config import (
    COMPONENT_WEIGHTS,
    CORE_DAILY_SERIES,
    FFILL_LIMIT_DAILY,
    FFILL_LIMIT_WEEKLY,
    FUNDING_SUBWEIGHTS,
    REGIME_CUTS,
    REGIME_THRESHOLDS,
    WEEKLY_SERIES,
)

BUSINESS_DAY_FREQ = "B"
ROLLING_WINDOW = 252
DELTA_WINDOW = 20
ALERT_DAYS = 3


def _ensure_columns(df: pd.DataFrame, required: list[str]) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def _col_or_nan(df: pd.DataFrame, col: str) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce")
    return pd.Series(np.nan, index=df.index, dtype=float)


def _reindex_business_days(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    start = pd.Timestamp(df.index.min()).normalize()
    end = pd.Timestamp(df.index.max()).normalize()
    idx = pd.date_range(start=start, end=end, freq=BUSINESS_DAY_FREQ)
    return df.reindex(idx)


def _ffill_limited(wide: pd.DataFrame) -> pd.DataFrame:
    """Forward-fill gaps (holidays, weekly releases) with a bounded limit and no back-fill.

    The old `ffill().bfill()` filled without limit (a dead feed kept printing its last value)
    and back-filled the start of the window (look-ahead).
    """

    out = wide.copy()
    for col in out.columns:
        limit = FFILL_LIMIT_WEEKLY if col in WEEKLY_SERIES else FFILL_LIMIT_DAILY
        out[col] = out[col].ffill(limit=limit)
    return out


def core_asof_date(wide: pd.DataFrame) -> pd.Timestamp | None:
    """Latest date on which every core daily input has a real observation."""

    last_dates = []
    for col in CORE_DAILY_SERIES:
        if col not in wide.columns:
            return None
        valid = wide[col].dropna()
        if valid.empty:
            return None
        last_dates.append(valid.index.max())
    return min(last_dates)


def _rolling_z_winsorized(series: pd.Series, window: int = ROLLING_WINDOW) -> pd.Series:
    series = pd.to_numeric(series, errors="coerce")
    mean = series.rolling(window=window, min_periods=window).mean()
    std = series.rolling(window=window, min_periods=window).std(ddof=0)
    z = (series - mean) / std
    zero_std_mask = std.eq(0) & series.notna() & mean.notna()
    z = z.mask(zero_std_mask, 0.0)
    return z.clip(lower=-5.0, upper=5.0)


def compute_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Compute long-form feature table.

    Input schema: `date`, `series_name`, `value`.
    Output schema: `date`, `feature_name`, `value`.
    """

    _ensure_columns(raw_df, ["date", "series_name", "value"])

    working = raw_df.copy()
    working["date"] = pd.to_datetime(working["date"], errors="coerce")
    working = working.dropna(subset=["date"])
    if working.empty:
        return pd.DataFrame(columns=["date", "feature_name", "value"])

    wide = (
        working.pivot_table(index="date", columns="series_name", values="value", aggfunc="last")
        .sort_index()
        .apply(pd.to_numeric, errors="coerce")
    )
    asof = core_asof_date(wide)
    if asof is not None:
        # Cut the panel where the core daily data ends, so the last rows are real
        # observations rather than forward-filled copies (this caused the F/C delta bug).
        wide = wide.loc[wide.index <= asof]
    wide = _reindex_business_days(wide)
    wide = _ffill_limited(wide)

    sofr = _col_or_nan(wide, "sofr")
    iorb = _col_or_nan(wide, "iorb")
    if "ioer" in wide.columns:
        # IORB replaced IOER on 2021-07-29; splice so long backtests keep a policy anchor.
        iorb = iorb.combine_first(_col_or_nan(wide, "ioer"))
    effr = _col_or_nan(wide, "effr")
    sofr_p1 = _col_or_nan(wide, "sofr_p1")
    sofr_p99 = _col_or_nan(wide, "sofr_p99")
    tga = _col_or_nan(wide, "tga")
    reserves = _col_or_nan(wide, "reserves")
    if "fed_loans" in wide.columns:
        # Reserves created by Fed emergency lending (discount window, BTFP, bridge banks) are a
        # symptom of stress, not an easing. Without this, SVB week (+$425bn reserves, of which
        # +$303bn were Fed loans) read as a large liquidity injection in the reserves factor.
        reserves = reserves - _col_or_nan(wide, "fed_loans").fillna(0.0)
    hy_oas = _col_or_nan(wide, "hy_oas")

    reserves_trend_252 = reserves.rolling(window=ROLLING_WINDOW, min_periods=ROLLING_WINDOW).mean()
    reserves_detrended = reserves - reserves_trend_252

    features = pd.DataFrame(index=wide.index)
    features["funding_spread"] = sofr - iorb
    features["funding_dispersion"] = sofr_p99 - sofr_p1
    features["funding_secured_unsecured"] = sofr - effr
    features["fiscal_delta20_tga"] = tga.diff(DELTA_WINDOW)
    features["reserves_delta20_detrended"] = reserves_detrended.diff(DELTA_WINDOW)
    features["credit_hy_oas"] = hy_oas
    # Optional future factor placeholder; only materializes if upstream data exists.
    if "eurusd_basis" in wide.columns:
        features["fx_eurusd_basis"] = _col_or_nan(wide, "eurusd_basis")

    long_features = (
        features.reset_index(names="date")
        .melt(id_vars=["date"], var_name="feature_name", value_name="value")
        .dropna(subset=["value"])
        .sort_values(["date", "feature_name"])
        .reset_index(drop=True)
    )
    return long_features


def _validate_weights(weights: Mapping[str, float]) -> dict[str, float]:
    required = set(COMPONENT_WEIGHTS.keys())
    given = set(weights.keys())
    if given != required:
        raise ValueError(f"weights keys must be exactly {sorted(required)}")
    total = float(sum(weights.values()))
    if not np.isclose(total, 1.0, atol=1e-6):
        raise ValueError(f"weights must sum to 1.0, got {total}")
    return {k: float(v) for k, v in weights.items()}


def _classify_regime_fixed(ulsi: float, cuts: tuple[float, float, float] = REGIME_CUTS) -> str:
    if pd.isna(ulsi):
        return "NA"
    if ulsi < cuts[0]:
        return "Normal"
    if ulsi < cuts[1]:
        return "Watch"
    if ulsi < cuts[2]:
        return "Tight"
    return "Stress"


def _classify_regime_dynamic(ulsi: float, q70: float, q85: float, q95: float) -> str:
    if any(pd.isna(v) for v in (ulsi, q70, q85, q95)):
        return "NA"
    if ulsi < q70:
        return "Normal"
    if ulsi < q85:
        return "Watch"
    if ulsi < q95:
        return "Tight"
    return "Stress"


def _funding_pillar(wide: pd.DataFrame, out: pd.DataFrame) -> pd.Series:
    """Funding factor: weighted average of z-scored overnight sub-factors.

    SOFR - IORB is required; the dispersion and secured/unsecured legs are optional and
    their weight is spread over the legs that are present on each date.
    """

    sub_z: dict[str, pd.Series] = {}
    for name in FUNDING_SUBWEIGHTS:
        z = _rolling_z_winsorized(_col_or_nan(wide, name))
        out[f"z_{name}"] = z
        sub_z[name] = z

    weights = pd.DataFrame({name: FUNDING_SUBWEIGHTS[name] * sub_z[name].notna() for name in sub_z})
    values = pd.DataFrame({name: sub_z[name] for name in sub_z})
    total_w = weights.sum(axis=1)
    pillar = (values.fillna(0.0) * weights).sum(axis=1) / total_w.where(total_w > 0)
    # Without the core spread there is no funding reading.
    return pillar.where(sub_z["funding_spread"].notna())


def compute_ulsi(features_df: pd.DataFrame, weights: Mapping[str, float] | None = None) -> pd.DataFrame:
    """Compute ULSI v2 and component contributions.

    Input schema: `date`, `feature_name`, `value`.
    Output schema: `date`, `ulsi`, `regime`, `alert_flag` (+ factors, z-scores, contributions).
    """

    _ensure_columns(features_df, ["date", "feature_name", "value"])
    final_weights = _validate_weights(weights or COMPONENT_WEIGHTS)

    working = features_df.copy()
    working["date"] = pd.to_datetime(working["date"], errors="coerce")
    working = working.dropna(subset=["date"])
    if working.empty:
        return pd.DataFrame(columns=["date", "ulsi", "ulsi_value", "regime", "alert_flag"])

    wide = (
        working.pivot_table(index="date", columns="feature_name", values="value", aggfunc="last")
        .sort_index()
        .apply(pd.to_numeric, errors="coerce")
    )
    wide = _reindex_business_days(wide)

    out = pd.DataFrame(index=wide.index)
    out["F_t"] = _funding_pillar(wide, out)
    out["G_t"] = _rolling_z_winsorized(_col_or_nan(wide, "fiscal_delta20_tga"))
    out["R_t"] = _rolling_z_winsorized(-_col_or_nan(wide, "reserves_delta20_detrended"))
    out["C_t"] = _rolling_z_winsorized(_col_or_nan(wide, "credit_hy_oas"))

    out["z_F"] = out["F_t"]
    out["z_G"] = out["G_t"]
    out["z_R"] = out["R_t"]
    out["z_C"] = out["C_t"]

    factor_cols = {"funding": "F_t", "fiscal": "G_t", "reserves": "R_t", "credit": "C_t"}
    for comp, factor_col in factor_cols.items():
        out[f"contrib_{comp}"] = out[factor_col] * final_weights[comp]

    contrib_cols = [f"contrib_{name}" for name in factor_cols]
    out["ulsi"] = out[contrib_cols].sum(axis=1, min_count=len(contrib_cols))
    out["ulsi_value"] = out["ulsi"]

    out["q70_252"] = out["ulsi"].rolling(window=ROLLING_WINDOW, min_periods=ROLLING_WINDOW).quantile(0.70)
    out["q85_252"] = out["ulsi"].rolling(window=ROLLING_WINDOW, min_periods=ROLLING_WINDOW).quantile(0.85)
    out["q95_252"] = out["ulsi"].rolling(window=ROLLING_WINDOW, min_periods=ROLLING_WINDOW).quantile(0.95)

    out["regime"] = [_classify_regime_fixed(ulsi) for ulsi in out["ulsi"]]
    # Old relative label (rolling quantiles of ULSI itself), kept for comparison.
    out["regime_rolling"] = [
        _classify_regime_dynamic(ulsi, q70, q85, q95)
        for ulsi, q70, q85, q95 in zip(out["ulsi"], out["q70_252"], out["q85_252"], out["q95_252"])
    ]
    out["alert_flag"] = (
        (out["ulsi"] > REGIME_THRESHOLDS[1])
        .rolling(ALERT_DAYS, min_periods=ALERT_DAYS)
        .sum()
        .fillna(0)
        .ge(ALERT_DAYS)
    )

    result = (
        out.reset_index(names="date")
        .sort_values("date")
        .reset_index(drop=True)
    )
    return result

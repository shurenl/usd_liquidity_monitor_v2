"""Tests for the ESI-Lite merge: panel cut, bounded fill, funding pillar, fetch errors, cache."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from usd_liquidity_monitor import data
from usd_liquidity_monitor.metrics import compute_features, compute_ulsi


def _raw(n: int = 800, extra: dict[str, int] | None = None, with_funding_legs: bool = True) -> pd.DataFrame:
    """Synthetic business-day inputs. `extra` maps series -> how many days it runs past the core."""

    dates = pd.date_range("2022-01-03", periods=n, freq="B")
    idx = np.arange(n, dtype=float)
    rng = np.random.default_rng(7)
    payload = {
        "sofr": 4.0 + 0.02 * np.sin(idx / 9.0) + rng.normal(0, 0.01, n),
        "iorb": np.full(n, 4.0),
        "effr": 3.99 + rng.normal(0, 0.005, n),
        "tga": 700 + 30 * np.sin(idx / 15.0),
        "reserves": 3200 + 40 * np.cos(idx / 25.0),
        "hy_oas": 3.5 + 0.3 * np.sin(idx / 40.0),
    }
    if with_funding_legs:
        payload["sofr_p1"] = payload["sofr"] - 0.05 - rng.uniform(0, 0.02, n)
        payload["sofr_p99"] = payload["sofr"] + 0.10 + rng.uniform(0, 0.05, n)
    rows = []
    for name, vals in payload.items():
        for d, v in zip(dates, vals):
            rows.append({"date": d, "series_name": name, "value": float(v), "source": "test"})
    for name, days in (extra or {}).items():
        more = pd.date_range(dates[-1] + pd.offsets.BDay(1), periods=days, freq="B")
        for d in pd.date_range(dates[0], more[-1], freq="B"):
            rows.append({"date": d, "series_name": name, "value": 1.0, "source": "test"})
    return pd.DataFrame(rows)


def test_panel_is_cut_at_core_asof_date() -> None:
    raw = _raw(extra={"nasdaq_composite": 3, "vix": 2})
    core_last = raw[raw["series_name"] == "sofr"]["date"].max()
    feats = compute_features(raw)
    assert feats["date"].max() == core_last


def test_last_two_rows_are_real_observations_for_delta() -> None:
    raw = _raw(extra={"nasdaq_composite": 3})
    out = compute_ulsi(compute_features(raw)).dropna(subset=["F_t"])
    last_two = out.tail(2)["date"].tolist()
    sofr_dates = set(raw[raw["series_name"] == "sofr"]["date"])
    assert all(d in sofr_dates for d in last_two)


def test_dead_feed_is_not_filled_forever() -> None:
    raw = _raw()
    # Weekly TGA stops 30 business days before the end: must go NaN after the 10-day limit.
    tga_dates = raw[raw["series_name"] == "tga"]["date"].sort_values()
    cutoff = tga_dates.iloc[-30]
    raw = raw[~((raw["series_name"] == "tga") & (raw["date"] > cutoff))]
    feats = compute_features(raw)
    fiscal = feats[feats["feature_name"] == "fiscal_delta20_tga"]
    assert fiscal["date"].max() < raw["date"].max()


def test_no_backfill_at_window_start() -> None:
    raw = _raw()
    first = raw["date"].min()
    raw = raw[~((raw["series_name"] == "hy_oas") & (raw["date"] < first + pd.Timedelta(days=30)))]
    feats = compute_features(raw)
    credit = feats[feats["feature_name"] == "credit_hy_oas"]
    assert credit["date"].min() >= first + pd.Timedelta(days=28)


def test_funding_pillar_falls_back_to_core_spread_when_legs_missing() -> None:
    raw = _raw(with_funding_legs=False)
    raw = raw[raw["series_name"] != "effr"]
    out = compute_ulsi(compute_features(raw)).dropna(subset=["F_t"])
    assert not out.empty
    np.testing.assert_allclose(out["F_t"], out["z_funding_spread"])


def test_funding_pillar_blends_all_legs() -> None:
    out = compute_ulsi(compute_features(_raw())).dropna(subset=["F_t", "z_funding_dispersion"])
    expected = (
        0.5 * out["z_funding_spread"]
        + 0.25 * out["z_funding_dispersion"]
        + 0.25 * out["z_funding_secured_unsecured"]
    )
    np.testing.assert_allclose(out["F_t"], expected)


def test_policy_hike_does_not_move_funding_factor() -> None:
    raw = _raw()
    last = raw["date"].max()
    hike_from = last - pd.Timedelta(days=40)
    mask = (raw["date"] >= hike_from) & raw["series_name"].isin(["sofr", "iorb", "effr", "sofr_p1", "sofr_p99"])
    hiked = raw.copy()
    hiked.loc[mask, "value"] += 0.25  # the whole corridor moves with the Fed
    base = compute_ulsi(compute_features(raw)).set_index("date")["F_t"]
    after = compute_ulsi(compute_features(hiked)).set_index("date")["F_t"]
    np.testing.assert_allclose(base.dropna(), after.dropna(), atol=1e-9)


def test_fetch_error_keeps_real_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise ConnectionError("403 Forbidden")

    monkeypatch.setattr(data, "_fetch_fred_series", _boom)
    with pytest.raises(RuntimeError, match="403 Forbidden"):
        data.fetch_series("hy_oas", start=date(2024, 1, 1), end=date(2024, 2, 1))


def test_failed_fetch_uses_cache(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv(data.CACHE_DIR_ENV, str(tmp_path))
    good = pd.DataFrame(
        {"date": pd.to_datetime(["2024-01-02", "2024-01-03"]), "value": [3.1, 3.2], "source": ["fred", "fred"]}
    )
    monkeypatch.setattr(data, "fetch_series", lambda name, start, end: good)
    data.fetch_all_series(date(2024, 1, 1), date(2024, 1, 5), ["hy_oas"])
    assert (tmp_path / "hy_oas.csv").exists()

    def _fail(name, start, end):  # type: ignore[no-untyped-def]
        raise RuntimeError("Failed to fetch hy_oas: fred: HTTPError: 503")

    monkeypatch.setattr(data, "fetch_series", _fail)
    raw, statuses = data.fetch_all_series(date(2024, 1, 1), date(2024, 1, 5), ["hy_oas"])
    assert statuses["hy_oas"].success is False
    assert statuses["hy_oas"].from_cache is True
    assert statuses["hy_oas"].latest_date == date(2024, 1, 3)
    assert "503" in statuses["hy_oas"].message
    assert raw["value"].tolist() == [3.1, 3.2]


def test_fred_api_key_is_used_first(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setenv("FRED_API_KEY", "abc")
    monkeypatch.setattr(data, "_fetch_fred_api", lambda *a, **k: calls.append("api") or pd.DataFrame(
        {"date": pd.to_datetime(["2024-01-02"]), "value": [1.0], "source": ["fred"]}
    ))
    monkeypatch.setattr(data, "_fetch_fredgraph_csv", lambda *a, **k: calls.append("csv"))
    out = data._fetch_fred_series("DFF", date(2024, 1, 1), date(2024, 1, 5))
    assert calls == ["api"] and out.shape[0] == 1


def test_request_gives_up_on_a_trickling_server(monkeypatch: pytest.MonkeyPatch) -> None:
    import requests

    class _Slow:
        def raise_for_status(self) -> None:
            return None

        def iter_content(self, chunk_size: int):  # type: ignore[no-untyped-def]
            while True:
                yield b"x"

        def close(self) -> None:
            return None

    class _Session:
        def get(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            return _Slow()

    monkeypatch.setattr(data, "REQUEST_DEADLINE_SECONDS", 0.05)
    monkeypatch.setattr(data.time, "sleep", lambda s: None)
    with pytest.raises(requests.Timeout):
        data._request_with_retry(_Session(), "https://example.invalid", params={})  # type: ignore[arg-type]


def test_regime_uses_fixed_cutoffs() -> None:
    from usd_liquidity_monitor.metrics import _classify_regime_fixed

    assert [_classify_regime_fixed(x) for x in (0.2, 0.7, 1.2, 1.6, float("nan"))] == [
        "Normal", "Watch", "Tight", "Stress", "NA"
    ]


def test_calendar_window_labels() -> None:
    from usd_liquidity_monitor.report import _is_calendar_window

    assert _is_calendar_window(date(2026, 12, 29)) == "year-end"
    assert _is_calendar_window(date(2026, 1, 1)) == "year-end"
    assert _is_calendar_window(date(2025, 9, 30)) == "quarter-end"
    assert _is_calendar_window(date(2025, 10, 31)) == "month-end"
    assert _is_calendar_window(date(2025, 10, 15)) is None


def test_reserves_factor_excludes_fed_emergency_loans() -> None:
    raw = _raw()
    dates = sorted(raw[raw["series_name"] == "reserves"]["date"].unique())
    # Fed lends 300 in the last 15 days and reserves rise by exactly that amount.
    loans = pd.DataFrame({"date": dates, "series_name": "fed_loans", "value": 0.0, "source": "test"})
    loans.loc[loans.index[-15:], "value"] = 300.0
    bumped = raw.copy()
    mask = (bumped["series_name"] == "reserves") & bumped["date"].isin(dates[-15:])
    bumped.loc[mask, "value"] += 300.0
    base = compute_features(raw)
    with_loans = compute_features(pd.concat([bumped, loans], ignore_index=True))
    pick = lambda f: f[f["feature_name"] == "reserves_delta20_detrended"].set_index("date")["value"]  # noqa: E731
    np.testing.assert_allclose(pick(with_loans).tail(10), pick(base).tail(10), atol=1e-9)

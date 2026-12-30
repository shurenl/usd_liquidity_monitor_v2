"""Data access layer for public USD liquidity inputs."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import io
import os
from pathlib import Path
import time
from typing import Iterable

import pandas as pd
import requests

from .config import DEFAULT_START_DATE, FRED_API_URL, FRED_CSV_URL, NYFED_SOFR_URL, SERIES_SPECS

# Hard wall-clock limit per HTTP attempt. requests' own timeout only bounds each socket
# read, so a server that trickles bytes can hold a call open indefinitely (a 2026-12-30
# run sat on the first FRED request for 28 minutes until the job was cancelled).
REQUEST_DEADLINE_SECONDS = 60
CACHE_DIR_ENV = "ULSI_CACHE_DIR"


@dataclass(frozen=True)
class SyncStatus:
    """Status of syncing one canonical series."""

    series_name: str
    source: str
    success: bool
    row_count: int
    latest_date: date | None
    message: str = ""
    from_cache: bool = False


def _request_with_retry(
    session: requests.Session,
    url: str,
    *,
    params: dict[str, str],
    timeout: int = 30,
    attempts: int = 3,
    backoff_seconds: float = 0.8,
) -> requests.Response:
    """Execute HTTP GET with bounded retries for transient request failures."""

    last_error: Exception | None = None
    for idx in range(attempts):
        try:
            started = time.monotonic()
            response = session.get(url, params=params, timeout=(10, timeout), stream=True)
            response.raise_for_status()
            chunks: list[bytes] = []
            for chunk in response.iter_content(chunk_size=65536):
                chunks.append(chunk)
                if time.monotonic() - started > REQUEST_DEADLINE_SECONDS:
                    response.close()
                    raise requests.Timeout(f"no complete response within {REQUEST_DEADLINE_SECONDS}s")
            response._content = b"".join(chunks)
            response._content_consumed = True
            return response
        except requests.RequestException as exc:
            last_error = exc
            if idx < attempts - 1:
                time.sleep(backoff_seconds * (idx + 1))
    assert last_error is not None
    raise last_error


def _normalize_series_frame(df: pd.DataFrame, date_col: str, value_col: str, source: str) -> pd.DataFrame:
    out = df.copy()
    out = out.rename(columns={date_col: "date", value_col: "value"})
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out["value"] = pd.to_numeric(out["value"], errors="coerce")
    out = out.dropna(subset=["date", "value"]).sort_values("date")
    out["source"] = source
    return out[["date", "value", "source"]]


def _fetch_fred_api(series_id: str, start: date, end: date, api_key: str, session: requests.Session | None = None) -> pd.DataFrame:
    """Official FRED API (needs a free key); far more reliable than fredgraph.csv from CI."""

    sess = session or requests.Session()
    params = {
        "series_id": series_id,
        "api_key": api_key,
        "file_type": "json",
        "observation_start": start.isoformat(),
        "observation_end": end.isoformat(),
    }
    response = _request_with_retry(sess, FRED_API_URL, params=params)
    rows = response.json().get("observations", [])
    if not rows:
        return pd.DataFrame(columns=["date", "value", "source"])
    data = pd.DataFrame({"date": [r.get("date") for r in rows], "value": [r.get("value") for r in rows]})
    return _normalize_series_frame(data, date_col="date", value_col="value", source="fred")


def _fetch_fred_series(series_id: str, start: date, end: date, session: requests.Session | None = None) -> pd.DataFrame:
    api_key = os.environ.get("FRED_API_KEY", "").strip()
    api_error: Exception | None = None
    if api_key:
        try:
            return _fetch_fred_api(series_id, start=start, end=end, api_key=api_key, session=session)
        except Exception as exc:  # fall through to fredgraph.csv
            api_error = exc
    try:
        return _fetch_fredgraph_csv(series_id, start=start, end=end, session=session)
    except Exception as exc:
        if api_error is not None:
            raise RuntimeError(f"FRED API: {api_error}; fredgraph: {exc}") from exc
        raise


def _fetch_fredgraph_csv(series_id: str, start: date, end: date, session: requests.Session | None = None) -> pd.DataFrame:
    sess = session or requests.Session()
    params = {
        "id": series_id,
        "cosd": start.isoformat(),
        "coed": end.isoformat(),
    }
    response = _request_with_retry(sess, FRED_CSV_URL, params=params)
    if response.text.lstrip().startswith("<!DOCTYPE"):
        raise ValueError(f"FRED returned HTML page for series_id={series_id}")
    raw = pd.read_csv(io.StringIO(response.text))
    if raw.empty:
        return pd.DataFrame(columns=["date", "value", "source"])
    if "observation_date" not in raw.columns:
        raise ValueError(f"Unexpected FRED payload schema for series_id={series_id}")
    date_col, value_col = raw.columns.tolist()[:2]
    return _normalize_series_frame(raw, date_col=date_col, value_col=value_col, source="fred")


def _fetch_nyfed_sofr(
    start: date, end: date, session: requests.Session | None = None, field: str = "percentRate"
) -> pd.DataFrame:
    """SOFR rate, or another field of the same NY Fed record (percentiles, volumeInBillions)."""

    sess = session or requests.Session()
    params = {
        "startDate": start.isoformat(),
        "endDate": end.isoformat(),
    }
    response = _request_with_retry(sess, NYFED_SOFR_URL, params=params)
    payload = response.json()
    rows = payload.get("refRates", [])
    if not rows:
        return pd.DataFrame(columns=["date", "value", "source"])
    data = pd.DataFrame(
        {
            "effectiveDate": [row.get("effectiveDate") for row in rows],
            field: [row.get(field) for row in rows],
        }
    )
    return _normalize_series_frame(data, date_col="effectiveDate", value_col=field, source="nyfed")


def fetch_series(series_name: str, start: date, end: date) -> pd.DataFrame:
    """Fetch one canonical series between start/end dates.

    Returns a DataFrame with schema: `date`, `value`, `source`.
    """

    if start > end:
        raise ValueError("start date must be <= end date")

    spec = SERIES_SPECS.get(series_name)
    if spec is None:
        raise KeyError(f"Unknown series_name: {series_name}")

    def _run(source: str, series_id: str) -> pd.DataFrame:
        if source == "fred":
            return _fetch_fred_series(series_id, start=start, end=end)
        if source == "nyfed" and series_id.split(":")[0] == "SOFR":
            field = series_id.split(":", 1)[1] if ":" in series_id else "percentRate"
            return _fetch_nyfed_sofr(start=start, end=end, field=field)
        raise ValueError(f"Unsupported source mapping: {source}:{series_id}")

    try:
        return _run(spec.source, spec.series_id)
    except Exception as exc:
        primary_error: Exception = exc

    if spec.fallback_source and spec.fallback_series_id:
        try:
            return _run(spec.fallback_source, spec.fallback_series_id)
        except Exception as fallback_error:
            raise RuntimeError(
                f"Failed to fetch {series_name}: {spec.source}: {_short(primary_error)}; "
                f"{spec.fallback_source}: {_short(fallback_error)}"
            ) from fallback_error

    # Keep the real reason: the Dec-19 outage only ever showed "Failed to fetch X".
    raise RuntimeError(f"Failed to fetch {series_name}: {spec.source}: {_short(primary_error)}") from primary_error


def _short(exc: Exception, limit: int = 160) -> str:
    text = f"{type(exc).__name__}: {exc}"
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _cache_dir() -> Path | None:
    raw = os.environ.get(CACHE_DIR_ENV, "").strip()
    return Path(raw) if raw else None


def _read_cache(series_name: str) -> pd.DataFrame:
    folder = _cache_dir()
    if folder is None:
        return pd.DataFrame(columns=["date", "value", "source"])
    path = folder / f"{series_name}.csv"
    if not path.exists():
        return pd.DataFrame(columns=["date", "value", "source"])
    cached = pd.read_csv(path)
    cached["date"] = pd.to_datetime(cached["date"], errors="coerce")
    cached["value"] = pd.to_numeric(cached["value"], errors="coerce")
    return cached.dropna(subset=["date", "value"])[["date", "value", "source"]]


def _write_cache(series_name: str, frame: pd.DataFrame) -> None:
    folder = _cache_dir()
    if folder is None or frame.empty:
        return
    folder.mkdir(parents=True, exist_ok=True)
    parts = [part for part in (_read_cache(series_name), frame[["date", "value", "source"]]) if not part.empty]
    merged = pd.concat(parts, ignore_index=True)
    merged["date"] = pd.to_datetime(merged["date"], errors="coerce")
    # Fresh observations win over cached ones (revisions, e.g. FRED back-fills).
    merged = merged.drop_duplicates(subset=["date"], keep="last").sort_values("date")
    out = merged.copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    out.to_csv(folder / f"{series_name}.csv", index=False)


def fetch_all_series(start: date, end: date, series_names: Iterable[str] | None = None) -> tuple[pd.DataFrame, dict[str, SyncStatus]]:
    """Fetch many canonical series and return long-form data + statuses."""

    names = list(series_names) if series_names is not None else list(SERIES_SPECS.keys())
    frames: list[pd.DataFrame] = []
    statuses: dict[str, SyncStatus] = {}

    for name in names:
        t0 = time.monotonic()
        try:
            frame = fetch_series(name, start=start, end=end)
            if frame.empty:
                raise ValueError("source returned no rows")
            frame = frame.copy()
            frame["series_name"] = name
            frames.append(frame[["date", "series_name", "value", "source"]])
            latest = None if frame.empty else frame["date"].max().date()
            source = "unknown" if frame.empty else str(frame["source"].iloc[0])
            statuses[name] = SyncStatus(
                series_name=name,
                source=source,
                success=True,
                row_count=int(frame.shape[0]),
                latest_date=latest,
            )
            print(f"[sync] {name}: {frame.shape[0]} rows to {latest} ({time.monotonic() - t0:.1f}s)", flush=True)
            try:
                _write_cache(name, frame)
            except Exception:  # noqa: BLE001 - cache is best-effort; never fail a fetch because of it
                pass
        except Exception as exc:
            spec = SERIES_SPECS[name]
            cached = _read_cache(name)
            cached = cached[(cached["date"] >= pd.Timestamp(start)) & (cached["date"] <= pd.Timestamp(end))]
            if not cached.empty:
                cached = cached.copy()
                cached["series_name"] = name
                frames.append(cached[["date", "series_name", "value", "source"]])
            statuses[name] = SyncStatus(
                series_name=name,
                source=spec.source,
                success=False,
                row_count=int(cached.shape[0]),
                latest_date=None if cached.empty else cached["date"].max().date(),
                message=str(exc),
                from_cache=not cached.empty,
            )
            print(f"[sync] {name}: FAILED ({time.monotonic() - t0:.1f}s) {exc}", flush=True)

    if not frames:
        empty = pd.DataFrame(columns=["date", "series_name", "value", "source"])
        return empty, statuses

    all_data = pd.concat(frames, ignore_index=True).sort_values(["date", "series_name"])
    return all_data.reset_index(drop=True), statuses


def sync_all(as_of: date) -> dict[str, SyncStatus]:
    """Sync all canonical series to `as_of`, returning per-series status."""

    _, statuses = fetch_all_series(start=DEFAULT_START_DATE, end=as_of)
    return statuses

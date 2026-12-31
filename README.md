# USD Liquidity Monitor (MVP)

A Python app to monitor USD liquidity stress on a daily basis using public data.

## Scope

- Daily batch update (ET-oriented macro use case)
- Public data first (FRED + NY Fed SOFR API)
- Feature engineering + ULSI composite index
- Streamlit web dashboard + CSV export

## Data Sources

- NY Fed: SOFR (`/api/rates/secured/sofr/search.json`)
- FRED: EFFR (DFF), IORB, ON RRP (RRPONTSYD), reserves (WRESBAL), Fed assets (WALCL),
  TGA (WTREGEN), yields (DGS3MO/DGS2/DGS10), CP proxy (CPF3M), TBill (TB3MS),
  OAS (BAMLC0A0CM/BAMLH0A0HYM2), DXY (DTWEXBGS), VIX (VIXCLS), NFCI

## Core Metrics

- `spread_policy = EFFR - IORB`
- `spread_repo = SOFR - IORB`
- `funding_dispersion = SOFR p99 - SOFR p1`
- `funding_secured_unsecured = SOFR - EFFR`
- `pressure_reserve = -delta(reserves, 20D)`
- `pressure_tga = delta(TGA, 20D)`
- `pressure_on_rrp = -delta(ON_RRP, 20D)`
- `pressure_fed_assets = -delta(FedAssets, 20D)`
- `pressure_cp = CP - 3M TBill`
- `pressure_credit = HY_OAS / IG_OAS`
- `pressure_curve_inversion = -(10Y - 3M)`
- `pressure_frontend_jump = delta(2Y, 20D)`
- `pressure_market = z(VIX) + z(MOVE_proxy) + z(DXY)`
- `ULSI = sum(weight_i * z_component_i)`

## Merged from ESI-Lite (v0.2)

ULSI and the separate ESI-Lite (Eurodollar Stress Index Lite) daily report both measured
overnight USD funding stress, mostly from the same SOFR print, pulled from the same FRED /
NY Fed feeds (they failed on the same days, 2026-12-19 to 12-21). They are now one report.

ULSI composite (weights sum to 1):

| Pillar | Weight | Definition |
|---|---|---|
| Funding (F) | 0.40 | 0.50 z(SOFR - IORB) + 0.25 z(SOFR p99 - p1) + 0.25 z(SOFR - EFFR) |
| Fiscal (G) | 0.20 | z(TGA 20D change) |
| Reserves (R) | 0.20 | z(-(detrended reserves 20D change)) |
| Credit (C) | 0.20 | z(HY OAS) |

Regime: Normal < 0.5 <= Watch < 1.0 <= Tight < 1.5 <= Stress (fixed cut-offs on the
ULSI scale). The old rolling-quantile label is still computed as `regime_rolling`.

IORB is spliced with IOER before 2021-07-29. Funding legs other than SOFR - IORB are
optional; their weight is spread over the legs present that day.

What came over from ESI-Lite:

- SOFR - OBFR (secured vs unsecured) -> kept as SOFR - EFFR (EFFR and OBFR differ by ~0-1bp
  and EFFR is already fetched).
- SOFR 20D volatility -> replaced by the cross-sectional SOFR p99 - p1 spread, which measures
  dispersion on the day without jumping when the Fed moves.
- SOFR volume -> monitor only (published by NY Fed; ESI-Lite's version went negative, which
  suggests it was a change, not a level).

What was dropped, and why: SOFR level, OBFR level, their 5D changes and "30D avg SOFR - SOFR"
all move one-for-one with the policy rate. Together they were ~57% of ESI-Lite's weight, so
the 2026-12-10 hike read as "Tight" funding. ESI-Lite's own validation page failed all three
historical events (2019-09 repo spike, 2020-03 COVID, 2023-03 regional banks). BIS USD credit
(quarterly, ~6 months stale, weight 0) is left out of the score.

Data handling changes:

- Panel is cut at the last date with SOFR, IORB and HY OAS all published ("Data as of" in
  the report), so the daily delta compares two real observations, not forward-filled copies.
- Forward fill is bounded (5 business days daily, 10 weekly) and there is no back-fill.
- FRED is read through the official API when `FRED_API_KEY` is set, with fredgraph.csv as
  fallback; fetch errors keep their real reason in the report.
- `ULSI_CACHE_DIR` keeps a last-good CSV per series; the workflow commits it daily.
- Subject line leads with the data date and flags a repeat of the same data.

### Backtest (2026-12-30)

`scripts/dump_history.py` (or the daily workflow with `task=dump-history`) fetches every
input from 2015; `scripts/backtest.py history.csv` replays ULSI. FRED serves ICE BofA HY
OAS for the last 3 years only (from 2023-12-31), so the production index (HY credit leg)
starts 2024-12. To see earlier episodes the backtest also runs a variant with Moody's
Baa - 10Y (BAA10Y) as the credit leg; that variant starts 2019-03 (SOFR starts 2018-04).

| Episode | Baa variant peak, fixed regime | rolling-quantile regime |
|---|---|---|
| 2019-09-17 repo spike | 2.44 Stress | NA (not enough history) |
| 2020-03 dash for cash | 1.38 Tight | Stress |
| 2023-03 SVB | 0.38 Normal (0.04 before reserves excluded Fed loans) | Tight |
| 2025-10-31 month-end, heavy SRF use | 2.13 Stress | Stress |
| 2025-12-31 year-end | 1.00 Watch | Watch |

Share of days in Tight/Stress, Baa variant: 2021 0% fixed vs 17% rolling; 2022 4% vs 23%;
2023 3% vs 20%; 2025 17% vs 26%. SVB is missed: funding spreads stayed calm and Fed lending
raised reserves; ULSI measures funding/plumbing stress, not bank-solvency stress.

Round 2 (2026-12-31):

- Tier cut-offs checked against the HY credit leg actually published: over the overlap
  (2024-12-18 to 2026-12-24, 527 days) HY- and Baa-based ULSI have the same spread
  (std 0.68 vs 0.70), the same tier shares (Normal/Watch/Tight/Stress 75/17/6/2% vs
  77/14/7/2%) and land in the same tier on 85% of days.
- Weekly inputs: on days with no new H.4.1 print, the fiscal and reserves factors move by
  0.009 and 0.012 on average (0% of their daily variance), against ~0.5 on print days, so the
  forward-fill artefact seen in the old code is gone.
- Reserves factor now excludes Fed loans to banks (WLCFLL). SVB peak 0.04 -> 0.38, still
  Normal; no other episode or year moved by more than 1pp. Fed loans are shown as a context
  line instead of being added to the index.

The old main-branch code back-filled every series to the start of the window, so its
history before Dec 2023 carries a constant HY OAS (and pre-2018 a constant SOFR); its
reading for 2020-03 was -0.90 (Normal).

## Leveraged ETF Fragility Sub-Index

The project also includes an optional sub-index named `lev_etf_fragility`.
It is designed to be merged into a broader factor set as a signed z-score
series, without changing the core four-factor ULSI formula.

Configuration:

- `src/usd_liquidity_monitor/configs/lev_etf_fragility.yaml`

Factor groups:

- Bank funding pressure:
  `SOFR - EFFR` and `SOFR - rolling_mean(SOFR, 20B)`.
  These proxy secured funding tightness and calendar-related swap financing stress.
- Leveraged ETF behavior traces:
  tracking gap for configurable `(leveraged ETF, benchmark ETF, leverage)` pairs,
  plus AUM growth proxies for configured leveraged ETF tickers.
- Close-flow concentration:
  reserved hook for future intraday data; not active in the baseline version.

Every factor in YAML has an explicit `sign`:

- `1`: larger raw value means higher fragility.
- `-1`: larger raw value means lower fragility.

AUM approximation is explicit in logs:

- Preferred proxy: `close * sharesOutstanding`.
- Fallback proxy: `close * volume` turnover if shares are unavailable.

Run the minimal example:

```bash
python -m usd_liquidity_monitor.lev_etf_fragility
```

It fetches the latest two years, prints latest raw factors and signed z-scores,
and saves:

```bash
lev_etf_fragility.png
```

### Leveraged ETF Integration Diagnostic

Before adding the sub-index to production ULSI, run the integration diagnostic:

```bash
ulsi-lev-etf-diagnose --start 2021-01-01 --end 2026-06-01 --output-dir /tmp/lev_etf_integration
```

or:

```bash
python -m usd_liquidity_monitor.lev_etf_integration --output-dir /tmp/lev_etf_integration
```

Default configuration:

- `src/usd_liquidity_monitor/configs/lev_etf_integration.yaml`

What it checks:

- Redundancy: full-sample/rolling correlation and OLS R² versus existing ULSI factor z-scores.
- Incremental value: forward Spearman IC versus future VIX changes, including residual IC after removing existing factor exposure.
- Stability: rolling IC, date subsamples, and top-1% absolute signal trimming.
- A/B comparison: `ulsi_base` versus an analysis-only candidate `ulsi_with_lev`.

The forward target avoids look-ahead bias:

```text
target_t = VIX_{t+h} - VIX_t
```

Artifacts:

- `lev_etf_integration_diagnostic.md`
- `redundancy_correlation_heatmap.png`
- `rolling_correlation.png`
- `rolling_ic.png`
- `lev_etf_fragility_residual.png`
- `ulsi_ab_comparison.png`

## Regime Thresholds

- `<0.5`: Normal
- `0.5-1.5`: Watch
- `1.5-2.5`: Tight
- `>2.5`: Stress

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .[dev]
```

## Run

```bash
ulsi-dashboard
```

or

```bash
streamlit run /Users/linshuren/Documents/project1/usd_liquidity_monitor/src/usd_liquidity_monitor/app.py
```

## Sync and Export

```bash
ulsi-sync --start 2015-01-01 --end 2026-02-10 --output /tmp/ulsi_output.csv
```

## Notes

- MOVE is not directly available from FRED in this MVP; NFCI is used as a public proxy.
- SOFR is fetched from NY Fed first, with FRED fallback.

## GitHub Automated Deployment

This repository includes a GitHub Actions workflow at:

- `.github/workflows/ci-cd.yml`

What it does:

1. On `pull_request` to `main`: installs dependencies and runs `pytest`.
2. On `push` to `main`: runs tests, then builds and pushes a Docker image to GHCR.

Published image:

- `ghcr.io/<your-github-username>/usd-liquidity-monitor-v2:latest`

Run the published image:

```bash
docker pull ghcr.io/<your-github-username>/usd-liquidity-monitor-v2:latest
docker run --rm -p 8501:8501 ghcr.io/<your-github-username>/usd-liquidity-monitor-v2:latest
```

Then open:

- `http://localhost:8501`

## GitHub Daily 9:30AM Email Report

This repository also includes:

- `.github/workflows/daily-report.yml`

Schedule:

- Runs daily at **09:30 Asia/Shanghai** (`01:30 UTC`) via GitHub Actions schedule.

Workflow behavior:

1. Installs project dependencies.
2. Generates daily ULSI + Nasdaq impact summary.
3. Generates a PDF with visual charts.
4. Sends report by SMTP email with the PDF attachment.

Required GitHub repository secrets:

- `SMTP_HOST` (e.g. `smtp.gmail.com`)
- `SMTP_PORT` (usually `587`)
- `SMTP_USER` (your SMTP login)
- `SMTP_PASSWORD` (SMTP/app password)
- `REPORT_TO` (recipient email)
- `REPORT_FROM` (optional sender email; defaults to `SMTP_USER`)

Optional GitHub repository variable:

- `REPORT_TIMEZONE` (defaults to `Asia/Shanghai`, used in email subject date)

Manual test run:

1. Open GitHub `Actions` tab.
2. Select `Daily ULSI Email Report`.
3. Click `Run workflow`.

Local dry-run (no email sent):

```bash
ulsi-daily-report --dry-run
```

Local dry-run and save PDF:

```bash
ulsi-daily-report --dry-run --save-pdf /tmp/ulsi_daily_report.pdf
```

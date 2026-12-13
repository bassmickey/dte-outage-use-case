# Implementation Plan: Michigan Outage Outlook ("singles" prediction demo)

**Audience:** Claude Code, running unattended in a cloud session (Linux).
**Repository:** a new **private** GitHub repo named **`dte-outage-use-case`** on the user's account (Section 2.1).
**Read this whole file before writing any code.** Work through the milestones in order. Commit and push at the end of each one; the git hook blocks any commit until tests pass with at least 90% coverage.
**Target machines:** built in the Linux cloud session, but it must also run on the user's **corporate Windows laptop** (Python 3.12, `.venv` at repo root, corporate proxy with TLS inspection). Every rule in Section 2.2 applies from the first commit.
**UI reference:** a design mock of the four main screens exists at https://claude.ai/artifact/EmanSphLNUCCZegVmdqJDt (for the user; Section 10 describes everything you need to build).

**Phase 2 (circuit condition, planner UI) changed parts of Sections 7–11. Section 16 lists what it supersedes; where they disagree, Section 16 wins.**

**No accounts, keys or licenses are needed.** Every data source below is a public download with no sign-up. Do not add any source that needs registration, an API key or a paid plan.

---

## 0. Why we are building this

A Detroit utility (DTE) spends a lot of money sending crews back to areas they already worked during a storm. The cause is "singles": individual outages left over at the end of a storm. Some were known but de-prioritized behind bigger events. Others were hidden behind multiple-customer outages and only surfaced once those were restored.

The client's question: **can we predict single outages about 24 hours before the weather hits**, using the weather forecast plus the condition of each circuit, so crews can sweep those circuits while they are already nearby? Two concerns were raised:

1. The weather forecast probably sets the ceiling on accuracy. We must measure how much skill is lost when we use a real day-ahead forecast instead of the observed weather.
2. Utility system data has quality problems.

Some utilities have AMI (smart meter) data. AMI voltage events and waveforms can reveal failing equipment days in advance. The demo must show **two use cases side by side: without AMI and with AMI**, each with its own machine learning model.

### Machine learning models at a glance

| # | Model | Level | Data | Predicts | Algorithm |
|---|---|---|---|---|---|
| M1 | County outage-day model | County × day | Real | Probability that a county has a significant outage tomorrow | LightGBM classifier, isotonic calibration |
| M2 | County impact model | County × day | Real | Customer-hours out and a small-outage ("singles proxy") count | LightGBM Tweedie and Poisson regression |
| M3 | Storm tail model | Storm event | Real | Hours of cleanup tail after the peak (where singles live) | LightGBM regression |
| **M4** | **Singles model, without AMI** | Circuit × day | Synthetic circuits, real weather | Probability of at least one single on the circuit tomorrow | LightGBM classifier, isotonic calibration |
| **M5** | **Singles model, with AMI** | Circuit × day | Synthetic circuits and AMI, real weather | Same target as M4, plus AMI features | LightGBM classifier, isotonic calibration |

M4 and M5 use the same target, the same train/test split and the same features, except that M5 adds AMI features. The difference between them is the "value of AMI" shown in the app. M1 and M2 outputs feed M4 and M5 as features.

### What is real and what is synthetic (state this in the README and in the UI)

| Layer | Data | Real or synthetic |
|---|---|---|
| County level, all 83 Michigan counties | EAGLE-I outages (15-min), NOAA airport weather observations, archived NOAA National Blend of Models forecasts, NOAA Storm Events | **Real** |
| Circuit level, DTE's 13-county territory | Circuits, circuit attributes, single outages, AMI signals, waveforms | **Synthetic**, driven by real weather and calibrated to real EAGLE-I county totals |

We checked for a state with public circuit-level outage history and AMI data. None exists. California's state outage-incident feed keeps only current outages, with no history. The DOE/ORNL ODIN feed is near-real-time from a few participating utilities. One municipal utility's monthly outage export (Mesa, AZ, on ORNL's OpenEnergyHub) has circuit names redacted. So Michigan stays the target, and the circuit layer is synthetic.

The synthetic layer exists to prove the workflow, the model design and the UI. **The AMI uplift shown in the demo is built into the generator, so it is illustrative only.** Real evidence requires the utility's OMS outage history and AMI event data. The code uses clear data contracts (Section 9) so real data can replace the synthetic tables without changing models or UI.

---

## 1. Decisions already made

| Topic | Decision | Reason |
|---|---|---|
| State | **Michigan** | DTE is in Michigan. EAGLE-I covers all 83 counties. Published research already uses EAGLE-I on Michigan's lower peninsula. |
| Circuit layer territory | DTE Electric's 13 counties: Huron, Tuscola, Sanilac, St. Clair, Lapeer, Livingston, Ingham, Oakland, Macomb, Wayne, Washtenaw, Lenawee, Monroe | Matches the client. Some counties are shared with other utilities; the DTE share is a config value. |
| Weather, observed | **NOAA ASOS airport stations via the Iowa Environmental Mesonet (IEM) CSV service** | Public NOAA data, no key, plain CSV, includes gusts, freezing rain codes and ice accretion. |
| Weather, forecast | **NOAA National Blend of Models station forecasts (NBS) via the IEM MOS archive** | Public NOAA data, no key, plain CSV. Archive starts November 2018, so we can both train and test on real day-ahead forecasts. Includes gust forecasts. |
| UI framework | **Streamlit (multipage, `st.navigation`) + Plotly MapLibre maps** | Fastest path to a polished app in pure Python. No map token. Built-in animation for time playback. |
| Models | **LightGBM**, isotonic calibration, SHAP explanations | Strong on tabular data, fast on CPU, easy to explain. |
| Data processing | pandas + **DuckDB** for large CSVs, Parquet for intermediate tables | EAGLE-I yearly files are up to 1.4 GB. |
| Testing | pytest unit + integration tests, **≥90% branch coverage enforced by a git pre-commit hook** | Per user. |
| Version control | Private GitHub repo `dte-outage-use-case`, branch `main`, pushed after every milestone | Per user. |
| Where it runs | Built and run in a Claude Code cloud session (Linux); the finished app also runs on a corporate Windows laptop | Per user; the full pipeline takes several hours, so the laptop only runs the app (Section 2.3). |
| Platforms | Cross-platform Python only; CI tests on Ubuntu and Windows | The cloud session cannot test Windows itself. |
| Python | 3.12, virtual environment at repo root in `.venv` | Per user. |

---

## 2. Environment setup (Linux cloud session)

Run from the repo root.

```bash
python3.12 -m venv .venv        # if python3.12 is missing, use `uv python install 3.12` or the session's package manager
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
git init -b main
git config core.hooksPath .githooks
```

**Network notes**

- The session needs outbound access to: `pypi.org`, `files.pythonhosted.org`, `github.com`, `api.github.com`, `figshare.com`, `api.figshare.com`, `ndownloader.figshare.com` (it redirects to figshare's storage host, so allow redirects), `www2.census.gov`, `www.ncei.noaa.gov`, `mesonet.agron.iastate.edu`. In Milestone 1, check each with a quick HEAD or GET and write the results to `RUN_REPORT.md`.
- All download code calls `truststore.inject_into_ssl()` at startup and honors `REQUESTS_CA_BUNDLE` / `SSL_CERT_FILE`, so it works behind the session's proxy.
- If a host is blocked, print the exact URL that failed and the folder it belongs in, then continue with the next item. Every downloader skips files that already exist with the expected size, so a rerun picks up where it stopped.

**Long-running work**

- Shell commands in a session time out after a few minutes. Every CLI command must accept narrowing options (`--years`, `--stations`, `--counties`) and be resumable from the files already on disk.
- Run any step expected to take more than about 5 minutes in the background with output to a log, for example `nohup python -m outage download-eaglei --years 2018 > logs/eaglei_2018.log 2>&1 &`, then check the log until it finishes. Work on other tasks (code, tests) while downloads run.
- Disk: process EAGLE-I **one year at a time** (download, extract Michigan, delete the raw CSV) so peak disk use stays near 2 GB. Check free space with `df -h` before each year.
- The session can end before the work is finished. Push after every milestone and keep `RUN_REPORT.md` current with what is done and what is next, so a new session can pick up from the repo alone. Data under `data/` is never committed; it is regenerated by the CLI.

### 2.1 GitHub repository

After the scaffold's first commit passes the hook:

```bash
gh auth status
gh repo create dte-outage-use-case --private --source=. --remote=origin --push
```

- The repo must be **private**. Confirm with `gh repo view dte-outage-use-case --json visibility`.
- If the session was started on an existing empty repo with that name, use it as `origin` and push instead of creating a new one.
- If `gh` is not authenticated or the session cannot create repositories, keep working locally, commit every milestone, and put this at the top of `RUN_REPORT.md`: "Create an empty private repo named dte-outage-use-case on GitHub, then run `git remote add origin <url> && git push -u origin main`." Do not stop the build for this.
- Push with `git push` after every milestone commit. Never force-push `main`.

### 2.2 Windows compatibility (required from the first commit)

The code is written and run on Linux but must work unchanged on Windows.

- **Paths:** `pathlib.Path` everywhere; no hard-coded `/` or `\` separators; keep paths short (under 200 characters from the repo root).
- **Files:** always pass `encoding="utf-8"` when opening text files. Close DuckDB connections and file handles before deleting or renaming a file, because Windows cannot delete a file that is still open.
- **Time zones:** use `zoneinfo` and add `tzdata` to the dependencies, since Windows has no system time zone database.
- **No shell in Python:** no `subprocess(..., shell=True)`, no `make`, no bash-only scripts in the user workflow. The Typer CLI (`python -m outage ...`) is the only interface. The only shell script is the git hook, which Git for Windows runs with its bundled bash.
- **Line endings:** add `.gitattributes` with `* text=auto eol=lf`, so the hook and fixtures keep LF endings on Windows checkouts. A hook with CRLF endings fails on Windows.
- **Corporate network:** download code calls `truststore.inject_into_ssl()` (uses the Windows certificate store, and the system store on Linux) and honors `HTTPS_PROXY`, `REQUESTS_CA_BUNDLE` and `SSL_CERT_FILE`. If pip fails with SSL errors on the laptop, the README tells the user to run `python -m pip install --use-feature=truststore -e ".[dev]"`.
- **Basemap tiles:** if the corporate network blocks map tiles, the app falls back to `map_style="white-bg"` with county outlines (Section 10.1).
- **CI:** add `.github/workflows/ci.yml` running on `ubuntu-latest` and `windows-latest` with Python 3.12: install, ruff, then `pytest -m "unit or integration"` with the 90% coverage gate. No network tests in CI. Keep it fast with the fixtures, because Windows runners use more of the private repo's free Actions minutes. If Actions is not available on the account, note it in `RUN_REPORT.md` and continue.

### 2.3 Running on the Windows laptop without the long pipeline

The laptop should only need to install and launch the app, not run hours of downloads and training.

- Commit the small outputs the app needs: `data/app/*.parquet`, `models/*.json` (metrics, best parameters) and the final LightGBM model files (`models/*.txt`), as long as all of them together stay under 50 MB. If they are larger, publish them as a GitHub Release asset (`gh release create`) and add a `python -m outage fetch-app-data` command that downloads and unpacks them.
- Everything else under `data/` stays out of git.
- The README has a "Run on Windows" section with exactly these steps:

```powershell
git clone https://github.com/<user>/dte-outage-use-case.git
cd dte-outage-use-case
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1      # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install --upgrade pip
pip install -e ".[dev]"            # SSL errors: add --use-feature=truststore
git config core.hooksPath .githooks
python -m outage app
```

- The README also explains how to rerun the full pipeline on Windows if ever needed, and warns that it takes several hours and about 2 GB of free disk.

### `pyproject.toml`

```toml
[project]
name = "outage-outlook"
requires-python = ">=3.12,<3.13"
dependencies = [
  "pandas>=2.2", "pyarrow>=16", "duckdb>=1.0", "numpy>=1.26", "scipy>=1.13",
  "geopandas>=1.0", "pyogrio>=0.9", "shapely>=2.0",
  "lightgbm>=4.3", "scikit-learn>=1.5", "shap>=0.45",
  "requests>=2.32", "truststore>=0.9", "pyyaml>=6", "typer>=0.12", "tqdm>=4.66", "tzdata>=2024.1",
  "optuna>=3.6",
  "streamlit>=1.40", "plotly>=5.24",
]
[project.optional-dependencies]
dev = ["pytest>=8", "pytest-cov>=5", "responses>=0.25", "ruff>=0.5"]

[tool.pytest.ini_options]
testpaths = ["tests"]
markers = [
  "unit: fast isolated tests",
  "integration: multi-module tests on fixture data, offline",
  "network: hits real public endpoints; never run by the git hook",
]
addopts = "-m 'not network' --strict-markers"

[tool.coverage.run]
source = ["outage"]
branch = true

[tool.coverage.report]
fail_under = 90
show_missing = true
exclude_also = ["if __name__ == .__main__.:"]
```

Do not add cfgrib, eccodes, GRIB readers or any package that needs native GRIB libraries. Pin exact versions in a `requirements.lock` (from `pip freeze`) at the end of Milestone 1 so later sessions install the same packages.

---

## 3. Repository layout

```
outage-outlook/
├─ CLAUDE.md                  # Claude writes and maintains this (≤150 lines, 200 hard cap)
├─ README.md
├─ IMPLEMENTATION_PLAN.md     # this file
├─ pyproject.toml
├─ .gitignore                 # .venv/, data/ except data/app/, logs/, models/optuna/, .coverage, htmlcov/, __pycache__/
├─ .gitattributes             # * text=auto eol=lf
├─ .github/workflows/ci.yml   # Ubuntu + Windows test matrix (Section 2.2)
├─ RUN_REPORT.md              # progress log and final results (Section 13)
├─ .githooks/pre-commit       # quality gate (Section 12)
├─ .streamlit/config.toml
├─ config/
│  ├─ settings.yaml           # years, paths, thresholds, station-matching radius
│  └─ synthetic.yaml          # every coefficient of the synthetic generator
├─ data/{raw,interim,processed,app}/
├─ models/                    # metrics, best params and final models committed if small (Section 2.3)
├─ src/outage/
│  ├─ __main__.py             # Typer CLI: python -m outage <command>
│  ├─ config.py, net.py, contracts.py, sweep.py, app_data.py
│  ├─ ui/                     # all logic the Streamlit pages use (charts, map builders, formatting)
│  ├─ ingest/{census.py, eaglei.py, storm_events.py, stations.py, asos.py, nbm.py}
│  ├─ targets/{county_targets.py, events.py}
│  ├─ features/{weather_features.py, county_features.py, circuit_features.py}
│  ├─ synthetic/{circuits.py, singles.py, ami.py, waveforms.py}
│  └─ models/{county_model.py, tail_model.py, circuit_model.py, evaluate.py, explain.py}
├─ app/
│  ├─ Home.py
│  └─ pages/{1_Statewide_Outlook.py, 2_Singles_Planner.py, 3_AMI_Signals.py, 4_Model_Performance.py, 5_About_the_Data.py}
└─ tests/
   ├─ conftest.py
   ├─ fixtures/               # tiny CSV/parquet samples and recorded HTTP responses
   ├─ unit/
   └─ integration/
```

Pages in `app/` must stay thin: read data, call functions in `src/outage/ui/`, render. That keeps the logic inside the coverage-measured package.

Git hygiene: commit after each milestone with a conventional message and push. Never commit anything under `data/` except `data/app/` (Section 2.3).

---

## 4. Data sources (exact locations, all public, no account)

### 4.1 EAGLE-I county outages

County-level customers out at 15-minute intervals, collected by ORNL from utility outage maps. Figshare record: `https://figshare.com/articles/dataset/The_Environment_for_Analysis_of_Geoocated_Energy_Information_s_Recorded_Electricity_Outages_2014-2022/24237376` (the current version covers 2014–2025 despite the URL).

| File | Size | URL |
|---|---|---|
| eaglei_outages_2018.csv | 1.0 GB | https://ndownloader.figshare.com/files/42547879 |
| eaglei_outages_2019.csv | 1.1 GB | https://ndownloader.figshare.com/files/42547885 |
| eaglei_outages_2020.csv | 1.2 GB | https://ndownloader.figshare.com/files/42547894 |
| eaglei_outages_2021.csv | 1.1 GB | https://ndownloader.figshare.com/files/42547891 |
| eaglei_outages_2022.csv | 1.2 GB | https://ndownloader.figshare.com/files/42547897 |
| eaglei_outages_2023.csv | 1.2 GB | https://ndownloader.figshare.com/files/44574907 |
| eaglei_outages_2024.csv | 1.4 GB | https://ndownloader.figshare.com/files/53581661 |
| eaglei_outages_2025.csv | 1.4 GB | https://ndownloader.figshare.com/files/62164877 |
| MCC.csv (modeled customers per county) | 40 KB | https://ndownloader.figshare.com/files/42547708 |
| coverage_history.csv | 12 KB | https://ndownloader.figshare.com/files/42547714 |
| DQI.csv (data quality index) | 4 KB | https://ndownloader.figshare.com/files/42547705 |

- At startup, call `https://api.figshare.com/v2/articles/24237376` and check names and sizes. If file IDs differ, use the API's `download_url` values. Fall back to the table if the API is unreachable.
- Stream downloads with HTTP Range resume and a progress bar. Total is about 10 GB.
- Column names changed over the years (older files use `sum` for customers out, newer ones `customers_out`). Detect columns by name and normalize to `fips_code, county, state, customers_out, ts`.
- Use DuckDB to filter `state = 'Michigan'` (also accept `'MI'`) into `data/interim/eaglei_mi_{year}.parquet`. Flag `--delete-raw` removes each big CSV after a successful extract; the `all` command uses it by default and processes one year at a time.
- Timestamps: confirm the time zone from the dataset documentation. If not stated, assume UTC, log the assumption, and convert to `America/Detroit` before daily aggregation.
- Use `coverage_history.csv` to report Michigan coverage by year. Exclude years below 80% coverage from training and say so on the Model Performance page.

### 4.2 Census geography and population

| Item | URL | Use |
|---|---|---|
| County boundaries 1:500k | https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_us_county_500k.zip | Michigan map (`STATEFP == "26"`, 83 counties). Simplify geometry for app speed. If it 404s, try `GENZ2024` / `cb_2024_...`. |
| County population centers | https://www2.census.gov/geo/docs/reference/cenpop2020/county/CenPop2020_Mean_CO.txt | Matching each county to weather stations. Filter `STATEFP == 26`. |
| Tract population centers, Michigan | https://www2.census.gov/geo/docs/reference/cenpop2020/tract/CenPop2020_Mean_TR26.txt | Placing synthetic circuits where people live. |

### 4.3 NOAA Storm Events Database

Directory: `https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/`

File names contain a creation date that changes when NOAA republishes, for example `StormEvents_details-ftp_v1.0_d2023_c20260323.csv.gz`. Parse the directory listing and download the newest `StormEvents_details-ftp_v1.0_d{YYYY}_c*.csv.gz` for 2018–2025. Filter `STATE == "MICHIGAN"`. Keep `BEGIN_DATE_TIME, END_DATE_TIME, CZ_TYPE, CZ_FIPS, CZ_NAME, EVENT_TYPE, MAGNITUDE, MAGNITUDE_TYPE, DAMAGE_PROPERTY`.

Use it for map overlays, naming storm events in the UI, and sanity checks. **Never use it as a model feature**, because reports are written after the fact.

### 4.4 Weather stations (`ingest/stations.py`)

- Michigan ASOS station list from IEM. Try `https://mesonet.agron.iastate.edu/geojson/network/MI_ASOS.geojson` first, then `https://mesonet.agron.iastate.edu/sites/networks.php?network=MI_ASOS&format=csv`. Keep station ID, name, lat, lon and archive start date.
- Also include stations in the neighboring networks `OH_ASOS`, `IN_ASOS` and `WI_ASOS` that sit within 50 km of Michigan, so border counties have nearby stations.
- For each county, pick the nearest 3 stations to its population center (4.2) within 75 km (config). Weight them by inverse distance. Store `data/processed/county_stations.parquet`.
- MOS/NBS forecasts use 4-letter ICAO IDs (for example `KDTW`); ASOS uses 3-letter IDs (`DTW`). Map between them by adding or removing the leading `K`. Drop stations with no NBS data and recompute weights.

### 4.5 Observed weather: ASOS via IEM (`ingest/asos.py`)

Service: `https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py` (documentation at the same URL with `?help`). Read the help page at runtime and log the accepted parameters before the first bulk request.

- One request per station per calendar year, 2018–2025, `tz=UTC`, CSV output, with `latlon=yes` and `missing=empty`.
- Variables: `tmpf, dwpf, relh, drct, sknt, gust, peak_wind_gust, p01i, wxcodes, ice_accretion_1hr, snowdepth`. Include routine and special reports as described in the help page.
- The service has an IP-based rate limit and returns HTTP 503 under load. Make one request at a time, sleep 2 seconds between requests, and retry 503 or timeouts with exponential backoff (up to 6 attempts).
- Save `data/raw/weather/asos/{station}_{year}.csv`. Convert to hourly per station: max gust, mean wind, precipitation total, any freezing rain (`FZRA` or `FZDZ` in `wxcodes`), ice accretion, temperature, dew point.

### 4.6 Forecast weather: National Blend of Models via IEM MOS archive (`ingest/nbm.py`)

IEM archives NOAA MOS and NBM text forecasts. The NBM short-range product (`NBS`) is archived from **7 November 2018** to the present. The run hours changed over time: 0/7/12/19 UTC until 25 Feb 2020, then 1/7/13/19 UTC until 5 May 2026, then 0/6/12/18 UTC.

- Bulk service: `https://mesonet.agron.iastate.edu/cgi-bin/request/mos.py` (read `?help` at runtime; it accepts at least `model`, `station`, a start and end time, and `format=csv`).
- Per-run JSON fallback: `https://mesonet.agron.iastate.edu/api/1/mos.json?station=KDTW&model=NBS&runtime=2024-07-15%2013:00Z`.
- Download NBS for every matched station from 2018-11-07 to 2025-12-31, one request per station per month. Same politeness rules as 4.5.
- **Probe first:** download one station-month and log every column. Expected NBM fields include temperature (`TMP`), dew point (`DPT`), wind speed (`WSP`), wind gust (`GST`), 6-hour precipitation probability and amount (`P06`, `Q06`), thunder probability (`T06` or `T03`), freezing rain probability (`PZR`) and snow amount. Use what exists, record what is missing, and continue.
- **Fallback model:** if NBS is missing for a station or period, use GFS MOS (`model=GFS`, archived since 2003), which has wind speed, precipitation probability and amount, thunder and freezing precipitation but no gusts. Add a `forecast_source` column.
- **Day-ahead definition (no look-ahead):** for target day D (local Detroit day), use the latest run issued at or before **13:00 UTC on day D−1**, covering all forecast hours inside day D. That is an 11–35 hour lead. For the two-day comparison, use the run at or before 13:00 UTC on D−2.
- Save `data/raw/weather/nbm/{station}_{yyyymm}.csv` and build `data/processed/forecast_hourly.parquet` with columns `station, run_time, valid_time, lead_hours, variable values, forecast_source`.

---

## 5. Targets from real EAGLE-I data (county level)

Build in `src/outage/targets/`. All daily aggregation uses local Detroit days.

1. **County-hour table:** resample 15-min data to hourly max of `customers_out`; join `MCC.csv` for `pct_out`.
2. **Outage day:** `y_outage_day = 1` if the county's daily max `customers_out` ≥ `max(50, 0.5% of county customers)` (both in config).
3. **Customer-hours:** sum of hourly customers out per county-day.
4. **Singles proxy:** at 15-min resolution, `delta = customers_out(t) − customers_out(t−1)`. Count positive deltas between 1 and 25 customers (config) per county-day. It approximates new small outages starting and undercounts when a new single and a restoration land in the same interval. Document this.
5. **Storm events and tails:** an event starts when a county crosses the outage-day threshold and ends when `customers_out` returns to its pre-event baseline (median of the prior 7 days), merging gaps under 12 hours. Record peak, start, end and **tail duration**: hours from when `customers_out` falls below 10% of peak until the event ends.

Write `data/processed/county_day.parquet` and `data/processed/events.parquet`.

---

## 6. County models M1–M3 (real data)

### 6.1 Features

Daily per county, combining its matched stations by inverse-distance weight:

- Wind: max gust, max sustained wind, hours with gusts ≥ 40 mph and ≥ 50 mph.
- Precipitation: daily total, max 6-hour amount, 3-day and 7-day antecedent totals (observed only, from days before D).
- Ice and snow: freezing rain hours (observed) or max freezing-rain probability (forecast), ice accretion (observed), snow amount.
- Thunder: max thunder probability (forecast only).
- Temperature: min, max, hours below −15 °C, hours above 32 °C.
- Season: day-of-year sine and cosine, leaf-on flag (May–October, config).
- Static: county customers, land area, customers per square mile, Michigan coverage for the year.
- History, ending the day before the issue time: outage days and singles proxy in the prior 7 and 365 days.

Every day-D weather feature exists in up to three versions: `obs_` (ASOS, what actually happened), `fc1_` (day-ahead NBS) and `fc2_` (two-day-ahead NBS). Antecedent and history features always come from observed data before D.

### 6.2 Training and evaluation design

This answers the client's question about the forecast ceiling directly.

| Scenario | Train (2019–2023) | Test (2024–2025) | What it tells us |
|---|---|---|---|
| A. Perfect forecast | `obs_` | `obs_` | Upper bound if the forecast were perfect |
| B. Day-ahead (main) | `fc1_` | `fc1_` | Realistic skill about 24 h ahead |
| C. Two days ahead | `fc2_` | `fc2_` | How skill decays with lead time |
| D. Mismatch check | `obs_` | `fc1_` | What happens if a model trained on observations is fed forecasts |
| Baselines | — | — | Climatology (same county, same month rate) and persistence (yesterday) |

Use 2023 as the early-stopping and calibration year inside training. Metrics go to `models/county_metrics.json`: PR-AUC, ROC-AUC, Brier score, reliability bins, Poisson deviance, MAE, and **skill retained = (B − baseline) / (A − baseline)**. That number is the headline answer to "is the forecast good enough?"

SHAP: mean absolute SHAP per feature and the top 3 drivers per test-period row, turned into plain phrases (for example "52 mph gusts forecast, ground already wet, leaf-on").

### 6.3 Hyperparameter tuning (applies to M1–M5)

Implement once in `src/outage/models/tuning.py` and reuse it for every model.

- **Tool:** Optuna with the TPE sampler and median pruning, seeded for repeatability. Store each study in a local SQLite file under `models/optuna/` so an interrupted run resumes.
- **Validation without leakage:** expanding-window time-series cross-validation over the training years only, with each fold validating on one later year (train 2019–2020 → validate 2021; 2019–2021 → 2022; 2019–2022 → 2023). **The 2024–2025 test period is never used for tuning.**
- **Search space:** `num_leaves` 15–255, `learning_rate` 0.01–0.2 (log scale), `min_child_samples` 10–500 (log), `feature_fraction` 0.5–1.0, `bagging_fraction` 0.5–1.0 with `bagging_freq` 1, `lambda_l1` and `lambda_l2` 1e-8–10 (log), `max_depth` −1 or 4–12. For classifiers, also tune `scale_pos_weight` 1–50, since outages and singles are rare. Use early stopping inside each fold to set the number of trees.
- **Objective:** mean validation PR-AUC for classifiers (M1, M4, M5), mean Poisson or Tweedie deviance for M2, MAE for M3.
- **Budget:** 60 trials or 45 minutes per model, whichever comes first (config). **M4 and M5 get identical budgets and search spaces**, so the comparison between them is fair.
- **Final fit:** retrain on all training years (2019–2023) with the best parameters and the median best tree count across folds, then calibrate. Calibration needs held-out data, so fit the isotonic calibrator on out-of-fold predictions from the CV folds.
- **Outputs:** `models/{model}_best_params.json`, a trial history CSV, and on the Model Performance page a small table of tuned vs default-parameter scores on the test period, so the gain from tuning is visible.
- **Tests:** a unit test checks that the CV splitter never puts a validation date before a training date and never touches 2024–2025. An integration test runs tuning with 2 trials on the fixture data. Set the trial count through config so the git hook stays fast.

---

## 7. Synthetic circuit layer (DTE territory)

All coefficients live in `config/synthetic.yaml`. The generator is seeded and deterministic. Each module starts with a docstring stating that the data is synthetic and how it is generated.

### 7.1 Circuits (`synthetic/circuits.py`)

- Circuits per county = DTE customers in county ÷ 1,800 (config). DTE customers = `MCC.csv` customers × DTE share (config: 1.0 for core metro counties, 0.5 for partly served counties such as Ingham, Lenawee and Huron).
- Place each circuit by sampling a Michigan census tract in that county weighted by population (4.2), plus 0.5–3 km of jitter.
- Attributes, with rural tracts getting longer, more overhead, more tree-covered circuits: `length_mi` (lognormal), `pct_overhead` (beta), `tree_canopy_pct` (beta), `pole_age_yrs` (uniform 5–70), `years_since_trim` (uniform 0–6), `n_customers`, `voltage_kv` (4.8 or 13.2), `has_ami` (coverage from config, default 100%).
- A hidden `health` score, normally distributed and made worse by pole age and time since trimming. Models never see it.
- Output `data/processed/circuits.parquet` with lat and lon.

### 7.2 Singles (`synthetic/singles.py`), 2019-01-01 to 2025-12-31

```
log(rate) = county_offset
          + b_gust  * z(max_gust)        + b_gust_hrs * z(hours_gust_40)
          + b_rain  * z(precip_total)    + b_ice      * freezing_rain_flag
          + b_leaf  * leaf_on * tree_canopy_pct
          + b_exp   * log(length_mi * pct_overhead)
          + b_health* health
          + b_incip * incipient_active
          + noise(normal, sd 0.3)
singles = Poisson(rate)
```

- Weather comes from the circuit's county **observed** series (what actually happened).
- `county_offset` is solved so each county's yearly synthetic singles match its real EAGLE-I singles proxy × DTE share. Write `models/synthetic_calibration.json`.
- Each single gets a time of day weighted toward storm hours, and `hidden_behind_multiple = 1` when the same county is inside an EAGLE-I storm event at that hour.

### 7.3 AMI signals (`synthetic/ami.py`)

An **incipient failure** process per circuit: it starts with a small daily probability that rises as `health` worsens, lasts 3–21 days, multiplies the single rate (`b_incip`), and ends when a single occurs or the window expires.

Daily AMI features for circuits with `has_ami = 1`: `momentary_count`, `sag_count` (higher when incipient and on windy days), `last_gasp_restore_pairs`, `voltage_std_pu`, `incipient_signature_count`, `pct_meters_reporting`.

Only 70% of incipient episodes produce a detectable signature (config). Add baseline noise, false alarms on healthy circuits, 2% missing meter-days and occasional stuck readings. Downstream code must handle these; it mirrors the client's data quality concern.

Write `data/processed/singles.parquet` and `data/processed/ami_daily.parquet`.

### 7.4 Waveforms (`synthetic/waveforms.py`)

Generate point-on-wave snippets at 7,680 Hz (128 samples per 60 Hz cycle): normal sine, voltage sag, incipient arcing (brief sub-cycle current spikes and distortion near the voltage peak), and a fault. Compute RMS, sag depth, duration and THD with numpy and scipy. Label them "synthetic" in the UI.

---

## 8. Circuit models M4 (without AMI) and M5 (with AMI)

Target: `y_single_next_day = 1` if the circuit has at least one single on day D.

| Feature group | M4 No-AMI | M5 AMI |
|---|---|---|
| Day-ahead weather for the circuit's county (`fc1_`) | ✓ | ✓ |
| Static attributes (length, overhead %, canopy, pole age, years since trim, customers) | ✓ | ✓ |
| Circuit singles history (prior 30 and 365 days) | ✓ | ✓ |
| M1 probability and M2 customer-hours for the county on day D | ✓ | ✓ |
| AMI rolling 3- and 7-day sums, slopes, missing-data flags | | ✓ |

- Train 2019–2023 and tune with the procedure in Section 6.3, then test on 2024–2025.
- Never use `health` or `incipient_active` as features; a unit test enforces this.
- Metrics in `models/circuit_metrics.json`: PR-AUC, Brier, and **capture rate at top-k** (share of next-day singles on the top 1%, 5% and 10% of circuits by risk), overall and for singles with `hidden_behind_multiple = 1`. Also run M5 at 50% AMI coverage to show partial deployment.
- SHAP top 3 drivers per circuit-day in the test period.

### 8.1 Crew sweep recommendation (`sweep.py`)

1. Find work areas: counties or 5-mile clusters where M1 predicts a storm event.
2. List high-risk circuits (above a chosen probability) within N miles (default 5) of those areas.
3. Output a ranked sweep list: circuit, risk, top drivers, distance to nearest work area.
4. Estimate avoided return trips: expected singles on swept circuits that would otherwise need a separate trip, times a **cost per return truck roll** set by the user in the UI. Default is a clearly labeled placeholder, never presented as DTE's real cost.
5. Backtest 2024–2025: share of actual singles the sweep list would have covered, with M4 vs M5.

---

## 9. Data contracts (so real utility data can replace synthetic data)

Typed column specs in `src/outage/contracts.py`; every table is validated on write.

| Table | Required columns |
|---|---|
| `circuits` | circuit_id, county_fips, lat, lon, length_mi, pct_overhead, tree_canopy_pct, pole_age_yrs, years_since_trim, n_customers, voltage_kv, has_ami |
| `singles` | circuit_id, start_ts (tz-aware), customers_affected, hidden_behind_multiple |
| `ami_daily` | circuit_id, date, momentary_count, sag_count, last_gasp_restore_pairs, voltage_std_pu, incipient_signature_count, pct_meters_reporting |
| `county_day` | county_fips, date, y_outage_day, customer_hours, singles_proxy, plus feature columns |

The README includes "Swapping in real utility data", explaining which files to replace.

---

## 10. Streamlit app

### 10.1 Look and feel

- `.streamlit/config.toml`: dark theme, `primaryColor = "#22D3EE"`, `backgroundColor = "#0B1220"`, `secondaryBackgroundColor = "#111A2E"`, `textColor = "#E5E7EB"`, font "sans serif".
- Wide layout; a small CSS block for rounded KPI cards and tighter padding.
- Maps: `plotly.express.choropleth_map` and `scatter_map` with `map_style="carto-darkmatter"` (no token). If basemap tiles are blocked, fall back to `map_style="white-bg"` with county outlines only.
- Fixed color range on risk scales so frames are comparable.
- Banner on circuit and AMI pages: "Circuit, single-outage and AMI data on this page are synthetic, generated from real weather and calibrated to real county totals."
- Footer: "Outages: DOE/ORNL EAGLE-I. Weather: NOAA ASOS and National Blend of Models via Iowa Environmental Mesonet. Storm reports: NOAA NCEI."
- All data read from `data/app/*.parquet` with `st.cache_data`; each page loads in under 3 seconds.

### 10.2 Pages

**Home**: summary, KPI cards (counties covered, years of outage history, skill retained with day-ahead forecasts), navigation.

**1. Statewide Outlook (real data)**
- Storm event picker (top 20 Michigan events by customer-hours, named by date and the most common Storm Events type that day), or a free date range up to 7 days.
- Left map: **Actual** percent of customers out per county, hourly frames with Plotly's play button (`animation_frame`), at most 168 frames.
- Right map: **Predicted** M1 probability per county, issued the day before. Toggle "Day-ahead forecast" vs "Perfect forecast" to show the ceiling.
- Optional Storm Events markers.
- Below: statewide customers-out line chart and a county table with prediction, actual outcome and top drivers.

**2. Singles Planner (synthetic, DTE territory)**
- Circuit points sized by customers, colored by tomorrow's single risk.
- Toggle **M4 Without AMI / M5 With AMI**, and AMI coverage 0% / 50% / 100%.
- Sweep panel (8.1) with ranked table, distances, drivers, and avoided return trips with the cost slider.
- Date slider over 2024–2025 with a play button.

**3. AMI Signals (synthetic)**
- Circuit picker (default: highest-risk circuit that day).
- 30-day timeline of momentaries, sags and voltage spread with actual singles marked.
- Waveform viewer: normal snippet next to the flagged event, with RMS, sag depth and THD.

**4. Model Performance**
- M1/M2: PR-AUC and Brier for scenarios A–D and baselines, with "skill retained" in large type; reliability curve.
- M3: predicted vs actual tail hours for test-period storms.
- M4 vs M5: capture rate at top 1/5/10%, overall and for hidden singles, plus the 50% coverage run.
- SHAP importance charts and a short plain-language note on what the results mean and cannot prove.

**5. About the Data**: sources, coverage by year, data quality notes, singles-proxy limitation, synthetic generator summary, citations.

---

## 11. CLI commands

`python -m outage <command>`; each step is idempotent and skips finished work.

| Command | Does |
|---|---|
| `download-census` | 4.2 |
| `download-eaglei [--years 2018-2025] [--delete-raw]` | 4.1 |
| `download-storms` | 4.3 |
| `download-weather [--kind observed|forecast|all]` | 4.4–4.6 |
| `build-targets` | Section 5 |
| `train-county` | M1–M3 |
| `synth` | Section 7 |
| `train-circuit` | M4, M5 and sweep backtest |
| `app-data` | builds `data/app/*` |
| `all` | everything in order, with `--delete-raw` |
| `app` | `streamlit run app/Home.py` |

---

## 12. Testing and the git quality gate

### 12.1 The hook

Create `.githooks/pre-commit` (an executable POSIX shell script) and activate it with `git config core.hooksPath .githooks` during setup. The script:

1. Finds the venv Python at `.venv/bin/python` (Linux) or `.venv/Scripts/python.exe` (Windows, run by Git for Windows' bash). Fails with a clear message if neither exists.
2. Runs `python -m ruff check .` and `python -m ruff format --check .`.
3. Runs `python -m pytest -m "unit or integration" --cov --cov-report=term-missing --cov-fail-under=90`.
4. Exits non-zero on any failure, which blocks the commit.

Everything runs at commit time, so whatever is pushed has already passed. Keep the full hook run under 2 minutes by using tiny fixtures.

Rules for Claude (also written into CLAUDE.md):
- Never commit with `--no-verify`, never edit the hook to skip checks, and never lower the 90% threshold.
- Do not use `# pragma: no cover` except on the `if __name__ == "__main__":` line.
- The first commit (scaffold) must already include the hook, a passing test suite and ≥90% coverage of the scaffold code.

### 12.2 Test structure

Every test uses the Arrange / Act / Assert pattern with those three comments.

**Unit tests (`tests/unit/`, marker `unit`)** — one test module per source module:

- EAGLE-I column normalization for both schemas; Michigan filter; time zone conversion.
- Singles proxy on a hand-made 15-min series; event segmentation, gap merging and tail duration.
- Station matching (nearest-3 within radius, inverse-distance weights, ICAO mapping).
- ASOS parsing: gusts, freezing rain from `wxcodes`, missing values.
- NBM parsing and the day-ahead run selection rule, including each run-hour era (2018–2020, 2020–2026, after May 2026).
- Weather feature functions (gust thresholds, antecedent precipitation, freezing hours).
- Leakage guards: `fc1_`/`fc2_` features come only from runs issued before the cutoff; history features end before D; `health` and `incipient_active` are never model inputs.
- Synthetic generator determinism for a fixed seed and calibration offset math.
- Contracts reject a table with a missing or wrongly typed column.
- Sweep logic: distance filter, ranking, avoided-trip arithmetic.
- `ui/` helpers: map and chart builders return figures with expected traces and frame counts.
- Downloaders with HTTP mocked by `responses`: success, 503 then success (retry), resume of a partial file, skip of an existing file, blocked host reported and skipped.

**Integration tests (`tests/integration/`, marker `integration`)** — offline, on fixtures:

- `tests/fixtures/` holds a tiny world: 3 Michigan counties, 2 stations, 120 days of EAGLE-I rows, recorded IEM CSV responses, a cut-down Storm Events file and a simplified county shapefile.
- Run the whole pipeline end to end with all HTTP mocked: ingest → targets → features → M1–M3 training → synthetic layer (20 circuits) → M4 and M5 training → sweep → app-data. Assert every output file exists, passes its contract and that metrics JSON files have the expected keys.
- Run every Streamlit page with `streamlit.testing.v1.AppTest` against the fixture app data and assert no exceptions, the banner on synthetic pages, and the M4/M5 toggle changing the displayed risk values.
- CLI test: `python -m outage all` on the fixture config with a `--config` override pointing at fixtures.

**Network smoke tests (`tests/network/`, marker `network`)** — excluded from the hook. One small live request per source (figshare API, Census file headers, NCEI listing, IEM ASOS one day, IEM NBS one run). Run these once in Milestone 2 to confirm endpoints, and the user can run them later with `pytest -m network`.

---

## 13. Milestones and definition of done

Each milestone ends with a commit that passes the hook, a push, and an update to `RUN_REPORT.md`.

1. **Scaffold**: venv, `pyproject.toml`, `requirements.lock`, layout, `.gitignore`, `.githooks/pre-commit`, `CLAUDE.md`, README skeleton, CLI stub, config loader, first tests, network host check. Done when `python -m outage --help` works, the first commit passes the hook, the private repo exists with `main` pushed (Section 2.1), and the Ubuntu and Windows CI jobs pass.
2. **Real data ingest**: census, EAGLE-I Michigan parquet, Storm Events, station matching. Run the network smoke tests. Done when a printed summary shows 83 counties, rows per year, Michigan coverage per year, and the top 10 events by customer-hours.
3. **Weather ingest**: NBS forecasts and ASOS observations. Done when every county has matched stations, the NBS column probe is logged, and hourly observed and forecast tables cover 2019–2025.
4. **Targets and M1–M3**: Done when `county_metrics.json` has all scenarios and baselines and the skill-retained number is printed.
5. **Synthetic layer**: Done when the calibration report shows synthetic yearly singles within ±10% of target for every DTE county.
6. **M4, M5 and sweep**: Done when `circuit_metrics.json` shows both models, the 50% coverage run and the sweep backtest.
7. **App**: five pages working from precomputed data, under 3 seconds per page, dark theme, banners, footer attribution, AppTest integration tests passing.
8. **Polish**: README with setup, the "Run on Windows" section (2.3), run steps, data sources, limits and "Swapping in real utility data". Commit the app outputs (2.3). Confirm the app runs on the real data (`python -m outage app` starts and every page loads), confirm both CI jobs pass, then push.

Keep `RUN_REPORT.md` current throughout, with a checklist of milestones (done / in progress / next) at the top so a new session can resume. At the end it also holds: data volumes per source, anything that failed to download, the NBS columns found, best hyperparameters and tuned-vs-default scores for M1–M5, key metrics for M1–M5, skill retained, and coverage percentage.

### CLAUDE.md (Claude writes it, ≤150 lines)

Project purpose in two lines, setup commands, CLI commands, repo map, data rules (never commit `data/`; synthetic vs real), testing rules (AAA, hook, 90% gate, no `--no-verify`), how to run long steps in the background and resume, the Windows compatibility rules from Section 2.2, and "read RUN_REPORT.md first when starting a session". Keep it current.

---

## 14. Risks and how to handle them

| Risk | Handling |
|---|---|
| Session network blocks a host | Print the URL and target folder, continue, and list it in `RUN_REPORT.md` so the user can allow it. |
| Session ends mid-build | Push every milestone; `RUN_REPORT.md` says what is next; every step resumes from disk or rebuilds from the CLI. |
| Shell command timeouts | Background long steps with logs; narrow every command by year, station or county. |
| IEM rate limits (HTTP 503) | One request at a time, 2-second pause, exponential backoff, resumable per-file downloads. |
| NBS missing a field or period | Probe and log; fall back to GFS MOS with a `forecast_source` flag. |
| Station gaps | Three stations per county with re-weighting; flag county-days with no station data and exclude them from training. |
| EAGLE-I gaps and scraping artifacts | Drop impossible values (customers out above county customers); forward-fill gaps of 30 minutes or less only; report data quality per year. |
| Code breaks on Windows | Section 2.2 rules, `.gitattributes`, and the Windows CI job on every push. |
| Disk space (~10 GB EAGLE-I) | One year at a time: download, extract Michigan, delete the raw CSV. |
| The singles proxy undercounts | Documented; used for calibration and as a county target, not as ground truth for individual outages. |
| Low skill with day-ahead forecasts | A valid finding; the UI shows it next to the perfect-forecast ceiling. |
| Overselling AMI uplift | Banner and About page: uplift is designed into the synthetic data and needs real AMI data to confirm. |

---

## 15. References (for the About page)

- Brelsford et al., "A dataset of recorded electricity outages by United States county 2014–2022," *Scientific Data* 11:271 (2024), doi:10.1038/s41597-024-03095-5.
- EAGLE-I figshare record 24237376 (versions through 2025).
- Biswas and Nazari (Wayne State University), "Predictive Modeling of Power Outages during Extreme Events: Integrating Weather and Socio-Economic Factors," arXiv:2512.22699 (EAGLE-I 2014–2024, Michigan lower peninsula).
- Sieminski and Donovan, "Forecasting overhead distribution line failures using weather data and gradient-boosted location, scale, and shape models," arXiv:2209.03495.
- EPRI, "Leveraging AMI Meter Flags to Analyze Momentaries and Voltage Sags" (data analytics use case).
- US Patent 11,062,212, "Outage prevention in an electric power distribution grid using smart meter messaging."
- Iowa Environmental Mesonet ASOS and MOS archives (Iowa State University), NOAA NWS National Blend of Models.
- NOAA NCEI Storm Events Database.
- US Census Bureau cartographic boundary files and 2020 centers of population.

---

## 16. Phase 2 addendum: circuit condition and planner UI

Question: how much does circuit condition (trim cycle, vegetation regrowth, equipment age) add
to the day-ahead forecast for singles? Evidence and every coefficient's source:
`docs/circuit_condition_research.md`. Planner decisions behind the pages: `docs/PLANNER_NEEDS.md`.

**Supersedes in Section 7.1:** `pole_age_yrs` and `years_since_trim` are no longer static circuit
columns. `tree_canopy_pct` (a 0–1 share) comes from REAL NLCD 2018 canopy within 400 m of the
circuit point, with the beta draw only as a fallback. Circuits carry `canopy_source` and
`tract_geoid`.

**New real inputs (`download-condition`):** `ingest/canopy.py` (NLCD Tree Canopy Cover via the
MRLC WCS, one tile grid per county) and `ingest/acs.py` (ACS 5-year B25034 year built by tract,
summary file, no key). The tract's housing age shifts each circuit's equipment install era.

**New synthetic condition layer (`synthetic/condition.py`, written by `synthetic/records.py`):**
- trim schedule from a burn-in year with DTE's target cycle and yearly crew capacity, so a
  backlog builds; cycle and hot-spot trims → `trim_events.parquet`;
- vegetation encroachment resets at each trim and regrows logistically with the growing season,
  canopy and a hidden per-circuit growth factor;
- equipment inventory (poles, transformers, cutouts, arresters, conductor) → `equipment.parquet`;
  Weibull lifetimes with hidden frailty, an inspection program and a porcelain-cutout program →
  `equipment_events.parquet`;
- hidden daily truth → `condition_hidden.parquet` (veg_encroach, equip_log_hazard, health,
  health_static) and `equipment_hidden.parquet`.

**Supersedes in Section 7.2:** the single rate gains `b_veg·E + b_veg_wind·E·leaf_on·z(gust) +
b_equip·log(H/H_ref)`, and `health` varies by day. The incipient-fault start probability is a
(days × circuits) matrix tied to equipment hazard. Calibration keeps every county-year within
±10% of the real singles proxy. `expected_rate_hidden.parquet` holds the generator's expected
rate for the test years, with observed and with day-ahead (fc1) weather.

**Supersedes in Section 8:** five models share one tuning budget: M4_base (no condition, no AMI),
M4 (+ condition), M5_base (+ AMI, no condition), M5 (+ both), M5_cov50. Condition features use
records dated ≤ D−1: years_since_trim, trim_overdue_yrs, veg_encroach_est, veg_wind_exposure,
pole_age_mean, pole_age_p90, share_poles_over_60, transformer_age_mean, porcelain_cutout_share,
sic_arrester_share, covered_conductor_share, replacements_365d. Metrics add the condition
uplift and an evaluation-only generator ceiling (`generator_ceiling` is the only reader of
`expected_rate_hidden`). The app shows M4, M5 and M5_cov50.

**Supersedes in Section 10:** `app/Home.py` runs `st.navigation(position="top")` over
`app/sections/`: Tomorrow, Storm Outlook, Crew Plan, Circuit Condition, AMI Alerts, About the
Data. The forecast day is shared across pages. The Model Performance page is gone; its numbers
are in `docs/MODEL_PERFORMANCE.md`, written by `perf-report` (classifier PR-AUC, ROC-AUC, Brier,
base rate; regressor MAE and R² on raw and log1p scale). References to that page in earlier
sections now mean that document.

**Supersedes in Sections 9 and 11:** the `circuits` contract drops `pole_age_yrs` and
`years_since_trim`; new contracts `trim_events`, `equipment`, `equipment_events`,
`condition_hidden`, `equipment_hidden`, `expected_rate_hidden`, `canopy_tiles`,
`tract_year_built`, `app_condition`. New commands: `download-condition`, `perf-report`.

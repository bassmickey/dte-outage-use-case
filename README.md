# Michigan Outage Outlook

A demo that asks: **can we predict single-customer outages ("singles") about 24 hours before
the weather hits**, so crews can sweep at-risk circuits while they are already nearby?

It shows two use cases side by side: a circuit model **without AMI** (M4) and one **with AMI**
smart-meter signals (M5), plus county-level models built on real outage history. A second
question is how much **circuit condition** (tree-trim cycle, vegetation regrowth, equipment age)
adds on top of the weather forecast. A Streamlit app for crew planners has six pages in a top
menu: Tomorrow, Storm Outlook, Crew Plan, Circuit Condition, AMI Alerts and About the Data.

Build status and results: `RUN_REPORT.md`. Model metrics: `docs/MODEL_PERFORMANCE.md` (written
by `python -m outage perf-report`). Full design: `IMPLEMENTATION_PLAN.md`. Evidence behind the
condition coefficients: `docs/circuit_condition_research.md`. What planners need from each page:
`docs/PLANNER_NEEDS.md`.

## What is real and what is synthetic

| Layer | Data | Real or synthetic |
|---|---|---|
| County level, all 83 Michigan counties | EAGLE-I outages, NOAA ASOS observations, NOAA National Blend of Models forecasts, NOAA Storm Events | **Real** |
| Circuit level, DTE's 13-county territory | Circuits, condition history, single outages, AMI signals, waveforms | **Synthetic**, driven by real weather and calibrated to real county totals |
| Circuit inputs that are real | NLCD 2018 tree canopy around each circuit; ACS year-built by census tract (sets when local equipment was installed); DTE's published trim-cycle and fleet-age figures | **Real** (canopy) or **real proxy / real aggregate** |

Per circuit field:

| Field | Source | Status |
|---|---|---|
| `tree_canopy_pct` | NLCD Tree Canopy Cover 2018 (USFS/MRLC), mean within 400 m of the circuit point | REAL (1,153 of 1,155 circuits) |
| Equipment install era | ACS 5-year B25034 "year structure built", by census tract | REAL proxy |
| Trim cycle target, crew capacity | DTE Distribution Grid Plan figures | REAL aggregate; per-circuit schedule SYNTHETIC |
| Trim dates, vegetation regrowth | `outage.synthetic.condition` | SYNTHETIC |
| Poles, transformers, cutouts, arresters, conductor, ages, replacements | `outage.synthetic.condition`, tuned to DTE's published pole age (mean 48 yrs, ~49% over 50) and porcelain-cutout counts | SYNTHETIC, calibrated to REAL fleet figures |
| Circuit location, customers, length, % overhead, AMI flag | Placed by census-tract population | SYNTHETIC |
| Singles, AMI signals, waveforms | `outage.synthetic.singles/ami/waveforms` | SYNTHETIC, calibrated to the REAL county singles proxy |

The AMI uplift and the condition uplift shown in the demo are built into the synthetic
generator, so they are illustrative only. Real evidence needs a utility's outage (OMS)
history, trim records, asset register and AMI event data. The app shows this caveat on every
synthetic page.

## Models

| Model | Level | Data | Predicts |
|---|---|---|---|
| M1 | County-day | Real | Probability of an outage day (calibrated LightGBM) |
| M2 | County-day | Real | Customer-hours (Tweedie) and a singles proxy (Poisson) |
| M3 | Storm event | Real | Hours of clean-up tail after the peak |
| M4_base | Circuit-day | Synthetic | Probability of at least one single: weather and static circuit attributes only |
| M4 | Circuit-day | Synthetic | M4_base plus circuit-condition features (trim, vegetation estimate, equipment age), no AMI |
| M5_base | Circuit-day | Synthetic | M4_base plus AMI rolling features |
| M5 | Circuit-day | Synthetic | M4 plus AMI (also run at 50% AMI coverage as M5_cov50) |

Condition features use only records dated on or before D−1 (trims done, replacements made);
AMI windows end at D−2. The generator's hidden truth (`health`, true encroachment, equipment
hazard, incipient faults) is never a feature. As an evaluation-only **ceiling**, the
generator's own expected rate is scored with all hidden truth, once with observed weather and
once with the day-ahead forecast. It shows how much headroom the synthetic world allows.

**Is the forecast good enough?** M1 is trained four ways on the same county-days: with observed
weather (a perfect-forecast ceiling), with day-ahead and two-day-ahead National Blend forecasts,
and observation-trained but fed forecasts. *Skill retained* = (day-ahead − climatology) /
(perfect − climatology). Day-ahead forecasts are the latest run at or before 13:00 UTC the day
before (issued about 10 AM Eastern); nothing from the target day or later enters a feature.

Every model is tuned with Optuna on expanding-window cross-validation over 2019–2023. The
2024–2025 test period is never used for tuning, early stopping or calibration.

## Results at a glance (2024–2025 test period)

| Question | Answer |
|---|---|
| Can day-ahead weather predict county outage days? (M1, real) | PR-AUC 0.395 vs 0.235 for climatology (15% of county-days are outage days) |
| How much of the perfect-forecast skill survives? | 85% with day-ahead forecasts, 79% with two-day forecasts |
| Customer-hours error (M2, real) | MAE 2,461 vs 3,902 for climatology |
| Clean-up tail length (M3, real) | MAE 2.0 h vs 2.3 h for the median; 80% of events have no tail |
| Circuit singles without / with AMI (M4 / M5, **synthetic**) | PR-AUC 0.247 / 0.256; each day's top 5% of circuits catch 18% / 19% of singles |
| What circuit condition adds (**synthetic**) | +0.012 PR-AUC without AMI (M4_base 0.235 → M4 0.247), +0.001 with AMI; within tuning noise |
| How high could it go? (generator ceiling, **synthetic**) | 0.302 PR-AUC with day-ahead weather and all hidden truth; perfect condition knowledge is worth about 0.012 of it, hidden incipient faults 0.068 |
| Singles caught on swept circuits (backtest, **synthetic**) | M4 22%, M5 30% of all singles; 49% / 69% of singles hidden behind a larger outage |

In this synthetic world, condition (trim cycle, regrowth, equipment age) barely raises the day-ahead
ceiling. It changes slowly, and a circuit's recent outage history already carries most of it. The
size of the condition effect is a generator setting, so treat this as a method, not a finding about
DTE. Details: `RUN_REPORT.md` (Results) and `docs/MODEL_PERFORMANCE.md`.

## Run on Windows

The repository includes the small tables the app needs, so the laptop only installs and launches:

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

### Rerunning the full pipeline (rarely needed)

`python -m outage all` downloads every source and retrains every model. It takes **several
hours** (the IEM weather archives are fetched one station-year at a time with pauses) and needs
about **2 GB of free disk** at peak (EAGLE-I is processed one year at a time and the raw CSVs are
deleted). Every step resumes from what is already on disk, so it can be stopped and restarted.
Individual steps:

```powershell
python -m outage check-hosts
python -m outage download-census
python -m outage download-condition
python -m outage download-eaglei --years 2018-2025 --delete-raw
python -m outage download-storms
python -m outage download-weather --kind all
python -m outage build-targets
python -m outage train-county
python -m outage synth
python -m outage train-circuit
python -m outage perf-report
python -m outage app-data
```

Behind a corporate proxy, set `HTTPS_PROXY`, and `REQUESTS_CA_BUNDLE` or `SSL_CERT_FILE` if
needed; the downloader also trusts the Windows certificate store.

## Quick start (Linux / macOS)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
git config core.hooksPath .githooks
python -m outage app
```

## Data sources

All public; no accounts, keys or licenses.

- Outages: DOE/ORNL EAGLE-I, figshare record 24237376 (15-minute county customers out).
- Observed weather: NOAA ASOS via the Iowa Environmental Mesonet (IEM) archive.
- Forecast weather: NOAA National Blend of Models (NBS text product) via the IEM MOS archive,
  with GFS MOS as a fallback where NBS is missing (flagged as `forecast_source`).
- Storm reports: NOAA NCEI Storm Events Database (context only; never a model feature, because
  it is written after the fact).
- Geography: US Census Bureau cartographic boundaries and 2020 centers of population.
- Tree canopy: NLCD Tree Canopy Cover 2018 (USFS, via the MRLC GeoServer WCS; public domain).
- Year structure built: Census ACS 5-year table B25034 by tract (summary file, no key).
- DTE program and fleet figures: DTE Distribution Grid Plan filings (cited in
  `docs/circuit_condition_research.md`).

## Limits

- **Singles proxy.** EAGLE-I counts customers out per county, not individual outage tickets. The
  singles proxy (small increases in customers out) undercounts and mixes in small multi-customer
  outages. It calibrates the synthetic generator and serves as a county target only.
- **EAGLE-I coverage.** Michigan coverage was about 52% in 2018 and 89–95% in 2019–2022, so 2018
  is excluded from training and any year below 80% coverage is dropped.
- **Synthetic circuits.** Circuit counts follow EAGLE-I's modeled customer counts times DTE's
  share per county. EAGLE-I's count for Wayne County (about 442,000) is low next to DTE's real
  customer base there, so Wayne has fewer synthetic circuits than reality. Kept for consistency
  with the calibration targets.
- **AMI uplift.** Designed into the synthetic data; it shows what the analysis would look like,
  not that AMI works. Its size follows from generator settings the spec leaves open: how often
  incipient faults start, how much they raise the single rate, and how fast (they ramp up over
  3 days while the meters already show them). About 17% of synthetic singles follow a meter
  signature that a forecast issued on D−1 can see; real systems may have far fewer. Because the
  forecast only sees meter data through D−2 and a fault ends at its first outage, the per-day
  gain from AMI is limited even in the synthetic world.
- **Condition uplift.** Trim dates, regrowth, equipment inventory and hazard curves are
  synthetic. Their coefficients come from published studies (see the research doc), but how
  strongly condition drives singles in the demo is a generator setting. The real parts are the
  canopy around each circuit, the age of local housing, and DTE's fleet-wide figures. The
  demo shows how a condition model would be built and judged, not that DTE's circuits behave
  this way.
- **Canopy vintage.** One 2018 canopy layer is used for every day, so canopy growth or loss
  after 2018 is not seen. Two circuits over water fall back to a synthetic draw.
- **No real circuit map.** OpenStreetMap substations and lines were not reachable from the
  build environment, so circuit locations are placed by census-tract population.
- **Truck-roll cost.** The default cost per return trip is a placeholder, not DTE's real cost;
  the app lets you enter your own.

## Swapping in real utility data

Every table passed between steps is checked against a column contract in
`src/outage/contracts.py`. To replace the synthetic layer with a utility's own data, write
tables with the same columns and types and rerun from `train-circuit`:

| Synthetic table (`data/processed/`) | Real source | Key columns |
|---|---|---|
| `circuits.parquet` | GIS / asset register | circuit_id, county_fips, lat, lon, length_mi, pct_overhead, tree_canopy_pct, n_customers, voltage_kv, has_ami |
| `trim_events.parquet` | Vegetation management work orders | circuit_id, trim_date, kind (cycle / hotspot), miles |
| `equipment.parquet` | Asset register | asset_id, circuit_id, asset_type, subtype (e.g. porcelain, covered), install_date |
| `equipment_events.parquet` | Replacement work orders | event_date, circuit_id, asset_id, asset_type, kind, new_subtype |
| `singles.parquet` | OMS outage history (single-customer tickets) | circuit_id, start_ts (UTC), customers_affected, hidden_behind_multiple |
| `ami_daily.parquet` | AMI head-end events aggregated per circuit-day | circuit_id, date, momentary_count, sag_count, last_gasp_restore_pairs, voltage_std_pu, incipient_signature_count, pct_meters_reporting |

`condition_hidden.parquet`, `equipment_hidden.parquet`, `expected_rate_hidden.parquet` and
`incipient_hidden.parquet` are synthetic ground truth used only for evaluation; real data has no
equivalent and the models never read them.

## Development

- `python -m outage <command> --config path/to/settings.yaml` for every command.
- Tests: `pytest` (unit + integration); live endpoint checks: `pytest -m network`.
- The pre-commit hook runs ruff and the test suite with at least 90% branch coverage.
- CI runs on Ubuntu and Windows.

## References

- Brelsford et al., "A dataset of recorded electricity outages by United States county
  2014–2022," *Scientific Data* 11:271 (2024), doi:10.1038/s41597-024-03095-5.
- Biswas and Nazari, "Predictive Modeling of Power Outages during Extreme Events: Integrating
  Weather and Socio-Economic Factors," arXiv:2512.22699.
- Sieminski and Donovan, "Forecasting overhead distribution line failures using weather data
  and gradient-boosted location, scale, and shape models," arXiv:2209.03495.
- EPRI, "Leveraging AMI Meter Flags to Analyze Momentaries and Voltage Sags."
- US Patent 11,062,212, "Outage prevention in an electric power distribution grid using smart
  meter messaging."
- Iowa Environmental Mesonet ASOS and MOS archives (Iowa State University); NOAA NWS National
  Blend of Models; NOAA NCEI Storm Events Database; US Census Bureau.

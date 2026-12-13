# RUN_REPORT

## Milestones

| # | Milestone | Status |
|---|---|---|
| 1 | Scaffold | done |
| 2 | Real data ingest (census, EAGLE-I, Storm Events, stations) | done |
| 3 | Weather ingest (ASOS, NBS) | done |
| 4 | Targets and M1–M3 | done |
| 5 | Synthetic layer | done |
| 6 | M4, M5 and sweep | done |
| 7 | App | done |
| 8 | Polish | pending |

**Next step:** Milestone 8: final results section below, README results, CI check on both
operating systems.

Build approach: one coordinating session hands self-contained modules to subagents (Haiku for
well-specified modules, Sonnet for leakage-critical ones), reviews each, runs the hook and commits.

## Environment

- Built in a Linux cloud session, Python 3.12.3, 4 CPUs, 15 GB RAM.
- Repo: private `bassmickey/dte-outage-use-case`, branch `main` (mirrored to
  `claude/relaxed-heisenberg-jo2sol`).
- The session proxy blocks the GitHub Actions API, but commit check-runs are readable:
  `gh api repos/bassmickey/dte-outage-use-case/commits/<sha>/check-runs`.

## Network host check (Milestone 1)

`python -m outage check-hosts` (a host counts as reachable unless the proxy denies it with 403/407):

| Host | Status | Reachable |
|---|---|---|
| https://pypi.org/simple/ | 206 | yes |
| https://files.pythonhosted.org/ | 404 (bare root) | yes |
| https://github.com/ | 400 (Range on root) | yes |
| https://api.github.com/ | 200 | yes |
| https://figshare.com/ | 202 | yes |
| https://api.figshare.com/v2/articles/24237376 | 200 | yes |
| https://ndownloader.figshare.com/files/42547705 | 206 (redirects to figshare R2 storage) | yes |
| https://www2.census.gov/.../CenPop2020_Mean_CO.txt | 206 | yes |
| https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/ | 200 | yes |
| https://mesonet.agron.iastate.edu/geojson/network/MI_ASOS.geojson | 200 | yes |

## Milestone 2 summary (real data)

- Census: 83 Michigan counties, 3,017 tracts.
- EAGLE-I Michigan rows (counties): 2018 730,418 (80) · 2019 841,019 (83) · 2020 853,617 (83) ·
  2021 841,614 (83) · 2022 864,179 (83) · 2023 834,644 (83) · 2024 870,294 (83) · 2025 904,719 (83).
  Raw yearly CSVs deleted after extraction; Michigan Parquet totals 28 MB.
- Michigan coverage (`coverage_history.csv`, min share covered): 2018 0.52 · 2019 0.89 · 2020 0.94 ·
  2021 0.95 · 2022 0.95. The file has no Michigan rows after 2022, so 2023–2025 are treated as
  covered. 2018 is below 80% and is excluded from training (training starts in 2019 anyway).
- Storm Events: 6,749 Michigan reports 2018–2025.
- Stations: 103 ASOS stations (78 MI, 11 IN, 10 WI, 4 OH within 50 km); every county matched to
  up to 3 stations within 75 km (87 distinct stations used).
- Targets: 242,526 county-days, 27,817 county events. Event end = first hour at or below
  max(7-day baseline, 20% of the outage threshold), capped at 10 days, because EAGLE-I often
  carries stale counts for weeks after a storm. Statewide storms group county events that start
  within 48 h.

Top 10 storms by customer-hours (county events grouped; type = most common Storm Events report):

| Storm date | Counties | Customer-hours | Max county peak | Type |
|---|---|---|---|---|
| 2023-02-20 | 19 | 36,975,486 | 311,048 | Winter Weather |
| 2021-08-10 | 65 | 33,971,876 | 159,871 | Thunderstorm Wind |
| 2023-02-22 | 28 | 29,457,402 | 142,457 | Winter Storm (ice) |
| 2021-08-08 | 42 | 26,988,632 | 265,444 | Thunderstorm Wind |
| 2023-08-22 | 48 | 21,464,502 | 120,526 | Hail / severe |
| 2019-07-19 | 54 | 13,597,502 | 97,824 | Thunderstorm Wind |
| 2018-04-13 | 67 | 13,490,376 | 170,309 | Winter Storm |
| 2019-07-17 | 37 | 12,551,392 | 157,013 | Flash Flood |
| 2024-08-26 | 66 | 12,348,504 | 104,826 | Thunderstorm Wind |
| 2025-03-27 | 24 | 10,267,180 | 17,912 | Ice Storm |

Network smoke tests (`pytest -m network`): 5 of 5 passed.

## Milestone 3 summary (weather)

- Stations: 87 distinct ASOS stations matched to the 83 counties (up to 3 within 75 km each).
- ASOS (observed): 696 station-years 2018–2025, 0 failed, 5,799,472 station-hours
  (`data/processed/obs_hourly.parquet`, 43 MB).
- NBS (forecast): 19,810,148 forecast rows from 86 stations, runs 2018-11-08 to 2025-12-31
  (`data/processed/forecast_hourly.parquet`, 184 MB). The IEM NBS archive starts 2018-11-08.
- NBS columns found: tmp, dpt, wdr, wsp, gst, sky, p06, p12, q06, q12, t03, t06, pzr, psn, ppl,
  pra, plus snow and ice amounts (mapped to `tmp_f … ice_in`).
- 10 small airports have no NBS before 2020 and no GFS MOS archive either (the fallback returned
  empty files), so all rows are `forecast_source = NBS`. Their counties use the other matched
  stations; any county-day left without a forecast is flagged `has_fc1 = 0` and excluded.

## Milestone 5 summary (synthetic layer, SYNTHETIC)

- 1,155 circuits in DTE's 13 counties (counts from EAGLE-I modeled customers x DTE share),
  all with AMI (the M5_cov50 run masks half).
- 306,030 synthetic singles 2019–2025, 28% hidden behind a larger outage.
- Calibration: all 91 county-years within ±10% of the EAGLE-I singles proxy after 9 iterations
  (worst 9.7%). 2.95M AMI circuit-days, 196,072 incipient-fault circuit-days.
- **Coefficient change.** The first run (`b_incip` 1.4, incipient `base_daily_prob` 0.0008, full
  boost from an episode's first day) put only 2.3% of singles inside an incipient episode, and
  M5 barely beat M4 (PR-AUC 0.263 vs 0.256). The spec gives no values for these settings.
  Raising the boost alone did not help: half of the episode singles then fell on the episode's
  first two days, before any AMI window ending at D−2 could see the fault. The generator now
  ramps the boost over the first 3 days (`incipient_ramp_days`: a fault that worsens while the
  meters already register it), with `b_incip` 3.0 and `base_daily_prob` 0.010. 29% of singles
  fall in an episode, 17% after a detectable signature that the D−2 window can see.
- **Why the AMI gain stays modest.** The forecast for day D can only use meter data through
  D−2, and an episode ends at its first single. A fault seen on D−2 must survive D−1 and then
  fail on D, so a single on D after a signature on D−2 is capped at roughly 25% however strong
  the fault. Measured: 16.5% against a 6.4% base rate. A 5-day ramp did no better (15.4%).
- To keep calibration converging, the expected singles of one circuit-day are capped at 30
  (`max_daily_rate`), the simulation replays the same random numbers each iteration, and
  offsets are updated inside a per-cell bracket.

## Milestone 6 summary (M4, M5, sweep; SYNTHETIC circuit layer)

Test period 2024–2025, 844,305 circuit-days, 6.7% with at least one single. Tuning: 60 Optuna
trials each on all positives plus 20% of negatives, folds 2021–2023; M5_cov50 reuses M5's
parameters with AMI masked on half the circuits.

| Model | PR-AUC (default params) | ROC-AUC | Brier | Top-5% capture | Hidden singles, top-5% |
|---|---|---|---|---|---|
| M4, no AMI | 0.242 (0.247) | 0.765 | 0.0574 | 0.184 | 0.129 |
| M5_cov50, AMI on half | 0.248 (0.251) | 0.773 | 0.0575 | 0.196 | 0.140 |
| M5, AMI everywhere | 0.256 (0.258) | 0.780 | 0.0570 | 0.209 | 0.148 |

- AMI uplift (M5 − M4): +0.013 PR-AUC, +0.025 top-5% capture. Built into the generator.
- Tuned vs default: tuning won in CV (M4 0.564 vs 0.559, M5 0.585 vs 0.579) but default
  parameters scored slightly higher on the test years, as with M1.
- Sweep backtest (day-ahead, risk ≥ 0.2, 5-mile radius): share of singles on swept circuits
  M4 27.7%, M5 29.3%, M5_cov50 26.1%; hidden singles 67.1%, 63.5%, 55.7%; 24, 29 and 24
  circuits swept a day. The sweep uses a fixed risk threshold, so the models sweep different
  numbers of circuits, and M5 sends crews to AMI-flagged circuits on calm days, away from the
  storm days where hidden singles occur. Model rankings (table) order as expected; the sweep
  rule does not, which is worth tuning with real data.

## Milestone 7 summary (app on real data)

- `data/app`: 15 files, 18.9 MB (county_hourly 5.8 MB, ami 5.1 MB, circuit_risk 4.7 MB,
  county_daily 3.4 MB); committed.
- Reviewed every page in headless Chromium (software rendering, no GPU). No exceptions; every
  page shows the real or SYNTHETIC banner and the source footer. Settle times 0.9–1.9 s; the
  Statewide maps finish drawing in 2.6–3.0 s once cached (3.6–4.0 s on a cold first visit).
- Fixes from the review:
  - the animated county map repeated the county GeoJSON in each of up to 168 frames
    (10.5 MB per visit, 6–7 s); shapes now sit on the displayed trace only (1.1 MB);
  - Statewide opens on the storm's peak day and peak hour; slider reads "Hour: …";
  - Planner opens on the day the M5 sweep catches the most singles within
    `app.planner_max_swept` (150) circuits, not the statewide storm day on which every circuit
    qualifies; cards compare expected and actual circuits with a single;
  - AMI Signals plots incipient-fault signatures and opens on a single that signatures
    announced by D−2 (stuck readings and recent singles excluded);
  - M2 table read a metrics shape the trainer never writes; fixed, and the app fixture now
    uses the trainer's shape;
  - plain phrases for every county and circuit feature (stored fallbacks such as
    `customers = 3.42e+03` are re-phrased when the app tables are built);
  - `data/app/metrics.json` was git-ignored; now committed with the tables.

## Failed downloads

None yet. Failures are appended to `logs/failed_downloads.tsv` with URL and target folder.

## Results

To be filled in: data volumes per source, NBS columns found, best hyperparameters and
tuned-vs-default scores for M1–M5, key metrics, skill retained, coverage percentage.

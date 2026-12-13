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
| 8 | Polish | done |

## Phase 2: circuit condition, planner UI (branch `claude/friendly-dirac-xowuq3`)

| # | Milestone | Status |
|---|---|---|
| P0 | Rebuild data in a fresh container (census, Storm Events, EAGLE-I 2018–2025, weather) | done |
| P1 | Research: `docs/circuit_condition_research.md` (+ `docs/research/`) | done |
| P2 | R² in regression metrics; `perf-report` writes `docs/MODEL_PERFORMANCE.md` | done |
| P3 | Real condition data: NLCD canopy (MRLC WCS), ACS year built (summary file) | done |
| P4 | Time-varying synthetic condition layer, wired into singles and AMI | done; 91 of 91 county-years within ±10% |
| P5 | Condition features, five-model ablation, generator ceiling | done (Results, Phase 2) |
| P6 | Planner UI (Tomorrow, Storm Outlook, Crew Plan, Circuit Condition, AMI Alerts, About), top navigation | done; reviewed in headless Chromium |
| P7 | Docs, CI, fast-forward `main` | done once CI is green on the final commit |

**Next step:** none planned. Possible follow-ups: make the ceiling decomposition below a
pipeline output; test how sensitive the condition result is to `b_veg` and `b_equip`.

### Data sources per circuit field (Phase 2)

| Field | Source | Status | Why |
|---|---|---|---|
| `tree_canopy_pct` | NLCD Tree Canopy Cover 2018 (USFS/MRLC WCS, public domain), mean within 400 m of the circuit point | REAL (1,153 of 1,155 circuits; 2 over water use the synthetic draw) | Free, keyless, 30 m; one pre-test vintage so it is known for every forecast day |
| equipment install era | ACS 2019–2023 5-year B25034 "year structure built", census tract of the circuit point (summary file, no key) | REAL proxy | Housing age tracks when the local grid was built; the API now needs a key, the summary file does not |
| circuit location, tract | Census tracts (population-weighted placement + jitter) | REAL inputs, SYNTHETIC placement | No public DTE circuit map |
| customers per circuit, length, % overhead, voltage, AMI flag | Drawn per county (1,800 customers per circuit; real DTE ≈ 700) | SYNTHETIC | Not public per circuit; larger circuits keep run time down |
| trim cycle, capacity, backlog | DTE published program figures (5-yr target cycle, miles per year 2008–2023) in `synthetic.yaml` | REAL aggregates → SYNTHETIC per-circuit schedule | DTE publishes totals, not per-circuit trim dates |
| trim dates, vegetation regrowth | `outage.synthetic.condition` (logistic regrowth, growing season, canopy-scaled) | SYNTHETIC | Shape from literature (see research doc); per-circuit growth factor hidden |
| poles, transformers, cutouts, arresters, conductor; ages; replacements | `outage.synthetic.condition` (Weibull lifetimes, inspection program, porcelain-cutout program) | SYNTHETIC, calibrated to REAL DTE fleet figures | Pole fleet on 2023-01-01: mean 47.0 yrs, 48.7% over 50 (DTE: 48 yrs, ~49%); porcelain cutouts ~9% in 2018 → ~2% after the 2018–21 program (DTE: 59k → 11k of ~668k) |
| `health`, true encroachment, equipment hazard | `condition_hidden.parquet` | SYNTHETIC, HIDDEN | Generator truth; never a model feature |
| singles, AMI, waveforms | `outage.synthetic.singles/ami/waveforms` | SYNTHETIC | Calibrated to the REAL EAGLE-I singles proxy per county-year |
| OSM substations/lines | overpass-api.de, download.geofabrik.de | not used | Both hosts reset the connection (site-side; the session network is unrestricted) |
| Meta/WRI 1 m canopy height | AWS open data | not used | 270–810 MB per tile; too large for the gain over NLCD at 400 m |
| MPSC documents on michigan.gov | www.michigan.gov | not used directly | HTTP 403; the DTE figures come from the DTE Distribution Grid Plan PDFs (cited in the research doc) |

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

## Milestone 4 summary (county models, REAL data)

- County features: 242,526 county-days with `obs_`, `fc1_` and `fc2_` weather, antecedent and
  history features ending before D; leakage tests cover the weather, county, circuit and NBS run-selection code.
- Rows: 151,557 train (2019–2023), 60,652 test (2024–2025); county-days without a day-ahead
  forecast, two-day forecast or observed weather are excluded, so all scenarios share rows.
- M1 scenarios A–D, M2 (customer-hours Tweedie, singles-proxy Poisson) for A–C, M3 tail model:
  60 trials each, numbers in Results below. Skill retained (PR-AUC) 0.848.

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

### Phase 2: does circuit condition raise the ceiling? (SYNTHETIC circuit layer)

All five circuit models share one tuning budget (60 Optuna trials on a sample with 20% of the
negatives, then a full-data fit and isotonic calibration). They are scored on 844,305 test
circuit-days, of which 6.8% have a single.

| Model | Features | PR-AUC | ROC-AUC | Brier | Top-5% capture | Hidden top-5% |
|---|---|---|---|---|---|---|
| M4_base | weather, static circuit, history | 0.235 | 0.762 | 0.0590 | 0.175 | 0.100 |
| M4 | + 12 condition features | 0.247 | 0.765 | 0.0588 | 0.180 | 0.119 |
| M5_base | M4_base + AMI | 0.255 | 0.773 | 0.0581 | 0.184 | 0.108 |
| M5 | M4 + AMI | 0.256 | 0.774 | 0.0578 | 0.193 | 0.133 |
| M5_cov50 | M5 at 50% AMI coverage | 0.254 | 0.770 | 0.0578 | 0.189 | 0.129 |

**Condition uplift.** +0.012 PR-AUC and +0.5 pp top-5% capture without AMI. With AMI it is
+0.001 PR-AUC and +0.9 pp capture. On singles hidden behind a larger outage it is +1.9 pp
(without AMI) and +2.5 pp (with AMI). The uplift is about the same size as the tuning noise:
with default parameters it is +0.003 PR-AUC without AMI and −0.005 with AMI.

**Generator ceiling** (evaluation only). The generator's own expected rate, with all hidden
truth, reaches PR-AUC 0.430 with observed weather and 0.302 with day-ahead weather. So M5 gets
85% of the way to the day-ahead ceiling. The jump from 0.302 to 0.430 is forecast error, which
no circuit data can recover.

**Where the day-ahead ceiling comes from.** This was a one-off evaluation in the session
scratchpad, not a pipeline step. It recomputes the hidden expected rate with each piece of
hidden truth removed, scored on the same test days:

| Hidden information removed | Ceiling PR-AUC | Within-day top-5% capture |
|---|---|---|
| nothing | 0.302 | 0.304 |
| condition known a year late | 0.300 | 0.301 |
| condition frozen at each circuit's own mean (no trim timing, no aging) | 0.300 | 0.302 |
| all condition (fleet mean for every circuit) | 0.291 | 0.297 |
| incipient-fault state (what AMI partly reveals) | 0.234 | 0.184 |
| incipient state and all condition | 0.223 | 0.176 |

Perfect, daily knowledge of the true condition is worth about 0.012 PR-AUC on the day-ahead
ceiling. Its time variation (trim timing, regrowth, aging and replacement within the test
years) is worth about 0.003. On the condition log-rate terms, the spread across circuit-days is
0.28; the spread within a circuit over the test years is only 0.04. The county weather term,
for comparison, spreads 0.60. Condition mostly tells you *which* circuits are weak, and the
circuit's own past singles already tell the models that. Incipient faults are the only hidden
state with large day-to-day value: +0.068 PR-AUC and +12 pp capture. AMI shows them only in
part, because 40% are detectable and meter data ends at D−2.

**Before → after.** Phase 1 had static `pole_age_yrs` and `years_since_trim`. There, M4 scored
0.242 PR-AUC with top-5% capture 0.184, and M5 scored 0.256 with 0.209. Phase 2 regenerates the
synthetic world, so the numbers are not like for like: M4 0.247 / 0.180, M5 0.256 / 0.193. In
the sweep backtest, M4 now catches 22% of singles (Phase 1: 28%) and M5 30% (29%). At the same
0.20 risk threshold, M4 now sweeps 17.6 circuits a day against M5's 29.0. Real data is
unchanged: M1 day-ahead PR-AUC 0.395, skill retained 0.848, M3 MAE 1.99 h.

**R² (new).** M2 customer-hours R² is 0.04 on the raw scale and −0.55 on the log1p scale
(day-ahead). The Tweedie model predicts the mean, which on most county-days sits well above the
typical small outcome. The singles proxy reaches 0.63 raw and 0.53 log1p, and M3 tail length
0.11 raw and 0.34 log1p. Full tables: `docs/MODEL_PERFORMANCE.md`.

**How much of this answer is real?** Real inputs: county weather and its forecast error, which
sets the 0.43 → 0.30 gap; the canopy around each circuit; local housing age; and DTE's
fleet-wide trim and pole figures. Synthetic: how strongly condition moves the single rate
(`b_veg` 0.50, `b_veg_wind` 0.25, `b_equip` 0.25, `b_health`), the regrowth and hazard curves,
and the incipient-fault process. These are anchored to the published shares and ratios in the
research doc, but the size of the condition effect is a generator setting. One finding is
structural and likely to carry over to real data: condition changes slowly, so a circuit's
recent outage history already absorbs most of it. The exact size of the uplift does not carry
over.

### Phase 1 (county models unchanged in Phase 2)

All scores are on the 2024–2025 test period, which was never used for tuning, early stopping
or calibration. Training years 2019–2023 (2018 dropped: EAGLE-I coverage 52%). Every model:
60 Optuna trials (TPE, median pruner), expanding-window CV with validation years 2021–2023.

**Data volumes.** EAGLE-I Michigan 6.74M county-intervals 2018–2025 (28 MB Parquet);
ASOS 5.80M station-hours from 87 stations; NBS 19.8M forecast rows from 86 stations, runs from
2018-11-08 (columns listed in the Milestone 3 summary; no GFS MOS fallback rows were needed or
available); 6,749 Storm Events reports (never features); 242,526 county-days, 27,817 county
events. Michigan EAGLE-I coverage 89–95% in 2019–2022.

**M1, outage day (real data; 60,652 test county-days, 15.1% positive).**

| Scenario | PR-AUC | ROC-AUC | Brier | Default-params PR-AUC |
|---|---|---|---|---|
| A, perfect forecast (observed weather) | 0.423 | 0.761 | 0.108 | 0.424 |
| B, day-ahead NBS forecast | 0.395 | 0.761 | 0.110 | 0.402 |
| C, two-day-ahead forecast | 0.383 | 0.755 | 0.111 | 0.384 |
| D, trained on observed, fed forecast | 0.390 | 0.753 | 0.111 | 0.397 |
| Climatology / persistence | 0.235 / 0.227 | | 0.125 / 0.192 | |

**Skill retained** with day-ahead forecasts (share of the perfect-forecast gain over
climatology): **85% on PR-AUC**, 88% on Brier; 79% with two-day forecasts. Training on
forecasts (B) beats training on observations and feeding forecasts (D) only slightly.
Top drivers (day-ahead): outage days in the past year, forecast gusts, forecast 6-hour rain,
recent small outages, thunder probability.

**M2, county customer-hours and singles proxy (real data, MAE on test).** Customer-hours:
day-ahead 2,461 vs climatology 3,902 (default params 2,349). Singles proxy: 2.18 vs 2.47.
The customer-hours models are tuned on Tweedie deviance, scored at a fixed power 1.5 (an
earlier run let each trial score at its own power, which made trials incomparable).

**M3, event tail length (real data, 7,052 test events).** MAE 1.99 h vs 2.27 h for the county
and overall medians. 79.5% of events have a zero tail, so both medians are 0 and identical.

**M4/M5, circuit single outage (SYNTHETIC circuit layer, Phase 1 generator).** PR-AUC M4 0.242, M5_cov50 0.248,
M5 0.256; top-5% capture 0.184 / 0.196 / 0.209; hidden-single top-5% capture 0.129 / 0.140 /
0.148 (details and the sweep backtest in the Milestone 6 summary). The AMI uplift is designed
into the generator (Milestone 5 summary explains the coefficient change and the D−2 cap).

**Tuned vs default.** Tuning beat default parameters in cross-validation for every model
(M1 day-ahead PR-AUC 0.406 vs 0.397, M4 0.564 vs 0.559, M5 0.585 vs 0.579; M2 customer-hours
deviance 181.7 vs 191.3; M3 MAE 2.08 vs 2.10 h). On the test years the picture is mixed:
defaults scored slightly higher for M1 (by 0.001–0.008 PR-AUC), M4 (0.005) and M5 (0.002), and
on M2 customer-hours MAE (2,349 vs 2,461), while tuned models won on M2 deviance (138.8 vs 140.7)
and tied on M3. The gains from tuning are within year-to-year variation; the shipped models
are the tuned ones, as the plan requires.

**Best parameters (day-ahead or main model; full sets in `models/*_best_params.json`).**

| Model | learning rate | leaves | depth | min child | feature / bagging fraction | rounds |
|---|---|---|---|---|---|---|
| M1 B | 0.033 | 75 | 10 | 471 | 0.70 / 0.51 | 173 |
| M2 customer-hours B (Tweedie p 1.50) | 0.115 | 22 | 5 | 193 | 0.96 / 0.70 | 31 |
| M2 singles proxy B | 0.010 | 168 | 12 | 13 | 0.52 / 0.52 | 999 (round cap) |
| M3 tail | 0.042 | 91 | 7 | 51 | 0.95 / 0.91 | 127 |
| M4 | 0.072 | 24 | 5 | 184 | 0.80 / 0.86 | 169 |
| M5 | 0.079 | 55 | 12 | 90 | 0.60 / 0.68 | 137 |

The singles-proxy models hit the round cap at a low learning rate; their model files are
15–18 MB each and are not committed (`train-county` regenerates them).

**Quality.** 986 tests (unit and integration), branch coverage 99.76% at the last full hook run;
CI runs ruff and pytest on ubuntu-latest and windows-latest for every push.

# What a storm and restoration planner needs from this app

This note defines the app's audience and the decisions it supports. The pages are built from it.
It is written for the people who plan and dispatch repair crews at a distribution utility. The
utility in this demo is DTE Electric; the circuit data is SYNTHETIC.

## The problem in the planner's words

Singles are individual outages left over at the end of a storm. Some were seen but ranked below
bigger jobs. Others were hidden behind a multiple-customer outage and only appeared once that
outage was restored. Each one can mean another truck roll into an area a crew has just left.
Knowing *tomorrow* which circuits are likely to produce singles lets dispatch:

1. stage crews where the work will be;
2. sweep likely-single circuits while a crew is already nearby;
3. send a patrol or a hot-spot trim crew before the weather arrives, where a circuit shows
   warning signs (overdue trim under heavy canopy, aged equipment, AMI precursors).

## When information is available

| Information | Available | Notes |
|---|---|---|
| Day-ahead weather forecast for day D | About 10:00 EDT on D−1 (13Z NBM run, published ~14Z) | REAL (NOAA NBM) |
| County outage-day probability and size (M1, M2) | With the forecast | REAL county data |
| Circuit single risk for D (M4 without AMI, M5 with AMI) | With the forecast | SYNTHETIC circuits |
| Trim dates, equipment ages and replacements | As recorded through D−1 | SYNTHETIC records; canopy is REAL |
| AMI meter events | Through the end of D−2 in this demo | Real AMI can arrive faster; the demo is conservative |
| What actually happened on D | After D | Used only for backtests, never as input |

## Decisions, and what each one needs

### 1. Where to stage crews tomorrow (D−1, late morning)
- **Question.** Which work areas (counties or 5-mile clusters) will have outage work tomorrow, and
  how much?
- **Needs:**
  - a county map of outage-day probability;
  - expected customer-hours out;
  - expected singles per work area;
  - the number of circuits that will need a sweep;
  - whether the weather is widespread (a storm) or scattered.
- **Output.** A short list of work areas ranked by expected work, with crew-days as a rough guide.

### 2. Which circuits to sweep while crews are nearby (D−1 for D, refreshed on D)
- **Question.** Within N miles of each work area, which circuits are most likely to leave a single
  behind, and why?
- **Needs:**
  - a ranked sweep list per work area: circuit, county, customers, risk, expected singles and
    distance to the work area;
  - a plain-language reason, e.g. "trim 1.8 yrs overdue · 64% canopy · 47 mph gusts
    forecast · 3 AMI sags in 7 days";
  - avoided return trips × cost per truck roll (the user enters the cost; the default is a
    placeholder).
- **Output.** A CSV per work area (and one for all areas) that dispatch can load into its own
  tools.

### 3. Where to act before the weather (D−1, or several days ahead)
- **Vegetation.** Circuits where overdue trim, dense canopy and tomorrow's forecast wind (in
  leaf-on season) line up. The action is a hot-spot trim or a patrol.
- **Equipment.** Circuits with many aged poles, transformers, porcelain cutouts or old arresters.
  The action is an inspection or targeted replacement, not same-day dispatch.
- **AMI precursors.** Circuits whose meters show rising momentaries, sags or incipient-fault
  signatures. The action is to send a patrol crew to find the failing part before it fails.
  These alerts matter most on calm days, when a failure would otherwise be a lone truck roll.

### 4. Context the planner needs to trust a list (not a decision)
- Is the data on a page REAL or SYNTHETIC (a banner on every page that shows synthetic data)?
- How often a similar list worked in the past: one line, e.g. "in 2024–25 sweeps like this
  covered X% of singles".
- Model scores (PR-AUC, ROC-AUC, R²) are for analysts. They live in `docs/MODEL_PERFORMANCE.md`,
  not in the app.

## Design rules that follow
- One page per decision. Each page has a map and a ranked table with the same rows, and each
  table has a CSV export.
- Every page opens on one shared **issue date**. Changing the date anywhere changes it
  everywhere.
- Plain language, no model jargon: "risk of a single tomorrow", "expected singles", "why".
- The model toggle stays (M4 without AMI vs M5 with AMI, and AMI coverage 0/50/100%), because the
  client's question is the value of AMI.
- The cost of a truck roll is an input with a visible placeholder note. It is never presented as
  DTE's real cost.
- Navigation is a top bar; the planner's working area is never covered by a sidebar.

## Page map

| Page | Decision | Data |
|---|---|---|
| Tomorrow (home) | Overview: what's coming, where, how much | REAL county + SYNTHETIC circuit totals |
| Storm Outlook | Decision 1, statewide view | REAL |
| Crew Plan | Decisions 1–2: work areas, sweep lists, CSV | SYNTHETIC circuits, REAL forecast |
| Circuit Condition | Decision 3: vegetation and equipment hotspots | SYNTHETIC records, REAL canopy |
| AMI Alerts | Decision 3: precursor alerts, timeline, waveforms | SYNTHETIC |
| About the Data | Context: sources, REAL vs SYNTHETIC per field | — |

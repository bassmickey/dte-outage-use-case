# Michigan Outage Outlook

A demo that asks: **can we predict single-customer outages ("singles") about 24 hours before
the weather hits**, so crews can sweep at-risk circuits while they are already nearby?

It shows two use cases side by side: a circuit model **without AMI** (M4) and one **with AMI**
smart-meter signals (M5), plus county-level models built on real outage history.

> Work in progress. See `RUN_REPORT.md` for build status. The full design is in
> `IMPLEMENTATION_PLAN.md`.

## What is real and what is synthetic

| Layer | Data | Real or synthetic |
|---|---|---|
| County level, all 83 Michigan counties | EAGLE-I outages, NOAA ASOS observations, NOAA National Blend of Models forecasts, NOAA Storm Events | **Real** |
| Circuit level, DTE's 13-county territory | Circuits, attributes, single outages, AMI signals, waveforms | **Synthetic**, driven by real weather and calibrated to real county totals |

The AMI uplift shown in the demo is built into the synthetic generator, so it is illustrative
only. Real evidence needs a utility's outage (OMS) history and AMI event data.

## Quick start (Linux / macOS)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
git config core.hooksPath .githooks
python -m outage --help
```

## Data sources

- Outages: DOE/ORNL EAGLE-I (figshare record 24237376).
- Weather: NOAA ASOS and National Blend of Models via Iowa Environmental Mesonet.
- Storm reports: NOAA NCEI Storm Events Database.
- Geography: US Census Bureau cartographic boundaries and 2020 centers of population.

No accounts, keys or licenses are needed.

# CLAUDE.md — Michigan Outage Outlook

Predict DTE "single" outages ~24 h ahead from day-ahead weather plus circuit condition, with and
without AMI. County level uses REAL data (EAGLE-I, NOAA); circuit/AMI level is SYNTHETIC.

**Starting a session? Read `RUN_REPORT.md` first** (milestone checklist, what is next).
The full spec is `IMPLEMENTATION_PLAN.md`; it is the source of truth.

## Setup
```bash
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip && pip install -e ".[dev]"
git config core.hooksPath .githooks
```
Exact versions: `requirements.lock`. Note: pandas 3.x (copy-on-write, default `str` dtype),
plotly 7, streamlit 1.68, numpy 2.

## CLI (`python -m outage <command>`, all idempotent and resumable)
check-hosts · download-census · download-condition [--years] (NLCD canopy, ACS year built) ·
download-eaglei [--years 2018-2025] [--delete-raw] · download-storms ·
download-weather [--kind observed|forecast|all] [--stations] [--years] · build-targets
[--counties] · train-county · synth (circuits, records, singles, waveforms) · train-circuit ·
perf-report (writes docs/MODEL_PERFORMANCE.md) · app-data · all · app.
Every command takes `--config path/to/settings.yaml`.

## How a step plugs in
- `src/outage/pipeline.py` maps each command to module names. Each module exposes
  `run(cfg: Config, **options) -> dict | None`; options it does not declare are dropped.
- `cfg = outage.config.Config`: `cfg.get("a.b")`, `cfg.syn("a.b")`, `cfg.raw/interim/processed/
  app_dir/models_dir/logs_dir`, `cfg.tz`. Settings: `config/settings.yaml`; synthetic
  coefficients: `config/synthetic.yaml`. Never hard-code a threshold that belongs in config.
- HTTP only through `outage.net` (`make_session`, `request_with_retry`, `download_file`,
  `report_failure`). Pass `failure_log=cfg.logs_dir / "failed_downloads.tsv"`.
- Tables between steps go through `outage.contracts.write_table(df, path, "<contract>")`.
  Processed tables use `county_fips` (5-char str); only `data/interim/eaglei_mi_*.parquet`
  uses `fips_code`. Timestamps tz-aware UTC; daily tables use naive local-Detroit `date`.

## Repo map
- `src/outage/{config,net,contracts,pipeline,sweep,app_data,report}.py`, `__main__.py` (Typer CLI)
- `src/outage/ingest/` census, eaglei, storm_events, stations, asos, nbm, canopy, acs
- `src/outage/targets/` county_targets, events · `features/` weather, county, circuit
- `src/outage/synthetic/` circuits, condition (trims, regrowth, equipment, hazard, health),
  records (writes condition tables), singles, ami, waveforms (all SYNTHETIC)
- `src/outage/models/` tuning, county_model, tail_model, circuit_model (M4_base, M4, M5_base,
  M5, M5_cov50, generator ceiling), evaluate, explain
- `src/outage/ui/` all logic (`views/` one module per page) · `app/Home.py` runs
  `st.navigation(position="top")` over thin scripts in `app/sections/`
- `docs/` research, planner needs, generated MODEL_PERFORMANCE.md
- `tests/unit`, `tests/integration`, `tests/network`, `tests/fixtures/<area>/`

## Data rules
- Never commit `data/` except `data/app/` (small app tables). Everything else is regenerated.
- Storm Events are never model features (written after the fact).
- No look-ahead: `fc1_` = latest NBS run at or before 13:00 UTC on D-1; `fc2_` = D-2.
  Antecedent/history features end before D. Condition features use records dated <= D-1;
  AMI windows end at D-2. Hidden truth (`*_hidden.parquet`, `health`, `incipient_active`)
  is never a feature; only `circuit_model.generator_ceiling` reads `expected_rate_hidden`.
- 2024–2025 is the test period: never used for tuning, early stopping or calibration.
- Synthetic layer and AMI uplift are illustrative; say so in UI and README.

## Testing rules
- Every test uses `# Arrange`, `# Act`, `# Assert` comments and a marker
  (`pytestmark = pytest.mark.unit` / `integration`; live calls `network`).
- HTTP mocked with `responses`; fixtures tiny. Use the `cfg` fixture (tmp data dirs, 2 trials).
- The pre-commit hook runs ruff check, ruff format --check and pytest with ≥90% branch coverage.
- Never `git commit --no-verify`, never edit the hook to skip checks, never lower 90%.
- No `# pragma: no cover` (only the `if __name__ == "__main__":` line is excluded by config).

## Long-running work
- Run anything > ~5 min in the background with a log:
  `nohup .venv/bin/python -m outage download-eaglei --years 2019 --delete-raw > logs/eaglei_2019.log 2>&1 &`
- Narrow with --years/--stations/--counties. Downloads skip complete files and resume `.part`.
- EAGLE-I one year at a time (download → extract Michigan → delete raw CSV). Check `df -h`.
- Push after every milestone and keep RUN_REPORT.md current.

## Windows compatibility (required)
- `pathlib.Path` everywhere; paths < 200 chars; `encoding="utf-8"` on every text open.
- `zoneinfo` + `tzdata`; no `shell=True`, no make, no bash scripts except the git hook.
- Close DuckDB connections/file handles before deleting or renaming files.
- `.gitattributes` keeps LF. Network code uses truststore and honors HTTPS_PROXY,
  REQUESTS_CA_BUNDLE, SSL_CERT_FILE. CI runs on ubuntu-latest and windows-latest.

## Git
- Branch `main`; also mirrored to `claude/relaxed-heisenberg-jo2sol`. Never force-push.
- Conventional commit messages; commit and push at the end of every milestone.

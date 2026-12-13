"""Command line interface: ``python -m outage <command>``.

Every step is idempotent: it skips work whose outputs already exist on disk, so a rerun
resumes where the previous run stopped.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Annotated, Any

import typer

from outage import pipeline
from outage.config import REPO_ROOT, Config, load_config, parse_list, parse_years, setup_logging

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Michigan Outage Outlook")

ConfigOpt = Annotated[
    Path | None, typer.Option("--config", help="Path to settings.yaml (default: config/)")
]
YearsOpt = Annotated[str | None, typer.Option("--years", help="e.g. 2018-2025 or 2019,2021")]
CountiesOpt = Annotated[str | None, typer.Option("--counties", help="Comma-separated FIPS")]
StationsOpt = Annotated[str | None, typer.Option("--stations", help="Comma-separated IDs")]


def _cfg(config: Path | None) -> Config:
    cfg = load_config(config)
    setup_logging(cfg)
    cfg.ensure_dirs()
    return cfg


def _run(step: str, config: Path | None, **options: Any) -> None:
    cfg = _cfg(config)
    try:
        pipeline.run_step(step, cfg, options)
    except pipeline.StepNotImplemented as exc:
        typer.echo(f"Not implemented yet: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command("check-hosts")
def check_hosts(config: ConfigOpt = None) -> None:
    """Check outbound access to every data host and write logs/host_check.tsv."""
    from outage.net import check_hosts as _check

    cfg = _cfg(config)
    results = _check(cfg.get("network.check_hosts"))
    out = cfg.logs_dir / "host_check.tsv"
    lines = ["url\tstatus\tok\terror"]
    for r in results:
        lines.append(f"{r['url']}\t{r['status']}\t{r['ok']}\t{r['error']}")
        typer.echo(f"{'OK ' if r['ok'] else 'BAD'} {r['status']} {r['url']}")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


@app.command("download-census")
def download_census(config: ConfigOpt = None) -> None:
    """Census county boundaries and population centers (spec 4.2)."""
    _run("download-census", config)


@app.command("download-condition")
def download_condition(config: ConfigOpt = None, years: YearsOpt = None) -> None:
    """REAL condition inputs: NLCD tree canopy tiles and ACS year-built by tract."""
    _run("download-condition", config, years=parse_years(years) or None)


@app.command("download-eaglei")
def download_eaglei(
    config: ConfigOpt = None,
    years: YearsOpt = None,
    delete_raw: Annotated[bool, typer.Option("--delete-raw/--keep-raw")] = False,
) -> None:
    """EAGLE-I outages: download, extract Michigan to Parquet (spec 4.1)."""
    _run("download-eaglei", config, years=parse_years(years) or None, delete_raw=delete_raw)


@app.command("download-storms")
def download_storms(config: ConfigOpt = None, years: YearsOpt = None) -> None:
    """NOAA Storm Events for Michigan (spec 4.3)."""
    _run("download-storms", config, years=parse_years(years) or None)


@app.command("download-weather")
def download_weather(
    config: ConfigOpt = None,
    kind: Annotated[str, typer.Option("--kind", help="observed | forecast | all")] = "all",
    years: YearsOpt = None,
    stations: StationsOpt = None,
) -> None:
    """Station matching, ASOS observations and NBM forecasts (spec 4.4-4.6)."""
    if kind not in {"observed", "forecast", "all"}:
        raise typer.BadParameter("kind must be observed, forecast or all")
    _run(
        f"download-weather:{kind}",
        config,
        years=parse_years(years) or None,
        stations=parse_list(stations),
    )


@app.command("build-targets")
def build_targets(config: ConfigOpt = None, counties: CountiesOpt = None) -> None:
    """County-hour, county-day targets and storm events from EAGLE-I (spec 5)."""
    _run("build-targets", config, counties=parse_list(counties))


@app.command("train-county")
def train_county(config: ConfigOpt = None) -> None:
    """Features and county models M1-M3 (spec 6)."""
    _run("train-county", config)


@app.command("synth")
def synth(config: ConfigOpt = None) -> None:
    """Synthetic circuits, singles, AMI and waveforms (spec 7)."""
    _run("synth", config)


@app.command("train-circuit")
def train_circuit(config: ConfigOpt = None) -> None:
    """Circuit models M4/M5 and the sweep backtest (spec 8)."""
    _run("train-circuit", config)


@app.command("perf-report")
def perf_report(config: ConfigOpt = None) -> None:
    """Write docs/MODEL_PERFORMANCE.md from the model metric files in models/."""
    _run("perf-report", config)


@app.command("app-data")
def app_data(config: ConfigOpt = None) -> None:
    """Build the small tables the Streamlit app reads (data/app)."""
    _run("app-data", config)


@app.command("all")
def run_all(config: ConfigOpt = None) -> None:
    """Every step in order, deleting raw EAGLE-I CSVs after extraction."""
    cfg = _cfg(config)
    try:
        for step in pipeline.ALL_ORDER:
            pipeline.run_step(step, cfg, {"delete_raw": True})
    except pipeline.StepNotImplemented as exc:
        typer.echo(f"Not implemented yet: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command("app")
def run_app(port: Annotated[int, typer.Option("--port")] = 8501) -> None:
    """Launch the Streamlit app."""
    home = REPO_ROOT / "app" / "Home.py"
    cmd = [sys.executable, "-m", "streamlit", "run", str(home), "--server.port", str(port)]
    raise typer.Exit(code=subprocess.call(cmd, cwd=str(REPO_ROOT)))


def main() -> None:
    app()


if __name__ == "__main__":
    main()

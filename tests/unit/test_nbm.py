"""Tests for outage.ingest.nbm: parsing, run-hour eras, no-look-ahead selection, downloads."""

from __future__ import annotations

import logging
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest
import requests
import responses

from outage.config import Config
from outage.contracts import read_table, write_table
from outage.ingest import nbm

pytestmark = pytest.mark.unit

URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/mos.py"
DETROIT = ZoneInfo("America/Detroit")


@pytest.fixture
def nbs_csv(fixtures_dir: Path) -> Path:
    return fixtures_dir / "nbm" / "kdtw_nbs_2024-07_trimmed.csv"


@pytest.fixture
def gfs_csv(fixtures_dir: Path) -> Path:
    return fixtures_dir / "nbm" / "kdtw_gfs_2024-07_trimmed.csv"


@pytest.fixture
def empty_csv(fixtures_dir: Path) -> Path:
    return fixtures_dir / "nbm" / "kdtw_nbs_empty.csv"


@pytest.fixture
def help_html(fixtures_dir: Path) -> str:
    return (fixtures_dir / "nbm" / "mos_help.html").read_text(encoding="utf-8")


def make_runs(
    run_times: list[str],
    station: str = "KDTW",
    source: str = "NBS",
    step_h: int = 1,
    max_lead: int = 70,
) -> pd.DataFrame:
    """Synthetic forecast rows: one block per run, ``tmp_f`` carries the run hour."""
    frames = []
    for text in run_times:
        run = pd.Timestamp(text, tz="UTC")
        valid = pd.date_range(
            run + pd.Timedelta(hours=step_h), run + pd.Timedelta(hours=max_lead), freq=f"{step_h}h"
        )
        frames.append(
            pd.DataFrame(
                {
                    "station": station,
                    "run_time": run,
                    "valid_time": valid,
                    "lead_hours": (valid - run) / pd.Timedelta(hours=1),
                    "forecast_source": source,
                    "tmp_f": float(run.hour),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def issue_for(out: pd.DataFrame, day: str, station: str = "KDTW") -> list[pd.Timestamp]:
    rows = out[(out["station"] == station) & (out["target_date"] == pd.Timestamp(day))]
    return sorted(rows["issue_run"].unique())


# ------------------------------------------------------------------------------ parsing


def test_parse_nbs_converts_units_and_normalizes_times(nbs_csv: Path):
    # Arrange
    raw = pd.read_csv(nbs_csv)
    # Act
    df = nbm.parse_mos_csv(nbs_csv)
    # Assert
    assert len(df) == len(raw) == 115
    assert df["forecast_source"].eq("NBS").all()
    assert df["station"].eq("KDTW").all()
    assert str(df["valid_time"].dt.tz) == "UTC"
    row = df[
        (df["run_time"] == pd.Timestamp("2024-07-15 13:00", tz="UTC"))
        & (df["valid_time"] == pd.Timestamp("2024-07-15 18:00", tz="UTC"))
    ].iloc[0]
    assert row["lead_hours"] == 5
    assert row["tmp_f"] == 83 and row["dpt_f"] == 71 and row["wdr_deg"] == 280
    assert row["wsp_mph"] == pytest.approx(10 * 1.15078, rel=1e-5)
    assert row["gst_mph"] == pytest.approx(17 * 1.15078, rel=1e-5)
    assert row["t03"] == 15 and row["t06"] == 1  # t06 comes from t06_1 in the first period
    assert np.isnan(row["p06"])  # 6-hour fields exist only at 00/06/12/18 UTC


def test_parse_nbs_scales_amounts_and_probabilities(nbs_csv: Path):
    # Arrange
    raw = pd.read_csv(nbs_csv)
    # Act
    df = nbm.parse_mos_csv(nbs_csv)
    # Assert
    ordered = raw.assign(ft=pd.to_datetime(raw["ftime"], utc=True)).sort_values(["runtime", "ft"])
    frame = df.sort_values(["run_time", "valid_time"]).reset_index(drop=True)
    ordered = ordered.reset_index(drop=True)
    wet = ordered["q06"] > 0
    assert wet.any()
    np.testing.assert_allclose(frame.loc[wet, "q06_in"], ordered.loc[wet, "q06"] / 100, rtol=1e-5)
    np.testing.assert_allclose(frame["p06"].fillna(-1), ordered["p06"].fillna(-1))
    both = ordered["t06_2"].notna()
    np.testing.assert_allclose(frame.loc[both, "t06"], ordered.loc[both, "t06_2"])
    assert nbm.missing_variables(df) == []
    assert set(df["pzr"].dropna()) == {0.0}


def test_parse_gfs_maps_categories_and_leaves_missing_vars_nan(gfs_csv: Path):
    # Arrange
    raw = pd.read_csv(gfs_csv)
    # Act
    df = nbm.parse_mos_csv(gfs_csv, source="GFS")
    # Assert
    assert df["forecast_source"].eq("GFS").all()
    assert df["gst_mph"].isna().all() and df["pzr"].isna().all() and df["t03"].isna().all()
    allowed = np.array(sorted(nbm.GFS_Q06_INCHES.values()), dtype="float32")
    assert np.isin(df["q06_in"].dropna().to_numpy(), allowed).all()
    assert df["q06_in"].notna().sum() == raw["q06"].notna().sum()
    both = raw["t06_1"].notna() & raw["t06_2"].notna()
    assert (df.loc[both, "t06"].to_numpy() == raw.loc[both, ["t06_1", "t06_2"]].max(axis=1)).all()
    assert {"gst_mph", "pzr", "t03"} <= set(nbm.missing_variables(df))


def test_parse_header_only_and_garbage_files_give_empty_tables(
    tmp_path: Path, empty_csv: Path, caplog: pytest.LogCaptureFixture
):
    # Arrange
    html = tmp_path / "error.csv"
    html.write_text("<html>Internal error</html>\n", encoding="utf-8")
    no_ftime = tmp_path / "no_ftime.csv"
    no_ftime.write_text("runtime,tmp\n2024-07-01 01:00:00,50\n", encoding="utf-8")
    # Act
    with caplog.at_level(logging.WARNING):
        results = [nbm.parse_mos_csv(p) for p in (empty_csv, html, no_ftime, tmp_path / "none.csv")]
    # Assert
    assert all(r.empty for r in results)
    assert list(results[0].columns[:5]) == list(nbm.KEY_COLUMNS)
    assert "no ftime/station" in caplog.text
    assert nbm.mos_file_has_data(empty_csv) is False
    assert nbm.mos_file_has_data(tmp_path / "none.csv") is False


def test_build_forecast_table_dedupes_overlapping_windows(
    tmp_path: Path, nbs_csv: Path, gfs_csv: Path
):
    # Arrange
    raw = tmp_path / "nbm"
    raw.mkdir()
    (raw / "KDTW_202407.csv").write_bytes(nbs_csv.read_bytes())
    (raw / "KDTW_2024.csv").write_bytes(nbs_csv.read_bytes())  # same runs again
    (raw / "KDTW_202408_gfs.csv").write_bytes(gfs_csv.read_bytes())
    # Act
    df = nbm.build_forecast_table(raw)
    # Assert
    assert df.groupby("forecast_source").size().to_dict() == {"GFS": 42, "NBS": 115}
    assert not df.duplicated(["station", "run_time", "valid_time", "forecast_source"]).any()
    assert nbm.build_forecast_table(tmp_path / "missing").empty


# ------------------------------------------------------------------------------ eras


@pytest.mark.parametrize(
    ("day", "hours"),
    [
        ("2018-11-07", (0, 7, 12, 19)),
        ("2019-07-15", (0, 7, 12, 19)),
        ("2020-02-25", (0, 7, 12, 19)),
        ("2020-02-26", (1, 7, 13, 19)),
        ("2021-06-01", (1, 7, 13, 19)),
        ("2025-12-31", (1, 7, 13, 19)),
        ("2026-05-04", (1, 7, 13, 19)),
        ("2026-05-05", (0, 6, 12, 18)),
        ("2027-01-01", (0, 6, 12, 18)),
    ],
)
def test_nbs_run_hours_eras(day: str, hours: tuple[int, ...]):
    # Arrange
    as_date = pd.Timestamp(day).date()
    # Act
    got = [nbm.nbs_run_hours(day), nbm.nbs_run_hours(as_date), nbm.nbs_run_hours(pd.Timestamp(day))]
    # Assert
    assert got == [hours, hours, hours]


def test_cutoff_time_is_previous_days_at_cutoff_hour():
    # Arrange
    day = pd.Timestamp("2024-07-16")
    aware = pd.Timestamp("2024-07-16 02:00", tz="UTC")  # still July 15 in Detroit
    # Act
    lead1 = nbm.cutoff_time(day, 1, "America/Detroit", 13)
    lead2 = nbm.cutoff_time(day, 2, DETROIT, 13)
    local = nbm.cutoff_time(aware, 1, "America/Detroit", 13)
    # Assert
    assert lead1 == pd.Timestamp("2024-07-15 13:00", tz="UTC")
    assert lead2 == pd.Timestamp("2024-07-14 13:00", tz="UTC")
    assert local == pd.Timestamp("2024-07-14 13:00", tz="UTC")


# ------------------------------------------------------------------------------ selection


@pytest.mark.parametrize(
    ("target", "expected_hour"),
    [
        ("2019-07-16", 12),  # era 0/7/12/19
        ("2021-01-20", 13),  # era 1/7/13/19
        ("2025-07-16", 13),
        ("2026-07-16", 12),  # era 0/6/12/18
    ],
)
def test_select_picks_latest_run_at_or_before_cutoff_in_each_era(target: str, expected_hour: int):
    # Arrange
    day = pd.Timestamp(target)
    runs = []
    for offset in (-2, -1, 0):  # runs on D-2, D-1 and D (the last is after the cutoff)
        run_day = day + pd.Timedelta(days=offset)
        runs += [f"{run_day:%Y-%m-%d} {h:02d}:00" for h in nbm.nbs_run_hours(run_day)]
    df = make_runs(runs)
    # Act
    out = nbm.select_day_ahead(df, lead_days=1)
    # Assert
    chosen = issue_for(out, target)
    assert chosen == [pd.Timestamp(f"{day - pd.Timedelta(days=1):%Y-%m-%d} {expected_hour}:00Z")]
    assert out["issue_run"].eq(out["run_time"]).all()


def test_select_returns_only_rows_inside_the_local_day_and_target_date_column():
    # Arrange
    df = make_runs(["2024-07-15 13:00", "2024-07-15 19:00"], step_h=3)
    # Act
    out = nbm.select_day_ahead(df)
    # Assert
    day = out[out["target_date"] == pd.Timestamp("2024-07-16")]
    local = day["valid_time"].dt.tz_convert(DETROIT)
    assert (local.dt.date == pd.Timestamp("2024-07-16").date()).all()
    assert len(day) == 8  # 3-hourly values at 05, 08, ..., 02 UTC = local 01, 04, ..., 22
    assert (
        str(out["target_date"].dtype).startswith("datetime64") and out["target_date"].dt.tz is None
    )
    assert {"forecast_source", "issue_run", "target_date"} <= set(out.columns)


def test_select_falls_back_to_earlier_run_when_cutoff_run_is_missing():
    # Arrange
    base = ["2024-07-14 19:00", "2024-07-15 01:00", "2024-07-15 07:00", "2024-07-15 19:00"]
    with_7z = make_runs(base)
    without_7z = make_runs([r for r in base if "07:00" not in r])
    only_old = make_runs(["2024-07-14 19:00", "2024-07-15 19:00"])
    # Act
    got_7z = nbm.select_day_ahead(with_7z)
    got_1z = nbm.select_day_ahead(without_7z)
    got_old = nbm.select_day_ahead(only_old)
    # Assert
    assert issue_for(got_7z, "2024-07-16") == [pd.Timestamp("2024-07-15 07:00Z")]
    assert issue_for(got_1z, "2024-07-16") == [pd.Timestamp("2024-07-15 01:00Z")]
    assert issue_for(got_old, "2024-07-16") == [pd.Timestamp("2024-07-14 19:00Z")]


def test_select_never_uses_a_run_issued_after_the_cutoff():
    # Arrange
    late = ["2024-07-15 13:01", "2024-07-15 14:00", "2024-07-15 19:00", "2024-07-16 01:00"]
    at_cutoff = [*late, "2024-07-15 13:00"]
    only_late = make_runs(late)
    with_cutoff_run = make_runs(at_cutoff)
    # Act
    nothing = nbm.select_day_ahead(only_late)
    picked = nbm.select_day_ahead(with_cutoff_run)
    # Assert
    assert issue_for(nothing, "2024-07-16") == []
    assert issue_for(picked, "2024-07-16") == [pd.Timestamp("2024-07-15 13:00Z")]
    for target, grp in picked.groupby("target_date"):
        assert (grp["issue_run"] <= nbm.cutoff_time(target)).all()


def test_select_leakage_property_against_brute_force_reference():
    # Arrange
    rng = np.random.default_rng(7)
    days = pd.date_range("2024-06-01", "2024-06-12", freq="D")
    runs = [
        f"{d:%Y-%m-%d} {h:02d}:00"
        for d in days
        for h in (0, 1, 6, 7, 12, 13, 14, 18, 19, 22)
        if rng.random() < 0.6
    ]
    df = pd.concat([make_runs(runs, station=s, step_h=3) for s in ("KDTW", "KPTK")])
    lead = 1
    # Act
    out = nbm.select_day_ahead(df, lead_days=lead, max_run_age_hours=None)
    # Assert
    assert not out.empty
    for (station, target), grp in out.groupby(["station", "target_date"]):
        cutoff = nbm.cutoff_time(target, lead, DETROIT, 13)
        assert (grp["issue_run"] <= cutoff).all()
        avail = df[df["station"] == station]
        local = avail["valid_time"].dt.tz_convert(DETROIT).dt.tz_localize(None).dt.normalize()
        covering = avail[(local == target) & (avail["run_time"] <= cutoff)]["run_time"]
        assert grp["issue_run"].nunique() == 1
        assert grp["issue_run"].iloc[0] == covering.max()


def test_select_lead_two_uses_cutoff_two_days_before():
    # Arrange
    df = make_runs(["2024-07-14 07:00", "2024-07-14 13:00", "2024-07-14 19:00", "2024-07-15 13:00"])
    # Act
    lead1 = nbm.select_day_ahead(df, lead_days=1)
    lead2 = nbm.select_day_ahead(df, lead_days=2)
    # Assert
    assert issue_for(lead1, "2024-07-16") == [pd.Timestamp("2024-07-15 13:00Z")]
    assert issue_for(lead2, "2024-07-16") == [pd.Timestamp("2024-07-14 13:00Z")]
    for target, grp in lead2.groupby("target_date"):
        assert (grp["issue_run"] <= nbm.cutoff_time(target, 2)).all()


def test_select_stale_runs_are_skipped_unless_age_limit_is_disabled():
    # Arrange
    df = make_runs(["2024-07-13 13:00"], max_lead=100)
    # Act
    limited = nbm.select_day_ahead(df, lead_days=1, max_run_age_hours=24)
    unlimited = nbm.select_day_ahead(df, lead_days=1, max_run_age_hours=None)
    # Assert
    assert issue_for(limited, "2024-07-16") == []
    assert issue_for(unlimited, "2024-07-16") == [pd.Timestamp("2024-07-13 13:00Z")]


@pytest.mark.parametrize(
    ("run", "day", "n_rows", "first_utc", "last_utc"),
    [
        ("2024-03-09 13:00", "2024-03-10", 23, "2024-03-10 05:00", "2024-03-11 03:00"),
        ("2024-11-02 13:00", "2024-11-03", 25, "2024-11-03 04:00", "2024-11-04 04:00"),
        ("2024-07-15 13:00", "2024-07-16", 24, "2024-07-16 04:00", "2024-07-17 03:00"),
    ],
)
def test_select_handles_dst_boundary_days(run, day, n_rows, first_utc, last_utc):
    # Arrange
    df = make_runs([run])
    # Act
    out = nbm.select_day_ahead(df)
    # Assert
    rows = out[out["target_date"] == pd.Timestamp(day)]
    assert len(rows) == n_rows
    assert rows["valid_time"].min() == pd.Timestamp(first_utc, tz="UTC")
    assert rows["valid_time"].max() == pd.Timestamp(last_utc, tz="UTC")
    assert issue_for(out, day) == [pd.Timestamp(run, tz="UTC")]


def test_select_prefers_nbs_and_falls_back_to_gfs_per_station_day():
    # Arrange
    nbs = make_runs(["2024-07-15 07:00"], source="NBS")
    gfs = make_runs(["2024-07-15 06:00", "2024-07-15 12:00"], source="GFS")
    gfs_only = make_runs(["2024-07-15 12:00"], station="KPTK", source="GFS")
    df = pd.concat([nbs, gfs, gfs_only], ignore_index=True)
    # Act
    out = nbm.select_day_ahead(df)
    # Assert
    detroit = out[out["station"] == "KDTW"]
    assert set(detroit["forecast_source"]) == {"NBS"}  # older NBS beats newer GFS
    assert issue_for(out, "2024-07-16") == [pd.Timestamp("2024-07-15 07:00Z")]
    pontiac = out[out["station"] == "KPTK"]
    assert set(pontiac["forecast_source"]) == {"GFS"}
    assert issue_for(out, "2024-07-16", "KPTK") == [pd.Timestamp("2024-07-15 12:00Z")]


def test_select_empty_input_returns_empty_frame_with_new_columns():
    # Arrange
    df = nbm.parse_mos_csv(Path("does-not-exist.csv"))
    # Act
    out = nbm.select_day_ahead(df)
    # Assert
    assert out.empty
    assert {"target_date", "issue_run"} <= set(out.columns)


# ------------------------------------------------------------------------------ windows


def test_make_windows_month_clamps_to_start_and_end():
    # Arrange
    start, end = "2018-11-07", "2019-01-15"
    # Act
    windows = nbm.make_windows(start, end, "month")
    # Assert
    assert windows == [
        ("201811", "2018-11-07T00:00Z", "2018-11-30T23:59Z"),
        ("201812", "2018-12-01T00:00Z", "2018-12-31T23:59Z"),
        ("201901", "2019-01-01T00:00Z", "2019-01-15T23:59Z"),
    ]


def test_make_windows_year_mode_filters_years():
    # Arrange
    start, end = "2018-11-07", "2025-12-31"
    # Act
    windows = nbm.make_windows(start, end, "year", years=[2018, 2024])
    # Assert
    assert windows == [
        ("2018", "2018-11-07T00:00Z", "2018-12-31T23:59Z"),
        ("2024", "2024-01-01T00:00Z", "2024-12-31T23:59Z"),
    ]
    assert len(nbm.make_windows(start, end, "month")) == 86


def test_make_windows_rejects_unknown_mode():
    # Arrange
    mode = "week"
    # Act / Assert
    with pytest.raises(ValueError, match="month"):
        nbm.make_windows("2024-01-01", "2024-02-01", mode)


# ------------------------------------------------------------------------------ download


def write_stations(cfg: Config, icaos: list[str]) -> None:
    df = pd.DataFrame(
        {
            "county_fips": [f"26{i:03d}" for i in range(len(icaos))],
            "station": [c[1:] for c in icaos],
            "icao": icaos,
            "distance_km": 10.0,
            "weight": 1.0,
        }
    )
    write_table(df, cfg.processed / "county_stations.parquet", "county_stations")


def set_period(cfg: Config, start: str, end: str, window: str = "month") -> None:
    cfg.settings["nbm"].update({"start": start, "end": end, "window": window})


class FakeMos:
    """responses callback: serves ``mos.py`` data per (model, sts) and the help page."""

    def __init__(self, help_html: str, bodies: dict[tuple[str, str], str | int]):
        self.help_html = help_html
        self.bodies = bodies
        self.calls: list[dict[str, str]] = []

    def __call__(self, request):
        query = {k: v[0] for k, v in parse_qs(urlparse(request.url).query, True).items()}
        if "help" in query:
            return 200, {}, self.help_html
        self.calls.append(query)
        body = self.bodies[(query["model"], query["sts"][:7])]
        if isinstance(body, int):
            return body, {}, "error"
        return 200, {}, body


def mount(help_html: str, bodies: dict[tuple[str, str], str | int]) -> FakeMos:
    fake = FakeMos(help_html, bodies)
    responses.add_callback(responses.GET, URL, callback=fake)
    return fake


@responses.activate
def test_run_downloads_months_uses_gfs_when_nbs_empty_and_builds_parquet(
    cfg: Config, nbs_csv: Path, gfs_csv: Path, empty_csv: Path, help_html: str
):
    # Arrange
    write_stations(cfg, ["KDTW", "KDTW"])
    set_period(cfg, "2024-07-01", "2024-08-31")
    fake = mount(
        help_html,
        {
            ("NBS", "2024-07"): nbs_csv.read_text(encoding="utf-8"),
            ("NBS", "2024-08"): empty_csv.read_text(encoding="utf-8"),
            ("GFS", "2024-08"): gfs_csv.read_text(encoding="utf-8"),
        },
    )
    # Act
    result = nbm.run(cfg)
    # Assert
    raw = cfg.raw / "weather" / "nbm"
    assert sorted(p.name for p in raw.glob("*.csv")) == [
        "KDTW_202407.csv",
        "KDTW_202408.csv",
        "KDTW_202408_gfs.csv",
    ]
    assert [(c["station"], c["model"], c["format"]) for c in fake.calls] == [
        ("KDTW", "NBS", "csv"),
        ("KDTW", "NBS", "csv"),
        ("KDTW", "GFS", "csv"),
    ]
    assert fake.calls[0]["sts"] == "2024-07-01T00:00Z" and fake.calls[0]["ets"].endswith("23:59Z")
    assert result["stations"] == 1 and result["gfs_fallback"] == 1 and result["failed"] == 0
    assert result["downloaded"] == 3 and "sts" in result["help_args"]
    table = read_table(cfg.processed / "forecast_hourly.parquet", "forecast_hourly")
    assert table.groupby("forecast_source").size().to_dict() == {"GFS": 42, "NBS": 115}
    assert result["rows"] == len(table) and result["built"] is True
    assert result["missing_variables"] == []
    day_ahead = nbm.select_day_ahead(table)
    assert set(day_ahead["forecast_source"]) == {"NBS"}


@responses.activate
def test_run_skips_existing_files_and_does_not_rebuild(
    cfg: Config, nbs_csv: Path, gfs_csv: Path, empty_csv: Path, help_html: str
):
    # Arrange
    write_stations(cfg, ["KDTW"])
    set_period(cfg, "2024-07-01", "2024-08-31")
    fake = mount(
        help_html,
        {
            ("NBS", "2024-07"): nbs_csv.read_text(encoding="utf-8"),
            ("NBS", "2024-08"): empty_csv.read_text(encoding="utf-8"),
            ("GFS", "2024-08"): gfs_csv.read_text(encoding="utf-8"),
        },
    )
    first = nbm.run(cfg)
    parquet = cfg.processed / "forecast_hourly.parquet"
    stamp = parquet.stat().st_mtime_ns
    calls_after_first = len(fake.calls)
    # Act
    second = nbm.run(cfg)
    # Assert
    assert first["downloaded"] == 3
    assert len(fake.calls) == calls_after_first  # nothing re-requested, not even the GFS file
    assert second["downloaded"] == 0 and second["skipped"] == 3 and second["gfs_fallback"] == 1
    assert second["built"] is False and parquet.stat().st_mtime_ns == stamp


@responses.activate
def test_run_reports_failed_download_and_continues(cfg: Config, nbs_csv: Path, help_html: str):
    # Arrange
    write_stations(cfg, ["KDTW"])
    set_period(cfg, "2024-07-01", "2024-08-31")
    fake = mount(
        help_html,
        {("NBS", "2024-07"): 503, ("NBS", "2024-08"): nbs_csv.read_text(encoding="utf-8")},
    )
    # Act
    result = nbm.run(cfg)
    # Assert
    assert result["failed"] == 1 and result["downloaded"] == 1
    assert len(result["failed_urls"]) == 1 and "2024-07-01" in result["failed_urls"][0]
    assert len([c for c in fake.calls if c["sts"].startswith("2024-07")]) == 3  # 3 attempts
    log_text = (cfg.logs_dir / "failed_downloads.tsv").read_text(encoding="utf-8")
    assert "KDTW" in log_text and "nbm" in log_text
    assert not (cfg.raw / "weather" / "nbm" / "KDTW_202407.csv").exists()
    assert (cfg.raw / "weather" / "nbm" / "KDTW_202408.csv").is_file()
    assert result["rows"] == 115


@responses.activate
def test_run_with_only_failures_writes_no_parquet(cfg: Config, help_html: str):
    # Arrange
    write_stations(cfg, ["KDTW"])
    set_period(cfg, "2024-07-01", "2024-07-31")
    mount(help_html, {("NBS", "2024-07"): 503})
    # Act
    result = nbm.run(cfg)
    # Assert
    assert result["failed"] == 1 and result["rows"] == 0 and result["built"] is False
    assert not (cfg.processed / "forecast_hourly.parquet").exists()


@responses.activate
def test_run_filters_stations_accepting_three_or_four_char_ids(
    cfg: Config, nbs_csv: Path, help_html: str, caplog: pytest.LogCaptureFixture
):
    # Arrange
    write_stations(cfg, ["KDTW", "KPTK", "KFNT"])
    set_period(cfg, "2024-07-01", "2024-07-31")
    fake = mount(help_html, {("NBS", "2024-07"): nbs_csv.read_text(encoding="utf-8")})
    # Act
    with caplog.at_level(logging.WARNING):
        result = nbm.run(cfg, stations=["PTK", "kfnt", "XYZ"])
    # Assert
    assert [c["station"] for c in fake.calls] == ["KFNT", "KPTK"]
    assert result["stations"] == 2
    assert "KXYZ" in caplog.text


@responses.activate
def test_run_year_mode_one_request_per_station_year_and_years_filter(
    cfg: Config, nbs_csv: Path, help_html: str
):
    # Arrange
    write_stations(cfg, ["KDTW"])
    set_period(cfg, "2018-11-07", "2025-12-31", window="year")
    fake = mount(help_html, {("NBS", "2024-01"): nbs_csv.read_text(encoding="utf-8")})
    # Act
    result = nbm.run(cfg, years=[2024])
    # Assert
    assert result["windows"] == 1 and len(fake.calls) == 1
    assert fake.calls[0]["ets"] == "2024-12-31T23:59Z"
    assert (cfg.raw / "weather" / "nbm" / "KDTW_2024.csv").is_file()


@responses.activate
def test_run_continues_when_help_page_is_unavailable(
    cfg: Config, nbs_csv: Path, caplog: pytest.LogCaptureFixture
):
    # Arrange
    write_stations(cfg, ["KDTW"])
    set_period(cfg, "2024-07-01", "2024-07-31")
    body = nbs_csv.read_text(encoding="utf-8")

    def callback(request):
        if "help" in request.url:
            return 404, {}, "no"
        return 200, {}, body

    responses.add_callback(responses.GET, URL, callback=callback)
    # Act
    with caplog.at_level(logging.WARNING):
        result = nbm.run(cfg)
    # Assert
    assert result["help_args"] == [] and result["downloaded"] == 1
    assert "could not read" in caplog.text


@responses.activate
def test_probe_help_lists_arguments_and_warns_about_missing_ones(
    help_html: str, caplog: pytest.LogCaptureFixture
):
    # Arrange
    thin = "<table><tr><td>station</td>\n<td>string</td>\n<td>x</td>\n</tr></table>"
    responses.add(responses.GET, URL + "?help", body=help_html)
    responses.add(responses.GET, "https://other.test/mos.py?help", body=thin)
    session = requests.Session()
    # Act
    with caplog.at_level(logging.WARNING):
        full = nbm.probe_help(session, URL, max_attempts=1)
        short = nbm.probe_help(session, "https://other.test/mos.py", max_attempts=1)
    # Assert
    assert {"model", "station", "sts", "ets", "format"} <= set(full)
    assert short == ["station"]
    assert "does not list expected arguments" in caplog.text


def test_stations_from_cfg_requires_the_station_table(cfg: Config):
    # Arrange
    missing = cfg.processed / "county_stations.parquet"
    # Act / Assert
    with pytest.raises(FileNotFoundError, match="download-weather"):
        nbm.stations_from_cfg(cfg)
    assert not missing.exists()


def test_stations_from_cfg_normalizes_and_deduplicates(cfg: Config):
    # Arrange
    write_stations(cfg, ["KDTW", "KDTW", "KPTK"])
    # Act
    everything = nbm.stations_from_cfg(cfg)
    only = nbm.stations_from_cfg(cfg, ["dtw"])
    # Assert
    assert everything == ["KDTW", "KPTK"]
    assert only == ["KDTW"]
    assert nbm.normalize_station(" ptk ") == "KPTK"


def test_build_outputs_rebuilds_when_raw_files_are_newer(tmp_path: Path, nbs_csv: Path):
    # Arrange
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "KDTW_202407.csv").write_bytes(nbs_csv.read_bytes())
    out = tmp_path / "out" / "forecast_hourly.parquet"
    first = nbm.build_outputs(out, raw)
    # Act
    current = nbm.build_outputs(out, raw)
    forced = nbm.build_outputs(out, raw, force=True)
    # Assert
    assert first["built"] is True and first["rows"] == 115
    assert current["built"] is False
    assert forced["built"] is True

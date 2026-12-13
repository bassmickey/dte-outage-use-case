"""End-to-end pipeline test on the offline fixture world (IMPLEMENTATION_PLAN section 12.2).

``python -m outage all`` runs in-process through the Typer test runner with every HTTP endpoint
mocked by ``responses``: census, Figshare (EAGLE-I), NCEI Storm Events, IEM stations, ASOS, NBS,
the MRLC canopy WCS and the ACS summary file. The world (``tests/fixtures/world``) is three
Michigan counties, two stations and three years (2021 to 2023) of 40 days each; ``make_world.py``
regenerates it. The settings copy points
``paths.root`` at a temporary folder, so the repository's own ``data/`` and ``models/`` are never
touched. The pipeline runs once per module (it is the slow part); each test reads its outputs.
"""

from __future__ import annotations

import gzip
import json
import re
import shutil
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd
import pytest
import responses
import yaml
from click.testing import Result
from typer.testing import CliRunner

from outage import contracts, pipeline
from outage.__main__ import app
from outage.config import REPO_ROOT, Config, load_config
from outage.contracts import APP_FILES, APP_GEOJSON, APP_METRICS, read_table
from outage.features import circuit_features

pytestmark = pytest.mark.integration

WORLD = Path(__file__).resolve().parents[1] / "fixtures" / "world"
NBM_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "nbm"
COUNTIES = ["26125", "26161", "26163"]
TRAIN_YEARS = [2021, 2022]
TEST_YEARS = [2023]
RUN_BUDGET_S = 45.0

STORMS_LISTING_URL = "https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/"
FIGSHARE_API = "https://api.figshare.com/v2/articles/24237376"
ASOS_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
MOS_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/mos.py"
WCS_URL = "https://www.mrlc.gov/geoserver/wcs"
ACS_URL = (
    "https://www2.census.gov/programs-surveys/acs/summary_file/2023/table-based-SF/data/"
    "5YRData/acsdt5y2023-b25034.dat"
)
ACS_FILE = WORLD / "acs" / "acsdt5y2023-b25034.dat"
CANOPY_YEAR = 2018  # settings condition_data.canopy.years and synthetic circuits.canopy_year
ASOS_HELP = (
    "<html><body><pre>station   array   Station identifiers\n"
    "data   Multi-Params   Variables to fetch\n"
    "year1   integer   Start year</pre></body></html>"
)

# processed table -> contract name (None: no contract exists, only the file is checked)
PROCESSED_TABLES: dict[str, str | None] = {
    "canopy_tiles": "canopy_tiles",
    "tract_year_built": "tract_year_built",
    "counties": "counties",
    "tracts": "tracts",
    "county_customers": "county_customers",
    "coverage": "coverage",
    "storm_events": "storm_events",
    "stations": "stations",
    "county_stations": "county_stations",
    "obs_hourly": "obs_hourly",
    "forecast_hourly": "forecast_hourly",
    "county_hour": "county_hour",
    "county_day": "county_day",
    "events": "events",
    "county_features": "county_day",
    "county_predictions": None,
    "tail_predictions": None,
    "circuits": "circuits",
    "trim_events": "trim_events",
    "equipment": "equipment",
    "equipment_events": "equipment_events",
    "equipment_hidden": "equipment_hidden",
    "condition_hidden": "condition_hidden",
    "singles": "singles",
    "ami_daily": "ami_daily",
    "incipient_hidden": "incipient_hidden",
    "expected_rate_hidden": "expected_rate_hidden",
    "waveforms": None,
    "waveform_metrics": None,
    "circuit_day": None,
    "circuit_predictions": None,
    "sweep_daily": None,
}


@dataclass
class WorldRun:
    """Everything the tests need from the one pipeline execution of this module."""

    cfg: Config
    settings_path: Path
    first: Result
    second: Result
    first_seconds: float
    second_seconds: float
    first_urls: list[str]
    second_urls: list[str]


# ----------------------------------------------------------------------------- the mocked web


def _gunzip(path: Path) -> bytes:
    return gzip.decompress(path.read_bytes())


def _register_world(mock: responses.RequestsMock, cfg: Config, urls: list[str]) -> None:
    """Answer every endpoint of the pipeline from the fixture world; log each requested URL."""

    def serve(body: bytes | str, status: int = 200):
        def callback(request):
            urls.append(request.url)
            return status, {}, body

        return callback

    def add(url: str | re.Pattern, body: bytes | str, status: int = 200) -> None:
        mock.add_callback(responses.GET, url, callback=serve(body, status))

    # EAGLE-I through the Figshare API, as the downloader prefers it
    template = str(cfg.get("eaglei.download_url_template"))
    entries = [*cfg.get("eaglei.files").values(), *cfg.get("eaglei.aux_files").values()]
    listing = []
    for entry in entries:
        name = entry["name"]
        source = WORLD / "eaglei" / (name + ".gz")
        body = _gunzip(source) if source.is_file() else (WORLD / "eaglei" / name).read_bytes()
        url = template.format(id=entry["id"])
        add(url, body)
        listing.append({"name": name, "id": entry["id"], "size": len(body), "download_url": url})
    add(FIGSHARE_API, json.dumps({"files": listing}))

    # Census
    first_zip = str(cfg.get("census.county_shapes_urls")[0])
    add(first_zip, (WORLD / "census" / "cb_2023_us_county_500k.zip").read_bytes())
    add(
        str(cfg.get("census.county_centers_url")),
        (WORLD / "census" / "CenPop2020_Mean_CO.txt").read_bytes(),
    )
    add(
        str(cfg.get("census.tract_centers_url")),
        (WORLD / "census" / "CenPop2020_Mean_TR26.txt").read_bytes(),
    )

    # ACS 5-year summary file (tract "year structure built"): one plain-text file
    add(str(cfg.get("condition_data.acs.url")), ACS_FILE.read_bytes())

    # MRLC canopy WCS 1.0.0 GetCoverage: one tile per request, chosen by the bbox. A tile the world
    # does not hold gets the server's usual HTTP 200 ServiceException, so the download fails loudly.
    canopy = cfg.get("condition_data.canopy")
    origin_x, origin_y = float(canopy["grid_origin_x"]), float(canopy["grid_origin_y"])
    tile_m = float(canopy["tile_px"]) * float(canopy["pixel_m"])

    def wcs_callback(request):
        urls.append(request.url)
        query = parse_qs(urlparse(request.url).query)
        if query.get("request") != ["GetCoverage"]:
            return (
                200,
                {},
                "<ServiceExceptionReport>not a coverage request</ServiceExceptionReport>",
            )
        x0, y0, _, y1 = (float(v) for v in query["bbox"][0].split(","))
        year = int(query["time"][0][:4])
        ix, iy = round((x0 - origin_x) / tile_m), round((origin_y - y1) / tile_m)
        path = WORLD / "canopy" / str(year) / f"tcc_{ix}_{iy}.tif.gz"
        if not path.is_file():
            body = "<ServiceExceptionReport><ServiceException>no coverage</ServiceException>"
            return 200, {}, body + "</ServiceExceptionReport>"
        return 200, {}, _gunzip(path)

    mock.add_callback(responses.GET, re.compile(re.escape(WCS_URL) + r".*"), callback=wcs_callback)

    # Storm Events: directory listing plus the newest details file per year
    add(STORMS_LISTING_URL, (WORLD / "storm_events" / "listing.html").read_text(encoding="utf-8"))
    for details in (WORLD / "storm_events").glob("StormEvents_details-*.csv.gz"):
        add(STORMS_LISTING_URL + details.name, details.read_bytes())

    # IEM station lists (GeoJSON)
    geojson = str(cfg.get("stations.geojson_url_template"))
    for path in (WORLD / "stations").glob("*.geojson"):
        add(geojson.format(network=path.stem), path.read_text(encoding="utf-8"))

    # ASOS: one CSV per station and year, chosen by the query string
    def asos_callback(request):
        urls.append(request.url)
        query = parse_qs(urlparse(request.url).query)
        if "station" not in query:
            return 200, {}, ASOS_HELP
        path = WORLD / "asos" / f"{query['station'][0]}_{query['year1'][0]}.csv.gz"
        return 200, {}, _gunzip(path)

    mock.add_callback(
        responses.GET, re.compile(re.escape(ASOS_URL) + r".*"), callback=asos_callback
    )

    # NBS: one CSV per station and year (sts starts on 1 January of the year)
    help_html = (NBM_FIXTURES / "mos_help.html").read_text(encoding="utf-8")

    def mos_callback(request):
        urls.append(request.url)
        query = parse_qs(urlparse(request.url).query)
        if "station" not in query:
            return 200, {}, help_html
        assert query["model"] == ["NBS"], "the world has no GFS fallback files"
        path = WORLD / "nbm" / f"{query['station'][0]}_{query['sts'][0][:4]}.csv.gz"
        return 200, {}, _gunzip(path)

    mock.add_callback(responses.GET, re.compile(re.escape(MOS_URL) + r".*"), callback=mos_callback)


def _settings_copy(root: Path) -> Path:
    """Copy the world's settings and synthetic config into ``root``; point paths.root at it."""
    work = root / "work"
    work.mkdir(parents=True)
    shutil.copy(WORLD / "synthetic.yaml", root / "synthetic.yaml")
    with (WORLD / "settings.yaml").open("r", encoding="utf-8") as fh:
        settings = yaml.safe_load(fh)
    settings["paths"]["root"] = str(work)
    path = root / "settings.yaml"
    with path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(settings, fh, sort_keys=False)
    return path


def _invoke(settings_path: Path):
    """Run ``python -m outage all --config settings_path`` in-process; return result, seconds."""
    started = time.perf_counter()
    result = CliRunner().invoke(app, ["all", "--config", str(settings_path)])
    seconds = time.perf_counter() - started
    if result.exit_code != 0:  # show the real failure, not just "exit code 1"
        detail = "".join(traceback.format_exception(*result.exc_info)) if result.exc_info else ""
        pytest.fail(f"outage all exited {result.exit_code}\n{result.output}\n{detail}")
    return result, seconds


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> WorldRun:
    """Run the whole pipeline twice on the fixture world: a cold run, then a resumed run."""
    root = tmp_path_factory.mktemp("world")
    settings_path = _settings_copy(root)
    cfg = load_config(settings_path)
    urls: list[str] = []
    with responses.RequestsMock(assert_all_requests_are_fired=False) as mock:
        _register_world(mock, cfg, urls)
        first, first_seconds = _invoke(settings_path)
        n_first = len(urls)
        second, second_seconds = _invoke(settings_path)
    return WorldRun(
        cfg,
        settings_path,
        first,
        second,
        first_seconds,
        second_seconds,
        urls[:n_first],
        urls[n_first:],
    )


# ----------------------------------------------------------------------------- helpers


def _processed(world: WorldRun, name: str) -> pd.DataFrame:
    return pd.read_parquet(world.cfg.processed / f"{name}.parquet")


def _json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _years(series: pd.Series) -> set[int]:
    return {int(y) for y in series.dt.year.unique()}


def hidden_columns_absent(columns) -> bool:
    """True when no hidden ground-truth column (health, incipient_active ...) is present."""
    return set(columns).isdisjoint(circuit_features.HIDDEN_COLUMNS)


# ----------------------------------------------------------------------------- the command


def test_all_command_succeeds_without_a_failed_download(world: WorldRun) -> None:
    # Arrange
    failures = world.cfg.logs_dir / "failed_downloads.tsv"

    # Act
    codes = (world.first.exit_code, world.second.exit_code)

    # Assert
    assert codes == (0, 0)
    assert not failures.exists(), failures.read_text(encoding="utf-8")
    assert "check-hosts" not in pipeline.ALL_ORDER


def test_all_command_reads_every_endpoint_of_the_world(world: WorldRun) -> None:
    # Arrange
    urls = world.first_urls

    # Act
    asos = [u for u in urls if ASOS_URL in u and "station=" in u]
    nbs = [u for u in urls if MOS_URL in u and "station=" in u]
    figshare = [u for u in urls if "ndownloader.figshare.com" in u]
    wcs = [u for u in urls if u.startswith(WCS_URL)]
    tiles = _processed(world, "canopy_tiles")

    # Assert
    assert len(asos) == 6  # 2 stations x 3 years
    assert len(nbs) == 6
    assert all("model=NBS" in u for u in nbs)
    assert len(figshare) == 3 + 3  # three yearly files and three aux files
    assert FIGSHARE_API in urls
    assert STORMS_LISTING_URL in urls
    assert ACS_URL in urls
    assert len(wcs) == len(tiles) > 0  # one GetCoverage per tile of the canopy year, no retries
    assert {int(u.split("time=")[1][:4]) for u in wcs} == {CANOPY_YEAR}


def test_pipeline_writes_only_inside_the_temporary_root(world: WorldRun) -> None:
    # Arrange
    cfg = world.cfg
    folders = [cfg.raw, cfg.interim, cfg.processed, cfg.app_dir, cfg.models_dir, cfg.logs_dir]

    # Act
    inside = [cfg.root in folder.parents for folder in folders]
    in_repo = [folder == REPO_ROOT or REPO_ROOT in folder.parents for folder in folders]

    # Assert
    assert all(inside)
    assert not any(in_repo)
    assert cfg.source == world.settings_path.resolve()
    assert cfg.processed.is_dir() and cfg.models_dir.is_dir()


# ----------------------------------------------------------------------------- ingest


def test_every_processed_table_exists_and_passes_its_contract(world: WorldRun) -> None:
    # Arrange
    names = sorted(PROCESSED_TABLES)

    paths = {name: world.cfg.processed / f"{name}.parquet" for name in names}

    # Act
    missing = [name for name, path in paths.items() if not path.is_file()]
    frames = {name: read_table(paths[name], PROCESSED_TABLES[name]) for name in names}

    # Assert
    assert missing == []
    assert all(len(frame) > 0 for frame in frames.values())
    for contract in (c for c in PROCESSED_TABLES.values() if c is not None):
        assert contract in contracts.CONTRACTS


def test_eaglei_interim_files_keep_only_michigan_rows(world: WorldRun) -> None:
    # Arrange
    cfg = world.cfg

    # Act
    frames = {
        y: read_table(cfg.interim / f"eaglei_mi_{y}.parquet", "eaglei_mi")
        for y in range(2021, 2024)
    }
    raw_left = sorted(p.name for p in (cfg.raw / "eaglei").glob("eaglei_outages_*"))

    # Assert
    for year, frame in frames.items():
        assert set(frame["fips_code"]) == set(COUNTIES)  # the Ohio row is gone
        assert _years(frame["ts"]) == {year}
    assert set(frames[2023]["state"]) == {"MI"}  # the 2023 file uses the postal code
    assert set(frames[2021]["state"]) == {"Michigan"}
    assert raw_left == []  # `all` deletes each raw CSV after extraction


def test_census_station_and_customer_tables_describe_the_world(world: WorldRun) -> None:
    # Arrange / Act
    counties = _processed(world, "counties")
    tracts = _processed(world, "tracts")
    customers = _processed(world, "county_customers").set_index("county_fips")["customers"]
    coverage = _processed(world, "coverage")
    stations = _processed(world, "stations")
    matches = _processed(world, "county_stations")

    # Assert
    assert set(counties["county_fips"]) == set(COUNTIES)
    assert len(tracts) == 12
    assert customers.to_dict() == {"26125": 10800, "26161": 9900, "26163": 19800}
    assert coverage["year"].tolist() == [2021, 2022, 2023]
    assert set(stations["station"]) == {"DTW", "PTK"}  # neighbors and the retired field are gone
    assert set(matches["county_fips"]) == set(COUNTIES)
    assert matches.groupby("county_fips")["weight"].sum().round(6).eq(1.0).all()
    assert not matches["beyond_radius"].any()


def test_weather_and_storm_tables_cover_every_year(world: WorldRun) -> None:
    # Arrange / Act
    obs = _processed(world, "obs_hourly")
    forecast = _processed(world, "forecast_hourly")
    storms = _processed(world, "storm_events")

    # Assert
    assert set(obs["station"]) == {"DTW", "PTK"}
    assert _years(obs["valid_time"]) == {2021, 2022, 2023}
    assert set(forecast["station"]) == {"KDTW", "KPTK"}
    assert set(forecast["forecast_source"]) == {"NBS"}
    assert forecast["lead_hours"].min() == 5 and forecast["lead_hours"].max() == 71
    assert _years(storms["begin_ts"]) == {2021, 2022, 2023}
    assert set(storms["county_fips"].dropna()) == set(COUNTIES)  # the Ohio row is gone
    assert storms["county_fips"].isna().sum() == 3  # one zone report per year


# ----------------------------------------------------------------------------- county models


def test_targets_cover_every_county_day_and_find_events_each_year(world: WorldRun) -> None:
    # Arrange / Act
    day = _processed(world, "county_day")
    hour = _processed(world, "county_hour")
    events = _processed(world, "events")
    features = _processed(world, "county_features")

    # Assert
    assert len(day) == 3 * (365 * 3)
    assert not day.duplicated(["county_fips", "date"]).any()
    assert set(hour["county_fips"]) == set(COUNTIES)
    assert _years(events["start_ts"]) == {2021, 2022, 2023}
    assert len(features) == len(day)
    usable = features[features["has_obs"] & features["has_fc1"] & features["has_fc2"]]
    assert _years(usable["date"]) == {2021, 2022, 2023}
    assert hidden_columns_absent(features.columns)


def test_county_metrics_json_has_the_documented_keys(world: WorldRun) -> None:
    # Arrange
    path = world.cfg.models_dir / "county_metrics.json"

    # Act
    metrics = _json(path)

    # Assert
    m1 = metrics["m1"]
    assert {"A_perfect", "B_day_ahead", "C_two_day", "D_mismatch", "baselines"} <= set(m1)
    assert {"climatology", "persistence"} <= set(m1["baselines"])
    for scenario in ("A_perfect", "B_day_ahead", "C_two_day", "D_mismatch"):
        assert {"pr_auc", "brier", "roc_auc", "base_rate", "n", "n_pos"} <= set(m1[scenario])
        assert 0.0 <= m1[scenario]["pr_auc"] <= 1.0
    assert {"baseline", "pr_auc", "brier", "two_day_pr_auc"} <= set(metrics["skill_retained"])
    assert set(metrics["m2"]) == {"customer_hours", "singles_proxy"}
    for target in metrics["m2"].values():
        assert {"A_perfect", "B_day_ahead", "C_two_day", "climatology"} <= set(target)
    assert {"tuned", "default", "baselines", "rows"} <= set(metrics["m3"])
    assert metrics["train_years"] == TRAIN_YEARS
    assert metrics["test_years"] == TEST_YEARS
    assert metrics["excluded_years_low_coverage"] == []


def test_county_predictions_never_score_or_train_across_the_test_split(world: WorldRun) -> None:
    # Arrange / Act
    preds = _processed(world, "county_predictions")
    tail = _processed(world, "tail_predictions")
    test = preds[preds["split"] == "test"]
    cross_fit = preds[preds["split"] == "train_loyo"]

    # Assert
    assert set(preds["scenario"]) == {"A_perfect", "B_day_ahead", "C_two_day", "D_mismatch"}
    assert _years(test["date"]) == set(TEST_YEARS)
    assert _years(cross_fit["date"]) == set(TRAIN_YEARS)
    assert set(cross_fit["scenario"]) == {"A_perfect", "B_day_ahead"}
    assert preds["p_outage"].between(0.0, 1.0).all()
    assert _years(tail["start_ts"]) == set(TEST_YEARS)
    assert (world.cfg.models_dir / "m3_tail.txt").is_file()
    assert (world.cfg.models_dir / "tail_metrics.json").is_file()


# ----------------------------------------------------------------------------- synthetic layer


def test_synthetic_layer_has_twenty_circuits_and_hides_its_truth(world: WorldRun) -> None:
    # Arrange / Act
    circuits = _processed(world, "circuits")
    singles = _processed(world, "singles")
    ami = _processed(world, "ami_daily")
    circuit_day = _processed(world, "circuit_day")
    calibration = _json(world.cfg.models_dir / "synthetic_calibration.json")

    # Assert
    assert len(circuits) == 20
    assert circuits.groupby("county_fips").size().to_dict() == {"26125": 6, "26161": 3, "26163": 11}
    assert 0 < circuits["has_ami"].sum() < 20  # AMI and non-AMI circuits both exist
    assert set(ami["circuit_id"]) == set(circuits.loc[circuits["has_ami"] == 1, "circuit_id"])
    assert singles["customers_affected"].between(1, 25).all()
    assert set(singles["circuit_id"]) <= set(circuits["circuit_id"])
    assert hidden_columns_absent(circuit_day.columns)
    assert set(circuit_features.M5_FEATURES) <= set(circuit_day.columns)
    assert {"passed", "cells", "tolerance"} <= set(calibration)
    assert len(calibration["cells"]) == 3 * 3  # counties x years


def test_canopy_and_tract_tables_describe_the_world(world: WorldRun) -> None:
    # Arrange
    tiles = _processed(world, "canopy_tiles")
    tracts = _processed(world, "tract_year_built")

    # Act
    counties = set(tracts["county_fips"])

    # Assert
    assert set(tiles["year"]) == {CANOPY_YEAR}
    assert tiles["valid_share"].between(0.9, 1.0).all()  # the no-data corner is a few pixels
    assert tiles["mean_canopy"].between(0.0, 100.0).all()
    assert counties == set(COUNTIES)
    assert len(tracts) == 12
    assert (tracts["units_total"] > 0).all()
    assert tracts["median_year_built"].between(1920.0, 2024.0).all()


def test_most_circuits_take_real_canopy_from_the_fixture_tiles(world: WorldRun) -> None:
    # Arrange
    circuits = _processed(world, "circuits")
    tracts = _processed(world, "tract_year_built")

    # Act
    source = circuits["canopy_source"]
    real = source.str.startswith("NLCD")

    # Assert
    assert set(source) <= {f"NLCD {CANOPY_YEAR}", "synthetic"}
    assert real.sum() >= 15  # the 1.5 km sample disc holds several pixels at most points
    assert set(circuits["tract_geoid"]) <= set(tracts["tract_geoid"])


def test_condition_records_cover_every_circuit(world: WorldRun) -> None:
    # Arrange
    ids = set(_processed(world, "circuits")["circuit_id"])

    # Act
    trims = _processed(world, "trim_events")
    equipment = _processed(world, "equipment")
    replacements = _processed(world, "equipment_events")

    # Assert
    assert set(trims["circuit_id"]) == ids
    assert set(equipment["circuit_id"]) == ids
    # Replacements are drawn per asset, so the two smallest circuits (4 and 11 poles at this seed)
    # can have none; every replacement must still belong to a real circuit.
    assert set(replacements["circuit_id"]) <= ids
    assert len(set(replacements["circuit_id"])) >= 15
    assert not equipment["asset_id"].duplicated().any()


def test_condition_hidden_covers_every_circuit_day(world: WorldRun) -> None:
    # Arrange
    keys = ["circuit_id", "date"]
    day = _processed(world, "circuit_day")[keys]
    hidden = _processed(world, "condition_hidden")[keys]

    # Act
    day = day.assign(date=pd.to_datetime(day["date"]).dt.strftime("%Y-%m-%d"))
    hidden = hidden.assign(date=pd.to_datetime(hidden["date"]).dt.strftime("%Y-%m-%d"))
    merged = day.merge(hidden, on=keys, how="left", indicator=True)

    # Assert
    assert len(day) > 0
    assert not hidden.duplicated(keys).any()
    assert (merged["_merge"] == "both").all()


def test_circuit_features_never_read_the_hidden_truth(world: WorldRun) -> None:
    # Arrange
    circuit_day = _processed(world, "circuit_day")
    features = [*circuit_features.CONDITION_FEATURES, *circuit_features.M5_FEATURES]

    # Act
    columns = set(circuit_day.columns)

    # Assert
    assert set(circuit_features.CONDITION_FEATURES) <= columns  # the feature step wrote them
    assert hidden_columns_absent(features)  # no model feature is ground truth
    assert hidden_columns_absent(columns)


def test_app_condition_table_passes_its_contract_and_hides_truth(world: WorldRun) -> None:
    # Arrange
    path = world.cfg.app_dir / APP_FILES["app_condition"]

    # Act
    frame = read_table(path, "app_condition")

    # Assert
    assert len(frame) > 0
    assert hidden_columns_absent(frame.columns)


def test_waveform_snippets_cover_every_kind(world: WorldRun) -> None:
    # Arrange / Act
    waves = _processed(world, "waveforms")
    metrics = _processed(world, "waveform_metrics")

    # Assert
    assert set(waves["kind"]) == {"normal", "sag", "incipient_arc", "fault"}
    assert set(metrics["snippet_id"]) == set(waves["snippet_id"])


# ----------------------------------------------------------------------------- circuit models


def test_circuit_metrics_json_has_m4_m5_and_the_half_coverage_run(world: WorldRun) -> None:
    # Arrange
    path = world.cfg.models_dir / "circuit_metrics.json"

    # Act
    metrics = _json(path)

    # Assert (subset checks: the run may also hold base-model variants, which are not asserted here)
    assert {"M4", "M5", "M5_cov50"} <= set(metrics["models"])
    for name in ("M4", "M5", "M5_cov50"):
        block = metrics["models"][name]
        assert {"top_1pct", "top_5pct", "top_10pct"} <= set(block["capture"])
        assert {"top_1pct", "top_5pct", "top_10pct"} <= set(block["capture_hidden"])
        assert 0.0 <= block["pr_auc"] <= 1.0
        assert block["n_test_rows"] == 20 * 42
    assert {"pr_auc_delta", "capture_top_5pct_delta"} <= set(metrics["ami_uplift"])
    for model in ("m4", "m5", "m5_cov50"):
        assert (world.cfg.models_dir / f"{model}.txt").is_file()


def test_circuit_predictions_and_sweep_only_use_the_test_year(world: WorldRun) -> None:
    # Arrange / Act
    preds = _processed(world, "circuit_predictions")
    sweep_daily = _processed(world, "sweep_daily")
    backtest = _json(world.cfg.models_dir / "sweep_backtest.json")

    # Assert
    assert {"M4", "M5", "M5_cov50"} <= set(preds["model"].astype(str))
    assert _years(preds["date"]) == set(TEST_YEARS)
    assert preds["risk"].between(0.0, 1.0).all()
    assert _years(sweep_daily["date"]) == set(TEST_YEARS)
    assert {"M4", "M5", "M5_cov50"} <= set(backtest)
    for name in ("M4", "M5", "M5_cov50"):  # base-model variants are not asserted here
        summary = backtest[name]
        assert {"coverage_all", "coverage_hidden", "avg_circuits_swept", "thresholds"} <= set(
            summary
        )
        assert summary["scenario"] == "B_day_ahead"
        assert summary["days_with_work"] > 0
        assert summary["singles"] >= summary["captured"] >= 0


# ----------------------------------------------------------------------------- app data


@pytest.mark.parametrize("name", sorted(APP_FILES))
def test_every_app_table_exists_and_passes_its_contract(world: WorldRun, name: str) -> None:
    # Arrange
    path = world.cfg.app_dir / APP_FILES[name]

    # Act
    frame = read_table(path, name)

    # Assert
    assert len(frame) > 0, f"{name} is empty"


def test_app_geojson_and_metrics_summarise_the_run(world: WorldRun) -> None:
    # Arrange
    app_dir = world.cfg.app_dir

    # Act
    geo = _json(app_dir / APP_GEOJSON)
    metrics = _json(app_dir / APP_METRICS)

    # Assert
    assert {f["properties"]["county_fips"] for f in geo["features"]} == set(COUNTIES)
    assert geo["type"] == "FeatureCollection"
    assert {"county", "circuit", "sweep", "tail", "data_summary"} <= set(metrics)
    for key in ("county", "circuit", "sweep", "tail", "synthetic_calibration"):
        assert metrics[key] is not None, f"{key} metrics are missing"
    assert metrics["data_summary"]["counties"] == 3
    assert metrics["data_summary"]["circuits"] == 20
    assert metrics["data_summary"]["eaglei_years"] == [2021, 2023]
    assert {"M4", "M5", "M5_cov50"} <= set(metrics["circuit"])  # flattened for the app
    assert "capture" in metrics["circuit"]["M5"]
    assert not any(app_dir.glob("*.tmp"))


def test_app_tables_keep_to_the_test_period_and_ami_circuits(world: WorldRun) -> None:
    # Arrange
    app_dir = world.cfg.app_dir
    circuits = _processed(world, "circuits")

    # Act
    risk = pd.read_parquet(app_dir / APP_FILES["app_circuit_risk"])
    ami = pd.read_parquet(app_dir / APP_FILES["app_ami"])
    daily = pd.read_parquet(app_dir / APP_FILES["app_county_daily"])

    # Assert
    assert _years(risk["date"]) == set(TEST_YEARS)
    assert {"M4", "M5", "M5_cov50"} <= set(risk["model"])
    assert set(ami["circuit_id"]) <= set(circuits.loc[circuits["has_ami"] == 1, "circuit_id"])
    assert set(daily["county_fips"]) == set(COUNTIES)
    assert daily.loc[daily["split"].notna(), "p_day_ahead"].notna().all()


# ----------------------------------------------------------------------------- resumability


def test_second_run_resumes_without_downloading_data(world: WorldRun) -> None:
    # Arrange
    allowed = {FIGSHARE_API, STORMS_LISTING_URL}

    # Act
    extra = [u for u in world.second_urls if u not in allowed and not u.endswith("?help")]

    # Assert
    assert world.second.exit_code == 0
    assert extra == []  # only the directory listing, the Figshare index and help pages
    assert world.second_seconds < world.first_seconds

"""Unit tests for the AMI Alerts page: alert formatting, default circuit choice, and renders."""

from __future__ import annotations

import datetime as dt
import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from outage.config import REPO_ROOT
from outage.ui import data as ui_data
from outage.ui.views import ami

pytestmark = pytest.mark.unit

FIXTURE_APP = REPO_ROOT / "tests" / "fixtures" / "app"
SECTION = "ami_alerts.py"
ALERT_DAY = dt.date(2024, 7, 15)  # meter data through July 13 gives alerts in the fixture
QUIET_DAY = dt.date(2024, 6, 1)  # no meter data before the window: no alerts


def _ami_rows(circuit: str, signatures: list[int], singles: list[int]) -> pd.DataFrame:
    """Daily AMI rows for one circuit, starting on 2024-07-01."""
    dates = pd.date_range("2024-07-01", periods=len(signatures), freq="D")
    return pd.DataFrame(
        {
            "circuit_id": circuit,
            "date": dates,
            "momentary_count": 0.0,
            "sag_count": 0.0,
            "voltage_std_pu": 0.01,
            "incipient_signature_count": np.asarray(signatures, dtype=float),
            "n_singles": singles,
        }
    )


def _alerts() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "circuit_id": ["C010", "C001"],
            "signatures": [3.0, 2.0],
            "sags": [0.0, 2.0],
            "momentaries": [3.0, 6.0],
            "severity": ["high", "medium"],
            "window_end": pd.to_datetime(["2024-07-13", "2024-07-13"]),
        }
    )


def _circuits() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "circuit_id": ["C001", "C010", "C002"],
            "county_fips": ["26163", "26099", "26125"],
            "n_customers": [981, 2034, 4163],
            "has_ami": np.array([1, 1, 0], dtype=np.int8),
        }
    )


def _app_copy(tmp_path: Path, **edits: Callable[[pd.DataFrame], pd.DataFrame]) -> Path:
    """A copy of the fixture app folder, with tables rewritten by ``edits`` (keyed by file stem)."""
    dest = tmp_path / "app"
    shutil.copytree(FIXTURE_APP, dest)
    for stem, edit in edits.items():
        path = dest / f"{stem}.parquet"
        edit(pd.read_parquet(path)).to_parquet(path, index=False)
    return dest


def _run_section(monkeypatch: pytest.MonkeyPatch, app_dir: Path) -> AppTest:
    monkeypatch.setenv("OUTAGE_APP_DIR", str(app_dir))
    return AppTest.from_file(str(REPO_ROOT / "app" / "sections" / SECTION), default_timeout=60)


def _info_texts(at: AppTest) -> list[str]:
    return [element.value for element in at.info]


# ---------------------------------------------------------------------------
# Helpers kept for the older tests and the backtest check
# ---------------------------------------------------------------------------


def test_ami_dates_keep_days_with_both_ami_rows_and_risk():
    # Arrange
    ami_frame = pd.DataFrame({"date": pd.to_datetime(["2024-07-01", "2024-07-02"])})
    risk = pd.DataFrame({"date": pd.to_datetime(["2024-07-02", "2024-07-03"])})

    # Act
    dates = ami.ami_dates(ami_frame, risk)

    # Assert
    assert dates == [dt.date(2024, 7, 2)]


@pytest.mark.parametrize(
    ("singles", "expected"),
    [([0, 2, 0], dt.date(2024, 7, 2)), ([0, 0, 0], dt.date(2024, 7, 3))],
)
def test_default_ami_date_is_the_busiest_listed_day_or_the_latest(singles, expected):
    # Arrange
    listed = [dt.date(2024, 7, 1), dt.date(2024, 7, 2), dt.date(2024, 7, 3)]
    ami_frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-07-01", "2024-07-02", "2024-07-03"]),
            "n_singles": singles,
        }
    )

    # Act
    day = ami.default_ami_date(ami_frame, listed)

    # Assert
    assert day == expected


def test_showcase_picks_the_announced_single_with_the_most_signatures():
    # Arrange
    rows = pd.concat(
        [
            _ami_rows("A", [1, 1, 1, 0, 0, 0], [0, 0, 0, 0, 0, 1]),
            _ami_rows("B", [0, 0, 0, 0, 5, 0], [0, 0, 0, 0, 0, 1]),
        ]
    )
    dates = sorted(pd.to_datetime(rows["date"]).dt.date.unique())

    # Act
    pick = ami.showcase(rows, dates)

    # Assert
    assert pick == (dt.date(2024, 7, 6), "A")


@pytest.mark.parametrize("case", ["no_column", "no_dates", "nothing_announced"])
def test_showcase_is_none_when_it_cannot_pick(case):
    # Arrange
    rows = _ami_rows("A", [0, 0, 0, 0], [0, 0, 1, 0])
    dates = sorted(pd.to_datetime(rows["date"]).dt.date.unique())
    if case == "no_column":
        rows = rows.drop(columns="incipient_signature_count")
    if case == "no_dates":
        dates = []

    # Act
    pick = ami.showcase(rows, dates)

    # Assert
    assert pick is None


def test_ami_circuit_ids_need_meters_and_an_ami_row():
    # Arrange
    circuits = _circuits()
    ami_frame = pd.DataFrame({"circuit_id": ["C001", "C010", "C002"]})

    # Act
    ids = ami.ami_circuit_ids(circuits, ami_frame)

    # Assert
    assert ids == ["C001", "C010"]  # C002 has no meters


def test_default_ami_circuit_takes_the_highest_risk_or_the_first_id():
    # Arrange
    day_risk = pd.DataFrame(
        {"circuit_id": ["C1", "C2", "C3"], "risk": [0.2, 0.9, np.nan]},
    )

    # Act
    best = ami.default_ami_circuit(day_risk, ["C1", "C2", "C3"])
    fallback = ami.default_ami_circuit(day_risk.assign(risk=np.nan), ["C1"])

    # Assert
    assert best == "C2"
    assert fallback == "C1"


def test_waveform_kinds_snippets_and_choice():
    # Arrange
    metrics = pd.DataFrame(
        {
            "snippet_id": ["n1", "s1", "s2", "m1"],
            "kind": ["normal", "sag", "sag", "momentary"],
        }
    )

    # Act
    kinds = ami.waveform_kinds(metrics)
    first_sag = ami.snippet_for(metrics, "sag")
    missing = ami.snippet_for(metrics, "swell")
    choice = ami.waveform_choice(metrics, "sag")
    no_choice = ami.waveform_choice(metrics, "swell")

    # Assert
    assert kinds == ["momentary", "sag"]
    assert first_sag == "s1"
    assert missing is None
    assert choice == ("n1", "s1")
    assert no_choice is None


def test_waveform_choice_needs_a_normal_snippet_too():
    # Arrange
    metrics = pd.DataFrame({"snippet_id": ["s1"], "kind": ["sag"]})

    # Act
    choice = ami.waveform_choice(metrics, "sag")

    # Assert
    assert choice is None


def test_waveform_table_formats_each_measure_with_its_digits():
    # Arrange
    normal = {"rms_pu": 1.0, "sag_depth_pu": 0.0, "duration_ms": 0.0, "thd_pct": 2.04}
    event = {"rms_pu": 0.82, "sag_depth_pu": 0.18, "duration_ms": 42.4, "thd_pct": 3.1}

    # Act
    table = ami.waveform_table(normal, event, "Flagged: sag")

    # Assert
    assert list(table.columns) == ["Measure", "Normal", "Flagged: sag"]
    assert table["Normal"].tolist() == ["1.00", "0.00", "0", "2.0"]
    assert table["Flagged: sag"].tolist() == ["0.82", "0.18", "42", "3.1"]


# ---------------------------------------------------------------------------
# Alert settings, windows and the alert table
# ---------------------------------------------------------------------------


def test_ami_thresholds_are_the_defaults_when_no_config_is_given():
    # Arrange
    config = None

    # Act
    thresholds = ami.ami_thresholds(config)

    # Assert
    assert thresholds == ami.ALERT_DEFAULTS


def test_ami_thresholds_take_the_configured_values_and_drop_other_keys():
    # Arrange
    config = {"window_days": 5, "high_signatures": 4, "unrelated": 1}

    # Act
    thresholds = ami.ami_thresholds(config)

    # Assert
    assert thresholds["window_days"] == 5
    assert thresholds["high_signatures"] == 4
    assert thresholds["lag_days"] == 2
    assert "unrelated" not in thresholds


def test_meter_data_end_is_the_lag_before_the_forecast_day():
    # Arrange
    day = dt.date(2024, 7, 15)

    # Act
    end = ami.meter_data_end(day, 2)

    # Assert
    assert end == dt.date(2024, 7, 13)


def test_alert_window_label_spans_the_window_ending_on_the_given_day():
    # Arrange
    window_end = pd.Timestamp("2024-07-13")

    # Act
    label = ami.alert_window_label(window_end, 7)

    # Assert
    assert label == "Jul 07 to Jul 13, 2024"


def test_alert_table_formats_severity_counts_county_and_window():
    # Arrange
    names = {"26163": "Wayne", "26125": "Oakland"}

    # Act
    table = ami.alert_table(_alerts(), _circuits(), names, 7)

    # Assert
    assert list(table.columns) == list(ami.ALERT_COLUMNS)
    assert table["Severity"].tolist() == ["High", "Medium"]
    assert table["Circuit"].tolist() == ["C010", "C001"]
    assert table["County"].tolist() == ["26099", "Wayne"]  # unnamed county shows its FIPS code
    assert table["Customers"].tolist() == [2034, 981]
    assert table["Signatures"].tolist() == [3, 2]
    assert table["Sags"].tolist() == [0, 2]
    assert table["Momentaries"].tolist() == [3, 6]
    assert table["Meter data window"].iloc[0] == "Jul 07 to Jul 13, 2024"


def test_alert_table_is_empty_with_its_columns_when_there_are_no_alerts():
    # Arrange
    empty = _alerts().iloc[0:0]

    # Act
    table = ami.alert_table(empty, _circuits(), {}, 7)

    # Assert
    assert table.empty
    assert list(table.columns) == list(ami.ALERT_COLUMNS)


def test_default_alert_circuit_is_the_top_alert_on_an_ami_circuit():
    # Arrange
    day_risk = pd.DataFrame({"circuit_id": ["C001", "C010"], "risk": [0.9, 0.1]})

    # Act
    circuit, reason = ami.default_alert_circuit(_alerts(), day_risk, ["C001", "C010"])

    # Assert
    assert circuit == "C010"  # the top alert, even though C001 has the higher risk
    assert reason == "top alert"


def test_default_alert_circuit_falls_back_to_the_highest_risk_without_an_alert():
    # Arrange
    day_risk = pd.DataFrame({"circuit_id": ["C001", "C010"], "risk": [0.9, 0.1]})

    # Act
    circuit, reason = ami.default_alert_circuit(_alerts().iloc[0:0], day_risk, ["C001", "C010"])

    # Assert
    assert circuit == "C001"
    assert reason == "no alert, highest M5 risk"


def test_default_alert_circuit_ignores_alerts_on_circuits_without_meters():
    # Arrange
    day_risk = pd.DataFrame({"circuit_id": ["C002"], "risk": [0.4]})

    # Act
    circuit, reason = ami.default_alert_circuit(_alerts(), day_risk, ["C002"])

    # Assert
    assert circuit == "C002"
    assert reason == "no alert, highest M5 risk"


# ---------------------------------------------------------------------------
# Renders (AppTest)
# ---------------------------------------------------------------------------


def test_ami_page_renders_on_the_fixture_world(monkeypatch):
    # Arrange
    at = _run_section(monkeypatch, FIXTURE_APP)

    # Act
    at.run()

    # Assert
    assert not at.exception
    assert any(c.key and c.key.startswith("ami_circuit_") for c in at.selectbox)
    assert "Voltage waveform, normal against flagged" in [s.value for s in at.subheader]


def test_ami_page_opens_on_the_top_alert_of_the_day(monkeypatch):
    # Arrange
    at = _run_section(monkeypatch, FIXTURE_APP)
    at.run()
    alerts = ui_data.ami_alerts(ALERT_DAY, **ami.ami_thresholds(None))
    top = alerts["circuit_id"].iloc[0]

    # Act
    at.date_input(key="issue_ami").set_value(ALERT_DAY).run()

    # Assert
    assert not at.exception
    circuit = at.selectbox(key=f"ami_circuit_{ALERT_DAY}")
    assert circuit.value == top
    assert circuit.label == "AMI circuit (default: top alert)"
    assert any("Precursor alerts for" in s.value for s in at.subheader)


def test_ami_page_says_when_no_alert_is_raised_and_defaults_to_risk(monkeypatch):
    # Arrange
    at = _run_section(monkeypatch, FIXTURE_APP)
    at.run()

    # Act
    at.date_input(key="issue_ami").set_value(QUIET_DAY).run()

    # Assert
    assert not at.exception
    assert _info_texts(at) == ["No AMI circuit has a precursor alert for this day."]
    circuit = at.selectbox(key=f"ami_circuit_{QUIET_DAY}")
    assert circuit.label == "AMI circuit (default: no alert, highest M5 risk)"


def test_ami_page_shows_the_alert_csv_and_the_meter_window_caption(monkeypatch):
    # Arrange
    at = _run_section(monkeypatch, FIXTURE_APP)
    at.run()

    # Act
    at.date_input(key="issue_ami").set_value(ALERT_DAY).run()

    # Assert
    assert not at.exception
    assert len(at.dataframe) >= 1
    captions = [c.value for c in at.caption]
    assert any("Meter data through Jul 13, 2024" in c for c in captions)
    assert any("These alerts matter most on calm days" in c for c in captions)


def test_ami_page_says_so_when_there_is_no_ami_data(monkeypatch, tmp_path):
    # Arrange
    app = _app_copy(tmp_path, ami=lambda d: d.iloc[0:0])
    at = _run_section(monkeypatch, app)

    # Act
    at.run()

    # Assert
    assert not at.exception
    assert _info_texts(at) == ["AMI signals not available yet."]


def test_ami_page_says_so_when_the_county_table_has_no_days(monkeypatch, tmp_path):
    # Arrange
    app = _app_copy(tmp_path, county_daily=lambda d: d.iloc[0:0])
    at = _run_section(monkeypatch, app)

    # Act
    at.run()

    # Assert
    assert not at.exception
    assert _info_texts(at) == ["AMI signals not available yet."]


def test_ami_page_says_so_when_no_circuit_has_meters(monkeypatch, tmp_path):
    # Arrange
    app = _app_copy(tmp_path, circuits=lambda d: d.assign(has_ami=0))
    at = _run_section(monkeypatch, app)

    # Act
    at.run()

    # Assert
    assert not at.exception
    assert "AMI circuit list not available yet." in _info_texts(at)


def test_ami_page_says_so_when_there_are_no_flagged_waveforms(monkeypatch, tmp_path):
    # Arrange
    app = _app_copy(tmp_path, waveform_metrics=lambda d: d.loc[d["kind"] == "normal"])
    at = _run_section(monkeypatch, app)

    # Act
    at.run()

    # Assert
    assert not at.exception
    assert "Waveform snippets not available yet." in _info_texts(at)


def test_ami_page_says_so_when_the_normal_waveform_is_missing(monkeypatch, tmp_path):
    # Arrange
    app = _app_copy(tmp_path, waveform_metrics=lambda d: d.loc[d["kind"] != "normal"])
    at = _run_section(monkeypatch, app)

    # Act
    at.run()

    # Assert
    assert not at.exception
    assert "Normal waveform snippet not available yet." in _info_texts(at)

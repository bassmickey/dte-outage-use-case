"""Unit tests for outage.report: the performance page built from tiny JSON metric files."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from outage import report

pytestmark = pytest.mark.unit

REPO_MODELS = Path(__file__).resolve().parents[2] / "models"
REAL_FILES = (
    "county_metrics.json",
    "circuit_metrics.json",
    "tail_metrics.json",
    "sweep_backtest.json",
    "synthetic_calibration.json",
)
OUT_NAME = Path("docs") / "MODEL_PERFORMANCE.md"
NOT_RUN_TRAIN_COUNTY = "Not available (run `python -m outage train-county`)."
NOT_RUN_TRAIN_CIRCUIT = "Not available (run `python -m outage train-circuit`)."
RERUN_R2 = "R² is not in this metrics file: re-run `python -m outage train-county` to compute R²."

CIRCUIT_BLOCK: dict[str, Any] = {
    "pr_auc": 0.2,
    "roc_auc": 0.7,
    "brier": 0.05,
    "base_rate": 0.06,
    "n_test_rows": 1000,
    "capture": {"top_1pct": 0.05, "top_5pct": 0.18, "top_10pct": 0.28},
    "capture_hidden": {"top_1pct": 0.03, "top_5pct": 0.12, "top_10pct": 0.2},
}


def _m1_block() -> dict[str, Any]:
    return {
        "pr_auc": 0.4,
        "roc_auc": 0.7,
        "brier": 0.1,
        "base_rate": 0.15,
        "n": 100,
        "n_pos": 15,
        "default_pr_auc": 0.41,
    }


def _m2_block() -> dict[str, Any]:
    return {
        "mae": 2.0,
        "default": {"mae": 2.1},
        "poisson_deviance": 3.0,
        "r2": 0.5,
        "r2_log1p": 0.6,
    }


def _county(**overrides: Any) -> dict[str, Any]:
    """A small county_metrics.json with every block the report reads. Blocks are not shared."""
    m2_scenarios = ("A_perfect", "B_day_ahead", "C_two_day", "climatology")
    data: dict[str, Any] = {
        "rows": {"train": 1000, "test": 100},
        "train_years": [2019, 2020, 2021, 2022, 2023],
        "test_years": [2024, 2025],
        "excluded_years_low_coverage": [2018],
        "m1": {
            "A_perfect": _m1_block(),
            "B_day_ahead": _m1_block(),
            "C_two_day": _m1_block(),
            "D_mismatch": _m1_block(),
            "baselines": {"climatology": _m1_block(), "persistence": _m1_block()},
        },
        "m2": {
            target: {scenario: _m2_block() for scenario in m2_scenarios}
            for target in ("customer_hours", "singles_proxy")
        },
        "skill_retained": {"baseline": "climatology", "pr_auc": 0.8, "brier": 0.9},
    }
    data.update(overrides)
    return data


def _run(cfg, files: dict[str, Any] | None = None) -> tuple[dict[str, Any], str]:
    """Write ``files`` (name to JSON data, or raw text) into models/, run the report, read it."""
    for name, data in (files or {}).items():
        path = cfg.models_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
    result = report.run(cfg)
    return result, (cfg.root / OUT_NAME).read_text(encoding="utf-8")


def _section(text: str, heading: str) -> str:
    """The text from ``heading`` up to the next level-2 heading."""
    start = text.index(heading)
    end = text.find("\n## ", start + 1)
    return text[start : len(text) if end == -1 else end]


def _cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _row(text: str, label: str) -> list[str]:
    """Cells of the first markdown table row whose first cell is ``label``."""
    for line in text.splitlines():
        if line.startswith(f"| {label} |"):
            return _cells(line)
    raise AssertionError(f"no table row for {label!r}")


# ----------------------------------------------------------------- inputs and output


def test_no_inputs_writes_header_and_marks_every_file_missing(cfg):
    # Arrange
    # (empty models folder)
    # Act
    result, text = _run(cfg)
    # Assert
    assert text.startswith("# Model performance")
    assert report.HEADER in text
    assert result["missing"] == list(report.SOURCE_FILES)
    assert text.count("| missing |") == len(report.SOURCE_FILES)
    assert NOT_RUN_TRAIN_COUNTY in text
    assert NOT_RUN_TRAIN_CIRCUIT in text
    assert "Not available (run `python -m outage synth`)." in text


def test_default_output_path_and_out_path_override(cfg, tmp_path):
    # Arrange
    custom = tmp_path / "custom" / "perf.md"
    # Act
    default_result = report.run(cfg)
    custom_result = report.run(cfg, out_path=str(custom))
    # Assert
    assert default_result["path"] == str(cfg.root / OUT_NAME)
    assert (cfg.root / OUT_NAME).is_file()
    assert custom_result["path"] == str(custom)
    assert custom.is_file()


def test_output_is_utf8_with_lf_line_endings(cfg):
    # Arrange
    _run(cfg, {"county_metrics.json": _county()})
    path = cfg.root / OUT_NAME
    # Act
    raw = path.read_bytes()
    # Assert
    assert b"\r\n" not in raw
    assert "R²".encode() in raw


def test_invalid_json_and_non_object_json_count_as_missing(cfg):
    # Arrange
    files = {"county_metrics.json": "{not json", "circuit_metrics.json": [1, 2]}
    # Act
    result, text = _run(cfg, files)
    # Assert
    assert "county_metrics.json" in result["missing"]
    assert "circuit_metrics.json" in result["missing"]
    assert NOT_RUN_TRAIN_COUNTY in text
    assert NOT_RUN_TRAIN_CIRCUIT in text


def test_table_escapes_pipes_in_cells():
    # Arrange
    rows = [["x|y", "1"]]
    # Act
    lines = report._table(["a", "b"], rows)
    # Assert
    assert lines == ["| a | b |", "|---|---|", "| x\\|y | 1 |"]


# ----------------------------------------------------------------- county M1


def test_missing_keys_render_dashes_without_crashing(cfg):
    # Arrange
    county = {"m1": {"A_perfect": {"pr_auc": 0.4}}}
    # Act
    _, text = _run(cfg, {"county_metrics.json": county})
    # Assert
    perfect = _row(_section(text, "### M1"), "Perfect forecast")
    day_ahead = _row(_section(text, "### M1"), "Day-ahead")
    assert perfect[1:4] == ["0.400", "–", "–"]
    assert day_ahead[1:] == ["–", "–", "–", "–", "– / –", "–"]
    assert "Skill retained is not in county_metrics.json." in text


@pytest.mark.parametrize(
    ("block", "expected"),
    [
        ({"base_rate": 0.15, "n": 4, "n_pos": 1}, "0.150"),
        ({"n": 4, "n_pos": 1}, "0.250"),
        ({"n_pos": 1}, "–"),
    ],
)
def test_base_rate_prefers_stored_then_positives_over_rows(cfg, block, expected):
    # Arrange
    county = {"m1": {"A_perfect": block}}
    # Act
    _, text = _run(cfg, {"county_metrics.json": county})
    # Assert
    assert _row(_section(text, "### M1"), "Perfect forecast")[4] == expected


def test_m1_without_county_file_says_how_to_produce_it(cfg):
    # Arrange
    # (no county_metrics.json)
    # Act
    _, text = _run(cfg)
    # Assert
    assert NOT_RUN_TRAIN_COUNTY in _section(text, "### M1")


def test_skill_retained_lines_skip_the_baseline_name(cfg):
    # Arrange
    county = _county()
    # Act
    _, text = _run(cfg, {"county_metrics.json": county})
    # Assert
    section = _section(text, "### M1")
    assert "- Skill retained, `pr_auc`: 0.800" in section
    assert "- Skill retained, `brier`: 0.900" in section
    assert "`baseline`" not in section


@pytest.mark.parametrize(
    ("test_years", "expected"),
    [
        ([2024, 2025], "Test years: 2024–2025."),
        ([2024], "Test years: 2024."),
        ([], "Test years: not recorded."),
        (["2024", "2025"], "Test years: not recorded."),
        (None, "Test years: not recorded."),
    ],
)
def test_summary_spells_out_the_test_years(cfg, test_years, expected):
    # Arrange
    county = _county(test_years=test_years)
    # Act
    _, text = _run(cfg, {"county_metrics.json": county})
    # Assert
    assert expected in _section(text, "## Summary")


def test_summary_lists_excluded_years_only_when_present(cfg):
    # Arrange
    county = _county(excluded_years_low_coverage=[])
    # Act
    _, text = _run(cfg, {"county_metrics.json": county})
    # Assert
    assert "Excluded for low coverage" not in text


# ----------------------------------------------------------------- county M2


def test_m2_without_r2_shows_dashes_and_rerun_note(cfg):
    # Arrange
    county = _county()
    for target in county["m2"].values():
        for block in target.values():
            block.pop("r2")
            block.pop("r2_log1p")
    # Act
    _, text = _run(cfg, {"county_metrics.json": county})
    # Assert
    row = _row(_section(text, "### M2"), "Customer-hours (Tweedie)")
    assert row[0] == "Customer-hours (Tweedie)"
    assert row[5:] == ["–", "–"]
    assert RERUN_R2 in text


def test_m2_with_r2_shows_values_and_no_note(cfg):
    # Arrange
    county = _county()
    county["m2"]["customer_hours"]["A_perfect"]["r2_log1p"] = None
    # Act
    _, text = _run(cfg, {"county_metrics.json": county})
    # Assert
    section = _section(text, "### M2")
    assert _row(section, "Customer-hours (Tweedie)")[5:7] == ["0.500", "–"]
    assert _row(section, "Singles proxy (Poisson)")[5:7] == ["0.500", "0.600"]
    assert RERUN_R2 not in text


def test_m2_missing_block_says_how_to_produce_it(cfg):
    # Arrange
    county = {"m1": {}}
    # Act
    _, text = _run(cfg, {"county_metrics.json": county})
    # Assert
    assert NOT_RUN_TRAIN_COUNTY in _section(text, "### M2")


# ----------------------------------------------------------------- tail M3


def test_tail_falls_back_to_county_m3_block(cfg):
    # Arrange
    county = _county(
        m3={
            "tuned": {"mae": 1.991, "n": 7052},
            "default": {"mae": 1.993},
            "baselines": {"county_median": {"mae": 2.27}, "overall_median": {"mae": 2.27}},
        }
    )
    # Act
    _, text = _run(cfg, {"county_metrics.json": county})
    # Assert
    section = _section(text, "## Tail length M3")
    assert _row(section, "Tuned tail model")[1] == "1.991"
    assert _row(section, "Overall median")[1] == "2.270"
    assert "Test events: 7,052." in section
    assert RERUN_R2 in section


def test_tail_file_with_r2_has_no_rerun_note(cfg):
    # Arrange
    tail = {
        "tuned": {"mae": 1.5, "r2": 0.25, "r2_log1p": 0.5, "n": 10},
        "default": {"mae": 1.6, "r2": 0.2, "r2_log1p": 0.4},
        "baselines": {
            "county_median": {"mae": 2.0, "r2": -0.1, "r2_log1p": 0.0},
            "overall_median": {"mae": 2.0, "r2": -0.2, "r2_log1p": 0.0},
        },
    }
    # Act
    _, text = _run(cfg, {"tail_metrics.json": tail})
    # Assert
    section = _section(text, "## Tail length M3")
    assert _row(section, "Tuned tail model")[1:] == ["1.500", "0.250", "0.500"]
    assert RERUN_R2 not in section


def test_tail_without_any_source_says_how_to_produce_it(cfg):
    # Arrange
    # (no tail_metrics.json and no m3 block in county_metrics.json)
    # Act
    _, text = _run(cfg)
    # Assert
    assert NOT_RUN_TRAIN_COUNTY in _section(text, "## Tail length M3")


# ----------------------------------------------------------------- circuit M4 and M5


def test_circuit_models_use_stable_order_and_skip_non_blocks(cfg):
    # Arrange
    models = {
        "Z_extra": CIRCUIT_BLOCK,
        "M5": CIRCUIT_BLOCK,
        "A_other": CIRCUIT_BLOCK,
        "bad": "not a block",
        "M4": CIRCUIT_BLOCK,
        "M5_cov50": CIRCUIT_BLOCK,
        "M4_base": CIRCUIT_BLOCK,
        "M5_base": CIRCUIT_BLOCK,
    }
    # Act
    _, text = _run(cfg, {"circuit_metrics.json": {"models": models}})
    # Assert
    expected = [
        report.CIRCUIT_LABELS["M4_base"],
        report.CIRCUIT_LABELS["M4"],
        report.CIRCUIT_LABELS["M5_base"],
        report.CIRCUIT_LABELS["M5"],
        report.CIRCUIT_LABELS["M5_cov50"],
        "A_other",
        "Z_extra",
    ]
    positions = [text.index(f"| {label} |") for label in expected]
    assert positions == sorted(positions)
    assert "| bad |" not in text


def test_circuit_scores_and_capture_rows(cfg):
    # Arrange
    circuit = {"models": {"M5": CIRCUIT_BLOCK}}
    # Act
    _, text = _run(cfg, {"circuit_metrics.json": circuit})
    # Assert
    section = _section(text, "## Circuit models")
    label = report.CIRCUIT_LABELS["M5"]
    rows = [_cells(line) for line in section.splitlines() if line.startswith(f"| {label} |")]
    scores, capture = rows
    assert scores[1:] == ["1,000", "0.200", "0.700", "0.050", "0.060", "0.180"]
    assert capture[1:] == ["0.050", "0.180", "0.280", "0.030", "0.120", "0.200"]


def _uplift_circuit() -> dict[str, Any]:
    """A circuit file with all five models and the new uplift and ceiling blocks."""
    models = {
        name: {**CIRCUIT_BLOCK, "pr_auc": 0.2 + i / 100}
        for i, name in enumerate(report.CIRCUIT_ORDER)
    }
    pair = {
        "pr_auc_delta": 0.05,
        "roc_auc_delta": 0.04,
        "brier_delta": -0.005,
        "capture_top_1pct_delta": 0.01,
        "capture_top_5pct_delta": 0.04,
        "capture_top_10pct_delta": 0.05,
        "capture_hidden_top_1pct_delta": 0.0,
        "capture_hidden_top_5pct_delta": 0.01,
        "capture_hidden_top_10pct_delta": -0.02,
    }
    return {
        "models": models,
        "ami_uplift": {"pr_auc_delta": 0.0133, "capture_top_5pct_delta": 0.025, "dropped": [1]},
        "condition_uplift": {
            "M4_vs_M4_base": dict(pair),
            "M5_vs_M5_base": {**pair, "pr_auc_delta": 0.03, "brier_delta": -0.002},
        },
        "generator_ceiling": {
            "n_rows": 1000,
            "base_rate": 0.06,
            "observed": {"pr_auc": 0.5, "roc_auc": 0.9},
            "dayahead": {"pr_auc": 0.45, "roc_auc": 0.88},
        },
        "notes": "synthetic layer",
    }


def test_circuit_uplift_condition_and_ceiling_tables(cfg):
    # Arrange
    circuit = _uplift_circuit()
    # Act
    _, text = _run(cfg, {"circuit_metrics.json": circuit})
    # Assert
    section = _section(text, "## Circuit models")
    assert "**AMI uplift (illustrative)**" in section
    assert "| pr_auc_delta | 0.013 |" in section
    assert "dropped" not in section
    assert "**Condition uplift** (SYNTHETIC)" in section
    headers = next(line for line in section.splitlines() if line.startswith("| Change |"))
    assert _cells(headers) == ["Change", "M4 − M4 base", "M5 − M5 base"]
    assert _row(section, "PR-AUC") == ["PR-AUC", "+0.050", "+0.030"]
    assert _row(section, "Brier (lower is better)") == [
        "Brier (lower is better)",
        "-0.005",
        "-0.002",
    ]
    assert _row(section, "Top-5% capture (all singles)")[1] == "+0.040"
    assert _row(section, "Top-10% capture (hidden)")[1] == "-0.020"
    assert "**Generator ceiling** (evaluation only, SYNTHETIC)" in section
    assert _row(section, "Observed weather") == ["Observed weather", "0.500", "0.900"]
    assert _row(section, "Day-ahead forecast weather") == [
        "Day-ahead forecast weather",
        "0.450",
        "0.880",
    ]
    assert "Scored on 1,000 test circuit-days with base rate 0.060." in section
    assert "Notes from the metrics file: synthetic layer." in section


def test_circuit_models_table_lists_all_five_with_top5_capture(cfg):
    # Arrange
    circuit = _uplift_circuit()
    # Act
    _, text = _run(cfg, {"circuit_metrics.json": circuit})
    # Assert
    section = _section(text, "### Scores")
    assert _cells(section.splitlines()[2])[-1] == "Top-5% capture"
    for name in report.CIRCUIT_ORDER:
        assert f"| {report.CIRCUIT_LABELS[name]} |" in section
    assert _row(section, report.CIRCUIT_LABELS["M4_base"])[-1] == "0.180"


def test_missing_uplift_keys_show_dashes_or_rerun_message(cfg):
    # Arrange
    circuit = {"models": {"M5": CIRCUIT_BLOCK}, "generator_ceiling": {"observed": {}}}
    # Act
    _, text = _run(cfg, {"circuit_metrics.json": circuit})
    # Assert
    section = _section(text, "## Circuit models")
    assert NOT_RUN_TRAIN_CIRCUIT in _section(section, "**Condition uplift**")
    assert "**AMI uplift (illustrative)**" in section
    assert NOT_RUN_TRAIN_CIRCUIT in _section(section, "**AMI uplift (illustrative)**")
    assert _row(section, "Observed weather") == ["Observed weather", "–", "–"]
    assert "Scored on – test circuit-days" in section


def test_generator_ceiling_none_says_how_to_produce_it(cfg):
    # Arrange
    circuit = {"models": {"M5": CIRCUIT_BLOCK}, "generator_ceiling": None}
    # Act
    _, text = _run(cfg, {"circuit_metrics.json": circuit})
    # Assert
    section = _section(text, "**Generator ceiling**")
    assert "Not available (run `python -m outage synth`)." in section


def test_circuit_without_uplift_or_models_says_so(cfg):
    # Arrange
    circuit = {"models": {}}
    # Act
    _, text = _run(cfg, {"circuit_metrics.json": circuit})
    # Assert
    section = _section(text, "## Circuit models")
    assert "No circuit model blocks in circuit_metrics.json." in section
    assert NOT_RUN_TRAIN_CIRCUIT in _section(section, "**AMI uplift (illustrative)**")


def test_circuit_without_file_says_how_to_produce_it(cfg):
    # Arrange
    # (no circuit_metrics.json)
    # Act
    _, text = _run(cfg)
    # Assert
    assert NOT_RUN_TRAIN_CIRCUIT in _section(text, "## Circuit models")


# ----------------------------------------------------------------- sweep and calibration


def test_sweep_block_in_circuit_file_renders_one_column_per_model(cfg):
    # Arrange
    sweep = {
        "M4": {"captured": 5, "thresholds": {"risk_threshold": 0.2}},
        "M5": {"captured": 7, "thresholds": {"risk_threshold": 0.2}},
    }
    circuit = {"models": {"M5": CIRCUIT_BLOCK}, "sweep": sweep}
    # Act
    _, text = _run(cfg, {"circuit_metrics.json": circuit})
    # Assert
    section = _section(text, "## Sweep backtest")
    assert "| Item | M4 | M5 |" in section
    assert "| captured | 5 | 7 |" in section
    assert "| thresholds.risk_threshold | 0.200 | 0.200 |" in section


def test_sweep_falls_back_to_sweep_file_and_renders_key_values(cfg):
    # Arrange
    circuit = {"models": {"M5": CIRCUIT_BLOCK}}
    files = {"circuit_metrics.json": circuit, "sweep_backtest.json": {"total": 12}}
    # Act
    _, text = _run(cfg, files)
    # Assert
    assert "| total | 12 |" in _section(text, "## Sweep backtest")


def test_sweep_without_any_source_says_how_to_produce_it(cfg):
    # Arrange
    circuit = {"models": {"M5": CIRCUIT_BLOCK}}
    # Act
    _, text = _run(cfg, {"circuit_metrics.json": circuit})
    # Assert
    assert NOT_RUN_TRAIN_CIRCUIT in _section(text, "## Sweep backtest")


def test_calibration_counts_county_years_within_tolerance(cfg):
    # Arrange
    calibration = {
        "passed": True,
        "tolerance": 0.1,
        "iterations": 9,
        "n_cells": 91,
        "n_outside_tolerance": 2,
        "max_abs_deviation": 0.2,
    }
    # Act
    _, text = _run(cfg, {"synthetic_calibration.json": calibration})
    # Assert
    section = _section(text, "## Synthetic calibration")
    assert _row(section, "Calibration passed")[1] == "yes"
    assert _row(section, "County-years within tolerance")[1] == "89 of 91"
    assert _row(section, "Worst absolute deviation")[1] == "0.200"
    assert _row(section, "Iterations")[1] == "9"


def test_calibration_with_missing_counts_shows_dashes(cfg):
    # Arrange
    calibration = {"passed": False}
    # Act
    _, text = _run(cfg, {"synthetic_calibration.json": calibration})
    # Assert
    section = _section(text, "## Synthetic calibration")
    assert _row(section, "Calibration passed")[1] == "no"
    assert _row(section, "County-years within tolerance")[1] == "–"


def test_calibration_without_file_says_how_to_produce_it(cfg):
    # Arrange
    # (no synthetic_calibration.json)
    # Act
    _, text = _run(cfg)
    # Assert
    assert "Not available (run `python -m outage synth`)." in _section(
        text, "## Synthetic calibration"
    )


# ----------------------------------------------------------------- committed real files


def test_committed_metrics_render_scores_and_r2_without_dashes(cfg):
    # Arrange
    for name in REAL_FILES:
        shutil.copyfile(REPO_MODELS / name, cfg.models_dir / name)
    county = json.loads((REPO_MODELS / "county_metrics.json").read_text(encoding="utf-8"))
    circuit = json.loads((REPO_MODELS / "circuit_metrics.json").read_text(encoding="utf-8"))
    # Act
    result = report.run(cfg)
    text = (cfg.root / OUT_NAME).read_text(encoding="utf-8")
    # Assert
    assert result["missing"] == []
    m1 = _section(text, "### M1")
    expected = {
        "Perfect forecast": county["m1"]["A_perfect"]["pr_auc"],
        "Day-ahead": county["m1"]["B_day_ahead"]["pr_auc"],
        "Two days ahead": county["m1"]["C_two_day"]["pr_auc"],
        "Obs-trained, fed forecast": county["m1"]["D_mismatch"]["pr_auc"],
        "Climatology (county × month)": county["m1"]["baselines"]["climatology"]["pr_auc"],
        "Persistence (previous day)": county["m1"]["baselines"]["persistence"]["pr_auc"],
    }
    for label, value in expected.items():
        assert _row(m1, label)[1] == f"{value:.3f}"
    m4 = _row(_section(text, "## Circuit models"), report.CIRCUIT_LABELS["M4"])
    assert m4[2] == f"{circuit['models']['M4']['pr_auc']:.3f}"
    assert "Calibration passed | yes" in text
    assert RERUN_R2 not in text
    hours = county["m2"]["customer_hours"]["B_day_ahead"]
    assert f"| {hours['r2']:,.3f} | {hours['r2_log1p']:,.3f} |" in _section(text, "### M2")

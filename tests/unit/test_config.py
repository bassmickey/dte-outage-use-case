from pathlib import Path

import pytest

from outage.config import (
    DEFAULT_SETTINGS,
    ConfigError,
    deep_merge,
    load_config,
    parse_list,
    parse_years,
    setup_logging,
)

pytestmark = pytest.mark.unit


def test_default_config_loads_and_resolves_root_to_repo():
    # Arrange
    expected_root = DEFAULT_SETTINGS.parent.parent.resolve()
    # Act
    cfg = load_config()
    # Assert
    assert cfg.root == expected_root
    assert cfg.processed == expected_root / "data" / "processed"
    assert cfg.get("years.test") == [2024, 2025]
    assert cfg.syn("circuits.customers_per_circuit") == 1800
    assert str(cfg.tz) == "America/Detroit"
    assert len(cfg.get("dte.counties")) == 13


def test_get_integer_keys_and_defaults(cfg):
    # Arrange / Act
    name = cfg.get("eaglei.files.2018.name")
    fallback = cfg.get("does.not.exist", 7)
    # Assert
    assert name == "eaglei_outages_2018.csv"
    assert fallback == 7
    with pytest.raises(ConfigError):
        cfg.get("does.not.exist")
    with pytest.raises(ConfigError):
        cfg.syn("nope")


def test_overrides_and_dirs(tmp_path, cfg):
    # Arrange / Act
    cfg.ensure_dirs()
    # Assert
    assert cfg.root == tmp_path.resolve()
    for p in (cfg.raw, cfg.interim, cfg.processed, cfg.app_dir, cfg.models_dir, cfg.logs_dir):
        assert p.is_dir()
    assert cfg.get("tuning.n_trials") == 2


def test_absolute_path_value_is_kept(tmp_path):
    # Arrange
    absolute = tmp_path / "elsewhere"
    # Act
    cfg = load_config(overrides={"paths": {"root": str(tmp_path), "raw": str(absolute)}})
    # Assert
    assert cfg.raw == absolute


def test_missing_settings_file_raises(tmp_path):
    # Arrange
    missing = tmp_path / "nope.yaml"
    # Act / Assert
    with pytest.raises(ConfigError):
        load_config(missing)


def test_non_mapping_yaml_raises(tmp_path):
    # Arrange
    bad = tmp_path / "settings.yaml"
    bad.write_text("- just\n- a list\n", encoding="utf-8")
    # Act / Assert
    with pytest.raises(ConfigError):
        load_config(bad)


def test_missing_synthetic_file_gives_empty_and_overrides_apply(tmp_path: Path):
    # Arrange
    settings = tmp_path / "settings.yaml"
    settings.write_text(
        "synthetic_config: absent.yaml\npaths:\n  root: .\n  raw: r\n", encoding="utf-8"
    )
    # Act
    cfg = load_config(settings, synthetic_overrides={"seed": 3})
    # Assert
    assert cfg.synthetic == {"seed": 3}
    assert cfg.raw == tmp_path.resolve() / "r"


def test_deep_merge_does_not_mutate():
    # Arrange
    base = {"a": {"b": 1, "c": 2}, "d": 1}
    # Act
    out = deep_merge(base, {"a": {"b": 9}, "e": 5})
    # Assert
    assert out == {"a": {"b": 9, "c": 2}, "d": 1, "e": 5}
    assert base["a"]["b"] == 1


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2018-2020", [2018, 2019, 2020]),
        ("2021, 2019", [2019, 2021]),
        ("2020", [2020]),
        ("2018-2019,2022,", [2018, 2019, 2022]),
        (None, []),
        ("", []),
    ],
)
def test_parse_years(text, expected):
    # Arrange / Act
    years = parse_years(text)
    # Assert
    assert years == expected


def test_parse_years_default_and_bad_range():
    # Arrange / Act
    years = parse_years(None, [2025, 2024])
    # Assert
    assert years == [2024, 2025]
    with pytest.raises(ConfigError):
        parse_years("2025-2020")


def test_parse_list():
    # Arrange / Act / Assert
    assert parse_list("DTW, PTK,") == ["DTW", "PTK"]
    assert parse_list(None) is None
    assert parse_list("  ") is None


def test_setup_logging_runs(cfg):
    # Arrange / Act
    setup_logging(cfg)
    setup_logging(None, "debug")
    # Assert
    assert True


def test_load_config_records_the_synthetic_file_it_read(tmp_path) -> None:
    # Arrange
    settings = tmp_path / "settings.yaml"
    settings.write_text("paths: {root: .}\n", encoding="utf-8")
    (tmp_path / "synthetic.yaml").write_text("seed: 3\n", encoding="utf-8")
    # Act
    with_syn = load_config(settings)
    (tmp_path / "synthetic.yaml").unlink()
    without_syn = load_config(settings)
    # Assert
    assert with_syn.synthetic_source == (tmp_path / "synthetic.yaml").resolve()
    assert without_syn.synthetic_source is None

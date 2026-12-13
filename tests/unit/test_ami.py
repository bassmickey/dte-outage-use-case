"""Unit tests for the synthetic AMI helpers: incipient process, daily features, data defects."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from outage.config import Config
from outage.contracts import validate
from outage.synthetic import ami

pytestmark = pytest.mark.unit

N_DAYS, N_CIRCUITS = 400, 300


def _features(cfg: Config, det: bool, windy: bool = False, seed: int = 1) -> dict[str, np.ndarray]:
    shape = (N_DAYS, N_CIRCUITS)
    return ami.generate_features(
        np.random.default_rng(seed),
        cfg.syn("ami"),
        np.full(shape, det),
        np.full(shape, windy),
    )


def test_start_prob_rises_as_health_worsens(cfg: Config) -> None:
    # Arrange
    incipient = cfg.syn("ami.incipient")
    health = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    # Act
    prob = ami.incipient_start_prob(health, incipient)
    # Assert
    assert np.all(np.diff(prob) < 0)  # better health -> lower probability
    assert prob[2] == pytest.approx(incipient["base_daily_prob"])


def test_start_episodes_empirical_rate_follows_health(cfg: Config) -> None:
    # Arrange
    incipient = cfg.syn("ami.incipient")
    n = 400_000
    rng = np.random.default_rng(3)
    rates = {}
    # Act
    for label, health in (("worse", -2.0), ("better", 2.0)):
        p_start = ami.incipient_start_prob(np.full(n, health), incipient)
        remaining = np.zeros(n, dtype=np.int16)
        detectable = np.zeros(n, dtype=bool)
        started = ami.start_episodes(
            rng, remaining, detectable, p_start, incipient["duration_days"], 0.7
        )
        rates[label] = started / n
        lo, hi = incipient["duration_days"]
        assert remaining[remaining > 0].min() >= lo
        assert remaining.max() <= hi
    # Assert
    assert rates["worse"] > 3 * rates["better"]
    expected = ami.incipient_start_prob(np.array([-2.0]), incipient)[0]
    assert rates["worse"] == pytest.approx(expected, rel=0.15)


def test_start_episodes_skips_circuits_already_in_episode_and_sets_detectable() -> None:
    # Arrange
    n = 50_000
    rng = np.random.default_rng(4)
    remaining = np.zeros(n, dtype=np.int16)
    remaining[:1000] = 7  # already in an episode
    detectable = np.zeros(n, dtype=bool)
    # Act
    started = ami.start_episodes(rng, remaining, detectable, np.ones(n), (3, 21), 0.7)
    # Assert
    assert started == n - 1000
    assert (remaining[:1000] == 7).all()  # untouched
    assert detectable[1000:].mean() == pytest.approx(0.7, abs=0.02)
    assert not detectable[:1000].any()


def test_start_episodes_returns_zero_when_nobody_starts() -> None:
    # Arrange
    remaining = np.zeros(10, dtype=np.int16)
    detectable = np.zeros(10, dtype=bool)
    # Act
    started = ami.start_episodes(
        np.random.default_rng(0), remaining, detectable, np.zeros(10), (3, 5), 1.0
    )
    # Assert
    assert started == 0
    assert not remaining.any()


def test_advance_episodes_counts_down_and_a_single_ends_the_episode() -> None:
    # Arrange
    remaining = np.array([0, 1, 5, 5], dtype=np.int16)
    had_single = np.array([False, False, False, True])
    # Act
    ami.advance_episodes(remaining, had_single)
    # Assert
    assert remaining.tolist() == [0, 0, 4, 0]


def test_incipient_effect_raises_every_signal_only_when_detectable(cfg: Config) -> None:
    # Arrange / Act
    healthy = _features(cfg, det=False)
    faulty = _features(cfg, det=True)
    # Assert
    for name in (
        "momentary_count",
        "sag_count",
        "last_gasp_restore_pairs",
        "voltage_std_pu",
        "incipient_signature_count",
    ):
        assert faulty[name].mean() > healthy[name].mean(), name
    base = cfg.syn("ami.baseline")
    effect = cfg.syn("ami.incipient_effect")
    assert healthy["momentary_count"].mean() == pytest.approx(base["momentary_rate"], rel=0.1)
    assert faulty["momentary_count"].mean() == pytest.approx(
        base["momentary_rate"] + effect["momentary_rate"], rel=0.05
    )
    assert healthy["incipient_signature_count"].mean() == pytest.approx(
        cfg.syn("ami.false_alarm_rate"), rel=0.15
    )
    assert faulty["incipient_signature_count"].mean() == pytest.approx(
        effect["signature_rate"] + cfg.syn("ami.false_alarm_rate"), rel=0.05
    )


def test_windy_days_raise_sag_counts_by_the_configured_multiplier(cfg: Config) -> None:
    # Arrange / Act
    calm = _features(cfg, det=False, windy=False)
    windy = _features(cfg, det=False, windy=True)
    # Assert
    ratio = windy["sag_count"].mean() / calm["sag_count"].mean()
    assert ratio == pytest.approx(cfg.syn("ami.baseline.windy_sag_multiplier"), rel=0.1)


def test_feature_values_are_float32_non_negative_and_reporting_is_a_share(cfg: Config) -> None:
    # Arrange / Act
    values = _features(cfg, det=True)
    # Assert
    assert set(values) == set(ami.AMI_VALUE_COLUMNS)
    for arr in values.values():
        assert arr.dtype == np.float32
        assert arr.min() >= 0
    assert values["pct_meters_reporting"].max() <= 1.0
    expected = float(cfg.syn("ami.pct_meters_reporting.mean"))  # clipped at 1, so a bit lower
    assert values["pct_meters_reporting"].mean() == pytest.approx(expected, abs=0.002)


def test_optional_config_overrides_replace_module_defaults(cfg: Config) -> None:
    # Arrange
    custom = dict(cfg.syn("ami"))
    custom["pct_meters_reporting"] = {"mean": 0.5, "sd": 0.01}
    custom["voltage_std_noise_pu"] = 0.0
    shape = (50, 50)
    # Act
    values = ami.generate_features(
        np.random.default_rng(0), custom, np.zeros(shape, dtype=bool), np.zeros(shape, dtype=bool)
    )
    # Assert
    assert values["pct_meters_reporting"].mean() == pytest.approx(0.5, abs=0.01)
    assert np.allclose(values["voltage_std_pu"], cfg.syn("ami.baseline.voltage_std_pu"))


def _quality(cfg: Config, missing: float | None = None, stuck: float | None = None):
    values = _features(cfg, det=True)
    return values, *ami.apply_data_quality(
        np.random.default_rng(9),
        values,
        cfg.syn("ami.missing_meter_day_rate") if missing is None else missing,
        cfg.syn("ami.stuck_reading_rate") if stuck is None else stuck,
    )


def test_missing_meter_days_are_all_nan_at_the_configured_rate(cfg: Config) -> None:
    # Arrange / Act
    _values, out, _stuck, missing = _quality(cfg)
    # Assert
    assert missing.mean() == pytest.approx(cfg.syn("ami.missing_meter_day_rate"), rel=0.1)
    for name, arr in out.items():
        assert np.isnan(arr[missing]).all(), name
        assert not np.isnan(arr[~missing]).any(), name  # no other NaN anywhere


def test_stuck_runs_repeat_the_previous_day_and_last_two_to_five_days(cfg: Config) -> None:
    # Arrange / Act
    values, out, stuck, missing = _quality(cfg, missing=0.0, stuck=0.01)
    # Assert
    assert stuck.any()
    assert not stuck[0].any()  # nothing to repeat on day 0
    d_idx, c_idx = np.nonzero(stuck)
    for name, arr in out.items():
        assert np.array_equal(arr[d_idx, c_idx], arr[d_idx - 1, c_idx]), name
    assert not missing.any()
    # run lengths: every run that does not touch the end of the series is >= 2 days
    lengths = []
    for c in range(N_CIRCUITS):
        run = 0
        for d in range(N_DAYS):
            if stuck[d, c]:
                run += 1
            elif run:
                lengths.append(run)
                run = 0
    assert min(lengths) >= 2
    assert max(lengths) <= 10  # two back-to-back runs at most with this rate
    # a stuck day equals the last unstuck reading, i.e. the raw value from before the run
    first_stuck = stuck & ~np.vstack([np.zeros((1, N_CIRCUITS), bool), stuck[:-1]])
    f_d, f_c = np.nonzero(first_stuck)
    assert np.array_equal(out["sag_count"][f_d, f_c], values["sag_count"][f_d - 1, f_c])


def test_zero_defect_rates_leave_values_unchanged(cfg: Config) -> None:
    # Arrange / Act
    values, out, stuck, missing = _quality(cfg, missing=0.0, stuck=0.0)
    # Assert
    assert not stuck.any()
    assert not missing.any()
    for name in values:
        assert np.array_equal(values[name], out[name])


def test_ami_table_is_contract_valid_circuit_major_and_ordered_by_date(cfg: Config) -> None:
    # Arrange
    days = pd.date_range("2024-01-01", periods=5, freq="D")
    ids = np.array(["C1", "C2", "C3"], dtype=object)
    values = {name: np.arange(15, dtype=np.float32).reshape(5, 3) for name in ami.AMI_VALUE_COLUMNS}
    # Act
    table = ami.ami_table(ids, days, values)
    # Assert
    validate(table, "ami_daily")
    assert len(table) == 15
    assert table["circuit_id"].tolist()[:6] == ["C1"] * 5 + ["C2"]
    assert table["date"].iloc[:5].tolist() == list(days)
    assert table["momentary_count"].iloc[:5].tolist() == [0, 3, 6, 9, 12]

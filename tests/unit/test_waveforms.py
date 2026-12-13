"""Unit tests for the SYNTHETIC point-on-wave generator (offline)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from outage.config import Config
from outage.synthetic import waveforms as wv

pytestmark = pytest.mark.unit

NOMINAL_RMS = 1.0 / np.sqrt(2.0)


def _sine(cfg: Config, extra: float = 0.0, order: int = 3) -> np.ndarray:
    """Pure 60 Hz sine (peak 1 pu) plus an optional harmonic of relative amplitude ``extra``."""
    t = wv.time_axis(cfg.syn("waveforms"))
    theta = 2.0 * np.pi * 60.0 * t
    return np.sin(theta) + extra * np.sin(order * theta)


def test_samples_per_cycle_is_128(cfg):
    # Arrange
    wf = cfg.syn("waveforms")

    # Act
    spc = wv.samples_per_cycle(wf)
    t = wv.time_axis(wf)

    # Assert
    assert spc == 128
    assert len(t) == 12 * 128
    assert t[1] - t[0] == pytest.approx(1.0 / 7680.0)


def test_pure_sine_has_nominal_rms_and_no_thd(cfg):
    # Arrange
    x = _sine(cfg)
    sample_rate = float(cfg.syn("waveforms.sample_rate_hz"))

    # Act
    value = wv.rms(x)
    thd = wv.thd_percent(x, sample_rate)

    # Assert
    assert value == pytest.approx(NOMINAL_RMS, rel=1e-6)
    assert thd < 0.1


def test_sine_with_ten_percent_third_harmonic_gives_ten_percent_thd(cfg):
    # Arrange
    x = _sine(cfg, extra=0.10, order=3)
    sample_rate = float(cfg.syn("waveforms.sample_rate_hz"))

    # Act
    thd = wv.thd_percent(x, sample_rate)

    # Assert
    assert thd == pytest.approx(10.0, abs=0.05)


def test_thd_of_zero_signal_is_zero(cfg):
    # Arrange
    x = np.zeros(wv.time_axis(cfg.syn("waveforms")).shape)
    sample_rate = float(cfg.syn("waveforms.sample_rate_hz"))

    # Act
    thd = wv.thd_percent(x, sample_rate)

    # Assert
    assert thd == 0.0


def test_rms_per_cycle_drops_partial_trailing_cycle():
    # Arrange
    x = np.ones(1000)  # 7 complete cycles of 128 samples plus 104 extra samples

    # Act
    per_cycle = wv.rms_per_cycle(x, 128)

    # Assert
    assert per_cycle.shape == (7,)
    assert np.allclose(per_cycle, 1.0)


def test_normal_wave_has_small_thd_and_bounded_noise(cfg):
    # Arrange
    wf = cfg.syn("waveforms")
    t = wv.time_axis(wf)
    rng = np.random.default_rng(1)

    # Act
    x = wv.normal_wave(t, rng)
    thd = wv.thd_percent(x, float(wf["sample_rate_hz"]))
    noise = x - np.sin(2.0 * np.pi * 60.0 * t) - 0.010 * np.sin(5 * 2 * np.pi * 60.0 * t)
    noise -= 0.006 * np.sin(7 * 2 * np.pi * 60.0 * t)

    # Assert
    assert 0.5 < thd < 3.0
    assert np.max(np.abs(noise)) <= 0.005 + 1e-12


def test_sag_depth_matches_configured_depth(cfg):
    # Arrange
    wf = cfg.syn("waveforms")
    t = wv.time_axis(wf)
    depth = float(wf["sag_depth_pu"])
    rng = np.random.default_rng(2)

    # Act
    x = wv.sag_wave(t, rng, depth)
    value = wv.sag_depth(x, wv.samples_per_cycle(wf))

    # Assert
    assert value == pytest.approx(depth, abs=0.05)


def test_normal_wave_has_no_sag_depth(cfg):
    # Arrange
    wf = cfg.syn("waveforms")
    t = wv.time_axis(wf)
    rng = np.random.default_rng(3)

    # Act
    value = wv.sag_depth(wv.normal_wave(t, rng), wv.samples_per_cycle(wf))

    # Assert
    assert value < 0.01


def test_four_cycle_sag_lasts_about_66_7_ms(cfg):
    # Arrange
    wf = cfg.syn("waveforms")
    t = wv.time_axis(wf)
    rng = np.random.default_rng(4)
    x = wv.sag_wave(t, rng, float(wf["sag_depth_pu"]), duration_cycles=4)
    cycle_ms = 1000.0 / 60.0

    # Act
    duration = wv.event_duration_ms(x, wv.samples_per_cycle(wf), float(wf["sample_rate_hz"]))

    # Assert
    assert duration == pytest.approx(4 * cycle_ms, abs=cycle_ms)


def test_fault_is_deeper_than_sag(cfg):
    # Arrange
    wf = cfg.syn("waveforms")
    t = wv.time_axis(wf)
    spc = wv.samples_per_cycle(wf)
    rng = np.random.default_rng(5)
    sag = wv.sag_wave(t, rng, float(wf["sag_depth_pu"]))
    fault = wv.fault_wave(t, rng, float(wf["fault_depth_pu"]))

    # Act
    sag_value = wv.sag_depth(sag, spc)
    fault_value = wv.sag_depth(fault, spc)

    # Assert
    assert fault_value > sag_value
    assert fault_value > 0.5


def test_incipient_arc_keeps_rms_nominal_but_raises_thd(cfg):
    # Arrange
    wf = cfg.syn("waveforms")
    t = wv.time_axis(wf)
    sample_rate = float(wf["sample_rate_hz"])
    spike = float(wf["arc_spike_pu"])
    normal = wv.normal_wave(t, np.random.default_rng(6))
    arc = wv.incipient_arc_wave(t, np.random.default_rng(6), spike)

    # Act
    rms_ratio = wv.rms(arc) / NOMINAL_RMS
    thd_normal = wv.thd_percent(normal, sample_rate)
    thd_arc = wv.thd_percent(arc, sample_rate)

    # Assert
    assert abs(rms_ratio - 1.0) < 0.05
    assert thd_arc > thd_normal


def test_generate_library_has_expected_tables(cfg):
    # Arrange
    n_per_kind = 3

    # Act
    waves, metrics = wv.generate_library(cfg, n_per_kind=n_per_kind)

    # Assert
    assert list(waves.columns) == [
        "snippet_id",
        "kind",
        "sample",
        "t_ms",
        "voltage_pu",
        "voltage_v",
    ]
    assert list(metrics.columns) == [
        "snippet_id",
        "kind",
        "rms_pu",
        "sag_depth_pu",
        "duration_ms",
        "thd_pct",
        "label",
    ]
    assert set(metrics["kind"]) == set(wv.KINDS)
    assert len(metrics) == 4 * n_per_kind
    assert set(metrics["label"]) == {"synthetic"}
    assert "incipient_arc_02" in set(metrics["snippet_id"])
    assert len(waves) == len(metrics) * 12 * 128
    assert waves["voltage_pu"].dtype == np.float32
    assert waves["voltage_v"].dtype == np.float32


def test_voltage_volts_use_nominal_rms_times_root_two(cfg):
    # Arrange
    waves, _ = wv.generate_library(cfg, n_per_kind=1)
    row = waves.iloc[100]
    scale = cfg.syn("waveforms.nominal_v_rms") * np.sqrt(2.0)

    # Act
    ratio = float(row["voltage_v"]) / float(row["voltage_pu"])

    # Assert
    assert ratio == pytest.approx(scale, rel=1e-5)


def test_generate_library_is_deterministic(cfg):
    # Arrange
    first = wv.generate_library(cfg)

    # Act
    second = wv.generate_library(cfg)

    # Assert
    pd.testing.assert_frame_equal(first[0], second[0])
    pd.testing.assert_frame_equal(first[1], second[1])


def test_run_writes_both_tables_then_skips(cfg, monkeypatch):
    # Arrange
    calls: list[str] = []
    real_write = wv.write_table

    def spy(df, path, *args, **kwargs):
        calls.append(str(path))
        return real_write(df, path, *args, **kwargs)

    # Act
    first = wv.run(cfg)
    wave_path = cfg.processed / "waveforms.parquet"
    metric_path = cfg.processed / "waveform_metrics.parquet"
    monkeypatch.setattr(wv, "write_table", spy)
    second = wv.run(cfg)

    # Assert
    assert first == {"snippets": 12}
    assert wave_path.is_file()
    assert metric_path.is_file()
    assert len(pd.read_parquet(metric_path)) == 12
    assert second == {"snippets": 12}
    assert calls == []

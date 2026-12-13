"""SYNTHETIC point-on-wave snippets for illustration.

Nothing here is a DTE measurement. The snippets are generated from the ``waveforms:`` block of
``config/synthetic.yaml`` to show what a normal waveform, a voltage sag, an incipient arc and a
fault look like at the sample level, and to exercise the RMS, sag, duration and THD metrics.

Units: voltages are per-unit of the nominal PEAK voltage. ``voltage_v`` converts with
``nominal_v_rms * sqrt(2)``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from outage.config import Config
from outage.contracts import write_table

KINDS = ("normal", "sag", "incipient_arc", "fault")
LABEL = "synthetic"
NOMINAL_HZ = 60.0
NOMINAL_RMS_PU = 1.0 / np.sqrt(2.0)
NOISE_PU = 0.005  # random noise, at most 0.5 % of the nominal peak
HARMONICS_PU = {5: 0.010, 7: 0.006}  # small 5th and 7th: THD about 1.2 %
MAX_HARMONIC = 25
SAG_START_CYCLE = 3
SAG_CYCLES = 4
FAULT_START_CYCLE = 3
FAULT_CYCLES = 3
FAULT_DC_FRACTION = 0.5  # DC offset at fault onset, as a fraction of the depth; decays in 1 cycle
ARC_BURST_CYCLES = (3, 6)  # number of cycles with an arc burst is drawn from [3, 6)
ARC_WIDTH_S = (0.5e-3, 1.0e-3)  # each burst lasts 0.5 to 1 ms
ARC_JITTER_S = 0.5e-3  # bursts sit within half a millisecond of a voltage peak
_EPS = 1e-9


def samples_per_cycle(cfg_wf: Mapping[str, Any]) -> int:
    """Samples in one nominal cycle (128 at 7,680 Hz and 60 Hz)."""
    return round(float(cfg_wf["sample_rate_hz"]) / float(cfg_wf["nominal_hz"]))


def time_axis(cfg_wf: Mapping[str, Any]) -> np.ndarray:
    """Time in seconds for ``cycles`` whole nominal cycles."""
    n = int(cfg_wf["cycles"]) * samples_per_cycle(cfg_wf)
    return np.arange(n, dtype=float) / float(cfg_wf["sample_rate_hz"])


def _cycle_pos(t: np.ndarray, hz: float) -> np.ndarray:
    """Position of each sample in nominal cycles from t = 0 (zero crossings are integers)."""
    return t * hz


def _window(t: np.ndarray, hz: float, start_cycle: float, n_cycles: float) -> np.ndarray:
    """Boolean mask for samples in [start_cycle, start_cycle + n_cycles) cycles."""
    pos = _cycle_pos(t, hz)
    return (pos >= start_cycle - _EPS) & (pos < start_cycle + n_cycles - _EPS)


def normal_wave(t: np.ndarray, rng: np.random.Generator, *, hz: float = NOMINAL_HZ) -> np.ndarray:
    """Clean sine (peak 1 pu) with a small 5th/7th harmonic and tiny random noise."""
    theta = 2.0 * np.pi * hz * t
    x = np.sin(theta)
    for order, amp in HARMONICS_PU.items():
        x = x + amp * np.sin(order * theta)
    return x + rng.uniform(-NOISE_PU, NOISE_PU, size=t.shape)


def sag_wave(
    t: np.ndarray,
    rng: np.random.Generator,
    depth_pu: float,
    start_cycle: float = SAG_START_CYCLE,
    duration_cycles: float = SAG_CYCLES,
    *,
    hz: float = NOMINAL_HZ,
) -> np.ndarray:
    """Normal wave whose amplitude drops by ``depth_pu`` for a whole number of cycles.

    The envelope switches at zero crossings, so the edges add no transient of their own.
    The RMS during the window is (1 - depth_pu) times nominal.
    """
    env = np.where(_window(t, hz, start_cycle, duration_cycles), 1.0 - depth_pu, 1.0)
    return env * normal_wave(t, rng, hz=hz)


def incipient_arc_wave(
    t: np.ndarray, rng: np.random.Generator, spike_pu: float, *, hz: float = NOMINAL_HZ
) -> np.ndarray:
    """Normal wave plus brief sub-cycle spikes next to the voltage peaks in a few random cycles.

    Each burst lasts 0.5 to 1 ms and carries the sign of the peak it sits on. The bursts add
    harmonic distortion while the RMS stays close to nominal.
    """
    x = normal_wave(t, rng, hz=hz)
    dt = t[1] - t[0]
    n_cycles = round((t[-1] + dt) * hz)
    n_bursts = int(rng.integers(*ARC_BURST_CYCLES))
    cycles = rng.choice(n_cycles, size=n_bursts, replace=False)
    for cycle in cycles:
        for peak in (0, 1):  # 0: positive peak (phase 1/4), 1: negative peak (phase 3/4)
            sign = 1.0 - 2.0 * peak
            centre = (cycle + 0.25 + 0.5 * peak) / hz + rng.uniform(-ARC_JITTER_S, ARC_JITTER_S)
            width = rng.uniform(*ARC_WIDTH_S)
            inside = np.abs(t - centre) < width / 2.0
            bump = np.sin(np.pi * (t - centre + width / 2.0) / width)
            x = x + np.where(inside, sign * spike_pu * bump, 0.0)
    return x


def fault_wave(
    t: np.ndarray, rng: np.random.Generator, depth_pu: float, *, hz: float = NOMINAL_HZ
) -> np.ndarray:
    """Deep sag with a decaying DC-offset transient at onset, then recovery to nominal."""
    env = np.where(_window(t, hz, FAULT_START_CYCLE, FAULT_CYCLES), 1.0 - depth_pu, 1.0)
    after_onset = _cycle_pos(t, hz) >= FAULT_START_CYCLE - _EPS
    decay = np.exp(-(t - FAULT_START_CYCLE / hz) * hz)  # one-cycle time constant
    sign = rng.choice([-1.0, 1.0])
    dc = np.where(after_onset, sign * FAULT_DC_FRACTION * depth_pu * decay, 0.0)
    return env * normal_wave(t, rng, hz=hz) + dc


def rms(x: np.ndarray) -> float:
    """Root-mean-square of the whole snippet, in per-unit."""
    return float(np.sqrt(np.mean(np.square(x))))


def rms_per_cycle(x: np.ndarray, samples_per_cycle: int) -> np.ndarray:
    """RMS of each complete nominal cycle; a trailing partial cycle is dropped."""
    n = len(x) // samples_per_cycle
    cycles = np.reshape(x[: n * samples_per_cycle], (n, samples_per_cycle))
    return np.sqrt(np.mean(np.square(cycles), axis=1))


def sag_depth(x: np.ndarray, samples_per_cycle: int) -> float:
    """1 - (lowest cycle RMS) / nominal RMS, floored at zero."""
    lowest = float(rms_per_cycle(x, samples_per_cycle).min())
    return max(0.0, 1.0 - lowest / NOMINAL_RMS_PU)


def event_duration_ms(
    x: np.ndarray, samples_per_cycle: int, sample_rate: float, threshold: float = 0.9
) -> float:
    """Time, in ms, during which cycle RMS is below ``threshold`` times nominal RMS."""
    below = rms_per_cycle(x, samples_per_cycle) < threshold * NOMINAL_RMS_PU
    return float(np.count_nonzero(below)) * samples_per_cycle / sample_rate * 1000.0


def thd_percent(x: np.ndarray, sample_rate: float, fundamental: float = NOMINAL_HZ) -> float:
    """Total harmonic distortion in percent, harmonics 2 to 25 of ``fundamental``.

    The snippet holds a whole number of cycles, so the FFT bins fall exactly on the
    harmonics and no window is needed.
    """
    n = len(x)
    spectrum = np.abs(np.fft.rfft(x)) * 2.0 / n
    fund = spectrum[int(round(fundamental * n / sample_rate))]
    if fund <= 0.0:
        return 0.0
    orders = np.arange(2, MAX_HARMONIC + 1)
    bins = np.round(orders * fundamental * n / sample_rate).astype(int)
    bins = bins[bins < len(spectrum)]
    return float(100.0 * np.sqrt(np.sum(np.square(spectrum[bins]))) / fund)


def generate_library(cfg: Config, n_per_kind: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the synthetic snippet library. Returns (long waveform table, metrics table)."""
    wf = cfg.syn("waveforms")
    rng = np.random.default_rng(cfg.syn("seed") + 7)
    hz = float(wf["nominal_hz"])
    spc = samples_per_cycle(wf)
    sample_rate = float(wf["sample_rate_hz"])
    peak_v = float(wf["nominal_v_rms"]) * np.sqrt(2.0)
    t = time_axis(wf)
    t_ms = t * 1000.0
    makers = {
        "normal": lambda: normal_wave(t, rng, hz=hz),
        "sag": lambda: sag_wave(t, rng, float(wf["sag_depth_pu"]), hz=hz),
        "incipient_arc": lambda: incipient_arc_wave(t, rng, float(wf["arc_spike_pu"]), hz=hz),
        "fault": lambda: fault_wave(t, rng, float(wf["fault_depth_pu"]), hz=hz),
    }
    wave_parts: list[pd.DataFrame] = []
    metric_rows: list[dict[str, Any]] = []
    for kind in KINDS:
        for i in range(1, n_per_kind + 1):
            snippet_id = f"{kind}_{i:02d}"
            x = makers[kind]()
            wave_parts.append(
                pd.DataFrame(
                    {
                        "snippet_id": [snippet_id] * len(t),
                        "kind": [kind] * len(t),
                        "sample": np.arange(len(t), dtype=np.int64),
                        "t_ms": t_ms,
                        "voltage_pu": x.astype(np.float32),
                        "voltage_v": (x * peak_v).astype(np.float32),
                    }
                )
            )
            metric_rows.append(
                {
                    "snippet_id": snippet_id,
                    "kind": kind,
                    "rms_pu": rms(x),
                    "sag_depth_pu": sag_depth(x, spc),
                    "duration_ms": event_duration_ms(x, spc, sample_rate),
                    "thd_pct": thd_percent(x, sample_rate, hz),
                    "label": LABEL,
                }
            )
    waves = pd.concat(wave_parts, ignore_index=True)
    metrics = pd.DataFrame(metric_rows)
    return waves, metrics


def run(cfg: Config) -> dict[str, int]:
    """Write ``waveforms.parquet`` and ``waveform_metrics.parquet`` into the processed folder."""
    wave_path = cfg.processed / "waveforms.parquet"
    metric_path = cfg.processed / "waveform_metrics.parquet"
    if wave_path.exists() and metric_path.exists():
        return {"snippets": len(pd.read_parquet(metric_path))}
    waves, metrics = generate_library(cfg)
    write_table(waves, wave_path)
    write_table(metrics, metric_path)
    return {"snippets": len(metrics)}

"""Synthetic AMI (smart-meter) signals and the incipient-failure process behind them.

SYNTHETIC DATA. Nothing here is measured from a real DTE meter or circuit. The AMI uplift that the
demo shows (circuits with a developing fault look different in AMI data, so the model predicts
singles better with AMI) is DESIGNED INTO THIS GENERATOR and is illustrative only.

How the data is generated (every coefficient lives in config/synthetic.yaml, block ``ami``):

1. Incipient process. Each day a circuit that is not already in an episode starts one with
   probability ``sigmoid(logit(base_daily_prob) + health_coef * health)``; ``health_coef`` is
   negative, so a worse (lower) hidden health score means a higher start probability. A new
   episode lasts a uniform integer number of days in ``duration_days``. The caller (see
   ``singles.py``) ends an episode early when a single occurs on that circuit. Each episode is
   *detectable* with probability ``detectable_fraction``; an undetectable episode still raises the
   single rate but leaves no AMI signature at all.
2. Daily features for circuits with ``has_ami = 1``: ``momentary_count``, ``sag_count`` (windier
   days and detectable episodes raise it), ``last_gasp_restore_pairs``, ``voltage_std_pu``,
   ``incipient_signature_count`` and ``pct_meters_reporting``. Counts are Poisson, voltage spread
   is ``|Normal|``, reporting share is a clipped Normal. ``baseline`` gives the healthy-circuit
   levels, ``incipient_effect`` the extra level while a detectable episode is active, and
   ``false_alarm_rate`` the signature rate on healthy circuits.
3. Data-quality defects, mirroring the client's AMI concerns: ``missing_meter_day_rate`` of
   circuit-days have every AMI value NaN (``pct_meters_reporting`` too), and
   ``stuck_reading_rate`` starts short runs (2-5 days) in which every value repeats the previous
   day's reading exactly. Downstream code must cope with both: NaN rows are real gaps (impute or
   mask, never read as zero), and a run of identical rows carries no new information.

Constants not in synthetic.yaml can be overridden by optional keys ``ami.voltage_std_noise_pu``,
``ami.pct_meters_reporting: {mean, sd}`` and ``ami.stuck_run_days``; the defaults below apply
otherwise. All draws use a numpy ``Generator`` passed in by the caller, so output is deterministic.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

VOLTAGE_STD_NOISE_PU = 0.002
PCT_REPORTING_MEAN = 0.985
PCT_REPORTING_SD = 0.01
STUCK_RUN_DAYS = (2, 5)

AMI_VALUE_COLUMNS = (
    "momentary_count",
    "sag_count",
    "last_gasp_restore_pairs",
    "voltage_std_pu",
    "incipient_signature_count",
    "pct_meters_reporting",
)


def incipient_start_prob(health: np.ndarray, incipient_cfg: Mapping[str, Any]) -> np.ndarray:
    """Daily probability that an episode starts: ``sigmoid(logit(base) + health_coef * health)``."""
    base = float(incipient_cfg["base_daily_prob"])
    coef = float(incipient_cfg["health_coef"])
    logit = np.log(base / (1.0 - base)) + coef * np.asarray(health, dtype=float)
    return 1.0 / (1.0 + np.exp(-logit))


def start_episodes(
    rng: np.random.Generator,
    remaining: np.ndarray,
    detectable: np.ndarray,
    p_start: np.ndarray,
    duration_days: Sequence[int],
    detectable_fraction: float,
) -> int:
    """Start new episodes on circuits not already in one; mutates ``remaining``/``detectable``.

    ``remaining`` is the number of episode days left (0 = no episode). Returns how many started.
    Draws the same number of random values every day (one start, duration and detectability
    draw per circuit), so a replayed seed stays aligned however many episodes are running.
    """
    lo, hi = int(duration_days[0]), int(duration_days[1])
    start_draw = rng.random(remaining.size)
    duration_draw = rng.integers(lo, hi + 1, size=remaining.size)
    detect_draw = rng.random(remaining.size) < detectable_fraction
    starts = (remaining == 0) & (start_draw < p_start)
    remaining[starts] = duration_draw[starts]
    detectable[starts] = detect_draw[starts]
    return int(starts.sum())


def advance_episodes(remaining: np.ndarray, had_single: np.ndarray) -> None:
    """End of day: burn one episode day; an episode that saw a single ends immediately."""
    np.subtract(remaining, 1, out=remaining, where=remaining > 0)
    remaining[np.asarray(had_single, dtype=bool)] = 0


def generate_features(
    rng: np.random.Generator,
    ami_cfg: Mapping[str, Any],
    detectable_incipient: np.ndarray,
    windy: np.ndarray,
) -> dict[str, np.ndarray]:
    """Clean daily AMI features, shape ``(n_days, n_circuits)`` float32, before data defects.

    ``detectable_incipient`` is True on days a *detectable* episode is active; ``windy`` is True on
    days with at least one hour of 40+ mph gusts (observed, at the circuit's county).
    """
    base = ami_cfg["baseline"]
    effect = ami_cfg["incipient_effect"]
    det = np.asarray(detectable_incipient, dtype=float)
    shape = det.shape
    sag_base = float(base["sag_rate"]) * np.where(windy, float(base["windy_sag_multiplier"]), 1.0)
    volt_noise = float(ami_cfg.get("voltage_std_noise_pu", VOLTAGE_STD_NOISE_PU))
    pct_cfg = ami_cfg.get("pct_meters_reporting", {})
    pct_mean = float(pct_cfg.get("mean", PCT_REPORTING_MEAN))
    pct_sd = float(pct_cfg.get("sd", PCT_REPORTING_SD))

    out = {
        "momentary_count": rng.poisson(
            float(base["momentary_rate"]) + det * effect["momentary_rate"]
        ),
        "sag_count": rng.poisson(sag_base + det * effect["sag_rate"]),
        "last_gasp_restore_pairs": rng.poisson(
            float(base["last_gasp_rate"]) + det * effect["last_gasp_rate"]
        ),
        "voltage_std_pu": np.abs(
            rng.normal(float(base["voltage_std_pu"]) + det * effect["voltage_std_pu"], volt_noise)
        ),
        "incipient_signature_count": rng.poisson(
            det * float(effect["signature_rate"]) + float(ami_cfg["false_alarm_rate"])
        ),
        "pct_meters_reporting": np.clip(rng.normal(pct_mean, pct_sd, size=shape), 0.0, 1.0),
    }
    return {name: np.asarray(values, dtype=np.float32) for name, values in out.items()}


def apply_data_quality(
    rng: np.random.Generator,
    values: Mapping[str, np.ndarray],
    missing_rate: float,
    stuck_rate: float,
    stuck_run_days: Sequence[int] = STUCK_RUN_DAYS,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Add stuck-reading runs, then missing meter-days. Returns ``(values, stuck, missing)``.

    A stuck run starts on a random circuit-day (never day 0), lasts a uniform integer number of
    days in ``stuck_run_days`` and repeats the reading of the day before the run for every column.
    A missing circuit-day sets every column to NaN (applied last, so it overrides a stuck day).
    """
    first = next(iter(values.values()))
    n_days, n_circuits = first.shape
    lo, hi = int(stuck_run_days[0]), int(stuck_run_days[1])

    starts = rng.random(first.shape) < stuck_rate
    starts[0, :] = False
    d_idx, c_idx = np.nonzero(starts)
    lengths = rng.integers(lo, hi + 1, size=d_idx.size)
    stuck = np.zeros(first.shape, dtype=bool)
    for offset in range(hi):
        sel = lengths > offset
        rows = d_idx[sel] + offset
        keep = rows < n_days
        stuck[rows[keep], c_idx[sel][keep]] = True

    # Forward-fill: a stuck day takes the value of the last day that was not stuck.
    source_row = np.where(~stuck, np.arange(n_days)[:, None], 0)
    source_row = np.maximum.accumulate(source_row, axis=0)
    missing = rng.random(first.shape) < missing_rate

    out: dict[str, np.ndarray] = {}
    for name, arr in values.items():
        filled = np.take_along_axis(arr, source_row, axis=0)
        filled[missing] = np.nan
        out[name] = filled
    return out, stuck, missing


def ami_table(
    circuit_ids: np.ndarray, days: pd.DatetimeIndex, values: Mapping[str, np.ndarray]
) -> pd.DataFrame:
    """Long ``ami_daily`` frame (circuit-major, then date) from ``(n_days, n_circuits)`` arrays."""
    n_days = len(days)
    n_circuits = len(circuit_ids)
    frame = pd.DataFrame(
        {
            "circuit_id": pd.Series(
                np.repeat(np.asarray(circuit_ids, dtype=object), n_days)
            ).astype("str"),
            "date": pd.DatetimeIndex(np.tile(days.to_numpy(), n_circuits)),
        }
    )
    for name in AMI_VALUE_COLUMNS:
        frame[name] = np.ascontiguousarray(values[name].T).ravel()
    return frame

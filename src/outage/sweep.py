"""Crew sweep recommendation (IMPLEMENTATION_PLAN section 8.1).

Steps: work areas from M1 county storm predictions -> high-risk circuits within a radius of
those work areas -> ranked sweep list -> avoided return trips -> 2024-2025 backtest against
actual singles (M4 vs M5).

Circuit locations, circuit risks and singles come from the SYNTHETIC circuit layer and are
illustrative. County storm predictions (M1) use real EAGLE-I / NOAA based data. The cost per
return truck roll is a user input; the configured default is a placeholder, not DTE's cost.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from outage.config import Config
from outage.contracts import read_table, write_table

EARTH_RADIUS_MI = 3958.8
DEFAULT_SCENARIO = "B_day_ahead"
WORK_COLUMNS = ["circuit_id", "lat", "lon", "county_fips"]
PRED_COLUMNS = ["circuit_id", "risk", "driver_1", "driver_2", "driver_3"]
SWEEP_COLUMNS = [
    "rank",
    "circuit_id",
    "county_fips",
    "risk",
    "distance_mi",
    "driver_1",
    "driver_2",
    "driver_3",
    "expected_singles",
]
DAILY_COLUMNS = [
    "model",
    "date",
    "n_swept",
    "n_work_points",
    "singles",
    "captured",
    "hidden_singles",
    "hidden_captured",
]


def haversine_miles(lat1: Any, lon1: Any, lat2: Any, lon2: Any) -> np.ndarray:
    """Great-circle distance in miles between points given in degrees. Vectorized."""
    lat1_r, lon1_r, lat2_r, lon2_r = (
        np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2)
    )
    a = (
        np.sin((lat2_r - lat1_r) / 2) ** 2
        + np.cos(lat1_r) * np.cos(lat2_r) * np.sin((lon2_r - lon1_r) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_MI * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def work_areas(
    county_pred_day: pd.DataFrame, circuits: pd.DataFrame, storm_threshold: float
) -> pd.DataFrame:
    """Circuits in counties where M1 predicts a storm event on this day.

    A county is a work area when its M1 ``p_outage`` is at or above ``storm_threshold``.
    Returns those circuits as work points with columns circuit_id, lat, lon, county_fips.
    """
    storm = county_pred_day.loc[county_pred_day["p_outage"] >= storm_threshold, "county_fips"]
    in_area = circuits["county_fips"].isin(set(storm))
    return circuits.loc[in_area, WORK_COLUMNS].reset_index(drop=True)


def distance_to_work(circuits: pd.DataFrame, work_points: pd.DataFrame) -> pd.Series:
    """Miles from each circuit to its nearest work point.

    A circuit in a work-area county is 0 miles away. With no work points at all, every
    distance is ``inf`` so nothing is swept.
    """
    if work_points.empty:
        return pd.Series(np.inf, index=circuits.index, name="distance_mi")
    dist = haversine_miles(
        circuits["lat"].to_numpy()[:, None],
        circuits["lon"].to_numpy()[:, None],
        work_points["lat"].to_numpy()[None, :],
        work_points["lon"].to_numpy()[None, :],
    ).min(axis=1)
    inside = circuits["county_fips"].isin(set(work_points["county_fips"])).to_numpy()
    return pd.Series(np.where(inside, 0.0, dist), index=circuits.index, name="distance_mi")


def sweep_list(
    day_circuit_pred: pd.DataFrame,
    circuits: pd.DataFrame,
    work_points: pd.DataFrame,
    risk_threshold: float,
    radius_miles: float,
) -> pd.DataFrame:
    """Ranked sweep list: circuits with risk >= threshold and distance <= radius.

    Sorted by risk (descending, circuit_id as tie-break). ``expected_singles`` equals ``risk``:
    with at most one single per circuit per day, P(>=1 single) is the expected single count.
    """
    cand = day_circuit_pred[PRED_COLUMNS].merge(
        circuits[["circuit_id", "county_fips", "lat", "lon"]], on="circuit_id", how="inner"
    )
    cand = cand.assign(distance_mi=distance_to_work(cand, work_points).to_numpy())
    keep = cand[(cand["risk"] >= risk_threshold) & (cand["distance_mi"] <= radius_miles)]
    ranked = keep.sort_values(["risk", "circuit_id"], ascending=[False, True]).reset_index(
        drop=True
    )
    ranked.insert(0, "rank", np.arange(1, len(ranked) + 1))
    ranked["expected_singles"] = ranked["risk"].astype(float)
    return ranked[SWEEP_COLUMNS]


def avoided_trips(
    sweep: pd.DataFrame,
    cost_per_truck_roll: float | None = None,
    placeholder_cost: float | None = None,
) -> dict[str, Any]:
    """Estimated return trips avoided by sweeping, and the savings they represent.

    expected_avoided_trips = sum of expected_singles over swept circuits (each single on a
    swept circuit would otherwise need its own return trip). estimated_savings = trips x cost.

    ``cost_per_truck_roll`` is the user's input. When it is None, ``placeholder_cost`` (the
    ``sweep.default_cost_per_truck_roll`` setting) is used and ``cost_is_placeholder`` is True.
    That placeholder is NOT DTE's real cost and must not be presented as one.
    """
    is_placeholder = cost_per_truck_roll is None
    if is_placeholder:
        if placeholder_cost is None:
            raise ValueError("pass cost_per_truck_roll or placeholder_cost")
        cost = float(placeholder_cost)
    else:
        cost = float(cost_per_truck_roll)
    if cost < 0:
        raise ValueError("cost_per_truck_roll must be zero or positive")
    trips = float(sweep["expected_singles"].sum())
    note = (
        "Cost is a PLACEHOLDER, not DTE's real cost. Enter your own figure to change it."
        if is_placeholder
        else "Cost supplied by the user."
    )
    return {
        "circuits_swept": int(len(sweep)),
        "expected_avoided_trips": trips,
        "cost_per_truck_roll": cost,
        "estimated_savings": trips * cost,
        "cost_is_placeholder": is_placeholder,
        "note": note,
    }


def _require(path: Path, step: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run the `{step}` step first")
    return path


def load_inputs(cfg: Config) -> dict[str, pd.DataFrame]:
    """Read the sweep inputs from ``cfg.processed``. Missing files name the writing step."""
    proc = cfg.processed
    return {
        "circuits": read_table(_require(proc / "circuits.parquet", "synth"), "circuits"),
        "singles": read_table(_require(proc / "singles.parquet", "synth"), "singles"),
        "county": pd.read_parquet(_require(proc / "county_predictions.parquet", "train-county")),
        "circuit": pd.read_parquet(_require(proc / "circuit_predictions.parquet", "train-circuit")),
    }


def _thresholds(cfg: Config) -> dict[str, float]:
    risk = float(cfg.get("sweep.risk_threshold"))
    return {
        "risk_threshold": risk,
        "radius_miles": float(cfg.get("sweep.radius_miles")),
        # M1 storm threshold: same as the risk threshold unless sweep.storm_threshold is set.
        "storm_threshold": float(cfg.get("sweep.storm_threshold", risk)),
    }


def _in_years(df: pd.DataFrame, years: list[int]) -> pd.DataFrame:
    return df[pd.to_datetime(df["date"]).dt.year.isin(years)]


def backtest_daily(
    cfg: Config,
    model: str,
    scenario: str = DEFAULT_SCENARIO,
    inputs: dict[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """One row per test day: sweep size, actual singles and how many the sweep covered.

    Days are the union of M1 county days and model circuit days inside ``years.test``.
    Singles are counted only on those days.
    """
    inp = load_inputs(cfg) if inputs is None else inputs
    if model not in set(inp["circuit"]["model"]):
        raise ValueError(f"model {model!r} is not in circuit_predictions")
    thr = _thresholds(cfg)
    test_years = [int(y) for y in cfg.get("years.test")]
    county = _in_years(inp["county"][inp["county"]["scenario"] == scenario], test_years)
    circ = _in_years(inp["circuit"][inp["circuit"]["model"] == model], test_years)
    singles = _in_years(inp["singles"], test_years)
    circuits = inp["circuits"]

    days = pd.DatetimeIndex(pd.concat([county["date"], circ["date"]]).unique()).sort_values()
    county_by_day = dict(tuple(county.groupby("date")))
    circ_by_day = dict(tuple(circ.groupby("date")))
    singles_by_day = dict(tuple(singles.groupby("date")))

    rows = []
    for day in days:
        work = work_areas(
            county_by_day.get(day, county.iloc[0:0]), circuits, thr["storm_threshold"]
        )
        sweep = sweep_list(
            circ_by_day.get(day, circ.iloc[0:0]),
            circuits,
            work,
            thr["risk_threshold"],
            thr["radius_miles"],
        )
        day_singles = singles_by_day.get(day, singles.iloc[0:0])
        swept = day_singles["circuit_id"].isin(sweep["circuit_id"])
        hidden = day_singles["hidden_behind_multiple"].astype(bool)
        rows.append(
            {
                "model": model,
                "date": day,
                "n_swept": int(len(sweep)),
                "n_work_points": int(len(work)),
                "singles": int(len(day_singles)),
                "captured": int(swept.sum()),
                "hidden_singles": int(hidden.sum()),
                "hidden_captured": int((swept & hidden).sum()),
            }
        )
    return pd.DataFrame(rows, columns=DAILY_COLUMNS)


def summarize(daily: pd.DataFrame, scenario: str, thresholds: dict[str, float]) -> dict[str, Any]:
    """Aggregate daily rows. Coverage is sum(captured) / sum(singles), None when no singles."""
    singles = int(daily["singles"].sum())
    captured = int(daily["captured"].sum())
    hidden = int(daily["hidden_singles"].sum())
    hidden_captured = int(daily["hidden_captured"].sum())
    return {
        "scenario": scenario,
        "n_days": int(len(daily)),
        "singles": singles,
        "captured": captured,
        "hidden_singles": hidden,
        "hidden_captured": hidden_captured,
        "coverage_all": captured / singles if singles else None,
        "coverage_hidden": hidden_captured / hidden if hidden else None,
        "avg_circuits_swept": float(daily["n_swept"].mean()) if len(daily) else None,
        "days_with_work": int((daily["n_work_points"] > 0).sum()),
        "thresholds": thresholds,
    }


def backtest(cfg: Config, model: str, scenario: str = DEFAULT_SCENARIO) -> dict[str, Any]:
    """Backtest one circuit model over the test years. See :func:`backtest_daily`."""
    daily = backtest_daily(cfg, model, scenario)
    return summarize(daily, scenario, _thresholds(cfg))


def run(cfg: Config) -> dict[str, Any]:
    """Backtest every model in circuit_predictions; write the JSON summary and the daily table."""
    inputs = load_inputs(cfg)
    summaries: dict[str, dict[str, Any]] = {}
    frames: list[pd.DataFrame] = []
    for model in sorted(str(m) for m in inputs["circuit"]["model"].unique()):
        daily = backtest_daily(cfg, model, DEFAULT_SCENARIO, inputs)
        summaries[model] = summarize(daily, DEFAULT_SCENARIO, _thresholds(cfg))
        frames.append(daily)

    json_path = cfg.models_dir / "sweep_backtest.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")

    daily_all = (
        pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=DAILY_COLUMNS)
    )
    daily_path = write_table(daily_all, cfg.processed / "sweep_daily.parquet")
    return {"models": summaries, "backtest_json": str(json_path), "sweep_daily": str(daily_path)}

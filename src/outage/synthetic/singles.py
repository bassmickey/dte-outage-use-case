"""Synthetic single outages (and the AMI signals tied to them), calibrated to real county totals.

SYNTHETIC DATA. Every circuit-level single, its start time, its customer count, the hidden
incipient-failure episodes and the AMI series are invented with a seeded random generator. Only the
*inputs* are real: observed county weather (``county_features.parquet``, ``obs_county_hourly``), the
EAGLE-I singles proxy per county-day and the EAGLE-I storm events. The AMI uplift is DESIGNED INTO
THE GENERATOR (detectable incipient episodes raise AMI counts and the single rate) and is
illustrative only.

How the data is generated (coefficients in config/synthetic.yaml, blocks ``singles`` and ``ami``),
sequentially over every day from ``start_date`` to ``end_date`` and vectorised over circuits:

1. Incipient process (``ami.py``): worse-health circuits start episodes more often; an episode
   lasts 3-21 days, ends early when a single occurs on the circuit, and is detectable with
   probability ``detectable_fraction``.
2. ``log(rate) = county_offset[county, year] + b_gust*z(max_gust) + b_gust_hrs*z(hours_gust_40) +
   b_rain*z(precip) + b_ice*(freezing_rain_hours > 0) + b_leaf*leaf_on*tree_canopy_pct +
   b_exp*log(length_mi*pct_overhead) + b_health*health + b_incip*w(episode_day) +
   Normal(0, noise_sd)``; singles ~ Poisson(rate). ``w`` ramps from 0 on an episode's first day
   to 1 after ``incipient_ramp_days`` (see :func:`incipient_weight`).
   z() standardises over all DTE county-days.
   Weather is always the circuit county's OBSERVED series; a county-day with no weather record is
   filled (gust and precip with the county-month median, flags with 0) and the share is logged.
3. Calibration: ``county_offset`` is solved per county x year so the expected synthetic total equals
   the real singles proxy summed over that county-year x the DTE share of the county:
   ``offset = log(target / (sum(exp(other terms)) * E[exp(noise)]))`` with ``E[exp(noise)] =
   exp(noise_sd^2 / 2)``. Because incipient episodes depend on singles, the loop simulates with
   the same random numbers each time, rescales each failing cell by ``target / realised`` and,
   once a cell has been seen both under and over its target, interpolates inside that bracket.
   It stops when every county-year is within ``calibration_tolerance`` or the iteration budget
   (``calibration_max_iter``) is used up; the best pass is kept. The expected singles of one
   circuit-day are capped at ``max_daily_rate``, so a single storm day cannot dominate a cell.
   ``models/synthetic_calibration.json``
   records target, realised total, expected total, ratio and offset per county-year plus an overall
   pass flag. Realised totals carry Poisson noise, so county-years with only ~100 singles can miss
   +-10% by chance even when the expectation is exact; the JSON also stores the expected ratio.
4. Each single gets a start time: a local hour weighted ``storm_hour_weight`` when the county's
   hourly gust is at least the first gust threshold (``features.gust_thresholds_mph[0]``) and 1
   otherwise, plus a uniform minute; stored as tz-aware UTC. ``customers_affected`` is geometric,
   clipped to ``[min, max]``. ``hidden_behind_multiple`` = 1 when the county is inside an EAGLE-I
   event (``start_ts <= t <= end_ts``) at that moment.
5. AMI daily features are generated for circuits with ``has_ami = 1`` (see ``ami.py``).

Outputs in ``data/processed``: ``singles.parquet`` (contract "singles" plus ``county_fips``,
``date`` and ``incipient_at_single``), ``ami_daily.parquet`` (contract "ami_daily", every day) and
``incipient_hidden.parquet`` (``circuit_id, date, incipient_active, detectable``). The hidden
columns (``incipient_at_single``, ``incipient_hidden``, ``health``) are ground truth for
evaluation only and must NEVER be model features. ``incipient_hidden.detectable`` is 1 only while
a detectable episode is active.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import poisson as poisson_dist

from outage.config import Config
from outage.contracts import read_table, write_table
from outage.synthetic import ami

logger = logging.getLogger(__name__)

MAX_CALIBRATION_ITERATIONS = 5  # default; override with synthetic.yaml singles.calibration_max_iter
NEG_OFFSET = -30.0  # offset for county-years whose real target is 0: rate is effectively zero
MAX_LOG_RATE = 20.0  # numeric guard against overflow in Poisson draws
AIM_SHARE = 0.5  # cells further than this share of the tolerance off are adjusted again
BRACKET_MARGIN = 0.1  # interpolated offsets stay this share of the bracket away from its ends
HOUR_NS = 3_600_000_000_000
MINUTE_NS = 60_000_000_000
SLOTS = 25  # elapsed-hour slots per local day (23, 24 or 25 hours long)
CHUNK = 200_000
WEATHER_COLS = ("obs_gust_max_mph", "obs_gust40_hrs", "obs_precip_in", "obs_fzra_hrs", "leaf_on")

# name -> (file, CLI step that makes it, contract or None)
_INPUTS: dict[str, tuple[str, str, str | None]] = {
    "circuits": ("circuits.parquet", "synth", "circuits"),
    "condition_hidden": ("condition_hidden.parquet", "synth", "condition_hidden"),
    "county_day": ("county_day.parquet", "build-targets", "county_day"),
    "events": ("events.parquet", "build-targets", "events"),
    "county_features": ("county_features.parquet", "train-county", None),
    "obs_county_hourly": ("obs_county_hourly.parquet", "train-county", None),
}
_OUTPUTS = (
    "singles.parquet",
    "ami_daily.parquet",
    "incipient_hidden.parquet",
    "expected_rate_hidden.parquet",
)
# Day-ahead forecast columns standing in for the observed weather terms of the generator, used
# only for the evaluation-only "generator ceiling" (expected_rate_hidden.rate_dayahead).
FORECAST_COLS = {
    "obs_gust_max_mph": "fc1_gust_max_mph",
    "obs_gust40_hrs": "fc1_gust40_hrs",
    "obs_precip_in": "fc1_precip_in",
    "obs_fzra_hrs": "fc1_ice_in",
}
CALIBRATION_FILE = "synthetic_calibration.json"


@dataclass
class Design:
    """Everything the day-by-day simulation needs, as compact arrays."""

    year_idx: np.ndarray  # (n_days,) index into ``years``
    county_idx: np.ndarray  # (n_circuits,) index into ``counties``
    other: np.ndarray  # (n_days, n_circuits) log-rate terms except offset, incipient and noise
    p_start: np.ndarray  # (n_days, n_circuits) or (n_circuits,) daily episode start probability
    b_incip: float
    noise_sd: float
    duration_days: tuple[int, int]
    detectable_fraction: float
    n_years: int
    n_counties: int
    max_log_rate: float = MAX_LOG_RATE  # log of the most singles a circuit can expect in a day
    incip_ramp_days: int = 0  # days for the incipient boost to reach full strength (0: at once)

    @property
    def group(self) -> np.ndarray:
        """Flat (year, county) cell id of every circuit-day."""
        return (self.year_idx[:, None] * self.n_counties + self.county_idx[None, :]).ravel()


@dataclass
class SimResult:
    """One full simulation pass."""

    counts: np.ndarray  # (n_days, n_circuits) int32 singles
    incipient: np.ndarray  # bool, episode active that day
    detectable: np.ndarray  # bool, active AND detectable
    episode_day: np.ndarray  # int16, day number inside the episode (1-based), 0 when inactive


@dataclass
class Calibration:
    """Outcome of the offset calibration loop."""

    offsets: np.ndarray  # (n_years, n_counties) used by the kept simulation
    sim: SimResult
    realised: np.ndarray
    expected: np.ndarray
    targets: np.ndarray
    deviation: np.ndarray  # |realised / target - 1|
    iterations: int
    passed: bool
    best_iteration: int


@dataclass
class Prepared:
    """Loaded and aligned inputs."""

    circuits: pd.DataFrame
    days: pd.DatetimeIndex
    years: list[int]
    counties: list[str]
    design: Design
    targets: np.ndarray  # (n_years, n_counties) real proxy x DTE share
    gust40_hrs: np.ndarray  # (n_days, n_counties)
    filled_share: float
    inputs: dict[str, pd.DataFrame]
    other_dayahead: np.ndarray | None = None  # ``other`` with day-ahead forecast weather


# --------------------------------------------------------------------------------------------
# inputs
# --------------------------------------------------------------------------------------------


def _input_paths(cfg: Config) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for name, (filename, command, _contract) in _INPUTS.items():
        path = cfg.processed / filename
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing; run `python -m outage {command}` first")
        paths[name] = path
    return paths


def _read_inputs(paths: dict[str, Path]) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for name, path in paths.items():
        contract = _INPUTS[name][2]
        out[name] = read_table(path, contract) if contract else pd.read_parquet(path)
    return out


def _day_ns(values: Any) -> pd.Series:
    return pd.to_datetime(values).dt.normalize().astype("datetime64[ns]")


def fill_weather(
    features: pd.DataFrame,
    counties: list[str],
    days: pd.DatetimeIndex,
    columns: tuple[str, ...] = WEATHER_COLS,
    median_cols: tuple[str, ...] = ("obs_gust_max_mph", "obs_precip_in"),
) -> tuple[dict[str, np.ndarray], float]:
    """Align observed weather to ``days x counties`` and fill gaps.

    Returns ``(arrays, filled_share)`` where each array is ``(n_days, n_counties)``. Gust and
    precipitation gaps take the county-month median (county median, then 0, if a county has no
    data in that month); gust-hour, freezing-rain and leaf-on gaps become 0. ``filled_share`` is
    the share of county-days with at least one missing weather value.
    """
    missing_cols = [c for c in ("county_fips", "date", *columns) if c not in features.columns]
    if missing_cols:
        raise ValueError(f"county_features.parquet lacks columns {missing_cols}")
    frame = features[["county_fips", "date", *columns]].copy()
    frame["date"] = _day_ns(frame["date"])
    frame = frame.drop_duplicates(["county_fips", "date"], keep="last")
    index = pd.MultiIndex.from_product([counties, days], names=["county_fips", "date"])
    grid = frame.set_index(["county_fips", "date"]).reindex(index)
    filled_share = float(grid[list(columns)].isna().any(axis=1).mean())

    county_key = grid.index.get_level_values("county_fips")
    month_key = grid.index.get_level_values("date").month
    for col in median_cols:
        by_month = grid[col].groupby([county_key, month_key]).transform("median")
        by_county = grid[col].groupby(county_key).transform("median")
        grid[col] = grid[col].fillna(by_month).fillna(by_county).fillna(0.0)
    for col in columns:
        if col not in median_cols:
            grid[col] = grid[col].fillna(0.0)
    n_k, n_d = len(counties), len(days)
    arrays = {col: grid[col].to_numpy(dtype=float).reshape(n_k, n_d).T for col in columns}
    return arrays, filled_share


def _zscore(x: np.ndarray, like: np.ndarray | None = None) -> np.ndarray:
    """Standardise ``x`` with the mean and SD of ``like`` (default: of ``x`` itself)."""
    ref = x if like is None else like
    sd = float(ref.std())
    return (x - float(ref.mean())) / (sd if sd > 0 else 1.0)


def condition_grids(
    hidden: pd.DataFrame, circuit_ids: np.ndarray, days: pd.DatetimeIndex
) -> dict[str, np.ndarray]:
    """``condition_hidden`` rows as ``(n_days, n_circuits)`` arrays in the given order."""
    frame = hidden.copy()
    frame["date"] = _day_ns(frame["date"])
    day_pos = days.get_indexer(pd.DatetimeIndex(frame["date"]))
    circuit_pos = pd.Index(circuit_ids).get_indexer(frame["circuit_id"])
    keep = (day_pos >= 0) & (circuit_pos >= 0)
    if int(keep.sum()) != len(days) * len(circuit_ids):
        raise ValueError(
            "condition_hidden.parquet does not cover every circuit-day; "
            "rerun `python -m outage synth`"
        )
    grids = {}
    for col in ("veg_encroach", "equip_log_hazard", "health", "health_static"):
        grid = np.empty((len(days), len(circuit_ids)), dtype=float)
        grid[day_pos[keep], circuit_pos[keep]] = frame[col].to_numpy(dtype=float)[keep]
        grids[col] = grid
    return grids


def weather_terms(
    syn: dict[str, Any],
    weather: dict[str, np.ndarray],
    reference: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """County weather log-rate term and standardised gust, both ``(n_days, n_counties)``.

    ``weather`` maps the observed column names to arrays; ``reference`` (default ``weather``) gives
    the mean and SD used to standardise, so forecast weather is scored on the observed scale.
    """
    ref = weather if reference is None else reference
    z_gust = _zscore(weather["obs_gust_max_mph"], ref["obs_gust_max_mph"])
    term = (
        float(syn["b_gust"]) * z_gust
        + float(syn["b_gust_hrs"]) * _zscore(weather["obs_gust40_hrs"], ref["obs_gust40_hrs"])
        + float(syn["b_rain"]) * _zscore(weather["obs_precip_in"], ref["obs_precip_in"])
        + float(syn["b_ice"]) * (weather["obs_fzra_hrs"] > 0)
    )
    return term, z_gust


def circuit_terms(
    syn: dict[str, Any],
    county_term: np.ndarray,
    z_gust: np.ndarray,
    leaf_on: np.ndarray,
    county_idx: np.ndarray,
    circuits: pd.DataFrame,
    grids: dict[str, np.ndarray],
) -> np.ndarray:
    """``(n_days, n_circuits)`` log-rate terms except offset, incipient and noise.

    Weather and season come from the circuit's county; condition terms from the hidden grids:
    ``b_veg*E + b_veg_wind*E*leaf_on*z(gust) + b_equip*log(H/H_ref) + b_health*health_static``.
    """
    exposure = np.maximum(circuits["length_mi"] * circuits["pct_overhead"], 1e-6)
    canopy = circuits["tree_canopy_pct"].to_numpy(dtype=float)
    leaf = leaf_on[:, county_idx]
    veg = grids["veg_encroach"]
    return (
        county_term[:, county_idx]
        + float(syn["b_leaf"]) * leaf * canopy[None, :]
        + float(syn["b_exp"]) * np.log(exposure.to_numpy())[None, :]
        + float(syn["b_health"]) * grids["health_static"]
        + float(syn["b_veg"]) * veg
        + float(syn["b_veg_wind"]) * veg * leaf * z_gust[:, county_idx]
        + float(syn["b_equip"]) * grids["equip_log_hazard"]
    )


def forecast_weather(
    features: pd.DataFrame, counties: list[str], days: pd.DatetimeIndex
) -> dict[str, np.ndarray] | None:
    """Day-ahead (fc1) weather under the observed column names, or None if not in the table."""
    if any(col not in features.columns for col in FORECAST_COLS.values()):
        logger.warning("county_features has no fc1 weather; the day-ahead ceiling is skipped")
        return None
    fc_cols = tuple(FORECAST_COLS.values())
    arrays, _ = fill_weather(
        features, counties, days, fc_cols, ("fc1_gust_max_mph", "fc1_precip_in")
    )
    return {obs: arrays[fc] for obs, fc in FORECAST_COLS.items()}


def county_year_targets(
    county_day: pd.DataFrame, counties: list[str], years: list[int], shares: np.ndarray
) -> np.ndarray:
    """Real singles proxy summed per county-year, times the DTE share: ``(n_years, n_counties)``."""
    frame = county_day[["county_fips", "date", "singles_proxy"]].copy()
    frame["year"] = pd.to_datetime(frame["date"]).dt.year
    totals = frame.groupby(["year", "county_fips"])["singles_proxy"].sum()
    grid = totals.reindex(pd.MultiIndex.from_product([years, counties])).fillna(0.0)
    return grid.to_numpy(dtype=float).reshape(len(years), len(counties)) * shares[None, :]


def prepare(cfg: Config) -> Prepared:
    """Read every input and build the simulation design (``Design``) and county-year targets."""
    inputs = _read_inputs(_input_paths(cfg))
    syn = cfg.syn("singles")
    ami_cfg = cfg.syn("ami")

    circuits = inputs["circuits"].sort_values("circuit_id").reset_index(drop=True)
    counties = sorted(circuits["county_fips"].unique().tolist())
    days = pd.date_range(str(cfg.syn("start_date")), str(cfg.syn("end_date")), freq="D").as_unit(
        "ns"
    )
    years = list(range(int(days[0].year), int(days[-1].year) + 1))
    shares = np.array([float(cfg.get(f"dte.counties.{fips}.share")) for fips in counties])

    weather, filled_share = fill_weather(inputs["county_features"], counties, days)
    if filled_share > 0:
        logger.info("synthetic weather: filled %.2f%% of county-days", 100 * filled_share)
    county_idx = circuits["county_fips"].map({c: i for i, c in enumerate(counties)}).to_numpy()
    grids = condition_grids(
        inputs["condition_hidden"], circuits["circuit_id"].to_numpy(dtype=object), days
    )
    county_term, z_gust = weather_terms(syn, weather)
    other = circuit_terms(syn, county_term, z_gust, weather["leaf_on"], county_idx, circuits, grids)
    forecast = forecast_weather(inputs["county_features"], counties, days)
    other_dayahead = None
    if forecast is not None:
        fc_term, fc_gust = weather_terms(syn, forecast, reference=weather)
        other_dayahead = circuit_terms(
            syn, fc_term, fc_gust, weather["leaf_on"], county_idx, circuits, grids
        )

    incipient_cfg = ami_cfg["incipient"]
    design = Design(
        year_idx=(days.year.to_numpy() - years[0]).astype(np.int64),
        county_idx=county_idx.astype(np.int64),
        other=other,
        p_start=ami.incipient_start_prob(grids["health"], incipient_cfg),
        b_incip=float(syn["b_incip"]),
        noise_sd=float(syn["noise_sd"]),
        duration_days=(
            int(incipient_cfg["duration_days"][0]),
            int(incipient_cfg["duration_days"][1]),
        ),
        detectable_fraction=float(ami_cfg["detectable_fraction"]),
        n_years=len(years),
        n_counties=len(counties),
        max_log_rate=float(np.log(float(syn.get("max_daily_rate", np.exp(MAX_LOG_RATE))))),
        incip_ramp_days=int(syn.get("incipient_ramp_days", 0)),
    )
    targets = county_year_targets(inputs["county_day"], counties, years, shares)
    return Prepared(
        circuits=circuits,
        days=days,
        years=years,
        counties=counties,
        design=design,
        targets=targets,
        gust40_hrs=weather["obs_gust40_hrs"],
        filled_share=filled_share,
        inputs=inputs,
        other_dayahead=other_dayahead,
    )


# --------------------------------------------------------------------------------------------
# simulation and calibration
# --------------------------------------------------------------------------------------------


def simulate(design: Design, offsets: np.ndarray, rng: np.random.Generator) -> SimResult:
    """Run the day-by-day incipient + Poisson singles simulation for fixed ``offsets``.

    On each day: new episodes may start (circuits not already in one), the rate is evaluated with
    the incipient term, singles are drawn, then episodes tick down and any episode that saw a
    single ends. The day of the single still counts as an incipient day.

    Common random numbers: episode starts, rate noise and the Poisson draws use three separate
    streams spawned from ``rng``, and singles come from the Poisson inverse CDF of a fixed
    uniform per circuit-day. With the same ``rng`` seed, counts therefore rise monotonically
    with the offsets, which lets :func:`calibrate` converge instead of chasing sampling noise.
    """
    start_rng, noise_rng, pois_rng = rng.spawn(3)
    n_days, n_circuits = design.other.shape
    offset_by_circuit = offsets[:, design.county_idx]
    remaining = np.zeros(n_circuits, dtype=np.int16)
    detectable = np.zeros(n_circuits, dtype=bool)
    age = np.zeros(n_circuits, dtype=np.int16)
    counts = np.zeros((n_days, n_circuits), dtype=np.int32)
    incipient = np.zeros((n_days, n_circuits), dtype=bool)
    detect_arr = np.zeros((n_days, n_circuits), dtype=bool)
    episode_day = np.zeros((n_days, n_circuits), dtype=np.int16)
    for d in range(n_days):
        ami.start_episodes(
            start_rng,
            remaining,
            detectable,
            design.p_start[d] if design.p_start.ndim == 2 else design.p_start,
            design.duration_days,
            design.detectable_fraction,
        )
        active = remaining > 0
        age = np.where(active, age + 1, 0).astype(np.int16)
        log_rate = (
            offset_by_circuit[design.year_idx[d]]
            + design.other[d]
            + design.b_incip * incipient_weight(age, design.incip_ramp_days)
            + noise_rng.normal(0.0, design.noise_sd, size=n_circuits)
        )
        uniform = pois_rng.random(n_circuits)
        today = poisson_dist.ppf(uniform, np.exp(np.minimum(log_rate, design.max_log_rate)))
        today = today.astype(np.int32)
        counts[d] = today
        incipient[d] = active
        detect_arr[d] = active & detectable
        episode_day[d] = age
        ami.advance_episodes(remaining, today > 0)
        age[remaining == 0] = 0
    return SimResult(counts, incipient, detect_arr, episode_day)


def incipient_weight(episode_day: np.ndarray, ramp_days: int) -> np.ndarray:
    """Share of ``b_incip`` applied on each day of an episode (``episode_day`` 0 = no episode).

    A fault worsens over time: day 1 gets no boost, which then grows linearly to full strength on
    day ``ramp_days + 1``. Meter signatures appear from day 1, so AMI sees the fault before the
    single rate rises. ``ramp_days = 0`` applies the full boost on every episode day.
    """
    day = np.asarray(episode_day, dtype=float)
    if ramp_days <= 0:
        return (day > 0).astype(float)
    return np.clip((day - 1.0) / ramp_days, 0.0, 1.0) * (day > 0)


def noise_factor(noise_sd: float) -> float:
    """``E[exp(Normal(0, sd))]`` = exp(sd^2 / 2), the lognormal mean correction."""
    return float(np.exp(0.5 * noise_sd**2))


def solve_offsets(targets: np.ndarray, exp_sum: np.ndarray, noise_mean: float) -> np.ndarray:
    """Closed form ``offset = log(target / (exp_sum * noise_mean))`` per county-year.

    ``exp_sum`` is the sum over the cell's circuit-days of ``exp(all log-rate terms except offset
    and noise)``. A cell with target <= 0 gets ``NEG_OFFSET`` (an effectively zero rate).
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        solved = np.log(targets / (exp_sum * noise_mean))
    return np.where(targets > 0, solved, NEG_OFFSET)


def rescale_offsets(
    offsets: np.ndarray, realised: np.ndarray, targets: np.ndarray, fallback: np.ndarray
) -> np.ndarray:
    """``offset + log(target / realised)`` per cell; ``fallback`` where either is not positive."""
    ok = (realised > 0) & (targets > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        scaled = offsets + np.log(np.where(ok, targets, 1.0) / np.where(ok, realised, 1.0))
    return np.where(ok, scaled, fallback)


@dataclass
class Bracket:
    """Per-cell offsets known to give too few (``lo``) and too many (``hi``) singles.

    With common random numbers a cell's count rises with its offset, apart from small jumps when
    an incipient episode shifts onto or off a storm day. Once a cell has been seen on both sides
    of its target, the next offset is interpolated inside the bracket (log count against offset,
    kept away from the ends), so it can only shrink, instead of the plain rescale that can
    oscillate around a jump.
    """

    lo: np.ndarray
    lo_count: np.ndarray
    hi: np.ndarray
    hi_count: np.ndarray

    @classmethod
    def empty(cls, shape: tuple[int, ...]) -> Bracket:
        return cls(
            lo=np.full(shape, -np.inf),
            lo_count=np.zeros(shape),
            hi=np.full(shape, np.inf),
            hi_count=np.zeros(shape),
        )

    def update(self, offsets: np.ndarray, realised: np.ndarray, targets: np.ndarray) -> None:
        below = (realised < targets) & (offsets > self.lo)
        above = (realised > targets) & (offsets < self.hi)
        self.lo = np.where(below, offsets, self.lo)
        self.lo_count = np.where(below, realised, self.lo_count)
        self.hi = np.where(above, offsets, self.hi)
        self.hi_count = np.where(above, realised, self.hi_count)

    def propose(self, fallback: np.ndarray, targets: np.ndarray) -> np.ndarray:
        """Interpolated offset where the cell is bracketed, else ``fallback``."""
        both = np.isfinite(self.lo) & np.isfinite(self.hi)
        lo = np.where(both, self.lo, 0.0)
        hi = np.where(both, self.hi, 1.0)
        ok = both & (self.lo_count > 0) & (targets > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            frac = np.log(np.where(ok, targets, 2.0) / np.where(ok, self.lo_count, 1.0)) / np.log(
                np.where(ok, self.hi_count, 4.0) / np.where(ok, self.lo_count, 1.0)
            )
        frac = np.clip(np.where(ok, frac, 0.5), BRACKET_MARGIN, 1.0 - BRACKET_MARGIN)
        return np.where(both, lo + frac * (hi - lo), fallback)


def cell_sums(design: Design, values: np.ndarray) -> np.ndarray:
    """Sum an ``(n_days, n_circuits)`` array into ``(n_years, n_counties)`` cells."""
    flat = np.bincount(
        design.group,
        weights=np.asarray(values, dtype=float).ravel(),
        minlength=design.n_years * design.n_counties,
    )
    return flat.reshape(design.n_years, design.n_counties)


def deviation(realised: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """``|realised / target - 1|``; a zero-target cell is 0 if nothing was simulated, else inf."""
    safe = np.where(targets > 0, targets, 1.0)
    dev = np.abs(realised / safe - 1.0)
    return np.where(targets > 0, dev, np.where(realised == 0, 0.0, np.inf))


def calibrate(
    design: Design,
    targets: np.ndarray,
    tolerance: float,
    seeds: list[np.random.SeedSequence],
) -> Calibration:
    """Iterate simulate -> adjust offsets until every county-year is within ``tolerance``.

    ``seeds`` has one entry per allowed iteration; only the first is used, so every iteration
    replays the same random numbers (see :func:`simulate`). The first solve is the closed form
    with no incipient episodes; later iterations scale each cell by ``target / realised``
    (closed form again for a cell that realised nothing). The best iteration (fewest failing
    cells, then smallest worst deviation) is kept, so the result is deterministic for a seed.
    """
    nm = noise_factor(design.noise_sd)
    base_exp = np.exp(design.other)
    offsets = solve_offsets(targets, cell_sums(design, base_exp), nm)
    best: Calibration | None = None
    best_key: tuple[int, float] | None = None
    bracket = Bracket.empty(targets.shape)
    for iteration, _ in enumerate(seeds, start=1):
        sim = simulate(design, offsets, np.random.default_rng(seeds[0]))
        boost = design.b_incip * incipient_weight(sim.episode_day, design.incip_ramp_days)
        exp_sum = cell_sums(design, base_exp * np.exp(boost))
        realised = cell_sums(design, sim.counts)
        expected = np.exp(offsets) * nm * exp_sum
        dev = deviation(realised, targets)
        key = (int((dev > tolerance).sum()), float(dev.max()))
        if best_key is None or key < best_key:
            best_key = key
            best = Calibration(
                offsets=offsets,
                sim=sim,
                realised=realised,
                expected=expected,
                targets=targets,
                deviation=dev,
                iterations=iteration,
                passed=key[0] == 0,
                best_iteration=iteration,
            )
        logger.info(
            "calibration iteration %d: %d of %d county-years outside +-%.0f%% (worst %.1f%%)",
            iteration,
            key[0],
            dev.size,
            100 * tolerance,
            100 * key[1],
        )
        if key[0] == 0:
            break
        bracket.update(offsets, realised, targets)
        proposal = rescale_offsets(offsets, realised, targets, solve_offsets(targets, exp_sum, nm))
        aim = AIM_SHARE * tolerance
        offsets = np.where(dev > aim, bracket.propose(proposal, targets), offsets)
    assert best is not None
    best.iterations = iteration
    return best


def write_calibration(
    path: Path, prep: Prepared, cal: Calibration, tolerance: float
) -> dict[str, Any]:
    """Write ``synthetic_calibration.json`` and return the payload."""
    cells = []
    for yi, year in enumerate(prep.years):
        for ki, fips in enumerate(prep.counties):
            target = float(cal.targets[yi, ki])
            realised = float(cal.realised[yi, ki])
            expected = float(cal.expected[yi, ki])
            cells.append(
                {
                    "county_fips": fips,
                    "year": year,
                    "target": target,
                    "synthetic": realised,
                    "expected": expected,
                    "ratio": realised / target if target > 0 else None,
                    "expected_ratio": expected / target if target > 0 else None,
                    "offset": float(cal.offsets[yi, ki]),
                    "within_tolerance": bool(cal.deviation[yi, ki] <= tolerance),
                }
            )
    payload = {
        "passed": bool(cal.passed),
        "tolerance": tolerance,
        "iterations": int(cal.iterations),
        "best_iteration": int(cal.best_iteration),
        "n_cells": len(cells),
        "n_outside_tolerance": int((cal.deviation > tolerance).sum()),
        "max_abs_deviation": float(cal.deviation.max()),
        "cells": cells,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return payload


# --------------------------------------------------------------------------------------------
# start times, customers, events
# --------------------------------------------------------------------------------------------


def _local_midnights_ns(days: pd.DatetimeIndex, tz: Any) -> np.ndarray:
    """UTC nanoseconds of local midnight for each day plus one extra (the day after the last)."""
    stamps = pd.date_range(days[0], periods=len(days) + 1, freq="D", tz=tz)
    return stamps.tz_convert("UTC").as_unit("ns").asi8


def hour_weights(
    hourly: pd.DataFrame,
    counties: list[str],
    midnights_ns: np.ndarray,
    threshold_mph: float,
    storm_weight: float,
) -> np.ndarray:
    """Per county-day weights over 25 elapsed-hour slots: storm hours get ``storm_weight``, others
    1, and slots past the end of a 23- or 24-hour local day 0. Shape ``(n_counties, n_days, 25)``.
    """
    n_days = len(midnights_ns) - 1
    gust = np.full((len(counties), n_days, SLOTS), np.nan, dtype=np.float32)
    county_pos = {c: i for i, c in enumerate(counties)}
    valid = pd.DatetimeIndex(pd.to_datetime(hourly["valid_time"], utc=True)).as_unit("ns").asi8
    day = np.searchsorted(midnights_ns, valid, side="right") - 1
    slot = (valid - midnights_ns[np.clip(day, 0, n_days)]) // HOUR_NS
    pos = hourly["county_fips"].map(county_pos).to_numpy(dtype=float)
    ok = (day >= 0) & (day < n_days) & (slot >= 0) & (slot < SLOTS) & ~np.isnan(pos)
    gust[pos[ok].astype(int), day[ok], slot[ok]] = hourly["gust_max_mph"].to_numpy(dtype=float)[ok]
    weights = np.where(gust >= threshold_mph, np.float32(storm_weight), np.float32(1.0))
    day_hours = np.diff(midnights_ns) // HOUR_NS
    weights[:, np.arange(SLOTS)[None, :] >= day_hours[:, None]] = 0.0
    return weights.astype(np.float32)


def sample_hours(
    rng: np.random.Generator,
    weights: np.ndarray,
    county_pos: np.ndarray,
    day_pos: np.ndarray,
    day_hours: np.ndarray,
) -> np.ndarray:
    """Draw an elapsed hour (0..23, or 24 on a 25-hour day) per single from its slot weights."""
    out = np.empty(county_pos.size, dtype=np.int64)
    for lo in range(0, county_pos.size, CHUNK):
        sl = slice(lo, lo + CHUNK)
        cum = np.cumsum(weights[county_pos[sl], day_pos[sl]], axis=1)
        target = rng.random(cum.shape[0]) * cum[:, -1]
        hour = (cum < target[:, None]).sum(axis=1)
        out[sl] = np.minimum(hour, day_hours[day_pos[sl]] - 1)
    return out


def inside_events(events: pd.DataFrame, fips: str, t_ns: np.ndarray) -> np.ndarray:
    """True where ``start_ts <= t <= end_ts`` for any event of county ``fips``."""
    sub = events[events["county_fips"] == fips].sort_values("start_ts")
    if sub.empty:
        return np.zeros(t_ns.size, dtype=bool)
    starts = pd.DatetimeIndex(sub["start_ts"]).as_unit("ns").asi8
    ends = np.maximum.accumulate(pd.DatetimeIndex(sub["end_ts"]).as_unit("ns").asi8)
    last = np.searchsorted(starts, t_ns, side="right") - 1
    return (last >= 0) & (ends[np.maximum(last, 0)] >= t_ns)


def build_singles(
    rng: np.random.Generator, cfg: Config, prep: Prepared, counts: np.ndarray, incipient: np.ndarray
) -> pd.DataFrame:
    """Expand daily counts into one row per single with times, sizes and event flags."""
    syn = cfg.syn("singles")
    d_idx, c_idx = np.nonzero(counts)
    reps = counts[d_idx, c_idx]
    d_idx = np.repeat(d_idx, reps)
    c_idx = np.repeat(c_idx, reps)
    county_pos = prep.design.county_idx[c_idx]
    n = d_idx.size

    midnights = _local_midnights_ns(prep.days, cfg.tz)
    day_hours = np.diff(midnights) // HOUR_NS
    weights = hour_weights(
        prep.inputs["obs_county_hourly"],
        prep.counties,
        midnights,
        float(cfg.get("features.gust_thresholds_mph")[0]),
        float(syn["storm_hour_weight"]),
    )
    hours = sample_hours(rng, weights, county_pos, d_idx, day_hours)
    minutes = rng.integers(0, 60, size=n)
    t_ns = midnights[d_idx] + hours * HOUR_NS + minutes * MINUTE_NS

    cust = syn["customers_affected"]
    affected = np.clip(rng.geometric(float(cust["geometric_p"]), size=n), cust["min"], cust["max"])
    behind = np.zeros(n, dtype=np.int8)
    for ki, fips in enumerate(prep.counties):
        sel = county_pos == ki
        behind[sel] = inside_events(prep.inputs["events"], fips, t_ns[sel])

    ids = prep.circuits["circuit_id"].to_numpy(dtype=object)
    frame = pd.DataFrame(
        {
            "circuit_id": pd.Series(ids[c_idx]).astype("str"),
            "start_ts": pd.to_datetime(t_ns, utc=True),
            "customers_affected": affected.astype(np.int64),
            "hidden_behind_multiple": behind,
            "county_fips": pd.Series(np.asarray(prep.counties, dtype=object)[county_pos]).astype(
                "str"
            ),
            "date": prep.days[d_idx],
            "incipient_at_single": incipient[d_idx, c_idx].astype(np.int8),
        }
    )
    return frame.sort_values(["start_ts", "circuit_id"], kind="stable").reset_index(drop=True)


# --------------------------------------------------------------------------------------------
# generator ceiling (evaluation only)
# --------------------------------------------------------------------------------------------


def expected_rate(design: Design, offsets: np.ndarray, other: np.ndarray, sim: SimResult):
    """Expected singles per circuit-day given every hidden term but the realised noise.

    ``exp(offset + other + b_incip*w(episode_day)) * E[exp(noise)]``, capped like the simulation.
    """
    log_rate = (
        offsets[design.year_idx[:, None], design.county_idx[None, :]]
        + other
        + design.b_incip * incipient_weight(sim.episode_day, design.incip_ramp_days)
    )
    return np.exp(np.minimum(log_rate, design.max_log_rate)) * noise_factor(design.noise_sd)


def expected_rate_table(prep: Prepared, cal: Calibration, years: list[int]) -> pd.DataFrame:
    """HIDDEN ``expected_rate_hidden`` rows for ``years``: the generator ceiling inputs.

    ``rate_observed`` uses the observed weather the singles were drawn with; ``rate_dayahead``
    swaps in the day-ahead (fc1) forecast for the weather terms (NaN-free; equal to the observed
    rate when the forecast columns are absent). Both include the true condition and incipient
    state, so they bound what any day-ahead model could reach. Never a model feature.
    """
    rows = np.flatnonzero(np.isin(prep.days.year, years))
    observed = expected_rate(prep.design, cal.offsets, prep.design.other, cal.sim)[rows]
    dayahead_other = prep.design.other if prep.other_dayahead is None else prep.other_dayahead
    dayahead = expected_rate(prep.design, cal.offsets, dayahead_other, cal.sim)[rows]
    ids = prep.circuits["circuit_id"].to_numpy(dtype=object)
    return pd.DataFrame(
        {
            "circuit_id": pd.Series(np.repeat(ids, rows.size)).astype("str"),
            "date": pd.DatetimeIndex(np.tile(prep.days[rows].to_numpy(), ids.size)),
            "rate_observed": np.ascontiguousarray(observed.T).ravel().astype(np.float32),
            "rate_dayahead": np.ascontiguousarray(dayahead.T).ravel().astype(np.float32),
        }
    )


# --------------------------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------------------------


def _is_current(outputs: list[Path], inputs: list[Path]) -> bool:
    if not all(p.is_file() for p in outputs):
        return False
    return min(p.stat().st_mtime for p in outputs) >= max(p.stat().st_mtime for p in inputs)


def _summary_from_disk(cfg: Config, calibration: Path) -> dict[str, Any]:
    with calibration.open("r", encoding="utf-8") as fh:
        cal = json.load(fh)
    singles = pd.read_parquet(cfg.processed / "singles.parquet", columns=["circuit_id"])
    ami_daily = pd.read_parquet(cfg.processed / "ami_daily.parquet", columns=["circuit_id"])
    return {
        "skipped": True,
        "singles": len(singles),
        "ami_rows": len(ami_daily),
        "calibration_passed": bool(cal["passed"]),
        "calibration_iterations": int(cal["iterations"]),
    }


def run(cfg: Config) -> dict[str, Any]:
    """Generate singles, AMI daily features and hidden incipient truth; skip when up to date."""
    started = time.perf_counter()
    paths = _input_paths(cfg)
    out_paths = [cfg.processed / name for name in _OUTPUTS]
    calibration_path = cfg.models_dir / CALIBRATION_FILE
    inputs = list(paths.values())
    if cfg.synthetic_source is not None:
        inputs.append(cfg.synthetic_source)  # coefficient edits must regenerate the data
    if _is_current([*out_paths, calibration_path], inputs):
        logger.info("synthetic singles and AMI already up to date; skipping")
        return _summary_from_disk(cfg, calibration_path)

    prep = prepare(cfg)
    syn = cfg.syn("singles")
    tolerance = float(syn["calibration_tolerance"])
    max_iter = int(syn.get("calibration_max_iter", MAX_CALIBRATION_ITERATIONS))
    children = np.random.SeedSequence(int(cfg.syn("seed"))).spawn(max_iter + 1)
    cal = calibrate(prep.design, prep.targets, tolerance, children[:max_iter])
    write_calibration(calibration_path, prep, cal, tolerance)
    if not cal.passed:
        logger.warning(
            "synthetic calibration: %d of %d county-years outside +-%.0f%% after %d iterations",
            int((cal.deviation > tolerance).sum()),
            cal.deviation.size,
            100 * tolerance,
            cal.iterations,
        )

    rng = np.random.default_rng(children[max_iter])
    sim = cal.sim
    singles = build_singles(rng, cfg, prep, sim.counts, sim.incipient)

    ami_cfg = cfg.syn("ami")
    circuits = prep.circuits
    has_ami = circuits["has_ami"].to_numpy() == 1
    ami_cols = np.flatnonzero(has_ami)
    windy = prep.gust40_hrs[:, prep.design.county_idx[ami_cols]] > 0
    features = ami.generate_features(rng, ami_cfg, sim.detectable[:, ami_cols], windy)
    features, _stuck, _missing = ami.apply_data_quality(
        rng,
        features,
        float(ami_cfg["missing_meter_day_rate"]),
        float(ami_cfg["stuck_reading_rate"]),
        ami_cfg.get("stuck_run_days", ami.STUCK_RUN_DAYS),
    )
    ami_daily = ami.ami_table(circuits["circuit_id"].to_numpy()[ami_cols], prep.days, features)

    all_ids = circuits["circuit_id"].to_numpy(dtype=object)
    hidden = pd.DataFrame(
        {
            "circuit_id": pd.Series(np.repeat(all_ids, len(prep.days))).astype("str"),
            "date": pd.DatetimeIndex(np.tile(prep.days.to_numpy(), len(all_ids))),
            "incipient_active": np.ascontiguousarray(sim.incipient.T).ravel().astype(np.int8),
            "detectable": np.ascontiguousarray(sim.detectable.T).ravel().astype(np.int8),
        }
    )

    test_years = [int(y) for y in cfg.get("years.test")]
    write_table(
        expected_rate_table(prep, cal, test_years),
        cfg.processed / "expected_rate_hidden.parquet",
        "expected_rate_hidden",
    )
    write_table(hidden, cfg.processed / "incipient_hidden.parquet", "incipient_hidden")
    write_table(ami_daily, cfg.processed / "ami_daily.parquet", "ami_daily")
    write_table(singles, cfg.processed / "singles.parquet", "singles")
    return _finish(prep, cal, singles, ami_daily, hidden, time.perf_counter() - started)


def _finish(
    prep: Prepared,
    cal: Calibration,
    singles: pd.DataFrame,
    ami_daily: pd.DataFrame,
    hidden: pd.DataFrame,
    seconds: float,
) -> dict[str, Any]:
    summary = {
        "skipped": False,
        "circuits": len(prep.circuits),
        "ami_circuits": int(ami_daily["circuit_id"].nunique()),
        "days": len(prep.days),
        "singles": len(singles),
        "ami_rows": len(ami_daily),
        "incipient_circuit_days": int(hidden["incipient_active"].sum()),
        "weather_filled_share": prep.filled_share,
        "calibration_passed": bool(cal.passed),
        "calibration_iterations": int(cal.iterations),
        "calibration_max_deviation": float(cal.deviation.max()),
        "seconds": round(seconds, 1),
    }
    logger.info("synthetic singles done: %s", summary)
    return summary

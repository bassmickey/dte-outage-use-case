"""Synthetic circuit condition over time: tree trimming, vegetation regrowth, equipment age.

SYNTHETIC DATA. No trim record, pole, transformer or replacement in this module is real. Real
inputs are the circuits' tree canopy (NLCD, where available) and the ACS housing-age histograms
of the census tracts (a proxy for when each circuit's equipment was first installed). Everything
else is invented with a seeded numpy ``Generator`` passed in by the caller, so output is
deterministic. Every coefficient lives in config/synthetic.yaml, block ``condition``.

The old generator drew ``years_since_trim`` and ``pole_age_yrs`` once per circuit and never changed
them. This module makes them move through time:

1. Trim schedule (``trim_schedule``). Each circuit starts with a last-trim age drawn uniformly from
   ``initial_last_trim_years`` (so a backlog exists on day one). Each calendar year the program can
   trim ``share(year)`` of all overhead miles. Circuits are picked in descending
   ``years_since_trim x lognormal noise`` until the mileage is used (the circuit that crosses the
   cap is still trimmed); circuits trimmed within ``min_years_between_trims`` are not eligible.
   The trim date follows ``month_weights``. Random hot-spot trims also occur; they cut regrowth by
   ``hotspot_reset_fraction`` instead of resetting it. The initial last trims are returned as
   ordinary ``cycle`` rows dated before the first day, so "last trim before D" always exists.
2. Vegetation encroachment (``encroachment``). A regrowth state G (growing-season years) restarts
   at 0 after a cycle trim and grows only inside the growing season, faster under heavier canopy
   and by a hidden per-circuit growth factor. ``E = residual + (1 - residual) x logistic(G)`` is
   flat for the first ~2 years, rises, and saturates near 1. ``encroachment_estimate`` runs the same
   recursion with no hidden factor; it is what a model could know.
3. Equipment inventory (``equipment_inventory``). Poles, transformers, cutouts, arresters and
   conductor segments per circuit; install dates start from the tract's housing-age histogram and
   mix in earlier replacements (Weibull lifetimes) so the fleet has a realistic age spread.
4. Replacements after the first day (``planned_replacements``). A pole inspection program rejects
   poles with an age-dependent probability; a porcelain-cutout program converts porcelain to
   polymer. ``asset_state`` gives each asset's install date and subtype on any date.
5. Equipment hazard (``equipment_hazard``). Weibull hazard per asset x subtype multiplier x hidden
   frailty, summed per circuit and asset group. Ages are evaluated on the first of each month and
   held constant within the month.
6. Hidden health (``health_series``). Static circuit noise minus vegetation and equipment terms.
   Lower is worse. It is for the generator only; models must never read it.

Conventions and simplifications (the spec was ambiguous here):

* ``days`` for every function that loops over days must be consecutive daily dates.
* ``E[d]`` is the state at the START of day ``d``: it reflects trims dated before ``d`` and growth
  before ``d``. A trim ON day ``d`` first shows on ``d + 1``, matching
  ``years_since_last_cycle_trim`` (so the estimate for day D uses only information through D - 1).
* A circuit with no cycle trim before the first day starts at ``2 x logistic_midpoint_yrs`` of
  regrowth.
* A hot-spot trim has ``miles = 0.0`` (not mileage-accounted). Hot-spot trims never reset the cycle
  age used for eligibility, priority or the overdue test.
* Capacity of a partial year is pro-rated by the share of that year's days that are present; a year
  earlier than the first ``capacity_share_by_year`` entry uses that first entry.
* Asset ids use one letter per type but conductors use ``w`` (cutouts keep ``c``) so that ids are
  unique; the spec's ``type[0]`` would collide for cutout and conductor.
* A tract with no usable histogram uses the aggregate histogram of its county, then the decade that
  holds ``equipment.fallback_median_year_built`` (optional key, default 1965).
* Assets whose draw would put their install after the burn-in start are installed on the burn-in
  start (age 0 there). Replacements after the first day (inspection, programs) are the only
  replacements modelled; failures do not trigger replacement.
* The pole inspection tests only poles aged ``inspection_min_age_years`` or more (optional key,
  default 20). Reject probability is a logistic curve fitted through ``reject_rate_points``.
* Optional program keys: ``porcelain_cutout_program`` (porcelain -> polymer) and
  ``sic_arrester_program`` (sic -> mov); each is ``{start_year, end_year, share_replaced}``.
* ``equipment_hazard`` returns ``(hazard, H_ref)`` and takes ``circuit_ids`` and ``ref_date``
  keywords because the spec's signature has neither the column order nor the reference date.
"""

from __future__ import annotations

import calendar
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

DAYS_PER_YEAR = 365.25
ASSET_TYPES = ("pole", "transformer", "cutout", "arrester", "conductor")
ASSET_PREFIX = {"pole": "p", "transformer": "t", "cutout": "c", "arrester": "a", "conductor": "w"}
HAZARD_GROUPS = (*ASSET_TYPES, "total")
DEFAULT_INSPECTION_MIN_AGE_YEARS = 20
DEFAULT_FALLBACK_MEDIAN_YEAR_BUILT = 1965
MIN_HAZARD_AGE_YEARS = 0.01
MIN_HAZARD_RATIO = 1e-6

# ACS "year structure built" columns of the tract_year_built contract and the years they span.
# "1939 or earlier" is taken as 1920-1939 and 2020 or later as 2020-2023.
YEAR_BUILT_BINS: tuple[tuple[str, int, int], ...] = (
    ("built_1939_earlier", 1920, 1939),
    ("built_1940_1949", 1940, 1949),
    ("built_1950_1959", 1950, 1959),
    ("built_1960_1969", 1960, 1969),
    ("built_1970_1979", 1970, 1979),
    ("built_1980_1989", 1980, 1989),
    ("built_1990_1999", 1990, 1999),
    ("built_2000_2009", 2000, 2009),
    ("built_2010_2019", 2010, 2019),
    ("built_2020_later", 2020, 2023),
)

# (config key, asset type, subtype before, subtype after) of replacement programs.
_PROGRAMS = (
    ("porcelain_cutout_program", "cutout", "porcelain", "polymer"),
    ("sic_arrester_program", "arrester", "sic", "mov"),
)


# --------------------------------------------------------------------------------------------
# date helpers
# --------------------------------------------------------------------------------------------


def _as_days(values: Any) -> np.ndarray:
    """Dates as ``datetime64[D]`` (naive dates; any time of day is dropped)."""
    return pd.DatetimeIndex(values).to_numpy().astype("datetime64[D]")


def _day_offsets(values: Any, origin: np.datetime64) -> np.ndarray:
    """Whole days from ``origin`` to each date, as int64."""
    return (_as_days(values) - origin).astype(np.int64)


def _from_offsets(offsets: np.ndarray, origin: np.datetime64) -> np.ndarray:
    """``origin`` plus whole days, as ``datetime64[ns]``."""
    return (origin + np.asarray(offsets).astype("timedelta64[D]")).astype("datetime64[ns]")


def _year_float_to_dates(years: np.ndarray) -> np.ndarray:
    """Fractional calendar years (2001.5) as ``datetime64[ns]`` dates."""
    whole = np.floor(years)
    start = (whole.astype(np.int64) - 1970).astype("datetime64[Y]").astype("datetime64[D]")
    extra = np.minimum(np.floor((years - whole) * DAYS_PER_YEAR), 364).astype("timedelta64[D]")
    return (start + extra).astype("datetime64[ns]")


def _timestamp_year_float(stamp: Any) -> float:
    """A date as a fractional calendar year (2008-01-01 -> 2008.0)."""
    ts = pd.Timestamp(stamp)
    return ts.year + (ts.dayofyear - 1) / DAYS_PER_YEAR


# --------------------------------------------------------------------------------------------
# 1. trim schedule
# --------------------------------------------------------------------------------------------


def _capacity_share(entries: Sequence[Mapping[str, Any]], year: int) -> float:
    """Share of overhead miles trimmable in ``year`` (last entry with from_year <= year)."""
    ordered = sorted(entries, key=lambda e: int(e["from_year"]))
    starts = np.array([int(e["from_year"]) for e in ordered])
    idx = max(int(np.searchsorted(starts, year, side="right")) - 1, 0)
    return float(ordered[idx]["share"])


def _cycle_trims_by_year(
    rng: np.random.Generator,
    oh_mi: np.ndarray,
    last: np.ndarray,
    days: pd.DatetimeIndex,
    offsets: np.ndarray,
    cfg_trim: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Year-by-year cycle trims; ``last`` (day offsets of each last trim) is updated in place."""
    years = days.year.to_numpy()
    months = days.month.to_numpy()
    month_weights = np.asarray(cfg_trim["month_weights"], dtype=float)
    min_gap = float(cfg_trim["min_years_between_trims"])
    noise_sd = float(cfg_trim["priority_noise_sd"])
    total_oh = float(oh_mi.sum())
    chosen_c: list[np.ndarray] = []
    chosen_d: list[np.ndarray] = []
    for year in np.unique(years):
        in_year = years == year
        year_offsets = offsets[in_year]
        capacity = (
            _capacity_share(cfg_trim["capacity_share_by_year"], int(year))
            * total_oh
            * year_offsets.size
            / (365 + calendar.isleap(int(year)))
        )
        age = (year_offsets[0] - last) / DAYS_PER_YEAR
        eligible = age >= min_gap
        noise = rng.lognormal(0.0, noise_sd, oh_mi.size)
        priority = np.where(eligible, age * noise, -np.inf)
        order = np.argsort(-priority, kind="stable")
        used_before = np.cumsum(oh_mi[order]) - oh_mi[order]
        chosen = order[(used_before < capacity) & eligible[order]]
        weights = month_weights[months[in_year] - 1]
        pick = rng.choice(year_offsets.size, size=chosen.size, p=weights / weights.sum())
        dates = np.maximum(year_offsets[pick], last[chosen] + 1)
        last[chosen] = dates
        chosen_c.append(chosen)
        chosen_d.append(dates)
    return np.concatenate(chosen_c), np.concatenate(chosen_d)


def _hotspot_trims(
    rng: np.random.Generator,
    n_circuits: int,
    n_days: int,
    cycle_c: np.ndarray,
    cycle_d: np.ndarray,
    cfg_trim: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Hot-spot trims by thinning: candidates at the maximum rate, kept by overdue status."""
    prob = float(cfg_trim["hotspot_daily_prob"])
    factor = float(cfg_trim["hotspot_not_overdue_factor"])
    overdue_years = float(cfg_trim["hotspot_overdue_yrs"])
    max_prob = prob * max(1.0, factor)
    counts = rng.binomial(n_days, max_prob, n_circuits)
    cand_c = np.repeat(np.arange(n_circuits), counts)
    cand_d = rng.integers(0, n_days, cand_c.size)
    shift = int(-cycle_d.min()) + 1
    span = shift + n_days + 1
    trim_key = np.sort(cycle_c * span + cycle_d + shift)
    cand_key = np.unique(cand_c * span + cand_d + shift)
    cand_c = cand_key // span
    cand_d = cand_key % span - shift
    last = trim_key[np.searchsorted(trim_key, cand_key, side="left") - 1] % span - shift
    overdue = (cand_d - last) / DAYS_PER_YEAR > overdue_years
    keep_prob = prob * np.where(overdue, 1.0, factor) / max_prob
    keep = rng.random(cand_c.size) < keep_prob
    return cand_c[keep], cand_d[keep]


def trim_schedule(
    rng: np.random.Generator,
    circuits: pd.DataFrame,
    days: pd.DatetimeIndex,
    cfg_trim: Mapping[str, Any],
) -> pd.DataFrame:
    """Tree-trim events for every circuit from the first of ``days`` to the last.

    Returns columns ``circuit_id`` (str), ``trim_date`` (datetime64[ns], naive local date),
    ``kind`` ("cycle" or "hotspot") and ``miles`` (float64), sorted by circuit and date. The initial
    last-trim of each circuit is included as a ``cycle`` row dated before ``days[0]``.
    """
    ids = circuits["circuit_id"].to_numpy()
    oh_mi = (circuits["length_mi"] * circuits["pct_overhead"]).to_numpy(dtype=float)
    n_circuits = ids.size
    origin = _as_days(days[:1])[0]
    offsets = _day_offsets(days, origin)
    low, high = (float(v) for v in cfg_trim["initial_last_trim_years"])
    age0 = rng.uniform(low, high, n_circuits)
    last = -np.maximum(1, np.round(age0 * DAYS_PER_YEAR)).astype(np.int64)
    initial_d = last.copy()
    chosen_c, chosen_d = _cycle_trims_by_year(rng, oh_mi, last, days, offsets, cfg_trim)
    cycle_c = np.concatenate([np.arange(n_circuits), chosen_c])
    cycle_d = np.concatenate([initial_d, chosen_d])
    hot_c, hot_d = _hotspot_trims(rng, n_circuits, len(days), cycle_c, cycle_d, cfg_trim)
    out = pd.DataFrame(
        {
            "circuit_id": ids[np.concatenate([cycle_c, hot_c])],
            "trim_date": _from_offsets(np.concatenate([cycle_d, hot_d]), origin),
            "kind": np.concatenate(
                [np.full(cycle_c.size, "cycle"), np.full(hot_c.size, "hotspot")]
            ),
            "miles": np.concatenate([oh_mi[cycle_c], np.zeros(hot_c.size)]),
        }
    )
    return out.sort_values(["circuit_id", "trim_date", "kind"], kind="stable", ignore_index=True)


def years_since_last_cycle_trim(
    trims: pd.DataFrame,
    circuit_ids: Sequence[str] | np.ndarray | pd.Index,
    days: pd.DatetimeIndex,
) -> np.ndarray:
    """Years since the last cycle trim dated STRICTLY before each day.

    Returns float32 ``(n_days, n_circuits)``; NaN where a circuit has no earlier cycle trim. A trim
    ON day d counts from d + 1, so for day D this uses only information through D - 1. Hot-spot
    trims are ignored. ``days`` need not be consecutive.
    """
    ids = pd.Index(circuit_ids)
    origin = _as_days(days[:1])[0]
    day_off = _day_offsets(days, origin)
    cycle = trims.loc[trims["kind"] == "cycle"]
    pos = ids.get_indexer(cycle["circuit_id"])
    trim_off = _day_offsets(cycle["trim_date"], origin)
    keep = pos >= 0
    pos, trim_off = pos[keep], trim_off[keep]
    order = np.lexsort((trim_off, pos))
    pos, trim_off = pos[order], trim_off[order]
    bounds = np.searchsorted(pos, np.arange(ids.size + 1))
    out = np.empty((ids.size, day_off.size), dtype=np.float32)
    for c in range(ids.size):
        dates = trim_off[bounds[c] : bounds[c + 1]]
        padded = np.concatenate([[0], dates])
        count = np.searchsorted(dates, day_off, side="left")
        out[c] = np.where(count > 0, (day_off - padded[count]) / DAYS_PER_YEAR, np.nan)
    return np.ascontiguousarray(out.T)


# --------------------------------------------------------------------------------------------
# 2. vegetation encroachment
# --------------------------------------------------------------------------------------------


def _canopy_scale(canopy: np.ndarray, cfg_veg: Mapping[str, Any]) -> np.ndarray:
    """Regrowth speed relative to the reference canopy: (floor + canopy) / (floor + ref)."""
    floor = float(cfg_veg["canopy_floor"])
    ref = float(cfg_veg["canopy_ref"])
    clean = np.clip(np.nan_to_num(np.asarray(canopy, dtype=float), nan=ref), 0.0, 1.0)
    return (floor + clean) / (floor + ref)


def growth_weights(season: Mapping[str, Any]) -> np.ndarray:
    """Share of a year's regrowth that happens on each day of year (index 1..366, sums to 1).

    A triangle: zero up to ``start_doy``, rising to ``peak_doy``, falling to zero at ``end_doy``.
    """
    start, peak, end = (float(season[k]) for k in ("start_doy", "peak_doy", "end_doy"))
    doy = np.arange(367, dtype=float)
    rising = (doy > start) & (doy <= peak)
    falling = (doy > peak) & (doy < end)
    weights = np.where(
        rising, (doy - start) / (peak - start), np.where(falling, (end - doy) / (end - peak), 0.0)
    )
    return weights / weights[1:366].sum()


def _logistic_index(state: np.ndarray, cfg_veg: Mapping[str, Any]) -> np.ndarray:
    """Encroachment index from regrowth state ``G``; in place on a float32 array, returns it."""
    slope = float(cfg_veg["logistic_slope"])
    mid = float(cfg_veg["logistic_midpoint_yrs"])
    residual = float(cfg_veg["residual_after_trim"])
    floor = 1.0 / (1.0 + np.exp(slope * mid))
    state -= np.float32(mid)
    state *= np.float32(-slope)
    np.exp(state, out=state)
    state += np.float32(1.0)
    np.reciprocal(state, out=state)
    state -= np.float32(floor)
    state *= np.float32((1.0 - residual) / (1.0 - floor))
    state += np.float32(residual)
    return np.clip(state, residual, 1.0, out=state)


def _regrowth(
    trims: pd.DataFrame,
    circuit_ids: Sequence[str] | np.ndarray | pd.Index,
    rate: np.ndarray,
    days: pd.DatetimeIndex,
    cfg_veg: Mapping[str, Any],
    cfg_hotspot_reset: float,
) -> np.ndarray:
    """The shared recursion: encroachment ``E`` (float32, n_days x n_circuits) from known trims.

    ``rate`` is growth factor x canopy scale per circuit (growing-season years per year).
    """
    ids = pd.Index(circuit_ids)
    n_days = len(days)
    origin = _as_days(days[:1])[0]
    weights = growth_weights(cfg_veg["growth_season"]).astype(np.float32)
    doy = days.dayofyear.to_numpy()
    rate32 = np.asarray(rate, dtype=np.float32)
    age0 = years_since_last_cycle_trim(trims, ids, days[:1])[0]
    fallback = 2.0 * float(cfg_veg["logistic_midpoint_yrs"])
    state = (np.where(np.isnan(age0), fallback, age0) * rate32).astype(np.float32)
    pos = ids.get_indexer(trims["circuit_id"])
    off = _day_offsets(trims["trim_date"], origin)
    keep = (pos >= 0) & (off >= 0) & (off < n_days)
    pos, off = pos[keep], off[keep]
    factor = np.where(trims["kind"].to_numpy()[keep] == "cycle", 0.0, 1.0 - cfg_hotspot_reset)
    order = np.argsort(off, kind="stable")
    pos, off, factor = pos[order], off[order], factor[order]
    bounds = np.searchsorted(off, np.arange(n_days + 1))
    out = np.empty((n_days, ids.size), dtype=np.float32)
    for i in range(n_days):
        out[i] = state
        state += weights[doy[i]] * rate32
        if bounds[i + 1] > bounds[i]:
            np.multiply.at(state, pos[bounds[i] : bounds[i + 1]], factor[bounds[i] : bounds[i + 1]])
    return _logistic_index(out, cfg_veg)


def encroachment(
    rng: np.random.Generator,
    circuits: pd.DataFrame,
    trims: pd.DataFrame,
    days: pd.DatetimeIndex,
    cfg_veg: Mapping[str, Any],
    cfg_hotspot_reset: float = 0.6,
) -> tuple[np.ndarray, np.ndarray]:
    """True (hidden) vegetation encroachment ``E`` and the hidden growth factor per circuit.

    Returns ``(E, growth_factor)``: ``E`` is float32 ``(n_days, n_circuits)`` in
    ``[residual_after_trim, 1]`` with columns in ``circuits`` order; ``growth_factor`` is float64
    ``(n_circuits,)``, lognormal(0, ``growth_factor_sd``). ``E[d]`` is the state at the start of
    day d.
    ``cfg_hotspot_reset`` is ``trim.hotspot_reset_fraction`` (pass it from the trim block).
    """
    growth = rng.lognormal(0.0, float(cfg_veg["growth_factor_sd"]), len(circuits))
    scale = _canopy_scale(circuits["tree_canopy_pct"].to_numpy(), cfg_veg)
    ids = circuits["circuit_id"].to_numpy()
    return _regrowth(trims, ids, growth * scale, days, cfg_veg, cfg_hotspot_reset), growth


def encroachment_estimate(
    trims: pd.DataFrame,
    canopy: pd.Series,
    days: pd.DatetimeIndex,
    cfg_veg: Mapping[str, Any],
    cfg_hotspot_reset: float = 0.6,
) -> np.ndarray:
    """Encroachment a model could compute: the same recursion with growth factor 1.

    ``canopy`` is a Series of canopy fractions indexed by ``circuit_id``; columns follow its order.
    """
    scale = _canopy_scale(canopy.to_numpy(), cfg_veg)
    return _regrowth(trims, canopy.index, scale, days, cfg_veg, cfg_hotspot_reset)


# --------------------------------------------------------------------------------------------
# 3. equipment inventory
# --------------------------------------------------------------------------------------------


def _fractional_count(rng: np.random.Generator, expected: np.ndarray) -> np.ndarray:
    """Integer count with the given mean: floor plus a Bernoulli for the remainder."""
    base = np.floor(expected)
    return (base + (rng.random(expected.size) < expected - base)).astype(np.int64)


def _development_years(
    rng: np.random.Generator,
    circuits: pd.DataFrame,
    year_built: pd.DataFrame,
    cfg_eq: Mapping[str, Any],
    burn_in_year: float,
) -> np.ndarray:
    """Year (fractional) in which each circuit's neighbourhood was built, from ACS histograms.

    Years on or after ``burn_in_year`` are cut off (the weight of a bin is scaled by the part of it
    before the burn-in start): the equipment of every circuit already exists on that day.
    """
    columns = [name for name, _, _ in YEAR_BUILT_BINS]
    low = np.array([lo for _, lo, _ in YEAR_BUILT_BINS], dtype=float)
    high = np.array([hi for _, _, hi in YEAR_BUILT_BINS], dtype=float)
    tracts = year_built.drop_duplicates("tract_geoid")
    before = np.clip((burn_in_year - low) / (high + 1.0 - low), 0.0, 1.0)
    counts = np.nan_to_num(tracts[columns].to_numpy(dtype=float)) * before
    by_county = pd.DataFrame(counts, index=tracts["county_fips"].to_numpy()).groupby(level=0).sum()
    tract_pos = pd.Index(tracts["tract_geoid"]).get_indexer(circuits["tract_geoid"])
    weights = np.zeros((len(circuits), len(columns)))
    weights[tract_pos >= 0] = counts[tract_pos[tract_pos >= 0]]
    county = np.nan_to_num(by_county.reindex(circuits["county_fips"].to_numpy()).to_numpy(float))
    weights = np.where((weights.sum(axis=1) <= 0)[:, None], county, weights)
    fallback_year = float(
        cfg_eq.get("fallback_median_year_built", DEFAULT_FALLBACK_MEDIAN_YEAR_BUILT)
    )
    fallback = np.zeros(len(columns))
    fallback[min(int(np.searchsorted(high, fallback_year)), len(columns) - 1)] = 1.0
    weights = np.where((weights.sum(axis=1) <= 0)[:, None], fallback, weights)
    cumulative = np.cumsum(weights, axis=1)
    target = rng.random(len(circuits)) * cumulative[:, -1]
    bin_idx = np.minimum((cumulative < target[:, None]).sum(axis=1), len(columns) - 1)
    span = np.minimum(high + 1.0, burn_in_year) - low
    years = low[bin_idx] + rng.random(len(circuits)) * np.maximum(span[bin_idx], 0.0)
    return years


def _simulate_past_replacements(
    rng: np.random.Generator,
    install: np.ndarray,
    burn_in_year: float,
    beta: float,
    eta: float,
) -> np.ndarray:
    """Replace assets that outlived a Weibull lifetime before burn-in (install += life)."""
    install = install.copy()
    active = np.arange(install.size)
    while active.size:
        life = eta * rng.weibull(beta, active.size)
        replaced = (burn_in_year - install[active]) > life
        active = active[replaced]
        install[active] += life[replaced]
    return install


def _asset_ids(circuit_ids: np.ndarray, asset_type: str, number: np.ndarray) -> np.ndarray:
    """``<circuit>-<letter><nnnn>`` ids."""
    left = np.char.add(circuit_ids, f"-{ASSET_PREFIX[asset_type]}")
    return np.char.add(left, np.char.zfill(number.astype(str), 4))


def _subtypes(
    rng: np.random.Generator,
    asset_type: str,
    install_year: np.ndarray,
    cfg_eq: Mapping[str, Any],
) -> np.ndarray:
    """Subtype of each asset ("" when the type has none)."""
    assets = cfg_eq["assets"]
    n = install_year.size
    if asset_type == "cutout":
        eras = sorted(cfg_eq["porcelain_share_by_era"], key=lambda e: float(e["before_year"]))
        before = np.array([float(e["before_year"]) for e in eras])
        share = np.array([float(e["share"]) for e in eras])
        idx = np.minimum(np.searchsorted(before, install_year, side="right"), before.size - 1)
        return np.where(rng.random(n) < share[idx], "porcelain", "polymer")
    if asset_type == "arrester":
        return np.where(install_year < float(assets["arrester"]["mov_since_year"]), "sic", "mov")
    if asset_type == "conductor":
        covered = rng.random(n) < float(assets["conductor"]["covered_share"])
        return np.where(covered, "covered", "bare")
    return np.full(n, "")


def equipment_inventory(
    rng: np.random.Generator,
    circuits: pd.DataFrame,
    year_built: pd.DataFrame,
    burn_in_start: Any,
    cfg_eq: Mapping[str, Any],
) -> pd.DataFrame:
    """Overhead equipment on each circuit on ``burn_in_start``.

    Returns ``asset_id`` (str), ``circuit_id`` (str), ``asset_type`` (str), ``subtype`` (str, "" if
    none), ``install_date`` (datetime64[ns], naive) and ``frailty`` (float64, HIDDEN), sorted by
    circuit then asset type.
    """
    assets = cfg_eq["assets"]
    n_circuits = len(circuits)
    ids = circuits["circuit_id"].to_numpy(dtype=str)
    oh_mi = (circuits["length_mi"] * circuits["pct_overhead"]).to_numpy(dtype=float)
    transformers = rng.poisson(
        circuits["n_customers"].to_numpy(dtype=float)
        * circuits["pct_overhead"].to_numpy(dtype=float)
        / float(assets["transformer"]["customers_per_unit"])
    )
    counts = {
        "pole": np.maximum(rng.poisson(float(assets["pole"]["per_oh_mile"]) * oh_mi), 1),
        "transformer": transformers,
        "cutout": _fractional_count(rng, transformers * float(assets["cutout"]["per_transformer"])),
        "arrester": _fractional_count(
            rng, transformers * float(assets["arrester"]["per_transformer"])
        ),
        "conductor": rng.poisson(float(assets["conductor"]["segments_per_oh_mile"]) * oh_mi),
    }
    burn_in_year = _timestamp_year_float(burn_in_start)
    development = _development_years(rng, circuits, year_built, cfg_eq, burn_in_year)
    parts: dict[str, list[np.ndarray]] = {
        k: [] for k in ("circuit_pos", "type_pos", "number", "id", "subtype", "date", "frailty")
    }
    for type_pos, asset_type in enumerate(ASSET_TYPES):
        spec = assets[asset_type]
        count = counts[asset_type]
        circuit_pos = np.repeat(np.arange(n_circuits), count)
        number = np.arange(circuit_pos.size) - np.repeat(np.cumsum(count) - count, count) + 1
        original = np.maximum(
            development[circuit_pos] - float(spec.get("development_lead_years", 0.0)),
            float(cfg_eq["earliest_install_year"]),
        ) + rng.exponential(float(spec["renewal_years_mean"]), circuit_pos.size)
        install = _simulate_past_replacements(
            rng,
            np.minimum(original, burn_in_year),
            burn_in_year,
            float(spec["beta"]),
            float(spec.get("replacement_eta", spec["eta"])),
        )
        parts["circuit_pos"].append(circuit_pos)
        parts["type_pos"].append(np.full(circuit_pos.size, type_pos))
        parts["number"].append(number)
        parts["id"].append(_asset_ids(ids[circuit_pos], asset_type, number))
        parts["subtype"].append(_subtypes(rng, asset_type, install, cfg_eq))
        parts["date"].append(_year_float_to_dates(install))
        parts["frailty"].append(rng.lognormal(0.0, float(cfg_eq["frailty_sd"]), circuit_pos.size))
    flat = {k: np.concatenate(v) for k, v in parts.items()}
    order = np.lexsort((flat["number"], flat["type_pos"], flat["circuit_pos"]))
    asset_type = np.array(ASSET_TYPES)[flat["type_pos"]]
    return pd.DataFrame(
        {
            "asset_id": flat["id"][order],
            "circuit_id": ids[flat["circuit_pos"]][order],
            "asset_type": asset_type[order],
            "subtype": flat["subtype"][order],
            "install_date": flat["date"][order],
            "frailty": flat["frailty"][order],
        }
    )


def age_profile(state: pd.DataFrame, on_date: Any) -> pd.DataFrame:
    """Age summary by asset type on ``on_date`` for an inventory or an ``asset_state`` table.

    Returns one row per asset type with ``n``, ``mean_age_yrs`` and ``share_over_50`` (share of
    assets older than 50 years).
    """
    age = (pd.Timestamp(on_date) - state["install_date"]) / pd.Timedelta(days=DAYS_PER_YEAR)
    frame = pd.DataFrame({"asset_type": state["asset_type"].to_numpy(), "age": age.to_numpy()})
    frame["over_50"] = frame["age"] > 50.0
    grouped = frame.groupby("asset_type")
    return pd.DataFrame(
        {
            "n": grouped["age"].size(),
            "mean_age_yrs": grouped["age"].mean(),
            "share_over_50": grouped["over_50"].mean(),
        }
    )


# --------------------------------------------------------------------------------------------
# 4. replacement events
# --------------------------------------------------------------------------------------------


def _reject_probability(ages: np.ndarray, points: Mapping[Any, float]) -> np.ndarray:
    """Logistic curve through ``{age: probability}`` points (least squares on the logits)."""
    xs = np.array([float(a) for a in points])
    ps = np.array([float(p) for p in points.values()])
    slope, intercept = np.polyfit(xs, np.log(ps / (1.0 - ps)), 1)
    return 1.0 / (1.0 + np.exp(-(intercept + slope * ages)))


def _inspection_events(
    rng: np.random.Generator,
    inventory: pd.DataFrame,
    origin: np.datetime64,
    last_off: int,
    cfg_eq: Mapping[str, Any],
) -> pd.DataFrame:
    """Pole inspection rounds: rejected poles are replaced a random lag after the inspection."""
    poles = inventory.loc[inventory["asset_type"] == "pole"]
    circuit_ids, pole_circuit = np.unique(poles["circuit_id"].to_numpy(), return_inverse=True)
    cycle_days = int(round(float(cfg_eq["inspection_cycle_years"]) * DAYS_PER_YEAR))
    first = np.floor(rng.random(circuit_ids.size) * cycle_days).astype(np.int64)
    lag_lo, lag_hi = (int(v) for v in cfg_eq["replace_lag_days"])
    min_age = float(cfg_eq.get("inspection_min_age_years", DEFAULT_INSPECTION_MIN_AGE_YEARS))
    installed = _day_offsets(poles["install_date"], origin)
    frames: list[pd.DataFrame] = []
    for round_no in range(last_off // cycle_days + 1):
        inspect_off = first + round_no * cycle_days
        tested = np.flatnonzero((inspect_off <= last_off)[pole_circuit])
        age = (inspect_off[pole_circuit[tested]] - installed[tested]) / DAYS_PER_YEAR
        prob = _reject_probability(age, cfg_eq["reject_rate_points"]) * (age >= min_age)
        rejected = tested[rng.random(tested.size) < prob]
        replaced_off = inspect_off[pole_circuit[rejected]] + rng.integers(
            lag_lo, lag_hi + 1, rejected.size
        )
        within = replaced_off <= last_off
        rejected, replaced_off = rejected[within], replaced_off[within]
        installed[rejected] = replaced_off
        frames.append(
            pd.DataFrame(
                {
                    "event_date": _from_offsets(replaced_off, origin),
                    "circuit_id": poles["circuit_id"].to_numpy()[rejected],
                    "asset_id": poles["asset_id"].to_numpy()[rejected],
                    "asset_type": "pole",
                    "kind": "inspection",
                    "new_subtype": "",
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _program_events(
    rng: np.random.Generator,
    inventory: pd.DataFrame,
    origin: np.datetime64,
    last_off: int,
    cfg_eq: Mapping[str, Any],
) -> pd.DataFrame:
    """Replacement programs (porcelain -> polymer cutouts) spread uniformly over their window."""
    frames: list[pd.DataFrame] = []
    for key, asset_type, old, new in _PROGRAMS:
        program = cfg_eq.get(key)
        if program is None:
            continue
        pool = inventory.loc[
            (inventory["asset_type"] == asset_type) & (inventory["subtype"] == old)
        ]
        picked = pool.loc[(rng.random(len(pool)) < float(program["share_replaced"]))]
        window_lo = int((np.datetime64(f"{int(program['start_year'])}-01-01") - origin).astype(int))
        window_hi = int((np.datetime64(f"{int(program['end_year'])}-12-31") - origin).astype(int))
        when = rng.integers(window_lo, window_hi + 1, len(picked))
        inside = (when >= 0) & (when <= last_off)
        frames.append(
            pd.DataFrame(
                {
                    "event_date": _from_offsets(when[inside], origin),
                    "circuit_id": picked["circuit_id"].to_numpy()[inside],
                    "asset_id": picked["asset_id"].to_numpy()[inside],
                    "asset_type": asset_type,
                    "kind": "program",
                    "new_subtype": new,
                }
            )
        )
    return pd.concat(frames, ignore_index=True) if frames else _empty_events()


def _empty_events() -> pd.DataFrame:
    """An events table with no rows."""
    return pd.DataFrame(
        {
            "event_date": pd.Series([], dtype="datetime64[ns]"),
            "circuit_id": pd.Series([], dtype="str"),
            "asset_id": pd.Series([], dtype="str"),
            "asset_type": pd.Series([], dtype="str"),
            "kind": pd.Series([], dtype="str"),
            "new_subtype": pd.Series([], dtype="str"),
        }
    )


def planned_replacements(
    rng: np.random.Generator,
    inventory: pd.DataFrame,
    days: pd.DatetimeIndex,
    cfg_eq: Mapping[str, Any],
) -> pd.DataFrame:
    """Replacements dated within ``days``: pole inspection rejects plus replacement programs.

    Returns ``event_date`` (datetime64[ns]), ``circuit_id``, ``asset_id``, ``asset_type``, ``kind``
    ("inspection" or "program") and ``new_subtype`` (str, "" for poles), sorted by date. The asset's
    age resets on ``event_date``.
    """
    origin = _as_days(days[:1])[0]
    last_off = int(_day_offsets(days[-1:], origin)[0])
    events = pd.concat(
        [
            _inspection_events(rng, inventory, origin, last_off, cfg_eq),
            _program_events(rng, inventory, origin, last_off, cfg_eq),
        ],
        ignore_index=True,
    )
    return events.sort_values("event_date", kind="stable", ignore_index=True)


def asset_state(inventory: pd.DataFrame, events: pd.DataFrame, on_date: Any) -> pd.DataFrame:
    """Each asset's ``install_date`` and ``subtype`` on ``on_date`` after the events up to then.

    Returns ``asset_id``, ``asset_type``, ``circuit_id``, ``install_date`` and ``subtype`` in
    inventory order. The last event dated on or before ``on_date`` replaces the install date (with
    the event date) and the subtype (with ``new_subtype``).
    """
    due = events.loc[events["event_date"] <= pd.Timestamp(on_date)]
    due = due.sort_values("event_date", kind="stable").drop_duplicates("asset_id", keep="last")
    pos = pd.Index(inventory["asset_id"]).get_indexer(due["asset_id"])
    install = inventory["install_date"].to_numpy().copy()
    install[pos] = due["event_date"].to_numpy()
    subtype = inventory["subtype"].to_numpy().astype(object)
    subtype[pos] = due["new_subtype"].to_numpy()
    return pd.DataFrame(
        {
            "asset_id": inventory["asset_id"].to_numpy(),
            "asset_type": inventory["asset_type"].to_numpy(),
            "circuit_id": inventory["circuit_id"].to_numpy(),
            "install_date": install,
            "subtype": pd.Series(subtype, dtype="str"),
        }
    )


# --------------------------------------------------------------------------------------------
# 5. equipment hazard
# --------------------------------------------------------------------------------------------


def _multipliers(subtypes: pd.Series | np.ndarray, table: Mapping[str, float]) -> np.ndarray:
    """Hazard multiplier per subtype (1.0 for subtypes not in the table)."""
    return pd.Series(np.asarray(subtypes)).map(dict(table)).fillna(1.0).to_numpy(np.float32)


def equipment_hazard(
    inventory: pd.DataFrame,
    events: pd.DataFrame,
    days: pd.DatetimeIndex,
    cfg_eq: Mapping[str, Any],
    circuit_ids: Sequence[str] | np.ndarray | pd.Index | None = None,
    ref_date: Any = None,
) -> tuple[dict[str, np.ndarray], float]:
    """Expected equipment failures per day per circuit, by asset group.

    Weibull hazard ``(beta/eta)(age/eta)^(beta-1)`` per year, times the subtype multiplier and the
    asset's frailty, summed over a circuit's assets of each type and divided by 365.25. Ages are
    evaluated on the first of each month and held constant within the month. ``days`` must be
    consecutive daily dates. Columns follow ``circuit_ids`` (default: order of first appearance in
    the inventory).

    Returns ``(hazard, H_ref)``. ``hazard`` maps ``pole``, ``transformer``, ``cutout``,
    ``arrester``, ``conductor`` and ``total`` to float32 ``(n_days, n_circuits)``. ``H_ref`` is the
    median over circuits of ``total`` on ``ref_date`` (default: the first day).
    """
    ids = pd.Index(pd.unique(inventory["circuit_id"]) if circuit_ids is None else circuit_ids)
    month_starts = pd.date_range(days[0].replace(day=1), days[-1], freq="MS")
    month_of_day = (days.year - month_starts[0].year) * 12 + days.month - month_starts[0].month
    origin = _as_days(month_starts[:1])[0]
    eval_off = _day_offsets(month_starts, origin)
    table = cfg_eq["subtype_hazard_mult"]

    type_code = pd.Index(ASSET_TYPES).get_indexer(inventory["asset_type"])
    order = np.argsort(type_code, kind="stable")
    rank = np.empty(order.size, dtype=np.int64)
    rank[order] = np.arange(order.size)
    install = _day_offsets(inventory["install_date"], origin)[order].astype(np.float32)
    mult = _multipliers(inventory["subtype"], table)[order]
    frailty = inventory["frailty"].to_numpy(np.float32)[order]
    circuit_pos = ids.get_indexer(inventory["circuit_id"])[order]
    bounds = np.searchsorted(type_code[order], np.arange(len(ASSET_TYPES) + 1))

    ev_sorted = events.sort_values("event_date", kind="stable")
    ev_pos = rank[pd.Index(inventory["asset_id"]).get_indexer(ev_sorted["asset_id"])]
    ev_off = _day_offsets(ev_sorted["event_date"], origin)
    ev_mult = _multipliers(ev_sorted["new_subtype"], table)

    monthly = {t: np.zeros((month_starts.size, ids.size), dtype=np.float32) for t in ASSET_TYPES}
    applied = 0
    for m, today in enumerate(eval_off):
        upto = int(np.searchsorted(ev_off, today, side="right"))
        install[ev_pos[applied:upto]] = ev_off[applied:upto]
        mult[ev_pos[applied:upto]] = ev_mult[applied:upto]
        applied = upto
        for t, asset_type in enumerate(ASSET_TYPES):
            sl = slice(bounds[t], bounds[t + 1])
            beta = float(cfg_eq["assets"][asset_type]["beta"])
            eta = float(cfg_eq["assets"][asset_type]["eta"])
            age = np.maximum(
                (today - install[sl]) / np.float32(DAYS_PER_YEAR), MIN_HAZARD_AGE_YEARS
            )
            rate = (beta / eta) * (age / np.float32(eta)) ** np.float32(beta - 1.0)
            rate *= mult[sl] * frailty[sl]
            summed = np.bincount(circuit_pos[sl], weights=rate, minlength=ids.size)
            monthly[asset_type][m] = summed / DAYS_PER_YEAR
    hazard = {t: monthly[t][month_of_day] for t in ASSET_TYPES}
    hazard["total"] = sum(hazard[t] for t in ASSET_TYPES)
    ref_idx = min(int(days.searchsorted(pd.Timestamp(ref_date or days[0]))), len(days) - 1)
    return hazard, float(np.median(hazard["total"][ref_idx]))


# --------------------------------------------------------------------------------------------
# 6. hidden health
# --------------------------------------------------------------------------------------------


def health_series(
    rng: np.random.Generator,
    encroachment_true: np.ndarray,
    hazard_total: np.ndarray,
    h_ref: float,
    cfg_health: Mapping[str, Any],
) -> np.ndarray:
    """Hidden health (lower is worse), float32 ``(n_days, n_circuits)``.

    ``health = Normal(0, static_sd) per circuit - veg_coef x E - equip_coef x log(hazard / H_ref)``.
    """
    static = rng.normal(0.0, float(cfg_health["static_sd"]), encroachment_true.shape[1])
    ratio = np.maximum(hazard_total / np.float32(h_ref), np.float32(MIN_HAZARD_RATIO))
    health = np.float32(cfg_health["veg_coef"]) * encroachment_true
    health += np.float32(cfg_health["equip_coef"]) * np.log(ratio)
    np.negative(health, out=health)
    health += static.astype(np.float32)
    return health


# --------------------------------------------------------------------------------------------
# 7. orchestrator
# --------------------------------------------------------------------------------------------


@dataclass
class Condition:
    """Output of :func:`build`. Fields marked HIDDEN are for the generator only."""

    trims: pd.DataFrame
    inventory: pd.DataFrame  # without frailty
    inventory_hidden: pd.DataFrame  # HIDDEN: asset_id, frailty
    events: pd.DataFrame
    E: np.ndarray  # HIDDEN: true encroachment, float32 (days_out, circuits)
    E_est_full: np.ndarray  # estimate (growth factor 1) on every day from burn-in start
    days_full: pd.DatetimeIndex
    hazard: dict[str, np.ndarray]  # days_out
    H_ref: float
    health: np.ndarray  # HIDDEN
    growth_factor: np.ndarray  # HIDDEN


def build(
    rng: np.random.Generator,
    circuits: pd.DataFrame,
    year_built: pd.DataFrame,
    cfg_condition: Mapping[str, Any],
    days_out: pd.DatetimeIndex,
) -> Condition:
    """Simulate trims, encroachment, equipment, replacements, hazard and health.

    Trims, encroachment and replacements run from ``burn_in_start`` to ``days_out[-1]``; arrays for
    the singles simulator (``E``, ``hazard``, ``health``) cover ``days_out`` only. ``days_out`` must
    be consecutive daily dates.
    """
    cfg_trim = cfg_condition["trim"]
    cfg_veg = cfg_condition["vegetation"]
    cfg_eq = cfg_condition["equipment"]
    days_full = pd.date_range(cfg_condition["burn_in_start"], days_out[-1], freq="D")
    first_out = int(days_full.searchsorted(days_out[0]))
    reset = float(cfg_trim["hotspot_reset_fraction"])

    trims = trim_schedule(rng, circuits, days_full, cfg_trim)
    e_full, growth = encroachment(rng, circuits, trims, days_full, cfg_veg, reset)
    canopy = pd.Series(circuits["tree_canopy_pct"].to_numpy(), index=circuits["circuit_id"])
    e_est = encroachment_estimate(trims, canopy, days_full, cfg_veg, reset)
    full_inventory = equipment_inventory(
        rng, circuits, year_built, cfg_condition["burn_in_start"], cfg_eq
    )
    events = planned_replacements(rng, full_inventory, days_full, cfg_eq)
    hazard, h_ref = equipment_hazard(
        full_inventory,
        events,
        days_out,
        cfg_eq,
        circuit_ids=circuits["circuit_id"],
        ref_date=days_out[0],
    )
    e_out = e_full[first_out : first_out + len(days_out)].copy()
    health = health_series(rng, e_out, hazard["total"], h_ref, cfg_condition["health"])
    return Condition(
        trims=trims,
        inventory=full_inventory.drop(columns="frailty"),
        inventory_hidden=full_inventory[["asset_id", "frailty"]].copy(),
        events=events,
        E=e_out,
        E_est_full=e_est,
        days_full=days_full,
        hazard=hazard,
        H_ref=h_ref,
        health=health,
        growth_factor=growth,
    )

"""Unit tests for the synthetic circuit-condition generator (trims, vegetation, equipment)."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pandas as pd
import pytest

from outage.config import Config
from outage.synthetic import condition as cd

pytestmark = pytest.mark.unit

BIN_COLUMNS = [name for name, _, _ in cd.YEAR_BUILT_BINS]
# Rough share of SE Michigan housing units by decade built (oldest first); used for calibration.
TYPICAL_SHARES = np.array([0.13, 0.09, 0.16, 0.12, 0.13, 0.07, 0.10, 0.09, 0.04, 0.01])


def _cond(cfg: Config) -> dict[str, Any]:
    """A private copy of the real ``condition`` config block."""
    return copy.deepcopy(cfg.syn("condition"))


def _circuits(n: int = 12, seed: int = 0, county: str = "26163") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "circuit_id": [f"C{i:03d}" for i in range(n)],
            "county_fips": county,
            "length_mi": np.exp(rng.normal(1.8, 0.4, n)),
            "pct_overhead": rng.beta(5, 3, n),
            "n_customers": rng.integers(800, 2500, n),
            "tree_canopy_pct": rng.beta(3, 4, n),
            "tract_geoid": [f"T{i % 4}" for i in range(n)],
        }
    )


def _year_built(
    counts: dict[str, list[float]] | None = None, county: str = "26163"
) -> pd.DataFrame:
    """Tract histograms: by default T0..T3, each with the typical SE Michigan shares."""
    counts = counts or {f"T{i}": list(TYPICAL_SHARES * 1000) for i in range(4)}
    rows = []
    for tract, values in counts.items():
        rows.append(
            {
                "tract_geoid": tract,
                "county_fips": county,
                **dict(zip(BIN_COLUMNS, values, strict=True)),
            }
        )
    frame = pd.DataFrame(rows)
    frame["units_total"] = frame[BIN_COLUMNS].sum(axis=1)
    frame["median_year_built"] = 1960.0
    return frame


def _decade(index: int, n: float = 1000.0) -> list[float]:
    """A histogram with every unit in one ACS decade (0 = 1939 or earlier)."""
    values = [0.0] * len(BIN_COLUMNS)
    values[index] = n
    return values


def _trim_cfg(cfg: Config, **changes: Any) -> dict[str, Any]:
    trim = _cond(cfg)["trim"]
    trim.update(changes)
    return trim


def _trims(rows: list[tuple[str, str, str]]) -> pd.DataFrame:
    """(circuit, date, kind) rows as a trims table."""
    return pd.DataFrame(
        {
            "circuit_id": [r[0] for r in rows],
            "trim_date": pd.to_datetime([r[1] for r in rows]).astype("datetime64[ns]"),
            "kind": [r[2] for r in rows],
            "miles": 1.0,
        }
    )


def _inventory(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Hand-made inventory; missing columns get defaults."""
    frame = pd.DataFrame(rows)
    frame["asset_id"] = [f"{c}-x{i:04d}" for i, c in enumerate(frame["circuit_id"])]
    frame["install_date"] = pd.to_datetime(frame["install_date"]).astype("datetime64[ns]")
    if "subtype" not in frame:
        frame["subtype"] = ""
    if "frailty" not in frame:
        frame["frailty"] = 1.0
    return frame


# --------------------------------------------------------------------------------------------
# trim schedule
# --------------------------------------------------------------------------------------------


def test_capacity_share_uses_last_entry_started_and_first_entry_before_all(cfg: Config) -> None:
    # Arrange
    entries = _cond(cfg)["trim"]["capacity_share_by_year"]
    # Act
    shares = [cd._capacity_share(entries, y) for y in (2000, 2008, 2015, 2016, 2018, 2019, 2030)]
    # Assert
    assert shares == [0.11, 0.11, 0.11, 0.14, 0.14, 0.175, 0.175]


def test_trim_schedule_layout_dates_and_initial_backlog(cfg: Config) -> None:
    # Arrange
    circuits = _circuits(15)
    days = pd.date_range("2008-01-01", "2012-12-31")
    # Act
    trims = cd.trim_schedule(np.random.default_rng(1), circuits, days, _cond(cfg)["trim"])
    # Assert
    assert list(trims.columns) == ["circuit_id", "trim_date", "kind", "miles"]
    assert str(trims["trim_date"].dtype) == "datetime64[ns]"
    assert trims["kind"].isin(["cycle", "hotspot"]).all()
    keys = list(zip(trims["circuit_id"], trims["trim_date"], strict=True))
    assert keys == sorted(keys)
    initial = trims.groupby("circuit_id")["trim_date"].min()
    low, high = cfg.syn("condition.trim.initial_last_trim_years")
    ages = (days[0] - initial) / pd.Timedelta(days=365.25)
    assert ((ages >= 1 / 365.25) & (ages <= high + 0.01)).all()
    later = trims.loc[trims["trim_date"] >= days[0]]
    assert later["trim_date"].max() <= days[-1]
    assert low == 0.0


def test_trim_capacity_respected_and_most_overdue_picked_first(cfg: Config) -> None:
    # Arrange: 20 equal circuits, capacity for ~3 of them in 2008, almost no noise
    circuits = _circuits(20)
    circuits["length_mi"] = 10.0
    circuits["pct_overhead"] = 1.0
    trim = _trim_cfg(
        cfg,
        capacity_share_by_year=[{"from_year": 2008, "share": 0.15}],
        priority_noise_sd=1e-9,
        hotspot_daily_prob=0.0,
        min_years_between_trims=0.0,
    )
    days = pd.date_range("2008-01-01", "2009-12-31")
    # Act
    trims = cd.trim_schedule(np.random.default_rng(2), circuits, days, trim)
    # Assert
    initial = trims.groupby("circuit_id")["trim_date"].min()
    in_2008 = trims.loc[(trims["trim_date"] >= days[0]) & (trims["trim_date"].dt.year == 2008)]
    assert len(in_2008) == 3  # 0.15 x 200 miles = 30 miles -> the third circuit crosses the cap
    oldest = set(initial.sort_values().index[:3])
    assert set(in_2008["circuit_id"]) == oldest
    assert in_2008["miles"].sum() == pytest.approx(30.0)


def test_trims_respect_min_gap_and_never_precede_previous_trim(cfg: Config) -> None:
    # Arrange: capacity large enough to trim everybody every year if it were allowed
    circuits = _circuits(10)
    trim = _trim_cfg(
        cfg,
        capacity_share_by_year=[{"from_year": 2008, "share": 1.0}],
        min_years_between_trims=2.0,
        hotspot_daily_prob=0.0,
    )
    days = pd.date_range("2008-01-01", "2015-12-31")
    # Act
    trims = cd.trim_schedule(np.random.default_rng(3), circuits, days, trim)
    # Assert
    gaps = trims.groupby("circuit_id")["trim_date"].diff().dropna()
    assert (gaps >= pd.Timedelta(days=2 * 365.25 - 1)).all()
    assert (trims["trim_date"].dt.month.value_counts(normalize=True).loc[[1, 2]].sum()) < 0.25


def test_hotspot_trims_only_when_overdue_if_factor_is_zero(cfg: Config) -> None:
    # Arrange
    circuits = _circuits(20)
    trim = _trim_cfg(
        cfg,
        capacity_share_by_year=[{"from_year": 2008, "share": 0.0}],
        hotspot_daily_prob=0.01,
        hotspot_not_overdue_factor=0.0,
        hotspot_overdue_yrs=3.0,
    )
    days = pd.date_range("2008-01-01", "2010-12-31")
    # Act
    trims = cd.trim_schedule(np.random.default_rng(4), circuits, days, trim)
    # Assert
    hot = trims.loc[trims["kind"] == "hotspot"]
    assert len(hot) > 0
    assert (hot["miles"] == 0.0).all()
    ages = cd.years_since_last_cycle_trim(trims, circuits["circuit_id"], days)
    pos = pd.Index(circuits["circuit_id"]).get_indexer(hot["circuit_id"])
    rows = days.get_indexer(hot["trim_date"])
    assert (ages[rows, pos] > 3.0).all()
    assert not hot.duplicated(["circuit_id", "trim_date"]).any()


def test_trim_schedule_handles_partial_first_and_last_year(cfg: Config) -> None:
    # Arrange
    circuits = _circuits(10)
    days = pd.date_range("2008-07-01", "2009-03-31")
    # Act
    trims = cd.trim_schedule(np.random.default_rng(5), circuits, days, _cond(cfg)["trim"])
    # Assert
    in_window = trims.loc[trims["trim_date"] >= days[0], "trim_date"]
    assert in_window.min() >= days[0]
    assert in_window.max() <= days[-1]


def test_years_since_last_cycle_trim_uses_only_trims_strictly_before_the_day() -> None:
    # Arrange
    trims = _trims(
        [
            ("A", "2019-12-01", "cycle"),
            ("A", "2020-01-10", "cycle"),
            ("A", "2020-01-12", "hotspot"),
            ("Z", "2020-01-05", "cycle"),  # not a known circuit
        ]
    )
    days = pd.DatetimeIndex(["2020-01-09", "2020-01-10", "2020-01-11", "2020-01-20"])
    # Act
    out = cd.years_since_last_cycle_trim(trims, ["A", "B"], days)
    # Assert
    assert out.shape == (4, 2) and out.dtype == np.float32
    assert out[0, 0] == pytest.approx(39 / 365.25, rel=1e-4)  # 2019-12-01 -> 01-09
    assert out[1, 0] == pytest.approx(40 / 365.25, rel=1e-4)  # the trim ON the 10th is not seen
    assert out[2, 0] == pytest.approx(1 / 365.25, rel=1e-4)  # from the 11th it counts
    assert out[3, 0] == pytest.approx(10 / 365.25, rel=1e-4)  # hot-spot trim ignored
    assert np.isnan(out[:, 1]).all()  # circuit B has no trims


# --------------------------------------------------------------------------------------------
# vegetation
# --------------------------------------------------------------------------------------------


def test_growth_weights_sum_to_one_and_are_zero_outside_the_season(cfg: Config) -> None:
    # Arrange
    season = _cond(cfg)["vegetation"]["growth_season"]
    # Act
    w = cd.growth_weights(season)
    # Assert
    assert w[1:366].sum() == pytest.approx(1.0)
    assert (w[: season["start_doy"] + 1] == 0).all() and (w[season["end_doy"] :] == 0).all()
    assert w.argmax() == season["peak_doy"]


def _veg_inputs(cfg: Config, canopy: list[float]) -> tuple[pd.DataFrame, dict[str, Any]]:
    circuits = _circuits(len(canopy))
    circuits["tree_canopy_pct"] = canopy
    veg = _cond(cfg)["vegetation"]
    veg["growth_factor_sd"] = 0.0
    return circuits, veg


def test_encroachment_resets_after_trim_and_grows_only_in_season(cfg: Config) -> None:
    # Arrange: one cycle trim on 2010-03-01 after an old initial trim, then one hot-spot trim
    circuits, veg = _veg_inputs(cfg, [0.3, 0.3])
    circuits = circuits.assign(circuit_id=["A", "B"])
    trims = _trims(
        [
            ("A", "1995-01-01", "cycle"),
            ("A", "2010-03-01", "cycle"),
            ("A", "2011-08-01", "hotspot"),
            ("B", "2005-01-01", "cycle"),
        ]
    )
    days = pd.date_range("2010-01-01", "2012-12-31")
    # Act
    e, growth = cd.encroachment(np.random.default_rng(1), circuits, trims, days, veg, 0.6)
    # Assert
    idx = days.get_indexer
    residual = veg["residual_after_trim"]
    assert e.dtype == np.float32 and e.shape == (len(days), 2)
    assert np.allclose(growth, 1.0)
    assert e[idx(["2010-02-28"])[0], 0] > 0.9  # fifteen years of regrowth: saturated
    assert e[idx(["2010-03-02"])[0], 0] == pytest.approx(residual, abs=1e-5)  # reset
    assert e[idx(["2010-03-01"])[0], 0] > 0.9  # a trim ON the day shows from the next day
    assert (e >= residual - 1e-6).all() and (e <= 1.0 + 1e-6).all()
    winter = e[idx(["2011-01-15", "2011-03-31"]), 0]
    assert winter[0] == pytest.approx(winter[1], abs=1e-6)  # no growth before the season
    season = e[idx(["2010-05-01", "2010-07-01", "2010-09-30"]), 0]
    assert season[0] < season[1] < season[2]
    before_hot, after_hot = e[idx(["2011-07-31", "2011-08-02"]), 0]
    assert residual < after_hot < before_hot  # partial reset
    assert e[idx(["2012-12-31"]), 1] > 0.97  # B is never trimmed again


def test_encroachment_grows_faster_under_heavier_canopy_and_nan_uses_reference(
    cfg: Config,
) -> None:
    # Arrange
    circuits, veg = _veg_inputs(cfg, [0.05, 0.60, np.nan, veg_ref := 0.30])
    assert veg_ref == veg["canopy_ref"]
    trims = _trims([(c, "2010-01-01", "cycle") for c in circuits["circuit_id"]])
    days = pd.date_range("2010-01-01", "2011-12-31")
    # Act
    e, _ = cd.encroachment(np.random.default_rng(1), circuits, trims, days, veg)
    # Assert
    last = e[-1]
    assert last[0] < last[3] < last[1]
    assert last[2] == pytest.approx(last[3])


def test_encroachment_without_prior_trim_starts_saturated(cfg: Config) -> None:
    # Arrange
    circuits, veg = _veg_inputs(cfg, [0.3])
    trims = _trims([("other", "2010-06-01", "cycle")])  # no trim for C000 at all
    days = pd.date_range("2010-01-01", "2010-12-31")
    # Act
    e, _ = cd.encroachment(np.random.default_rng(1), circuits, trims, days, veg)
    # Assert
    assert e[0, 0] > 0.99


def test_encroachment_estimate_matches_truth_when_growth_factor_is_one(cfg: Config) -> None:
    # Arrange
    circuits = _circuits(12)
    cfg_c = _cond(cfg)
    cfg_c["vegetation"]["growth_factor_sd"] = 0.0
    days = pd.date_range("2008-01-01", "2013-12-31")
    trims = cd.trim_schedule(np.random.default_rng(1), circuits, days, cfg_c["trim"])
    canopy = pd.Series(circuits["tree_canopy_pct"].to_numpy(), index=circuits["circuit_id"])
    # Act
    truth, _ = cd.encroachment(np.random.default_rng(2), circuits, trims, days, cfg_c["vegetation"])
    est = cd.encroachment_estimate(trims, canopy, days, cfg_c["vegetation"])
    # Assert
    assert np.allclose(truth, est, atol=1e-6)


def test_encroachment_estimate_differs_from_truth_with_hidden_growth_factor(cfg: Config) -> None:
    # Arrange
    circuits = _circuits(12)
    cfg_c = _cond(cfg)
    cfg_c["vegetation"]["growth_factor_sd"] = 0.6
    days = pd.date_range("2008-01-01", "2013-12-31")
    trims = cd.trim_schedule(np.random.default_rng(1), circuits, days, cfg_c["trim"])
    canopy = pd.Series(circuits["tree_canopy_pct"].to_numpy(), index=circuits["circuit_id"])
    # Act
    truth, growth = cd.encroachment(
        np.random.default_rng(2), circuits, trims, days, cfg_c["vegetation"]
    )
    est = cd.encroachment_estimate(trims, canopy, days, cfg_c["vegetation"])
    # Assert
    assert growth.std() > 0.2
    assert np.abs(truth - est).max() > 0.05
    assert np.corrcoef(truth[-1], est[-1])[0, 1] > 0.3


def test_encroachment_estimate_follows_canopy_order_and_ignores_unknown_trims(cfg: Config) -> None:
    # Arrange
    veg = _cond(cfg)["vegetation"]
    canopy = pd.Series([0.3, 0.3], index=["B", "A"])
    trims = _trims(
        [
            ("A", "2009-01-01", "cycle"),
            ("B", "2005-01-01", "cycle"),
            ("Z", "2010-02-01", "cycle"),  # unknown circuit
            ("A", "2015-01-01", "cycle"),  # after the last day
        ]
    )
    days = pd.date_range("2010-01-01", "2010-12-31")
    # Act
    e = cd.encroachment_estimate(trims, canopy, days, veg)
    # Assert
    assert e.shape == (365, 2)
    assert e[-1, 0] > e[-1, 1]  # column 0 is B (trimmed in 2005), column 1 is A (2009)


# --------------------------------------------------------------------------------------------
# equipment inventory
# --------------------------------------------------------------------------------------------


def test_inventory_layout_ids_and_counts_scale_with_miles_and_customers(cfg: Config) -> None:
    # Arrange
    eq = _cond(cfg)["equipment"]
    circuits = _circuits(6)
    circuits["length_mi"] = [0.0001, 5, 20, 5, 5, 5]
    circuits["pct_overhead"] = [0.1, 1.0, 1.0, 1.0, 1.0, 0.5]
    circuits["n_customers"] = [100, 1000, 1000, 100, 4000, 1000]
    # Act
    inv = cd.equipment_inventory(
        np.random.default_rng(1), circuits, _year_built(), "2008-01-01", eq
    )
    # Assert
    assert list(inv.columns) == [
        "asset_id",
        "circuit_id",
        "asset_type",
        "subtype",
        "install_date",
        "frailty",
    ]
    assert inv["asset_id"].is_unique
    assert inv["asset_id"].str.match(r"^C\d{3}-[ptcaw]\d{4}$").all()
    assert str(inv["install_date"].dtype) == "datetime64[ns]"
    assert (inv["frailty"] > 0).all()
    counts = inv.groupby(["circuit_id", "asset_type"]).size().unstack(fill_value=0)
    assert counts.loc["C000", "pole"] >= 1  # at least one pole even on a tiny circuit
    assert counts.loc["C002", "pole"] > 2 * counts.loc["C001", "pole"]  # ~4x the miles
    assert counts.loc["C004", "transformer"] > 5 * counts.loc["C003", "transformer"]
    assert counts.loc["C001", "transformer"] > 1.5 * counts.loc["C005", "transformer"]
    per = eq["assets"]["cutout"]["per_transformer"]
    expect = counts["transformer"] * per
    assert ((counts["cutout"] - expect).abs() <= 1).all()
    assert (counts["arrester"] == counts["transformer"]).all()
    assert inv.loc[inv["asset_type"].isin(["pole", "transformer"]), "subtype"].eq("").all()
    ordered = list(zip(inv["circuit_id"], inv["asset_type"].map(cd.ASSET_TYPES.index), strict=True))
    assert ordered == sorted(ordered)


def test_subtypes_follow_install_era_and_config(cfg: Config) -> None:
    # Arrange
    eq = _cond(cfg)["equipment"]
    eq["porcelain_share_by_era"] = [
        {"before_year": 1990, "share": 1.0},
        {"before_year": 2005, "share": 0.0},
        {"before_year": 9999, "share": 0.0},
    ]
    eq["assets"]["arrester"]["mov_since_year"] = 1985
    eq["assets"]["conductor"]["covered_share"] = 1.0
    eq["assets"]["cutout"]["renewal_years_mean"] = 30
    eq["assets"]["arrester"]["renewal_years_mean"] = 30
    circuits = _circuits(10)
    # Act
    inv = cd.equipment_inventory(
        np.random.default_rng(1), circuits, _year_built(), "2008-01-01", eq
    )
    # Assert
    year = inv["install_date"].dt.year
    cut = inv["asset_type"] == "cutout"
    assert (inv.loc[cut & (year < 1990), "subtype"] == "porcelain").all()
    assert (inv.loc[cut & (year >= 1990), "subtype"] == "polymer").all()
    assert (cut & (year < 1990)).sum() > 0 and (cut & (year >= 1990)).sum() > 0
    arr = inv["asset_type"] == "arrester"
    assert (inv.loc[arr & (year < 1985), "subtype"] == "sic").all()
    assert (inv.loc[arr & (year >= 1985), "subtype"] == "mov").all()
    assert (arr & (year < 1985)).sum() > 0 and (arr & (year >= 1985)).sum() > 0
    assert (inv.loc[inv["asset_type"] == "conductor", "subtype"] == "covered").all()
    eq["assets"]["conductor"]["covered_share"] = 0.0
    bare = cd.equipment_inventory(np.random.default_rng(1), circuits, _year_built(), "2008", eq)
    assert (bare.loc[bare["asset_type"] == "conductor", "subtype"] == "bare").all()


def test_acs_histogram_drives_install_years(cfg: Config) -> None:
    # Arrange: T0 all built before 1940, T1 all built 2000-2009 (cut off at the 2008 burn-in)
    eq = _cond(cfg)["equipment"]
    eq["assets"]["pole"]["development_lead_years"] = 0
    year_built = _year_built(
        {"T0": _decade(0), "T1": _decade(7), "T2": _decade(4), "T3": _decade(4)}
    )
    circuits = _circuits(8)
    circuits["tract_geoid"] = ["T0", "T1"] * 4
    # Act
    inv = cd.equipment_inventory(np.random.default_rng(1), circuits, year_built, "2008-01-01", eq)
    # Assert
    poles = inv.loc[inv["asset_type"] == "pole"]
    by_tract = poles.assign(
        t=poles["circuit_id"].map(dict(zip(circuits.circuit_id, circuits.tract_geoid, strict=True)))
    )
    median = by_tract.groupby("t")["install_date"].median()
    assert median["T0"] < pd.Timestamp("1960-01-01")
    assert median["T1"] > pd.Timestamp("1998-01-01")
    assert (inv["install_date"] <= pd.Timestamp("2008-01-01")).all()
    assert (inv["install_date"] >= pd.Timestamp(f"{eq['earliest_install_year']}-01-01")).all()


def test_missing_tract_falls_back_to_county_then_config_year(cfg: Config) -> None:
    # Arrange: tract T9 is unknown -> county histogram (all 1940s); county 26999 unknown -> 1925;
    # tract T8 is all "built 2020 or later" so it is cut off at the burn-in start -> fallback too
    eq = _cond(cfg)["equipment"]
    eq["fallback_median_year_built"] = 1925
    eq["assets"]["pole"]["development_lead_years"] = 0
    eq["assets"]["pole"]["renewal_years_mean"] = 1
    year_built = _year_built({"T0": _decade(1), "T8": _decade(9), "T7": [0.0] * 10})
    circuits = _circuits(3)
    circuits["tract_geoid"] = ["T9", "T9", "T8"]
    circuits["county_fips"] = ["26163", "26999", "26163"]
    # Act
    inv = cd.equipment_inventory(np.random.default_rng(1), circuits, year_built, "2008-01-01", eq)
    # Assert
    dev = cd._development_years(np.random.default_rng(1), circuits, year_built, eq, 2008.0)
    assert 1940 <= dev[0] < 1950  # county histogram: all 1940s
    assert 1920 <= dev[1] < 1940  # fallback decade holds 1925: 1939 or earlier
    assert 1940 <= dev[2] < 1950  # T8 has no usable weight -> county histogram (T0's decade)
    poles = inv.loc[inv["asset_type"] == "pole"]
    assert poles.groupby("circuit_id")["install_date"].median().max() < pd.Timestamp("1995-01-01")


def test_pre_burn_in_replacements_make_assets_younger(cfg: Config) -> None:
    # Arrange: all circuits very old; cutouts get an extremely short replacement life
    eq = _cond(cfg)["equipment"]
    eq["assets"]["cutout"]["replacement_eta"] = 0.5
    circuits = _circuits(6)
    year_built = _year_built({f"T{i}": _decade(0) for i in range(4)})
    # Act
    inv = cd.equipment_inventory(np.random.default_rng(1), circuits, year_built, "2008-01-01", eq)
    # Assert
    profile = cd.age_profile(inv, "2008-01-01")
    assert profile.loc["cutout", "mean_age_yrs"] < 2.0
    assert profile.loc["transformer", "mean_age_yrs"] > 30.0
    assert profile.loc["cutout", "share_over_50"] == 0.0


def test_simulate_past_replacements_leaves_new_assets_alone() -> None:
    # Arrange
    install = np.array([2008.0, 1900.0])
    # Act
    out = cd._simulate_past_replacements(np.random.default_rng(1), install, 2008.0, 2.0, 1.0)
    # Assert
    assert out[0] == 2008.0
    assert out[1] > 2000.0  # a 108-year-old asset with a ~1 year life was replaced again and again


def test_default_config_pole_age_profile_matches_dte_figures(cfg: Config) -> None:
    # Arrange: 300 circuits, typical SE Michigan housing age, 2008 burn-in, 2025 end date
    eq = _cond(cfg)["equipment"]
    circuits = _circuits(300, seed=3)
    year_built = _year_built({f"T{i}": list(TYPICAL_SHARES * 1000) for i in range(4)})
    days = pd.date_range("2008-01-01", "2025-12-31")
    rng = np.random.default_rng(11)
    # Act
    inv = cd.equipment_inventory(rng, circuits, year_built, "2008-01-01", eq)
    events = cd.planned_replacements(rng, inv, days, eq)
    profile = cd.age_profile(cd.asset_state(inv, events, days[-1]), days[-1])
    # Assert: DTE reports an average pole age of 48 years with 49% older than 50
    assert profile.loc["pole", "mean_age_yrs"] == pytest.approx(48.0, abs=5.0)
    assert profile.loc["pole", "share_over_50"] == pytest.approx(0.49, abs=0.10)
    assert profile.loc["transformer", "mean_age_yrs"] < profile.loc["pole", "mean_age_yrs"]


# --------------------------------------------------------------------------------------------
# replacement events
# --------------------------------------------------------------------------------------------


def test_reject_probability_passes_through_the_configured_points() -> None:
    # Arrange
    points = {50: 0.10, 75: 0.30}
    ages = np.array([10.0, 50.0, 75.0, 100.0])
    # Act
    prob = cd._reject_probability(ages, points)
    # Assert
    assert prob[1] == pytest.approx(0.10) and prob[2] == pytest.approx(0.30)
    assert np.all(np.diff(prob) > 0)
    assert prob[0] < 0.02


def _old_young_poles() -> pd.DataFrame:
    rows = []
    for circuit, installed in (("A", "2010-01-01"), ("B", "1980-01-01"), ("C", "1940-01-01")):
        rows += [{"circuit_id": circuit, "asset_type": "pole", "install_date": installed}] * 600
    return _inventory(rows)


def test_inspection_rejections_rise_with_age_and_skip_young_poles(cfg: Config) -> None:
    # Arrange: pole ages in 2020 are 10 (A), 40 (B) and 80 (C) years
    eq = _cond(cfg)["equipment"]
    eq.pop("porcelain_cutout_program")
    inv = _old_young_poles()
    days = pd.date_range("2020-01-01", "2049-12-31")
    # Act
    events = cd.planned_replacements(np.random.default_rng(1), inv, days, eq)
    # Assert
    counts = events.groupby("circuit_id").size()
    assert "A" not in counts.index or counts["A"] < 0.3 * counts["C"]
    assert counts["B"] > 0 and counts["C"] > counts["B"] * 1.5
    assert (events["kind"] == "inspection").all() and (events["new_subtype"] == "").all()
    assert events["event_date"].between(days[0], days[-1]).all()
    assert events["event_date"].is_monotonic_increasing
    assert str(events["event_date"].dtype) == "datetime64[ns]"
    assert list(events.columns) == [
        "event_date",
        "circuit_id",
        "asset_id",
        "asset_type",
        "kind",
        "new_subtype",
    ]
    # a replaced pole is new, so it is not rejected again in the following rounds
    assert events["asset_id"].value_counts().max() <= 2


def test_inspection_min_age_override_tests_young_poles_too(cfg: Config) -> None:
    # Arrange
    eq = _cond(cfg)["equipment"]
    eq.pop("porcelain_cutout_program")
    eq["inspection_min_age_years"] = 0
    inv = _old_young_poles()
    days = pd.date_range("2020-01-01", "2031-12-31")  # at least one full inspection cycle
    # Act
    events = cd.planned_replacements(np.random.default_rng(1), inv, days, eq)
    # Assert
    assert (events["circuit_id"] == "A").sum() > 0


def _cutout_inventory(n: int = 400) -> pd.DataFrame:
    rows = [{"circuit_id": "A", "asset_type": "cutout", "install_date": "1985-06-01"}] * n
    rows += [{"circuit_id": "A", "asset_type": "cutout", "install_date": "2001-06-01"}] * n
    inv = _inventory(rows)
    inv["subtype"] = ["porcelain"] * n + ["polymer"] * n
    arr = _inventory(
        [{"circuit_id": "B", "asset_type": "arrester", "install_date": "1980-01-01"}] * n
    )
    arr["subtype"] = "sic"
    return pd.concat([inv, arr.assign(asset_id=arr["asset_id"] + "b")], ignore_index=True)


def test_program_converts_porcelain_to_polymer_inside_its_window(cfg: Config) -> None:
    # Arrange
    eq = _cond(cfg)["equipment"]
    eq["porcelain_cutout_program"] = {"start_year": 2019, "end_year": 2020, "share_replaced": 0.5}
    inv = _cutout_inventory()
    days = pd.date_range("2018-01-01", "2022-12-31")
    # Act
    events = cd.planned_replacements(np.random.default_rng(1), inv, days, eq)
    # Assert
    program = events.loc[events["kind"] == "program"]
    assert len(program) == pytest.approx(200, rel=0.2)  # half of the 400 porcelain cutouts
    assert (program["new_subtype"] == "polymer").all() and (program["asset_type"] == "cutout").all()
    assert program["event_date"].between("2019-01-01", "2020-12-31").all()
    assert set(program["asset_id"]) <= set(inv.loc[inv["subtype"] == "porcelain", "asset_id"])
    assert program["asset_id"].is_unique
    state = cd.asset_state(inv, events, "2022-12-31")
    assert (state["subtype"] == "porcelain").sum() == pytest.approx(200, rel=0.2)


def test_program_window_outside_days_yields_no_events_and_missing_key_is_skipped(
    cfg: Config,
) -> None:
    # Arrange
    eq = _cond(cfg)["equipment"]
    inv = _cutout_inventory(50)
    days = pd.date_range("2018-01-01", "2020-12-31")
    eq["porcelain_cutout_program"] = {"start_year": 2030, "end_year": 2031, "share_replaced": 1.0}
    # Act
    outside = cd.planned_replacements(np.random.default_rng(1), inv, days, eq)
    eq.pop("porcelain_cutout_program")
    none = cd.planned_replacements(np.random.default_rng(1), inv, days, eq)
    # Assert
    assert (outside["kind"] != "program").all()
    assert none.empty
    assert str(none["event_date"].dtype) == "datetime64[ns]"


def test_sic_arrester_program_converts_to_mov(cfg: Config) -> None:
    # Arrange
    eq = _cond(cfg)["equipment"]
    eq["sic_arrester_program"] = {"start_year": 2019, "end_year": 2019, "share_replaced": 1.0}
    inv = _cutout_inventory(30)
    days = pd.date_range("2018-01-01", "2020-12-31")
    # Act
    events = cd.planned_replacements(np.random.default_rng(1), inv, days, eq)
    # Assert
    arr = events.loc[events["asset_type"] == "arrester"]
    assert len(arr) == 30 and (arr["new_subtype"] == "mov").all()
    assert arr["event_date"].dt.year.eq(2019).all()


def test_asset_state_applies_the_last_event_up_to_the_date() -> None:
    # Arrange
    inv = _inventory(
        [
            {"circuit_id": "A", "asset_type": "cutout", "install_date": "1990-01-01"},
            {"circuit_id": "A", "asset_type": "cutout", "install_date": "1991-01-01"},
            {"circuit_id": "A", "asset_type": "pole", "install_date": "1950-01-01"},
        ]
    )
    inv["subtype"] = ["porcelain", "porcelain", ""]
    ids = inv["asset_id"]
    events = pd.DataFrame(
        {
            "event_date": pd.to_datetime(["2019-05-01", "2021-05-01", "2020-01-01"]).astype(
                "datetime64[ns]"
            ),
            "circuit_id": "A",
            "asset_id": [ids[0], ids[0], ids[2]],
            "asset_type": ["cutout", "cutout", "pole"],
            "kind": ["program", "program", "inspection"],
            "new_subtype": ["polymer", "porcelain", ""],
        }
    )
    # Act
    before = cd.asset_state(inv, events, "2019-01-01")
    middle = cd.asset_state(inv, events, "2020-06-01")
    after = cd.asset_state(inv, events, "2022-01-01")
    # Assert
    assert before["install_date"].tolist() == inv["install_date"].tolist()
    assert before["subtype"].tolist() == ["porcelain", "porcelain", ""]
    assert middle["install_date"].tolist()[0] == pd.Timestamp("2019-05-01")
    assert middle["install_date"].tolist()[2] == pd.Timestamp("2020-01-01")
    assert middle["subtype"].tolist() == ["polymer", "porcelain", ""]
    assert after["install_date"].tolist()[0] == pd.Timestamp("2021-05-01")  # last event wins
    assert after["subtype"].tolist()[0] == "porcelain"
    assert after["install_date"].tolist()[1] == inv["install_date"].tolist()[1]


def test_age_profile_reports_mean_age_and_share_over_50() -> None:
    # Arrange
    inv = _inventory(
        [
            {"circuit_id": "A", "asset_type": "pole", "install_date": "1950-01-01"},
            {"circuit_id": "A", "asset_type": "pole", "install_date": "2000-01-01"},
            {"circuit_id": "A", "asset_type": "cutout", "install_date": "2010-01-01"},
        ]
    )
    # Act
    profile = cd.age_profile(inv, "2020-01-01")
    # Assert
    assert profile.loc["pole", "n"] == 2
    assert profile.loc["pole", "mean_age_yrs"] == pytest.approx(45.0, abs=0.1)
    assert profile.loc["pole", "share_over_50"] == 0.5
    assert profile.loc["cutout", "share_over_50"] == 0.0


# --------------------------------------------------------------------------------------------
# hazard and health
# --------------------------------------------------------------------------------------------


def _no_events() -> pd.DataFrame:
    return cd._empty_events()


def test_hazard_rises_with_age_is_constant_within_a_month_and_sums_to_total(cfg: Config) -> None:
    # Arrange
    eq = _cond(cfg)["equipment"]
    inv = _inventory(
        [
            {"circuit_id": "A", "asset_type": "pole", "install_date": "1960-01-01"},
            {"circuit_id": "A", "asset_type": "transformer", "install_date": "1990-01-01"},
            {"circuit_id": "B", "asset_type": "pole", "install_date": "1990-01-01"},
        ]
    )
    days = pd.date_range("2020-01-15", "2022-12-31")
    # Act
    hazard, h_ref = cd.equipment_hazard(inv, _no_events(), days, eq)
    # Assert
    assert set(hazard) == set(cd.HAZARD_GROUPS)
    assert all(v.shape == (len(days), 2) and v.dtype == np.float32 for v in hazard.values())
    pole = hazard["pole"]
    assert pole[-1, 0] > pole[0, 0]
    assert pole[0, 0] > pole[0, 1]  # the older pole is riskier
    same_month = days.month == 3
    assert np.all(
        pole[same_month & (days.year == 2021)] == pole[same_month & (days.year == 2021)][0]
    )
    assert (
        pole[days.get_loc(pd.Timestamp("2021-04-01")), 0]
        > pole[days.get_loc(pd.Timestamp("2021-03-31")), 0]
    )
    assert hazard["cutout"].sum() == 0
    summed = sum(hazard[t] for t in cd.ASSET_TYPES)
    assert np.allclose(hazard["total"], summed)
    assert h_ref == pytest.approx(float(np.median(hazard["total"][0])))


def test_hazard_expected_value_subtype_multiplier_and_frailty(cfg: Config) -> None:
    # Arrange: same install date, porcelain vs polymer, and a frailty of 2
    eq = _cond(cfg)["equipment"]
    inv = _inventory(
        [
            {"circuit_id": "A", "asset_type": "cutout", "install_date": "1990-01-01"},
            {"circuit_id": "B", "asset_type": "cutout", "install_date": "1990-01-01"},
            {"circuit_id": "C", "asset_type": "cutout", "install_date": "1990-01-01"},
        ]
    )
    inv["subtype"] = ["porcelain", "polymer", "polymer"]
    inv["frailty"] = [1.0, 1.0, 2.0]
    days = pd.date_range("2020-01-01", "2020-01-31")
    # Act
    hazard, _ = cd.equipment_hazard(inv, _no_events(), days, eq, circuit_ids=["B", "A", "C"])
    # Assert: columns follow circuit_ids
    b, a, c = hazard["cutout"][0]
    assert a == pytest.approx(3.0 * b, rel=1e-4)
    assert c == pytest.approx(2.0 * b, rel=1e-4)
    spec = eq["assets"]["cutout"]
    age = (pd.Timestamp("2020-01-01") - pd.Timestamp("1990-01-01")).days / 365.25
    weibull = spec["beta"] / spec["eta"] * (age / spec["eta"]) ** (spec["beta"] - 1)
    assert b == pytest.approx(weibull / 365.25, rel=1e-3)


def test_hazard_drops_after_a_replacement_event(cfg: Config) -> None:
    # Arrange: pole replaced on 2020-06-15; an older event (2019) is applied from the start
    eq = _cond(cfg)["equipment"]
    inv = _inventory(
        [
            {"circuit_id": "A", "asset_type": "pole", "install_date": "1950-01-01"},
            {"circuit_id": "A", "asset_type": "cutout", "install_date": "1990-01-01"},
        ]
    )
    inv["subtype"] = ["", "porcelain"]
    events = pd.DataFrame(
        {
            "event_date": pd.to_datetime(["2020-06-15", "2019-03-01"]).astype("datetime64[ns]"),
            "circuit_id": "A",
            "asset_id": [inv["asset_id"][0], inv["asset_id"][1]],
            "asset_type": ["pole", "cutout"],
            "kind": ["inspection", "program"],
            "new_subtype": ["", "polymer"],
        }
    )
    days = pd.date_range("2020-01-01", "2020-12-31")
    # Act
    base, _ = cd.equipment_hazard(inv, _no_events(), days, eq)
    hazard, _ = cd.equipment_hazard(inv, events, days, eq)
    # Assert
    june, july = days.get_loc(pd.Timestamp("2020-06-30")), days.get_loc(pd.Timestamp("2020-07-01"))
    assert hazard["pole"][june, 0] == pytest.approx(base["pole"][june, 0])
    assert hazard["pole"][july, 0] < 0.2 * hazard["pole"][june, 0]
    spec = eq["assets"]["cutout"]  # replaced on 2019-03-01: age 0.84 years, polymer (x1)
    age = (pd.Timestamp("2020-01-01") - pd.Timestamp("2019-03-01")).days / 365.25
    weibull = spec["beta"] / spec["eta"] * (age / spec["eta"]) ** (spec["beta"] - 1)
    assert hazard["cutout"][0, 0] == pytest.approx(weibull / 365.25, rel=1e-3)
    assert hazard["cutout"][0, 0] < base["cutout"][0, 0] / 3.0


def test_hazard_reference_date_selects_the_row_for_h_ref(cfg: Config) -> None:
    # Arrange
    eq = _cond(cfg)["equipment"]
    inv = _inventory(
        [
            {"circuit_id": "A", "asset_type": "pole", "install_date": "1950-01-01"},
            {"circuit_id": "B", "asset_type": "pole", "install_date": "1970-01-01"},
        ]
    )
    days = pd.date_range("2019-01-01", "2020-12-31")
    # Act
    hazard, h_first = cd.equipment_hazard(inv, _no_events(), days, eq)
    _, h_later = cd.equipment_hazard(inv, _no_events(), days, eq, ref_date="2020-07-01")
    _, h_past_end = cd.equipment_hazard(inv, _no_events(), days, eq, ref_date="2031-01-01")
    # Assert
    assert h_later > h_first
    assert h_past_end == pytest.approx(float(np.median(hazard["total"][-1])))


def test_health_is_lower_with_more_encroachment_and_more_hazard(cfg: Config) -> None:
    # Arrange
    health_cfg = {"static_sd": 0.0, "veg_coef": 1.0, "equip_coef": 1.0}
    e = np.array([[0.1, 0.9, 0.1, 0.1]], dtype=np.float32)
    hazard = np.array([[1.0, 1.0, 4.0, 0.0]], dtype=np.float32)
    # Act
    health = cd.health_series(np.random.default_rng(1), e, hazard, 1.0, health_cfg)
    # Assert
    assert health.dtype == np.float32 and health.shape == (1, 4)
    assert health[0, 1] < health[0, 0]
    assert health[0, 2] < health[0, 0]
    assert health[0, 0] == pytest.approx(-0.1, abs=1e-6)
    assert health[0, 2] == pytest.approx(-0.1 - np.log(4.0), abs=1e-5)
    assert np.isfinite(health).all()  # zero hazard is clipped, not -inf/+inf


def test_health_static_term_differs_by_circuit_and_is_constant_in_time() -> None:
    # Arrange
    health_cfg = {"static_sd": 0.5, "veg_coef": 0.0, "equip_coef": 0.0}
    e = np.zeros((5, 200), dtype=np.float32)
    hazard = np.ones((5, 200), dtype=np.float32)
    # Act
    health = cd.health_series(np.random.default_rng(1), e, hazard, 1.0, health_cfg)
    # Assert
    assert health.std(axis=1).min() == pytest.approx(0.5, abs=0.07)
    assert np.all(health == health[0])


# --------------------------------------------------------------------------------------------
# orchestrator
# --------------------------------------------------------------------------------------------


def _build(cfg: Config, seed: int) -> cd.Condition:
    cond = _cond(cfg)
    cond["burn_in_start"] = "2016-01-01"
    return cd.build(
        np.random.default_rng(seed),
        _circuits(8),
        _year_built(),
        cond,
        pd.date_range("2019-01-01", "2019-12-31"),
    )


def test_build_shapes_hidden_split_and_consistency(cfg: Config) -> None:
    # Arrange / Act
    out = _build(cfg, 1)
    # Assert
    assert out.E.shape == (365, 8) and out.E.dtype == np.float32
    assert out.E_est_full.shape == (len(out.days_full), 8)
    assert out.days_full[0] == pd.Timestamp("2016-01-01") and out.days_full[-1] == pd.Timestamp(
        "2019-12-31"
    )
    assert out.health.shape == (365, 8)
    assert all(v.shape == (365, 8) for v in out.hazard.values())
    assert "frailty" not in out.inventory.columns
    assert list(out.inventory_hidden.columns) == ["asset_id", "frailty"]
    assert out.inventory_hidden["asset_id"].tolist() == out.inventory["asset_id"].tolist()
    assert out.H_ref > 0 and out.growth_factor.shape == (8,)
    assert (out.trims["trim_date"] <= pd.Timestamp("2019-12-31")).all()
    assert (out.events["event_date"] <= pd.Timestamp("2019-12-31")).all()
    first_out = out.days_full.get_loc(pd.Timestamp("2019-01-01"))
    expected, _ = cd.encroachment(
        np.random.default_rng(0),
        _circuits(8),
        out.trims,
        out.days_full,
        {**_cond(cfg)["vegetation"], "growth_factor_sd": 0.0},
    )
    assert expected[first_out:].shape == out.E.shape
    assert np.median(out.hazard["total"][0]) == pytest.approx(out.H_ref)


def test_build_is_deterministic_for_a_seed_and_changes_with_it(cfg: Config) -> None:
    # Arrange / Act
    one, two, other = _build(cfg, 5), _build(cfg, 5), _build(cfg, 6)
    # Assert
    pd.testing.assert_frame_equal(one.trims, two.trims)
    pd.testing.assert_frame_equal(one.inventory, two.inventory)
    pd.testing.assert_frame_equal(one.inventory_hidden, two.inventory_hidden)
    pd.testing.assert_frame_equal(one.events, two.events)
    for a, b in ((one.E, two.E), (one.E_est_full, two.E_est_full), (one.health, two.health)):
        assert np.array_equal(a, b)
    assert np.array_equal(one.growth_factor, two.growth_factor)
    assert all(np.array_equal(one.hazard[k], two.hazard[k]) for k in one.hazard)
    assert one.H_ref == two.H_ref
    assert not np.array_equal(one.E, other.E)

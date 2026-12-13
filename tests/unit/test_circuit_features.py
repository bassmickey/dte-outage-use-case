"""Unit tests for outage.features.circuit_features (SYNTHETIC circuits, singles and AMI)."""

from __future__ import annotations

import copy
import os
from typing import Any

import numpy as np
import pandas as pd
import pytest

from outage.config import DEFAULT_SETTINGS, Config, ConfigError, load_config
from outage.features import circuit_features as cf
from outage.synthetic.condition import DAYS_PER_YEAR, encroachment_estimate

pytestmark = pytest.mark.unit

START = pd.Timestamp("2021-01-01")
END = pd.Timestamp("2021-03-01")  # 60 days
DAYS = pd.date_range(START, END)
COUNTY = "26163"
OTHER_COUNTY = "26125"

# Published program parameters; the burn-in is shortened so the regrowth recursion stays small.
CONDITION: dict[str, Any] = copy.deepcopy(load_config(DEFAULT_SETTINGS).syn("condition"))
CONDITION["burn_in_start"] = "2020-01-01"
TARGET_YEARS = float(CONDITION["trim"]["target_cycle_years"])


def make_circuits(has_ami: dict[str, int], county: str = COUNTY) -> pd.DataFrame:
    rows = []
    for i, (cid, flag) in enumerate(has_ami.items()):
        rows.append(
            {
                "circuit_id": cid,
                "county_fips": county,
                "lat": 42.0,
                "lon": -83.0,
                "length_mi": 10.0 + i,
                "pct_overhead": 0.5,
                "tree_canopy_pct": 0.4,
                "canopy_source": "nlcd",
                "tract_geoid": "26163500100",
                "n_customers": 1000 + i,
                "voltage_kv": 13.2,
                "has_ami": flag,
                "rural": i % 2,
            }
        )
    return pd.DataFrame(rows)


def make_trims(rows: list[tuple[str, str, str]]) -> pd.DataFrame:
    """Trims as (circuit_id, trim_date, kind); hot-spot trims carry no mileage."""
    return pd.DataFrame(
        {
            "circuit_id": pd.Series([r[0] for r in rows], dtype="str"),
            "trim_date": pd.to_datetime([r[1] for r in rows]).astype("datetime64[ns]"),
            "kind": pd.Series([r[2] for r in rows], dtype="str"),
            "miles": [1.0 if r[2] == "cycle" else 0.0 for r in rows],
        }
    )


def make_equipment(spec: dict[str, list[tuple[str, str, str]]]) -> pd.DataFrame:
    """Inventory from ``{circuit: [(asset_type, subtype, install_date), ...]}``.

    Asset ids are ``<circuit>-<type>-<n>`` with ``n`` counting that type within the circuit.
    """
    rows = []
    for cid, assets in spec.items():
        seen: dict[str, int] = {}
        for asset_type, subtype, install in assets:
            n = seen.get(asset_type, 0)
            seen[asset_type] = n + 1
            rows.append((f"{cid}-{asset_type}-{n}", cid, asset_type, subtype, install))
    return pd.DataFrame(
        {
            "asset_id": pd.Series([r[0] for r in rows], dtype="str"),
            "circuit_id": pd.Series([r[1] for r in rows], dtype="str"),
            "asset_type": pd.Series([r[2] for r in rows], dtype="str"),
            "subtype": pd.Series([r[3] for r in rows], dtype="str"),
            "install_date": pd.to_datetime([r[4] for r in rows]).astype("datetime64[ns]"),
        }
    )


def make_events(
    equipment: pd.DataFrame, rows: list[tuple[str, str, str]], circuit: str | None = None
) -> pd.DataFrame:
    """Replacement events as (event_date, asset_id, new_subtype); ``circuit`` overrides lookup."""
    info = equipment.set_index("asset_id")
    return pd.DataFrame(
        {
            "event_date": pd.to_datetime([r[0] for r in rows]).astype("datetime64[ns]"),
            "circuit_id": pd.Series(
                [circuit or info.loc[r[1], "circuit_id"] for r in rows], dtype="str"
            ),
            "asset_id": pd.Series([r[1] for r in rows], dtype="str"),
            "asset_type": pd.Series(
                [info.loc[r[1], "asset_type"] if r[1] in info.index else "pole" for r in rows],
                dtype="str",
            ),
            "kind": pd.Series(["inspection"] * len(rows), dtype="str"),
            "new_subtype": pd.Series([r[2] for r in rows], dtype="str"),
        }
    )


C1_POLES = ["1951-01-01", "1971-01-01", "1981-01-01", "2001-01-01"]
C2_POLES = ["1961-02-10", "2011-01-01"]
ASSETS: dict[str, list[tuple[str, str, str]]] = {
    "C1": [
        *(("pole", "", d) for d in C1_POLES),
        ("transformer", "", "2001-01-01"),
        ("transformer", "", "2011-01-01"),
        ("cutout", "porcelain", "1991-01-01"),
        ("cutout", "polymer", "2005-01-01"),
        ("arrester", "sic", "1985-01-01"),
        ("arrester", "mov", "2005-01-01"),
        *(("conductor", "bare", "1975-01-01") for _ in range(4)),
        ("conductor", "covered", "2015-01-01"),
    ],
    "C2": [*(("pole", "", d) for d in C2_POLES)],
    "C3": [("pole", "", "1991-01-01")],
}
TRIMS = [
    ("C1", "2019-03-01", "cycle"),
    ("C2", "2014-03-01", "cycle"),
    ("C3", "2020-07-01", "cycle"),
    ("C3", "2020-12-01", "hotspot"),
]
EVENT_ROWS = [("2020-09-15", "C1-pole-0", "")]  # the 1951 pole of C1 was replaced


def default_condition() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    equipment = make_equipment(ASSETS)
    return make_trims(TRIMS), equipment, make_events(equipment, EVENT_ROWS)


def make_county(counties: list[str] = [COUNTY]) -> pd.DataFrame:  # noqa: B006
    rows = []
    for fips in counties:
        frame = pd.DataFrame({"county_fips": fips, "date": DAYS})
        for j, name in enumerate(cf.WEATHER_FEATURES):
            frame[name] = np.arange(len(DAYS)) * 0.1 + j
        frame["leaf_on"] = (DAYS.month >= 2).astype(float)
        frame["doy_sin"] = 0.1
        frame["doy_cos"] = 0.9
        rows.append(frame)
    return pd.concat(rows, ignore_index=True)


def make_preds(counties: list[str] = [COUNTY]) -> pd.DataFrame:  # noqa: B006
    frames = []
    for scenario, p in (("B_day_ahead", 0.25), ("A_observed", 0.99)):
        for fips in counties:
            frames.append(
                pd.DataFrame(
                    {
                        "county_fips": fips,
                        "date": DAYS,
                        "scenario": scenario,
                        "p_outage": p,
                        "customer_hours_pred": 123.0 if scenario == "B_day_ahead" else 9.0,
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


def make_singles(events: list[tuple[str, int, int]]) -> pd.DataFrame:
    """Events are (circuit_id, day index, hidden flag)."""
    return pd.DataFrame(
        {
            "circuit_id": [e[0] for e in events],
            "start_ts": [DAYS[e[1]].tz_localize("UTC") for e in events],
            "customers_affected": 3,
            "hidden_behind_multiple": [e[2] for e in events],
            "county_fips": COUNTY,
            "date": [DAYS[e[1]] for e in events],
            "incipient_at_single": 0,
        }
    )


def make_ami(
    circuits: list[str],
    overrides: dict[tuple[str, int], dict[str, float] | None] | None = None,
    absent: set[tuple[str, int]] | None = None,
) -> pd.DataFrame:
    """Quiet AMI rows with unique voltage/reporting values per day, plus per-day overrides.

    An override of ``None`` makes the whole row NaN (a missing meter-day).
    """
    overrides = overrides or {}
    absent = absent or set()
    rows = []
    for cid in circuits:
        for i, day in enumerate(DAYS):
            if (cid, i) in absent:
                continue
            row = {
                "circuit_id": cid,
                "date": day,
                "momentary_count": 0.0,
                "sag_count": 0.0,
                "last_gasp_restore_pairs": 0.0,
                "voltage_std_pu": 0.01 + 0.0001 * i,
                "incipient_signature_count": 0.0,
                "pct_meters_reporting": 0.9 + 0.001 * i,
            }
            if (cid, i) in overrides:
                change = overrides[(cid, i)]
                row.update({k: np.nan for k in cf.AMI_RAW} if change is None else change)
            rows.append(row)
    return pd.DataFrame(rows, columns=["circuit_id", "date", *cf.AMI_RAW])


def build_day(
    circuits: pd.DataFrame,
    singles: pd.DataFrame,
    ami: pd.DataFrame,
    county: pd.DataFrame,
    preds: pd.DataFrame,
    start: pd.Timestamp = START,
    end: pd.Timestamp = END,
    condition: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | None = None,
    cfg_condition: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """``build_circuit_day`` with the default condition records unless others are given."""
    trims, equipment, events = condition or default_condition()
    return cf.build_circuit_day(
        circuits,
        singles,
        ami,
        county,
        preds,
        start,
        end,
        trims,
        equipment,
        events,
        cfg_condition or CONDITION,
    )


def build(
    events: list[tuple[str, int, int]] | None = None,
    ami: pd.DataFrame | None = None,
    has_ami: dict[str, int] | None = None,
    condition: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    has_ami = has_ami or {"C1": 1, "C2": 1, "C3": 0}
    circuits = make_circuits(has_ami)
    ami = make_ami(["C1", "C2"]) if ami is None else ami
    return build_day(
        circuits,
        make_singles(events or []),
        ami,
        make_county(),
        make_preds(),
        condition=condition,
    )


def value(day: pd.DataFrame, cid: str, i: int, column: str) -> float:
    row = day[(day["circuit_id"] == cid) & (day["date"] == DAYS[i])]
    assert len(row) == 1
    return float(row[column].iloc[0])


# ------------------------------------------------------------------------------ registry


def test_registry_excludes_hidden_targets_ids_and_dates() -> None:
    # Arrange
    forbidden = set(cf.HIDDEN_COLUMNS) | set(cf.TARGET_COLUMNS) | set(cf.ID_COLUMNS)
    forbidden |= {"has_ami", "date", "health", "y_single"}
    lists = (cf.M4_BASE_FEATURES, cf.M4_FEATURES, cf.M5_BASE_FEATURES, cf.M5_FEATURES)
    # Act
    leaked = [sorted(forbidden & set(names)) for names in lists]
    # Assert
    assert leaked == [[], [], [], []]
    assert all(len(names) == len(set(names)) for names in lists)
    assert not any("storm" in name or "hidden" in name for name in cf.M5_FEATURES)


def test_hidden_columns_cover_generator_truth() -> None:
    # Arrange
    truth = {
        "health",
        "incipient_active",
        "veg_encroach",
        "equip_log_hazard",
        "health_static",
        "frailty",
        "growth_factor",
        "rate_observed",
        "rate_dayahead",
    }
    # Act
    present = truth & cf.HIDDEN_COLUMNS
    # Assert
    assert present == truth


def test_feature_lists_nest_base_then_condition_then_ami() -> None:
    # Arrange / Act
    ami_extra = [n for n in cf.M5_FEATURES if n not in cf.M4_FEATURES]
    # Assert
    assert [*cf.M4_BASE_FEATURES, *cf.CONDITION_FEATURES] == cf.M4_FEATURES
    assert [*cf.M4_BASE_FEATURES, *cf.AMI_FEATURES] == cf.M5_BASE_FEATURES
    assert [*cf.M4_FEATURES, *cf.AMI_FEATURES] == cf.M5_FEATURES
    assert set(cf.M4_BASE_FEATURES) < set(cf.M4_FEATURES) < set(cf.M5_FEATURES)
    assert set(cf.M5_BASE_FEATURES) < set(cf.M5_FEATURES)
    assert not set(cf.CONDITION_FEATURES) & set(cf.M4_BASE_FEATURES)
    assert ami_extra == cf.AMI_FEATURES
    assert {"singles_30d", "singles_365d", "m1_prob", "m2_customer_hours"} <= set(
        cf.M4_BASE_FEATURES
    )
    assert "tree_canopy_pct" in cf.M4_BASE_FEATURES
    assert not {"pole_age_yrs", "years_since_trim"} & set(cf.STATIC_FEATURES)
    assert all(name.startswith("fc1_") for name in cf.WEATHER_FEATURES)
    assert cf.GUST_COLUMN in cf.WEATHER_FEATURES


def test_output_columns_are_ids_flags_targets_then_m5_features() -> None:
    # Arrange / Act
    day = build()
    # Assert
    expected = [*cf.ID_COLUMNS, *cf.FLAG_COLUMNS, *cf.TARGET_COLUMNS, *cf.M5_FEATURES]
    assert list(day.columns) == expected
    assert day[cf.M5_FEATURES].dtypes.map(lambda t: t == np.float32).all()
    assert isinstance(day["circuit_id"].dtype, pd.CategoricalDtype)
    assert not cf.HIDDEN_COLUMNS & set(day.columns)
    assert set(cf.M5_FEATURES) <= set(day.columns)


# ------------------------------------------------------------------------------ target and history


def test_target_counts_singles_and_hidden_on_day_d() -> None:
    # Arrange
    events = [("C1", 10, 0), ("C1", 10, 1), ("C2", 11, 1)]
    # Act
    day = build(events)
    # Assert
    assert value(day, "C1", 10, "y_single") == 1
    assert value(day, "C1", 10, "n_singles") == 2
    assert value(day, "C1", 10, "n_hidden_singles") == 1
    assert value(day, "C1", 11, "y_single") == 0
    assert value(day, "C2", 11, "n_hidden_singles") == 1
    assert value(day, "C3", 10, "n_singles") == 0
    assert len(day) == 3 * len(DAYS)


def test_singles_history_windows_end_two_days_before() -> None:
    # Arrange: one single on day 10
    # Act
    day = build([("C1", 10, 0)])
    # Assert: not visible on D=10, D-1 -> 11, first visible on D=12
    assert value(day, "C1", 10, "singles_30d") == 0
    assert value(day, "C1", 11, "singles_30d") == 0
    assert value(day, "C1", 12, "singles_30d") == 1
    assert value(day, "C1", 41, "singles_30d") == 1  # window [10, 39]
    assert value(day, "C1", 42, "singles_30d") == 0
    assert value(day, "C1", 59, "singles_365d") == 1
    assert value(day, "C2", 20, "singles_30d") == 0


def test_singles_history_window_start_boundary() -> None:
    # Arrange: single on day 0 is inside the 30-day window for D in 2..31
    # Act
    day = build([("C1", 0, 0)])
    # Assert
    assert value(day, "C1", 1, "singles_30d") == 0
    assert value(day, "C1", 2, "singles_30d") == 1
    assert value(day, "C1", 31, "singles_30d") == 1
    assert value(day, "C1", 32, "singles_30d") == 0
    assert value(day, "C1", 32, "singles_365d") == 1


# ------------------------------------------------------------------------------ AMI windows


def test_ami_sums_end_two_days_before() -> None:
    # Arrange: sag on day 10 only
    ami = make_ami(["C1", "C2"], {("C1", 10): {"sag_count": 5.0, "momentary_count": 2.0}})
    # Act
    day = build(ami=ami)
    # Assert
    assert value(day, "C1", 11, "sag_count_3d") == 0  # D-1 is not yet known
    assert value(day, "C1", 12, "sag_count_3d") == 5
    assert value(day, "C1", 14, "sag_count_3d") == 5
    assert value(day, "C1", 15, "sag_count_3d") == 0
    assert value(day, "C1", 12, "sag_count_7d") == 5
    assert value(day, "C1", 18, "sag_count_7d") == 5
    assert value(day, "C1", 19, "sag_count_7d") == 0
    assert value(day, "C1", 13, "momentary_count_3d") == 2
    assert value(day, "C2", 13, "sag_count_3d") == 0


def test_ami_sums_are_nan_aware_and_nan_when_window_fully_missing() -> None:
    # Arrange: day 10 missing (NaN row), day 11 absent; day 12 has a sag
    ami = make_ami(
        ["C1", "C2"],
        {("C1", 10): None, ("C1", 12): {"sag_count": 4.0}},
        absent={("C1", 11)},
    )
    # Act
    day = build(ami=ami)
    # Assert: D=14 window [10, 12] -> NaN days skipped, sag counted
    assert value(day, "C1", 14, "sag_count_3d") == 4
    # D=13 window [9, 11]: day 9 present with zero, so the sum is 0 not NaN
    assert value(day, "C1", 13, "sag_count_3d") == 0
    # 3-day window fully missing: D=13 would need days 9-11 (9 valid); build a fully missing one
    ami2 = make_ami(
        ["C1", "C2"],
        {("C1", 10): None, ("C1", 11): None, ("C1", 12): None},
    )
    day2 = build(ami=ami2)
    assert np.isnan(value(day2, "C1", 14, "sag_count_3d"))
    assert not np.isnan(value(day2, "C1", 14, "sag_count_7d"))
    assert not np.isnan(value(day2, "C1", 14, "voltage_std_pu_7d"))


def test_voltage_std_is_seven_day_mean_of_valid_days() -> None:
    # Arrange: values 0.01 + 0.0001 * i; D=20 -> window days 12..18, day 14 missing
    ami = make_ami(["C1", "C2"], {("C1", 14): None})
    # Act
    day = build(ami=ami)
    # Assert
    days = [12, 13, 15, 16, 17, 18]
    expected = np.mean([0.01 + 0.0001 * i for i in days])
    assert value(day, "C1", 20, "voltage_std_pu_7d") == pytest.approx(expected, rel=1e-5)


def test_ami_missing_share_counts_nan_rows_and_absent_rows() -> None:
    # Arrange: D=20 window is days 12..18; day 12 NaN row, day 13 absent
    ami = make_ami(["C1", "C2"], {("C1", 12): None}, absent={("C1", 13)})
    # Act
    day = build(ami=ami)
    # Assert
    assert value(day, "C1", 20, "ami_missing_7d") == pytest.approx(2 / 7)
    assert value(day, "C2", 20, "ami_missing_7d") == 0
    assert value(day, "C1", 25, "ami_missing_7d") == 0  # window 17..23 is clean


def test_ami_stuck_counts_days_equal_to_previous_day() -> None:
    # Arrange: days 15 and 16 repeat day 14 exactly (a stuck run of 2)
    base = make_ami(["C1", "C2"])
    same = base[(base["circuit_id"] == "C1") & (base["date"] == DAYS[14])].iloc[0]
    overrides = {("C1", i): {k: float(same[k]) for k in cf.AMI_RAW} for i in (15, 16)}
    ami = make_ami(["C1", "C2"], overrides)
    # Act
    day = build(ami=ami)
    # Assert: D=18 window 10..16 holds both stuck days; D=25 none
    assert value(day, "C1", 18, "ami_stuck_7d") == 2
    assert value(day, "C1", 17, "ami_stuck_7d") == 1  # window 9..15: only day 15
    assert value(day, "C1", 24, "ami_stuck_7d") == 1  # window 16..22: only day 16
    assert value(day, "C1", 25, "ami_stuck_7d") == 0
    assert value(day, "C2", 18, "ami_stuck_7d") == 0


def test_ami_slope_is_least_squares_over_last_seven_days() -> None:
    # Arrange: sag_count rises 2 per day on days 0..59; one missing day inside the window
    overrides: dict[tuple[str, int], dict[str, float] | None] = {
        ("C1", i): {"sag_count": 2.0 * i, "incipient_signature_count": 1.0} for i in range(60)
    }
    overrides[("C1", 15)] = None
    ami = make_ami(["C1", "C2"], overrides)
    # Act
    day = build(ami=ami)
    # Assert: D=20 uses days 12..18 (day 15 missing); slope stays exactly 2, flat signature 0
    assert value(day, "C1", 20, "sag_count_slope_7d") == pytest.approx(2.0, abs=1e-4)
    assert value(day, "C1", 20, "incipient_signature_count_slope_7d") == pytest.approx(0, abs=1e-5)
    assert value(day, "C1", 40, "sag_count_slope_7d") == pytest.approx(2.0, abs=1e-4)
    assert value(day, "C2", 20, "sag_count_slope_7d") == pytest.approx(0, abs=1e-5)


def test_ami_slope_needs_two_valid_days() -> None:
    # Arrange: D=20 window 12..18 has a single valid day
    overrides: dict[tuple[str, int], dict[str, float] | None] = {
        ("C1", i): None for i in range(12, 19) if i != 15
    }
    ami = make_ami(["C1", "C2"], overrides)
    # Act
    day = build(ami=ami)
    # Assert
    assert np.isnan(value(day, "C1", 20, "sag_count_slope_7d"))
    assert not np.isnan(value(day, "C2", 20, "sag_count_slope_7d"))


def test_early_days_have_nan_ami_and_zero_history() -> None:
    # Arrange / Act
    day = build([("C1", 0, 0)])
    # Assert: windows ending at D-2 are empty for the first two days
    assert np.isnan(value(day, "C1", 0, "sag_count_3d"))
    assert np.isnan(value(day, "C1", 1, "ami_missing_7d"))
    assert value(day, "C1", 0, "singles_365d") == 0
    assert value(day, "C1", 2, "ami_missing_7d") == 0


def test_circuits_without_ami_get_nan_ami_features_even_if_rows_exist() -> None:
    # Arrange: C3 has_ami == 0 but the table (wrongly) carries rows for it
    ami = make_ami(["C1", "C2", "C3"], {("C3", 10): {"sag_count": 9.0}})
    # Act
    day = build(ami=ami)
    c3 = day[day["circuit_id"] == "C3"]
    c1 = day[day["circuit_id"] == "C1"]
    # Assert
    assert c3[cf.AMI_FEATURES].isna().all().all()
    assert c1.loc[c1["date"] >= DAYS[10], cf.AMI_FEATURES].notna().all().all()
    assert c3[cf.M4_BASE_FEATURES].notna().all().all()
    assert (c3["has_ami"] == 0).all()


# ------------------------------------------------------------------------------ static and county


def test_static_season_and_county_model_features() -> None:
    # Arrange / Act
    day = build()
    # Assert
    row = day[(day["circuit_id"] == "C2") & (day["date"] == DAYS[40])].iloc[0]
    assert row["length_mi"] == 11.0
    assert row["n_customers"] == 1001.0
    assert row["rural"] == 1.0
    assert row["leaf_on"] == 1.0
    assert row["leaf_canopy"] == pytest.approx(0.4)
    assert row["exposure"] == pytest.approx(np.log(11.0 * 0.5), rel=1e-5)
    assert row["m1_prob"] == pytest.approx(0.25)  # B_day_ahead, not the 0.99 decoy
    assert row["m2_customer_hours"] == pytest.approx(123.0)
    assert row["fc1_gust_max_mph"] == pytest.approx(4.0)  # 40 * 0.1, column 0
    early = day[(day["circuit_id"] == "C2") & (day["date"] == DAYS[3])].iloc[0]
    assert early["leaf_on"] == 0.0
    assert early["leaf_canopy"] == 0.0


def test_exposure_is_floored_for_zero_overhead() -> None:
    # Arrange
    circuits = make_circuits({"C1": 0})
    circuits["pct_overhead"] = 0.0
    # Act
    day = build_day(
        circuits, make_singles([]), make_ami([]), make_county(), make_preds(), START, END
    )
    # Assert
    assert np.isfinite(day["exposure"]).all()
    assert day["exposure"].iloc[0] == pytest.approx(np.log(cf.EXPOSURE_FLOOR), rel=1e-5)


def test_rows_limited_to_county_dates_inside_range() -> None:
    # Arrange: county table lacks the last 5 days; range ends one day early
    county = make_county()
    preds = make_preds()
    county = county[county["date"] < DAYS[55]]
    # Act
    day = build_day(
        make_circuits({"C1": 1}),
        make_singles([]),
        make_ami(["C1"]),
        county,
        preds,
        START,
        DAYS[50],
    )
    # Assert
    assert day["date"].max() == DAYS[50]
    assert len(day) == 51


def test_other_counties_dates_do_not_leak_into_circuit_rows() -> None:
    # Arrange: two counties, only C1 sits in the first one
    county = make_county([COUNTY, OTHER_COUNTY])
    preds = make_preds([COUNTY, OTHER_COUNTY])
    # Act
    day = build_day(
        make_circuits({"C1": 1}),
        make_singles([]),
        make_ami(["C1"]),
        county,
        preds,
        START,
        END,
    )
    # Assert
    assert (day["county_fips"] == COUNTY).all()
    assert len(day) == len(DAYS)


# ------------------------------------------------------------------------------ condition


def years_between(start: str | pd.Timestamp, end: str | pd.Timestamp) -> float:
    return (pd.Timestamp(end) - pd.Timestamp(start)).days / DAYS_PER_YEAR


def ages(installs: list[str], on: pd.Timestamp) -> np.ndarray:
    return np.array([years_between(d, on) for d in installs])


EQUIPMENT_FEATURES = [
    "pole_age_mean",
    "pole_age_p90",
    "share_poles_over_60",
    "transformer_age_mean",
    "porcelain_cutout_share",
    "sic_arrester_share",
    "covered_conductor_share",
]


def with_events(rows: list[tuple[str, str, str]]) -> tuple[pd.DataFrame, ...]:
    """Default condition records plus extra replacement events (event_date, asset_id, subtype)."""
    trims, equipment, events = default_condition()
    extra = make_events(equipment, rows)
    return trims, equipment, pd.concat([events, extra], ignore_index=True)


def with_trims(rows: list[tuple[str, str, str]]) -> tuple[pd.DataFrame, ...]:
    """Default condition records plus extra trims (circuit_id, trim_date, kind)."""
    trims, equipment, events = default_condition()
    return pd.concat([trims, make_trims(rows)], ignore_index=True), equipment, events


def same_through(base: pd.DataFrame, other: pd.DataFrame, last: int, columns: list[str]) -> None:
    """Assert ``columns`` match on every day up to and including day index ``last``."""
    keep = (base["date"] <= DAYS[last]).to_numpy()
    pd.testing.assert_frame_equal(
        base.loc[keep, columns].reset_index(drop=True),
        other.loc[keep, columns].reset_index(drop=True),
    )


def test_trim_features_follow_last_cycle_trim_dated_before_the_day() -> None:
    # Arrange
    i = 40  # 2021-02-10
    # Act
    day = build()
    # Assert
    c1 = years_between("2019-03-01", DAYS[i])
    c2 = years_between("2014-03-01", DAYS[i])
    assert value(day, "C1", i, "years_since_trim") == pytest.approx(c1, rel=1e-5)
    assert value(day, "C2", i, "years_since_trim") == pytest.approx(c2, rel=1e-5)
    assert value(day, "C2", i, "trim_overdue_yrs") == pytest.approx(c2 - TARGET_YEARS, rel=1e-4)
    # the hot-spot trim of 2020-12-01 does not restart the cycle clock of C3
    assert value(day, "C3", i, "years_since_trim") == pytest.approx(
        years_between("2020-07-01", DAYS[i]), rel=1e-5
    )


def test_trim_overdue_is_floored_at_zero() -> None:
    # Arrange
    i = 40
    # Act
    day = build()
    # Assert: C1 is trimmed 1.9 years ago, well inside the 5-year cycle
    assert value(day, "C1", i, "years_since_trim") < TARGET_YEARS
    assert value(day, "C1", i, "trim_overdue_yrs") == 0.0
    assert (day["trim_overdue_yrs"].dropna() >= 0).all()
    assert value(day, "C2", i, "trim_overdue_yrs") > 0


def test_overdue_crosses_zero_at_the_published_cycle_length() -> None:
    # Arrange: the cycle trim is 12 days short of one cycle (1826 days) old on day 10
    cycle_days = int(TARGET_YEARS * 365.25)
    trim_date = DAYS[10] - pd.Timedelta(days=cycle_days - 12)
    trims = make_trims([("C1", str(trim_date.date()), "cycle")])
    _, equipment, events = default_condition()
    # Act
    day = build(condition=(trims, equipment, events))
    # Assert: day 22 is 1826 days old (cycle is 1826.25), day 23 is 0.75 days over
    assert value(day, "C1", 10, "trim_overdue_yrs") == 0.0
    assert value(day, "C1", 22, "trim_overdue_yrs") == 0.0
    assert value(day, "C1", 23, "trim_overdue_yrs") == pytest.approx(0.75 / DAYS_PER_YEAR, abs=1e-5)


def test_circuit_without_any_cycle_trim_has_nan_trim_features_but_finite_regrowth() -> None:
    # Arrange: only a hot-spot trim is on the books
    trims = make_trims([("C1", "2020-12-01", "hotspot")])
    _, equipment, events = default_condition()
    # Act
    day = build(condition=(trims, equipment, events))
    c1 = day[day["circuit_id"] == "C1"]
    # Assert
    assert c1["years_since_trim"].isna().all()
    assert c1["trim_overdue_yrs"].isna().all()
    assert np.isfinite(c1["veg_encroach_est"]).all()


def test_veg_encroach_est_matches_the_published_regrowth_recursion() -> None:
    # Arrange
    trims, _, _ = default_condition()
    ids = pd.Index(["C1", "C2", "C3"], name="circuit_id")
    canopy = pd.Series(0.4, index=ids)
    burn_in = pd.Timestamp(CONDITION["burn_in_start"])
    expected = encroachment_estimate(
        trims,
        canopy,
        pd.date_range(burn_in, END),
        CONDITION["vegetation"],
        CONDITION["trim"]["hotspot_reset_fraction"],
    )
    first = (START - burn_in).days
    # Act
    day = build()
    # Assert
    for i in (0, 40, 59):
        for c, cid in enumerate(ids):
            assert value(day, cid, i, "veg_encroach_est") == pytest.approx(
                expected[first + i, c], rel=1e-5
            )
    assert value(day, "C2", 40, "veg_encroach_est") > value(day, "C1", 40, "veg_encroach_est")


def test_veg_wind_exposure_is_regrowth_times_leaf_on_times_gust() -> None:
    # Arrange
    day = build()
    # Act
    leaf_off = day[day["date"] == DAYS[3]]
    leaf_on = day[day["date"] == DAYS[40]]
    # Assert: gust column is 0.1 * day index
    assert (leaf_off["veg_wind_exposure"] == 0).all()
    np.testing.assert_allclose(
        leaf_on["veg_wind_exposure"],
        leaf_on["veg_encroach_est"] * leaf_on["leaf_on"] * leaf_on[cf.GUST_COLUMN],
        rtol=1e-6,
    )
    assert (leaf_on["veg_wind_exposure"] > 0).all()
    assert value(day, "C2", 40, "veg_wind_exposure") == pytest.approx(
        value(day, "C2", 40, "veg_encroach_est") * 4.0, rel=1e-5
    )


def test_pole_and_transformer_ages_use_state_before_the_month_started() -> None:
    # Arrange: the 1951 pole of C1 was replaced on 2020-09-15
    i = 40
    installs = ["2020-09-15", "1971-01-01", "1981-01-01", "2001-01-01"]
    pole_ages = ages(installs, DAYS[i])
    # Act
    day = build()
    # Assert
    assert value(day, "C1", i, "pole_age_mean") == pytest.approx(pole_ages.mean(), rel=1e-5)
    assert value(day, "C1", i, "pole_age_p90") == pytest.approx(
        np.percentile(pole_ages, 90), rel=1e-5
    )
    assert value(day, "C1", i, "share_poles_over_60") == 0.0
    expected_transformers = ages(["2001-01-01", "2011-01-01"], DAYS[i]).mean()
    assert value(day, "C1", i, "transformer_age_mean") == pytest.approx(
        expected_transformers, rel=1e-5
    )
    # ages keep growing inside a month while the asset set stays frozen
    assert value(day, "C1", i + 1, "pole_age_mean") - value(
        day, "C1", i, "pole_age_mean"
    ) == pytest.approx(1 / DAYS_PER_YEAR, rel=1e-3)


def test_single_pole_circuit_has_equal_mean_and_p90() -> None:
    # Arrange
    i = 20
    expected = years_between("1991-01-01", DAYS[i])
    # Act
    day = build()
    # Assert
    assert value(day, "C3", i, "pole_age_mean") == pytest.approx(expected, rel=1e-5)
    assert value(day, "C3", i, "pole_age_p90") == pytest.approx(expected, rel=1e-5)


def test_share_of_poles_over_60_flips_the_day_after_the_sixtieth_birthday() -> None:
    # Arrange: C2 has a pole installed 1961-02-10, exactly 60.0 years old on 2021-02-10
    # Act
    day = build()
    # Assert
    assert value(day, "C2", 39, "share_poles_over_60") == 0.0
    assert value(day, "C2", 40, "share_poles_over_60") == 0.0  # 60.0 is not over 60
    assert value(day, "C2", 41, "share_poles_over_60") == 0.5
    pole_ages = ages(C2_POLES, DAYS[41])
    assert value(day, "C2", 41, "pole_age_p90") == pytest.approx(
        np.percentile(pole_ages, 90), rel=1e-5
    )


def test_shares_count_subtypes_and_are_nan_when_the_asset_type_is_missing() -> None:
    # Arrange
    i = 40
    # Act
    day = build()
    # Assert: C1 has 1 of 2 porcelain cutouts, 1 of 2 sic arresters, 1 of 5 covered segments
    assert value(day, "C1", i, "porcelain_cutout_share") == 0.5
    assert value(day, "C1", i, "sic_arrester_share") == 0.5
    assert value(day, "C1", i, "covered_conductor_share") == pytest.approx(0.2)
    # C2 and C3 only own poles; C3 owns a single pole
    for cid in ("C2", "C3"):
        for name in (
            "transformer_age_mean",
            "porcelain_cutout_share",
            "sic_arrester_share",
            "covered_conductor_share",
        ):
            assert np.isnan(value(day, cid, i, name)), (cid, name)
    assert not np.isnan(value(day, "C2", i, "pole_age_mean"))
    # a circuit with assets but none of one subtype gets 0, not NaN
    assert value(day, "C1", i, "covered_conductor_share") > 0


def test_empty_inventory_gives_nan_equipment_features_and_zero_replacements() -> None:
    # Arrange
    trims, _, _ = default_condition()
    equipment = make_equipment({})
    events = make_events(equipment, [])
    # Act
    day = build(condition=(trims, equipment, events))
    # Assert
    assert day[EQUIPMENT_FEATURES].isna().all().all()
    assert (day["replacements_365d"] == 0).all()
    assert day[cf.CONDITION_FEATURES].dtypes.map(lambda t: t == np.float32).all()


def test_replacements_365d_counts_events_dated_d_minus_365_through_d_minus_1() -> None:
    # Arrange: 2020-01-10 is 365 days before 2021-01-09 (2020 is a leap year)
    trims, equipment, _ = default_condition()
    rows = [
        ("2020-01-10", "C1-pole-1", ""),
        ("2021-02-01", "C1-pole-2", ""),
        ("2021-04-01", "C1-pole-3", ""),  # after the grid
    ]
    events = pd.concat(
        [
            make_events(equipment, rows),
            make_events(equipment, [("2021-01-20", "C1-pole-0", "")], circuit="ZZ"),
        ],
        ignore_index=True,
    )
    # Act
    day = build(condition=(trims, equipment, events))
    # Assert
    assert value(day, "C1", 0, "replacements_365d") == 1
    assert value(day, "C1", 8, "replacements_365d") == 1  # 2021-01-09: D-365 is the event date
    assert value(day, "C1", 9, "replacements_365d") == 0  # 2021-01-10: event is 366 days back
    assert value(day, "C1", 31, "replacements_365d") == 0  # an event ON D is not yet known
    assert value(day, "C1", 32, "replacements_365d") == 1
    assert value(day, "C1", 59, "replacements_365d") == 1
    assert (day.loc[day["circuit_id"] != "C1", "replacements_365d"] == 0).all()


def test_replacements_365d_counts_every_event_kind_in_the_window() -> None:
    # Arrange: two events on one day plus one a month later, all for C1
    trims, equipment, _ = default_condition()
    rows = [
        ("2020-12-01", "C1-pole-1", ""),
        ("2020-12-01", "C1-cutout-0", "polymer"),
        ("2021-01-05", "C1-arrester-0", "mov"),
    ]
    events = make_events(equipment, rows)
    # Act
    day = build(condition=(trims, equipment, events))
    # Assert
    assert value(day, "C1", 3, "replacements_365d") == 2
    assert value(day, "C1", 6, "replacements_365d") == 3
    assert value(day, "C1", 59, "replacements_365d") == 3


@pytest.mark.parametrize("offset", [0, 10, 25])
@pytest.mark.parametrize("kind", ["cycle", "hotspot"])
def test_leakage_trim_dated_d_or_later_never_changes_day_d(kind: str, offset: int) -> None:
    # Arrange: the trim is booked on day T; day T and earlier must not see it
    t = 30 + offset
    base = build()
    # Act
    other = build(condition=with_trims([("C2", str(DAYS[t].date()), kind)]))
    # Assert
    same_through(base, other, t, cf.CONDITION_FEATURES)
    assert value(other, "C2", t + 1, "veg_encroach_est") != value(
        base, "C2", t + 1, "veg_encroach_est"
    )
    if kind == "cycle":
        assert value(other, "C2", t + 1, "years_since_trim") < 0.01
        assert value(other, "C2", t + 1, "trim_overdue_yrs") == 0.0
        assert value(base, "C2", t + 1, "trim_overdue_yrs") > 0.0
    else:
        assert value(other, "C2", t + 1, "years_since_trim") == value(
            base, "C2", t + 1, "years_since_trim"
        )


def test_leakage_trim_after_the_grid_changes_nothing() -> None:
    # Arrange
    base = build()
    # Act
    other = build(
        condition=with_trims([("C2", "2021-06-01", "cycle"), ("C1", "2022-01-01", "cycle")])
    )
    # Assert
    same_through(base, other, len(DAYS) - 1, cf.CONDITION_FEATURES)


@pytest.mark.parametrize("t", [30, 31, 40, 55])
def test_leakage_equipment_event_is_visible_from_the_next_month_only(t: int) -> None:
    # Arrange: replace the 1971 pole of C1 on day T; ages only roll at the next month's first day
    base = build()
    other = build(condition=with_events([(str(DAYS[t].date()), "C1-pole-1", "")]))
    visible = (DAYS[t].to_period("M") + 1).to_timestamp()
    first = int((visible - START).days)
    # Act / Assert
    same_through(base, other, first - 1, EQUIPMENT_FEATURES)
    assert value(other, "C1", first, "pole_age_mean") < value(base, "C1", first, "pole_age_mean")
    # replacement counts are exact: unchanged through T, one more from T+1
    same_through(base, other, t, ["replacements_365d"])
    assert value(other, "C1", t + 1, "replacements_365d") == (
        value(base, "C1", t + 1, "replacements_365d") + 1
    )
    # other circuits never see C1's event
    for cid in ("C2", "C3"):
        assert value(other, cid, 59, "pole_age_mean") == value(base, cid, 59, "pole_age_mean")


@pytest.mark.parametrize(
    ("asset_id", "new_subtype", "column"),
    [
        ("C1-pole-1", "", "pole_age_mean"),
        ("C1-pole-1", "", "pole_age_p90"),
        ("C1-transformer-0", "", "transformer_age_mean"),
        ("C1-cutout-0", "polymer", "porcelain_cutout_share"),
        ("C1-arrester-0", "mov", "sic_arrester_share"),
        ("C1-conductor-4", "bare", "covered_conductor_share"),
    ],
)
def test_leakage_any_equipment_event_dated_d_leaves_day_d_unchanged(
    asset_id: str, new_subtype: str, column: str
) -> None:
    # Arrange: event on 2021-02-10; the table ends 2021-03-01, the next month's first day
    t = 40
    base = build()
    # Act
    other = build(condition=with_events([(str(DAYS[t].date()), asset_id, new_subtype)]))
    # Assert
    same_through(base, other, t, cf.CONDITION_FEATURES)
    same_through(base, other, 58, EQUIPMENT_FEATURES)  # rest of February: still frozen
    assert value(other, "C1", 59, column) != value(base, "C1", 59, column)


def test_leakage_equipment_event_after_the_grid_changes_nothing() -> None:
    # Arrange
    base = build()
    # Act
    other = build(
        condition=with_events([("2021-03-02", "C1-pole-1", ""), ("2022-01-01", "C2-pole-0", "")])
    )
    # Assert
    same_through(base, other, len(DAYS) - 1, cf.CONDITION_FEATURES)


def test_condition_grid_rejects_a_start_before_the_burn_in() -> None:
    # Arrange
    early = copy.deepcopy(CONDITION)
    early["burn_in_start"] = "2021-01-02"
    # Act / Assert
    with pytest.raises(ValueError, match="burn_in_start"):
        build_day(
            make_circuits({"C1": 1}),
            make_singles([]),
            make_ami(["C1"]),
            make_county(),
            make_preds(),
            cfg_condition=early,
        )


@pytest.mark.parametrize("table", ["trims", "equipment", "events"])
def test_missing_condition_columns_raise(table: str) -> None:
    # Arrange
    trims, equipment, events = default_condition()
    broken = {
        "trims": (trims.drop(columns=["kind"]), equipment, events, "trim_events"),
        "equipment": (trims, equipment.drop(columns=["subtype"]), events, "equipment"),
        "events": (trims, equipment, events.drop(columns=["event_date"]), "equipment_events"),
    }[table]
    # Act / Assert
    with pytest.raises(ValueError, match=f"{broken[3]} is missing columns"):
        build_day(
            make_circuits({"C1": 1}),
            make_singles([]),
            make_ami(["C1"]),
            make_county(),
            make_preds(),
            condition=broken[:3],
        )


# ------------------------------------------------------------------------------ errors


def test_missing_columns_raise() -> None:
    # Arrange
    singles = make_singles([]).drop(columns=["hidden_behind_multiple"])
    # Act / Assert
    with pytest.raises(ValueError, match="singles is missing columns"):
        build_day(
            make_circuits({"C1": 1}),
            singles,
            make_ami(["C1"]),
            make_county(),
            make_preds(),
            START,
            END,
        )


def test_no_day_ahead_scenario_raises() -> None:
    # Arrange
    preds = make_preds()
    preds["scenario"] = "A_observed"
    # Act / Assert
    with pytest.raises(ValueError, match="B_day_ahead"):
        build_day(
            make_circuits({"C1": 1}),
            make_singles([]),
            make_ami(["C1"]),
            make_county(),
            preds,
            START,
            END,
        )


def test_duplicate_county_rows_raise() -> None:
    # Arrange
    county = pd.concat([make_county(), make_county().iloc[:1]], ignore_index=True)
    # Act / Assert
    with pytest.raises(ValueError, match="duplicate"):
        build_day(
            make_circuits({"C1": 1}),
            make_singles([]),
            make_ami(["C1"]),
            county,
            make_preds(),
            START,
            END,
        )


def test_duplicate_circuit_ids_raise() -> None:
    # Arrange
    circuits = pd.concat([make_circuits({"C1": 1}), make_circuits({"C1": 1})], ignore_index=True)
    # Act / Assert
    with pytest.raises(ValueError, match="duplicate circuit_id"):
        build_day(
            circuits, make_singles([]), make_ami(["C1"]), make_county(), make_preds(), START, END
        )


def test_no_shared_county_dates_raises() -> None:
    # Arrange
    circuits = make_circuits({"C1": 1}, county="26999")
    # Act / Assert
    with pytest.raises(ValueError, match="no circuit-day rows"):
        build_day(
            circuits, make_singles([]), make_ami(["C1"]), make_county(), make_preds(), START, END
        )


# ------------------------------------------------------------------------------ mask_ami


def test_mask_ami_keeps_exactly_the_covered_share_and_leaves_m4_alone() -> None:
    # Arrange: 20 circuits with AMI, 4 days each
    ids = [f"X{i:02d}" for i in range(20)]
    circuits = make_circuits({cid: 1 for cid in ids})
    df = pd.DataFrame(
        {
            "circuit_id": pd.Categorical(np.repeat(ids, 4), categories=ids),
            "date": np.tile(DAYS[:4], len(ids)),
        }
    )
    for name in cf.M5_FEATURES:
        df[name] = np.float32(1.0)
    # Act
    masked = cf.mask_ami(df, circuits, coverage=0.5, seed=7)
    again = cf.mask_ami(df, circuits, coverage=0.5, seed=7)
    # Assert
    covered = masked.groupby("circuit_id", observed=True)["sag_count_3d"].apply(
        lambda s: s.notna().all()
    )
    uncovered = masked.groupby("circuit_id", observed=True)["sag_count_3d"].apply(
        lambda s: s.isna().all()
    )
    assert covered.sum() == 10
    assert uncovered.sum() == 10
    assert masked[cf.AMI_FEATURES].isna().any(axis=1).mean() == pytest.approx(0.5)
    assert masked[cf.M4_FEATURES].notna().all().all()
    assert df[cf.AMI_FEATURES].notna().all().all()  # input untouched
    pd.testing.assert_frame_equal(masked, again)


# ------------------------------------------------------------------------------ run()


def write_inputs(cfg: Config, drop: str | None = None) -> None:
    trims, equipment, events = default_condition()
    tables = {
        "circuits.parquet": make_circuits({"C1": 1, "C2": 1, "C3": 0}),
        "singles.parquet": make_singles([("C1", 10, 0)]),
        "ami_daily.parquet": make_ami(["C1", "C2"]),
        "trim_events.parquet": trims,
        "equipment.parquet": equipment,
        "equipment_events.parquet": events,
        "county_features.parquet": make_county(),
        "county_predictions.parquet": make_preds(),
    }
    for name, table in tables.items():
        if name != drop:
            table.to_parquet(cfg.processed / name, index=False)


def shift_dates_to_2019(cfg: Config) -> None:
    for name in ("singles.parquet", "ami_daily.parquet", "county_features.parquet"):
        path = cfg.processed / name
        table = pd.read_parquet(path)
        table["date"] = table["date"] - pd.DateOffset(years=2)
        table.to_parquet(path, index=False)
    path = cfg.processed / "county_predictions.parquet"
    table = pd.read_parquet(path)
    table["date"] = table["date"] - pd.DateOffset(years=2)
    table.to_parquet(path, index=False)


def test_run_names_the_step_when_an_input_is_missing(cfg: Config) -> None:
    # Arrange
    write_inputs(cfg, drop="county_predictions.parquet")
    # Act / Assert
    with pytest.raises(FileNotFoundError, match="train-county"):
        cf.run(cfg)


def test_run_missing_synthetic_input_names_synth(cfg: Config) -> None:
    # Arrange
    write_inputs(cfg, drop="ami_daily.parquet")
    # Act / Assert
    with pytest.raises(FileNotFoundError, match="synth"):
        cf.run(cfg)


def test_run_writes_table_then_skips_until_forced(cfg: Config) -> None:
    # Arrange
    write_inputs(cfg)
    shift_dates_to_2019(cfg)
    out = cfg.processed / cf.OUT_FILE
    # Act
    first = cf.run(cfg)
    stamp = out.stat().st_mtime_ns
    second = cf.run(cfg)
    forced = cf.run(cfg, force=True)
    table = pd.read_parquet(out)
    # Assert
    assert first["rows"] == 3 * len(DAYS) == len(table)
    assert first["skipped"] is False
    assert second["skipped"] is True
    assert out.stat().st_mtime_ns >= stamp
    assert forced["skipped"] is False
    assert first["circuits"] == 3
    assert 0 < first["positive_rate"] < 0.05
    assert first["n_m5_features"] == len(cf.M5_FEATURES)
    assert table["date"].min() == pd.Timestamp("2019-01-01")


def test_run_rejects_changed_window_config(cfg: Config) -> None:
    # Arrange
    write_inputs(cfg)
    cfg.settings["features"]["ami_windows_days"] = [3, 5]
    # Act / Assert
    with pytest.raises(ConfigError, match="ami_windows_days"):
        cf.run(cfg)


def test_run_rejects_changed_history_config(cfg: Config) -> None:
    # Arrange
    write_inputs(cfg)
    cfg.settings["features"]["circuit_history_days"] = [7, 365]
    # Act / Assert
    with pytest.raises(ConfigError, match="circuit_history_days"):
        cf.run(cfg)


@pytest.mark.parametrize(
    "name", ["trim_events.parquet", "equipment.parquet", "equipment_events.parquet"]
)
def test_run_names_synth_for_each_missing_condition_input(cfg: Config, name: str) -> None:
    # Arrange
    write_inputs(cfg, drop=name)
    # Act / Assert
    with pytest.raises(FileNotFoundError, match=f"{name}.*python -m outage synth"):
        cf.run(cfg)


@pytest.mark.parametrize(
    "name", ["trim_events.parquet", "equipment.parquet", "equipment_events.parquet"]
)
def test_run_recomputes_when_a_condition_input_is_newer(cfg: Config, name: str) -> None:
    # Arrange
    write_inputs(cfg)
    shift_dates_to_2019(cfg)
    first = cf.run(cfg)
    out = cfg.processed / cf.OUT_FILE
    newer = out.stat().st_mtime + 10
    os.utime(cfg.processed / name, (newer, newer))
    # Act
    second = cf.run(cfg)
    # Assert
    assert first["skipped"] is False
    assert second["skipped"] is False


def test_run_writes_condition_features_without_hidden_columns(cfg: Config) -> None:
    # Arrange
    write_inputs(cfg)
    shift_dates_to_2019(cfg)
    # Act
    cf.run(cfg)
    table = pd.read_parquet(cfg.processed / cf.OUT_FILE)
    # Assert
    assert set(cf.CONDITION_FEATURES) <= set(table.columns)
    assert not cf.HIDDEN_COLUMNS & set(table.columns)
    c2 = table[table["circuit_id"] == "C2"]
    assert c2["years_since_trim"].notna().all()  # C2 was trimmed in 2014
    assert (table["trim_overdue_yrs"].dropna() >= 0).all()


def test_inputs_never_include_hidden_truth_files() -> None:
    # Arrange / Act
    names = set(cf.INPUTS)
    # Assert
    assert not any("hidden" in name for name in names)
    assert not any("hidden" in name for name in cf.M5_FEATURES)

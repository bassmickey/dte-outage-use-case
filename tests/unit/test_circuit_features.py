"""Unit tests for outage.features.circuit_features (SYNTHETIC circuits, singles and AMI)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from outage.config import Config, ConfigError
from outage.features import circuit_features as cf

pytestmark = pytest.mark.unit

START = pd.Timestamp("2021-01-01")
END = pd.Timestamp("2021-03-01")  # 60 days
DAYS = pd.date_range(START, END)
COUNTY = "26163"
OTHER_COUNTY = "26125"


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
                "pole_age_yrs": 30 + i,
                "years_since_trim": 2.0,
                "n_customers": 1000 + i,
                "voltage_kv": 13.2,
                "has_ami": flag,
                "rural": i % 2,
            }
        )
    return pd.DataFrame(rows)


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


def build(
    events: list[tuple[str, int, int]] | None = None,
    ami: pd.DataFrame | None = None,
    has_ami: dict[str, int] | None = None,
) -> pd.DataFrame:
    has_ami = has_ami or {"C1": 1, "C2": 1, "C3": 0}
    circuits = make_circuits(has_ami)
    ami = make_ami(["C1", "C2"]) if ami is None else ami
    return cf.build_circuit_day(
        circuits, make_singles(events or []), ami, make_county(), make_preds(), START, END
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
    # Act
    m4, m5 = set(cf.M4_FEATURES), set(cf.M5_FEATURES)
    # Assert
    assert not forbidden & m4
    assert not forbidden & m5
    assert len(cf.M4_FEATURES) == len(m4)
    assert len(cf.M5_FEATURES) == len(m5)
    assert not any("storm" in name or "hidden" in name for name in m5)


def test_m5_adds_only_ami_features_to_m4() -> None:
    # Arrange / Act
    extra = [name for name in cf.M5_FEATURES if name not in cf.M4_FEATURES]
    # Assert
    assert set(cf.M4_FEATURES) < set(cf.M5_FEATURES)
    assert extra == cf.AMI_FEATURES
    assert cf.M5_FEATURES[: len(cf.M4_FEATURES)] == cf.M4_FEATURES
    assert {"singles_30d", "singles_365d", "m1_prob", "m2_customer_hours"} <= set(cf.M4_FEATURES)
    assert all(name.startswith("fc1_") for name in cf.WEATHER_FEATURES)


def test_output_columns_are_ids_flags_targets_then_m5_features() -> None:
    # Arrange / Act
    day = build()
    # Assert
    expected = [*cf.ID_COLUMNS, *cf.FLAG_COLUMNS, *cf.TARGET_COLUMNS, *cf.M5_FEATURES]
    assert list(day.columns) == expected
    assert day[cf.M5_FEATURES].dtypes.map(lambda t: t == np.float32).all()
    assert isinstance(day["circuit_id"].dtype, pd.CategoricalDtype)
    assert not cf.HIDDEN_COLUMNS & set(day.columns)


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
    assert c3[cf.M4_FEATURES].notna().all().all()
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
    day = cf.build_circuit_day(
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
    day = cf.build_circuit_day(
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
    day = cf.build_circuit_day(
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


# ------------------------------------------------------------------------------ errors


def test_missing_columns_raise() -> None:
    # Arrange
    singles = make_singles([]).drop(columns=["hidden_behind_multiple"])
    # Act / Assert
    with pytest.raises(ValueError, match="singles is missing columns"):
        cf.build_circuit_day(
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
        cf.build_circuit_day(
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
        cf.build_circuit_day(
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
        cf.build_circuit_day(
            circuits, make_singles([]), make_ami(["C1"]), make_county(), make_preds(), START, END
        )


def test_no_shared_county_dates_raises() -> None:
    # Arrange
    circuits = make_circuits({"C1": 1}, county="26999")
    # Act / Assert
    with pytest.raises(ValueError, match="no circuit-day rows"):
        cf.build_circuit_day(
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
    tables = {
        "circuits.parquet": make_circuits({"C1": 1, "C2": 1, "C3": 0}),
        "singles.parquet": make_singles([("C1", 10, 0)]),
        "ami_daily.parquet": make_ami(["C1", "C2"]),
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


def test_inputs_never_include_hidden_truth_files() -> None:
    # Arrange / Act
    names = set(cf.INPUTS)
    # Assert
    assert not any("hidden" in name for name in names)
    assert not any("hidden" in name for name in cf.M5_FEATURES)

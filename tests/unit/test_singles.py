"""Unit tests for the synthetic singles generator and its calibration. Inputs are tiny tables."""

from __future__ import annotations

import dataclasses
import json
import os
import time

import numpy as np
import pandas as pd
import pytest

from outage.config import Config
from outage.contracts import read_table
from outage.synthetic import singles as mod

pytestmark = pytest.mark.unit

A, B = "26163", "26125"  # A: share 1.0, B: share 0.5
START, END = "2024-11-01", "2025-02-28"
EVENT_START = pd.Timestamp("2024-12-10 12:00", tz="UTC")
EVENT_END = pd.Timestamp("2024-12-12 12:00", tz="UTC")
N_CIRCUITS = 20


def _write(cfg: Config, name: str, frame: pd.DataFrame) -> None:
    frame.to_parquet(cfg.processed / f"{name}.parquet", index=False)


def _seed(cfg: Config, per_day: float = 40.0) -> Config:
    """Write every input table and point the config at the tiny scenario.

    ``per_day`` is the real singles proxy per county-day (before the DTE share).
    """
    cfg.settings["dte"]["counties"] = {
        A: {"name": "Wayne", "share": 1.0},
        B: {"name": "Oakland", "share": 0.5},
    }
    cfg.synthetic["start_date"] = START
    cfg.synthetic["end_date"] = END
    rng = np.random.default_rng(7)
    days = pd.date_range(START, END, freq="D")

    ids = [f"C{i:02d}" for i in range(N_CIRCUITS)]
    circuits = pd.DataFrame(
        {
            "circuit_id": ids,
            "county_fips": [A if i < N_CIRCUITS // 2 else B for i in range(N_CIRCUITS)],
            "lat": 42.4 + rng.random(N_CIRCUITS) * 0.1,
            "lon": -83.2 + rng.random(N_CIRCUITS) * 0.1,
            "length_mi": rng.lognormal(1.5, 0.4, N_CIRCUITS),
            "pct_overhead": rng.beta(4, 3, N_CIRCUITS),
            "tree_canopy_pct": rng.beta(3, 4, N_CIRCUITS),
            "canopy_source": "synthetic",
            "tract_geoid": "26163000100",
            "n_customers": np.full(N_CIRCUITS, 1800),
            "voltage_kv": np.full(N_CIRCUITS, 13.2),
            "has_ami": np.array([0 if i % 5 == 4 else 1 for i in range(N_CIRCUITS)]),
            "rural": np.zeros(N_CIRCUITS, dtype=int),
        }
    )
    _write(cfg, "circuits", circuits)
    _write(cfg, "condition_hidden", _condition_hidden(rng, ids, days))

    keys = pd.MultiIndex.from_product([[A, B], days], names=["county_fips", "date"]).to_frame(
        index=False
    )
    _write(
        cfg,
        "county_day",
        keys.assign(
            y_outage_day=1,
            customer_hours=100.0,
            singles_proxy=per_day * (1.0 + 0.2 * rng.random(len(keys))),
        ),
    )

    start_ts = pd.Series([EVENT_START])
    _write(
        cfg,
        "events",
        pd.DataFrame(
            {
                "event_id": ["E1"],
                "county_fips": [A],
                "start_ts": pd.to_datetime(start_ts, utc=True),
                "peak_ts": pd.to_datetime(start_ts + pd.Timedelta(hours=6), utc=True),
                "end_ts": pd.to_datetime(pd.Series([EVENT_END]), utc=True),
                "peak_customers_out": [500.0],
                "customer_hours": [9000.0],
                "tail_hours": [12.0],
            }
        ),
    )

    n = len(keys)
    features = keys.assign(
        obs_gust_max_mph=rng.gamma(4.0, 6.0, n),
        obs_gust40_hrs=np.where(rng.random(n) < 0.2, rng.integers(1, 6, n), 0).astype(float),
        obs_precip_in=rng.gamma(0.6, 0.2, n),
        obs_fzra_hrs=np.where(rng.random(n) < 0.05, 2.0, 0.0),
        leaf_on=keys["date"].dt.month.isin([5, 6, 7, 8, 9, 10]).astype(int),
        fc1_gust_max_mph=rng.gamma(4.0, 6.0, n),
        fc1_gust40_hrs=np.where(rng.random(n) < 0.2, rng.integers(1, 6, n), 0).astype(float),
        fc1_precip_in=rng.gamma(0.6, 0.2, n),
        fc1_ice_in=np.where(rng.random(n) < 0.05, 0.1, 0.0),
    )
    features.loc[features.sample(8, random_state=1).index, "obs_gust_max_mph"] = np.nan
    features = features.drop(features.sample(6, random_state=2).index)  # absent county-days
    _write(cfg, "county_features", features)

    hours = pd.date_range(START, pd.Timestamp(END) + pd.Timedelta(days=1), freq="h", tz=cfg.tz)
    hours = hours[:-1]
    local_hour = hours.hour
    gust = np.where((local_hour >= 16) & (local_hour <= 19), 60.0, 10.0)
    hourly = pd.concat(
        [
            pd.DataFrame(
                {"county_fips": fips, "valid_time": hours.tz_convert("UTC"), "gust_max_mph": gust}
            )
            for fips in (A, B)
        ],
        ignore_index=True,
    )
    _write(cfg, "obs_county_hourly", hourly)
    return cfg


def _condition_hidden(
    rng: np.random.Generator, ids: list[str], days: pd.DatetimeIndex
) -> pd.DataFrame:
    """Hidden condition per circuit-day: static health plus slowly varying veg and equipment."""
    n_c, n_d = len(ids), len(days)
    static = rng.normal(0.0, 1.0, n_c)
    veg = np.clip(rng.uniform(0.05, 0.9, n_c)[None, :] + np.linspace(0, 0.1, n_d)[:, None], 0, 1)
    equip = rng.normal(0.0, 0.3, n_c)[None, :] + np.zeros((n_d, 1))
    health = static[None, :] - veg - equip
    return pd.DataFrame(
        {
            "circuit_id": np.repeat(ids, n_d),
            "date": np.tile(days.to_numpy(), n_c),
            "veg_encroach": veg.T.ravel(),
            "equip_log_hazard": equip.T.ravel(),
            "health": health.T.ravel(),
            "health_static": np.repeat(static, n_d),
        }
    )


@pytest.fixture
def world(cfg: Config) -> Config:
    return _seed(cfg)


def _outputs(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return (
        read_table(cfg.processed / "singles.parquet", "singles"),
        read_table(cfg.processed / "ami_daily.parquet", "ami_daily"),
        pd.read_parquet(cfg.processed / "incipient_hidden.parquet"),
    )


def test_run_writes_contract_valid_tables_and_summary(world: Config) -> None:
    # Arrange
    n_days = len(pd.date_range(START, END))
    # Act
    summary = mod.run(world)
    singles, ami_daily, hidden = _outputs(world)
    # Assert
    assert summary["skipped"] is False
    assert summary["singles"] == len(singles) > 1000
    assert summary["circuits"] == N_CIRCUITS
    assert summary["days"] == n_days
    assert summary["ami_rows"] == len(ami_daily) == 16 * n_days
    assert len(hidden) == N_CIRCUITS * n_days
    assert isinstance(singles["start_ts"].dtype, pd.DatetimeTZDtype)
    assert str(singles["start_ts"].dt.tz) == "UTC"
    assert singles["start_ts"].is_monotonic_increasing
    assert {"county_fips", "date", "incipient_at_single"} <= set(singles.columns)
    assert set(singles["incipient_at_single"]) <= {0, 1}
    assert set(hidden.columns) == {"circuit_id", "date", "incipient_active", "detectable"}
    assert (hidden["detectable"] <= hidden["incipient_active"]).all()
    local_date = singles["start_ts"].dt.tz_convert(world.tz).dt.tz_localize(None).dt.normalize()
    assert (local_date == singles["date"]).all()
    assert singles["date"].min() >= pd.Timestamp(START)
    assert singles["date"].max() <= pd.Timestamp(END)


def test_customers_affected_stay_within_configured_bounds(world: Config) -> None:
    # Arrange
    bounds = world.syn("singles.customers_affected")
    # Act
    mod.run(world)
    singles, _, _ = _outputs(world)
    # Assert
    assert singles["customers_affected"].min() >= bounds["min"]
    assert singles["customers_affected"].max() <= bounds["max"]
    assert singles["customers_affected"].mean() < 4  # geometric p = 0.35, mostly small


def test_output_is_deterministic_for_a_fixed_seed(world: Config) -> None:
    # Arrange
    mod.run(world)
    first = [frame.copy() for frame in _outputs(world)]
    for name in mod._OUTPUTS:
        (world.processed / name).unlink()
    # Act
    mod.run(world)
    second = _outputs(world)
    # Assert
    for a, b in zip(first, second, strict=True):
        pd.testing.assert_frame_equal(a, b)


def test_a_different_seed_changes_the_output(world: Config) -> None:
    # Arrange
    mod.run(world)
    first = _outputs(world)[0]
    for name in mod._OUTPUTS:
        (world.processed / name).unlink()
    world.synthetic["seed"] = int(world.syn("seed")) + 1
    # Act
    mod.run(world)
    second = _outputs(world)[0]
    # Assert
    assert len(first) != len(second) or not first["start_ts"].equals(second["start_ts"])


def test_calibration_lands_within_tolerance_and_is_written(world: Config) -> None:
    # Arrange
    tolerance = world.syn("singles.calibration_tolerance")
    county_day = pd.read_parquet(world.processed / "county_day.parquet")
    # Act
    summary = mod.run(world)
    payload = json.loads((world.models_dir / "synthetic_calibration.json").read_text("utf-8"))
    # Assert
    assert summary["calibration_passed"] is True
    assert payload["passed"] is True
    assert payload["tolerance"] == tolerance
    assert len(payload["cells"]) == 2 * 2  # two counties x two calendar years
    for cell in payload["cells"]:
        share = 1.0 if cell["county_fips"] == A else 0.5
        rows = county_day[
            (county_day["county_fips"] == cell["county_fips"])
            & (county_day["date"].dt.year == cell["year"])
        ]
        assert cell["target"] == pytest.approx(rows["singles_proxy"].sum() * share)
        assert abs(cell["ratio"] - 1.0) <= tolerance
        # calibration fits the realised draw (fixed random numbers), so on these small cells the
        # expected total can sit a Poisson-noise width away from the target
        assert abs(cell["expected_ratio"] - 1.0) <= 2 * tolerance
        assert cell["within_tolerance"] is True
        assert np.isfinite(cell["offset"])
    singles, _, _ = _outputs(world)
    realised = singles.groupby([singles["county_fips"], singles["date"].dt.year]).size()
    for cell in payload["cells"]:
        assert realised[(cell["county_fips"], cell["year"])] == cell["synthetic"]


def test_unreachable_tolerance_reports_failure_after_the_iteration_budget(world: Config) -> None:
    # Arrange
    world.synthetic["singles"]["calibration_tolerance"] = 1e-9
    world.synthetic["singles"]["calibration_max_iter"] = 3
    # Act
    summary = mod.run(world)
    payload = json.loads((world.models_dir / "synthetic_calibration.json").read_text("utf-8"))
    # Assert
    assert summary["calibration_passed"] is False
    assert summary["calibration_iterations"] == 3
    assert payload["passed"] is False
    assert payload["n_outside_tolerance"] == payload["n_cells"]
    assert 1 <= payload["best_iteration"] <= 3


def test_zero_target_county_year_gets_no_singles(world: Config) -> None:
    # Arrange
    county_day = pd.read_parquet(world.processed / "county_day.parquet")
    county_day.loc[county_day["county_fips"] == B, "singles_proxy"] = 0.0
    _write(world, "county_day", county_day)
    # Act
    summary = mod.run(world)
    singles, _, _ = _outputs(world)
    payload = json.loads((world.models_dir / "synthetic_calibration.json").read_text("utf-8"))
    # Assert
    assert summary["calibration_passed"] is True
    assert (singles["county_fips"] == A).all()
    b_cells = [c for c in payload["cells"] if c["county_fips"] == B]
    assert all(c["ratio"] is None and c["offset"] == mod.NEG_OFFSET for c in b_cells)


def test_solve_offsets_closed_form_on_a_toy_case() -> None:
    # Arrange: 2 circuits x 10 days, no covariates, so sum(exp(other)) = 20
    design = mod.Design(
        year_idx=np.zeros(10, dtype=np.int64),
        county_idx=np.zeros(2, dtype=np.int64),
        other=np.zeros((10, 2)),
        p_start=np.zeros(2),
        b_incip=1.4,
        noise_sd=0.3,
        duration_days=(3, 5),
        detectable_fraction=0.7,
        n_years=1,
        n_counties=1,
    )
    targets = np.array([[100.0]])
    # Act
    exp_sum = mod.cell_sums(design, np.exp(design.other))
    plain = mod.solve_offsets(targets, exp_sum, 1.0)
    corrected = mod.solve_offsets(targets, exp_sum, mod.noise_factor(0.3))
    # Assert
    assert exp_sum[0, 0] == 20.0
    assert plain[0, 0] == pytest.approx(np.log(100.0 / 20.0))
    assert corrected[0, 0] == pytest.approx(np.log(100.0 / 20.0) - 0.5 * 0.3**2)
    # the expected total under the solved offset reproduces the target exactly
    expected = np.exp(corrected) * mod.noise_factor(0.3) * exp_sum
    assert expected[0, 0] == pytest.approx(100.0)


def test_solve_offsets_marks_zero_targets_and_deviation_handles_them() -> None:
    # Arrange
    targets = np.array([[0.0, 50.0]])
    # Act
    offsets = mod.solve_offsets(targets, np.array([[10.0, 10.0]]), 1.0)
    dev_zero_ok = mod.deviation(np.array([[0.0, 55.0]]), targets)
    dev_zero_bad = mod.deviation(np.array([[3.0, 50.0]]), targets)
    # Assert
    assert offsets[0, 0] == mod.NEG_OFFSET
    assert offsets[0, 1] == pytest.approx(np.log(5.0))
    assert dev_zero_ok[0].tolist() == pytest.approx([0.0, 0.1])
    assert np.isinf(dev_zero_bad[0, 0])
    assert dev_zero_bad[0, 1] == 0.0


def _low_rate_design(world: Config, duration: int = 5, per_day: float = 4.0):
    """Design with frequent episodes (so many episodes occur) and a modest single rate."""
    _seed(world, per_day=per_day)
    world.synthetic["ami"]["incipient"]["base_daily_prob"] = 0.05
    world.synthetic["ami"]["incipient"]["duration_days"] = [duration, duration]
    prep = mod.prepare(world)
    design = prep.design
    nm = mod.noise_factor(design.noise_sd)
    offsets = mod.solve_offsets(prep.targets, mod.cell_sums(design, np.exp(design.other)), nm)
    return prep, offsets


def test_episodes_end_on_a_single_or_after_the_window(cfg: Config) -> None:
    # Arrange
    prep, offsets = _low_rate_design(cfg, duration=5, per_day=1.0)  # many episodes run 5 days
    # Act
    sim = mod.simulate(prep.design, offsets, np.random.default_rng(11))
    day, counts = sim.episode_day, sim.counts
    # Assert
    assert day.max() == 5  # never past the window
    ended = (day[:-1] > 0) & (day[1:] != day[:-1] + 1)
    by_single = ended & (counts[:-1] > 0)
    by_window = ended & (day[:-1] == 5)
    assert by_single.any() and by_window.any()
    assert (by_single | by_window)[ended].all()  # no episode ends for any other reason
    # a single always ends the episode: the next day is inactive or a brand-new day 1
    after_single = (day[:-1] > 0) & (counts[:-1] > 0)
    assert np.isin(day[1:][after_single], (0, 1)).all()
    assert np.array_equal(sim.incipient, day > 0)
    assert not (sim.detectable & ~sim.incipient).any()
    share = prep.design.detectable_fraction
    assert share - 0.2 < sim.detectable[sim.incipient].mean() < share + 0.2


def test_singles_are_more_frequent_on_incipient_days(cfg: Config) -> None:
    # Arrange
    prep, offsets = _low_rate_design(cfg, duration=8)
    # Act
    sim = mod.simulate(prep.design, offsets, np.random.default_rng(5))
    on = sim.counts[sim.incipient].mean()
    off = sim.counts[~sim.incipient].mean()
    # Assert
    assert sim.incipient.sum() > 100
    assert on > 2.0 * off  # b_incip = 1.4 -> about 4x


def test_worse_health_starts_more_episodes(cfg: Config) -> None:
    # Arrange
    prep, offsets = _low_rate_design(cfg, duration=3)
    health = mod.condition_grids(
        prep.inputs["condition_hidden"], prep.circuits["circuit_id"].to_numpy(), prep.days
    )["health"].mean(axis=0)
    # Act
    starts = np.zeros(N_CIRCUITS)
    for seed in range(40):
        sim = mod.simulate(prep.design, offsets, np.random.default_rng(seed))
        first_day = (sim.episode_day == 1).sum(axis=0)
        starts += first_day
    # Assert
    order = np.argsort(health)
    worst, best = starts[order[:6]].sum(), starts[order[-6:]].sum()
    assert worst > 1.5 * best


def test_undetectable_episodes_leave_no_ami_signature(cfg: Config) -> None:
    # Arrange
    _seed(cfg, per_day=4.0)
    cfg.synthetic["ami"]["incipient"]["base_daily_prob"] = 0.08
    cfg.synthetic["ami"]["incipient"]["duration_days"] = [8, 12]
    # Act
    mod.run(cfg)
    _, ami_daily, hidden = _outputs(cfg)
    joined = ami_daily.merge(hidden, on=["circuit_id", "date"]).dropna(
        subset=["incipient_signature_count"]
    )
    undetectable = joined[(joined["incipient_active"] == 1) & (joined["detectable"] == 0)]
    detectable = joined[joined["detectable"] == 1]
    healthy = joined[joined["incipient_active"] == 0]
    # Assert
    assert len(undetectable) > 50 and len(detectable) > 50
    false_alarm = cfg.syn("ami.false_alarm_rate")
    assert undetectable["incipient_signature_count"].mean() < 0.1
    assert healthy["incipient_signature_count"].mean() < 0.1
    assert detectable["incipient_signature_count"].mean() > 0.5
    assert detectable["incipient_signature_count"].mean() > 5 * false_alarm


def test_ami_is_only_written_for_has_ami_circuits_with_data_defects(world: Config) -> None:
    # Arrange
    circuits = pd.read_parquet(world.processed / "circuits.parquet")
    n_days = len(pd.date_range(START, END))
    # Act
    mod.run(world)
    _, ami_daily, hidden = _outputs(world)
    # Assert
    assert set(ami_daily["circuit_id"]) == set(circuits.loc[circuits["has_ami"] == 1, "circuit_id"])
    assert (ami_daily.groupby("circuit_id").size() == n_days).all()
    assert set(hidden["circuit_id"]) == set(circuits["circuit_id"])  # truth for every circuit
    nan_rows = ami_daily["momentary_count"].isna()
    assert 0.005 < nan_rows.mean() < 0.05
    assert (ami_daily["pct_meters_reporting"].isna() == nan_rows).all()
    assert ami_daily[ami_daily.columns[2:]].isna().all(axis=1).sum() == nan_rows.sum()


def test_storm_hour_weighting_shifts_start_times_toward_gusty_hours(world: Config) -> None:
    # Arrange: gusts >= 40 mph only in local hours 16-19 (4 of 24), weight 4 -> 16/36 = 44%
    # Act
    mod.run(world)
    singles, _, _ = _outputs(world)
    hour = singles["start_ts"].dt.tz_convert(world.tz).dt.hour
    share = hour.between(16, 19).mean()
    # Assert
    assert share == pytest.approx(16 / 36, abs=0.04)
    assert share > 4 / 24 + 0.15  # clearly above the unweighted 17%
    assert singles["start_ts"].dt.tz_convert(world.tz).dt.minute.nunique() == 60


def test_hour_weights_cover_dst_days_and_ignore_missing_gusts() -> None:
    # Arrange: 2025-03-09 has 23 local hours, 2025-11-02 has 25
    tz = "America/Detroit"
    days = pd.date_range("2025-03-08", "2025-03-10", freq="D").as_unit("ns")
    midnights = mod._local_midnights_ns(days, tz)
    stamps = pd.date_range("2025-03-08", "2025-03-11", freq="h", tz=tz)[:-1].tz_convert("UTC")
    gust = np.full(len(stamps), np.nan)
    gust[(stamps.tz_convert(tz).hour == 15)] = 55.0
    hourly = pd.DataFrame({"county_fips": "X", "valid_time": stamps, "gust_max_mph": gust})
    # Act
    weights = mod.hour_weights(hourly, ["X"], midnights, 40.0, 4.0)
    long_day = mod._local_midnights_ns(pd.date_range("2025-11-02", periods=1, freq="D"), tz)
    # Assert
    assert weights.shape == (1, 3, 25)
    assert weights[0, 0, :24].sum() == 23 + 4  # 24 hours, one storm hour
    assert weights[0, 0, 24] == 0
    assert weights[0, 1, 23] == 0  # the 23-hour day has no slot 23
    assert (weights[0, 1, :23] > 0).all()
    assert (np.diff(long_day) // mod.HOUR_NS).tolist() == [25]


def test_sample_hours_never_exceeds_the_local_day_length() -> None:
    # Arrange
    weights = np.zeros((1, 2, mod.SLOTS), dtype=np.float32)
    weights[0, 0, :23] = 1.0
    weights[0, 1, :25] = 1.0
    day_hours = np.array([23, 25])
    county_pos = np.zeros(4000, dtype=np.int64)
    day_pos = np.repeat([0, 1], 2000)
    # Act
    hours = mod.sample_hours(np.random.default_rng(0), weights, county_pos, day_pos, day_hours)
    # Assert
    assert hours[:2000].max() == 22
    assert hours[2000:].max() == 24
    assert hours.min() == 0


def test_hidden_behind_multiple_flags_singles_inside_an_event(world: Config) -> None:
    # Arrange / Act
    mod.run(world)
    singles, _, _ = _outputs(world)
    inside = (
        (singles["county_fips"] == A)
        & (singles["start_ts"] >= EVENT_START)
        & (singles["start_ts"] <= EVENT_END)
    )
    # Assert
    assert inside.sum() > 50
    assert (singles["hidden_behind_multiple"] == inside.astype(int)).all()
    assert singles["hidden_behind_multiple"].sum() == inside.sum()


def test_inside_events_handles_overlap_boundaries_and_unknown_county() -> None:
    # Arrange
    t0 = pd.Timestamp("2024-01-01", tz="UTC")
    events = pd.DataFrame(
        {
            "county_fips": [A, A, B],
            "start_ts": [t0, t0 + pd.Timedelta(hours=1), t0 + pd.Timedelta(hours=100)],
            "end_ts": [t0 + pd.Timedelta(hours=10), t0 + pd.Timedelta(hours=3), t0],
        }
    )
    hours = np.array([-1, 0, 2, 5, 10, 11])
    t_ns = (t0 + pd.to_timedelta(hours, unit="h")).as_unit("ns").asi8
    # Act
    flags = mod.inside_events(events, A, t_ns)
    none = mod.inside_events(events, "26001", t_ns)
    # Assert
    assert flags.tolist() == [False, True, True, True, True, False]  # long first event spans gap
    assert not none.any()


def test_incipient_singles_flag_is_never_in_the_public_contract_columns(world: Config) -> None:
    # Arrange
    from outage.contracts import CONTRACTS

    # Act
    mod.run(world)
    singles, _, _ = _outputs(world)
    # Assert
    public = {c.name for c in CONTRACTS["singles"]}
    assert "incipient_at_single" not in public
    assert "incipient_at_single" in singles.columns


def test_missing_weather_is_filled_and_logged(
    world: Config, caplog: pytest.LogCaptureFixture
) -> None:
    # Arrange
    n_cells = 2 * len(pd.date_range(START, END))
    # Act
    with caplog.at_level("INFO"):
        summary = mod.run(world)
    # Assert
    assert summary["weather_filled_share"] == pytest.approx(14 / n_cells, abs=1 / n_cells)
    assert any("filled" in rec.getMessage() for rec in caplog.records)


def test_fill_weather_uses_county_month_median_then_zero_for_flags() -> None:
    # Arrange
    days = pd.date_range("2024-01-01", "2024-02-29", freq="D").as_unit("ns")
    frame = pd.MultiIndex.from_product([["X"], days], names=["county_fips", "date"]).to_frame(
        index=False
    )
    frame["obs_gust_max_mph"] = np.where(frame["date"].dt.month == 1, 20.0, 40.0)
    frame["obs_precip_in"] = 0.1
    frame["obs_gust40_hrs"] = 1.0
    frame["obs_fzra_hrs"] = 1.0
    frame["leaf_on"] = 0
    frame.loc[3, "obs_gust_max_mph"] = np.nan  # January gap -> median 20
    frame.loc[40, "obs_gust_max_mph"] = np.nan  # February gap -> median 40
    frame = frame.drop(index=[10, 11])  # absent days
    frame.loc[5, "obs_fzra_hrs"] = np.nan
    # Act
    arrays, share = mod.fill_weather(frame, ["X", "Y"], days)
    # Assert
    assert arrays["obs_gust_max_mph"][3, 0] == 20.0
    assert arrays["obs_gust_max_mph"][40, 0] == 40.0
    assert arrays["obs_gust_max_mph"][10, 0] == 20.0
    assert arrays["obs_fzra_hrs"][5, 0] == 0.0
    assert arrays["obs_gust40_hrs"][10, 0] == 0.0
    assert (arrays["obs_gust_max_mph"][:, 1] == 0.0).all()  # county with no data at all
    assert share == pytest.approx((5 + len(days)) / (2 * len(days)))
    assert arrays["obs_gust_max_mph"].shape == (len(days), 2)


@pytest.mark.parametrize(
    ("name", "command"),
    [
        ("circuits", "synth"),
        ("condition_hidden", "synth"),
        ("county_day", "build-targets"),
        ("events", "build-targets"),
        ("county_features", "train-county"),
        ("obs_county_hourly", "train-county"),
    ],
)
def test_missing_input_names_the_step_that_makes_it(world: Config, name: str, command: str) -> None:
    # Arrange
    (world.processed / f"{name}.parquet").unlink()
    # Act / Assert
    with pytest.raises(FileNotFoundError, match=f"python -m outage {command}"):
        mod.run(world)


def test_county_features_without_required_columns_is_rejected(world: Config) -> None:
    # Arrange
    features = pd.read_parquet(world.processed / "county_features.parquet")
    _write(world, "county_features", features.drop(columns=["obs_fzra_hrs"]))
    # Act / Assert
    with pytest.raises(ValueError, match="obs_fzra_hrs"):
        mod.run(world)


def test_condition_hidden_missing_a_circuit_day_is_rejected(world: Config) -> None:
    # Arrange
    hidden = pd.read_parquet(world.processed / "condition_hidden.parquet")
    _write(world, "condition_hidden", hidden.iloc[1:])
    # Act / Assert
    with pytest.raises(ValueError, match="every circuit-day"):
        mod.run(world)


def test_expected_rate_table_covers_test_years_and_tracks_singles(world: Config) -> None:
    # Arrange
    world.settings["years"]["test"] = [2025]
    # Act
    mod.run(world)
    rates = read_table(world.processed / "expected_rate_hidden.parquet", "expected_rate_hidden")
    singles = read_table(world.processed / "singles.parquet", "singles")
    # Assert
    n_days_2025 = len(pd.date_range("2025-01-01", END))
    assert len(rates) == N_CIRCUITS * n_days_2025
    assert (rates["date"].dt.year == 2025).all()
    assert (rates["rate_observed"] > 0).all() and (rates["rate_dayahead"] > 0).all()
    assert not np.allclose(rates["rate_observed"], rates["rate_dayahead"])
    counts = (
        pd.read_parquet(world.processed / "singles.parquet").groupby(["circuit_id", "date"]).size()
    )
    joined = rates.set_index(["circuit_id", "date"]).join(counts.rename("n")).fillna({"n": 0})
    hit = joined["n"] > 0
    assert len(singles) > 0
    assert joined.loc[hit, "rate_observed"].mean() > joined.loc[~hit, "rate_observed"].mean()


def test_without_forecast_columns_the_dayahead_rate_equals_the_observed(world: Config) -> None:
    # Arrange
    world.settings["years"]["test"] = [2025]
    features = pd.read_parquet(world.processed / "county_features.parquet")
    _write(world, "county_features", features.drop(columns=["fc1_ice_in"]))
    # Act
    mod.run(world)
    rates = pd.read_parquet(world.processed / "expected_rate_hidden.parquet")
    # Assert
    assert np.allclose(rates["rate_observed"], rates["rate_dayahead"])


def test_condition_terms_raise_the_rate_of_worse_circuits() -> None:
    # Arrange
    syn = {k: 0.0 for k in ("b_leaf", "b_exp", "b_health")} | {
        "b_veg": 0.5,
        "b_veg_wind": 0.25,
        "b_equip": 0.25,
    }
    circuits = pd.DataFrame(
        {"length_mi": [1.0, 1.0], "pct_overhead": [1.0, 1.0], "tree_canopy_pct": [0.3, 0.3]}
    )
    grids = {
        "veg_encroach": np.array([[0.1, 0.9]]),
        "equip_log_hazard": np.array([[0.0, 1.0]]),
        "health_static": np.zeros((1, 2)),
    }
    county_term = np.zeros((1, 1))
    z_gust = np.array([[2.0]])
    leaf = np.ones((1, 1))
    # Act
    other = mod.circuit_terms(syn, county_term, z_gust, leaf, np.array([0, 0]), circuits, grids)
    # Assert
    expected_gap = 0.5 * 0.8 + 0.25 * 0.8 * 2.0 + 0.25 * 1.0
    assert other[0, 1] - other[0, 0] == pytest.approx(expected_gap)


def test_second_run_skips_while_outputs_are_newer_than_inputs(world: Config) -> None:
    # Arrange
    first = mod.run(world)
    stamp = (world.processed / "singles.parquet").stat().st_mtime_ns
    # Act
    second = mod.run(world)
    # Assert
    assert second["skipped"] is True
    assert second["singles"] == first["singles"]
    assert second["ami_rows"] == first["ami_rows"]
    assert second["calibration_passed"] == first["calibration_passed"]
    assert (world.processed / "singles.parquet").stat().st_mtime_ns == stamp


def test_newer_input_or_missing_output_triggers_a_rebuild(world: Config) -> None:
    # Arrange
    mod.run(world)
    future = time.time() + 120
    os.utime(world.processed / "county_day.parquet", (future, future))
    # Act
    rebuilt = mod.run(world)
    (world.processed / "ami_daily.parquet").unlink()
    restored = mod.run(world)
    # Assert
    assert rebuilt["skipped"] is False
    assert restored["skipped"] is False
    assert (world.processed / "ami_daily.parquet").is_file()


def test_edited_synthetic_config_triggers_a_rebuild(world: Config, tmp_path) -> None:
    # Arrange
    syn_file = tmp_path / "synthetic_edit.yaml"
    syn_file.write_text("seed: 1\n", encoding="utf-8")
    cfg = dataclasses.replace(world, synthetic_source=syn_file)
    mod.run(cfg)
    future = time.time() + 120
    os.utime(syn_file, (future, future))
    # Act
    rebuilt = mod.run(cfg)
    # Assert
    assert rebuilt["skipped"] is False


def test_rescale_offsets_scales_by_target_over_realised_with_fallback() -> None:
    # Arrange
    offsets = np.array([[0.0, 1.0, 2.0]])
    realised = np.array([[50.0, 0.0, 10.0]])
    targets = np.array([[100.0, 10.0, 0.0]])
    fallback = np.array([[9.0, 8.0, 7.0]])
    # Act
    out = mod.rescale_offsets(offsets, realised, targets, fallback)
    # Assert
    assert out[0].tolist() == pytest.approx([np.log(2.0), 8.0, 7.0])


def test_same_seed_with_higher_offsets_gives_at_least_as_many_singles(cfg: Config) -> None:
    # Arrange
    prep, offsets = _low_rate_design(cfg, duration=5, per_day=1.0)
    # Act
    low = mod.simulate(prep.design, offsets, np.random.default_rng(5)).counts
    high = mod.simulate(prep.design, offsets + 0.5, np.random.default_rng(5)).counts
    # Assert
    assert high.sum() > low.sum()
    assert (high[0] >= low[0]).all()  # day 1: identical uniforms and noise, larger rate


def test_bracket_interpolates_once_a_cell_is_seen_on_both_sides() -> None:
    # Arrange: cell 0 under then over its target, cell 1 only ever under, cell 2 under at 0
    bracket = mod.Bracket.empty((1, 3))
    targets = np.array([[100.0, 100.0, 100.0]])
    fallback = np.array([[7.0, 8.0, 9.0]])
    # Act
    bracket.update(np.array([[0.0, 0.0, 0.0]]), np.array([[50.0, 10.0, 0.0]]), targets)
    one_side = bracket.propose(fallback, targets)
    bracket.update(np.array([[1.0, -1.0, 1.0]]), np.array([[200.0, 5.0, 300.0]]), targets)
    both = bracket.propose(fallback, targets)
    # Assert
    assert one_side[0].tolist() == [7.0, 8.0, 9.0]
    assert bracket.lo[0, 1] == 0.0  # a lower offset that is also under the target is not kept
    assert both[0, 0] == pytest.approx(0.5)  # log(100/50) / log(200/50) = 0.5 of the way
    assert both[0, 1] == 8.0
    assert both[0, 2] == pytest.approx(0.5)  # nothing at the low end: midpoint


def test_bracket_proposals_stay_inside_the_bracket_margin() -> None:
    # Arrange: the target sits almost on the high count
    bracket = mod.Bracket.empty((1, 1))
    targets = np.array([[199.0]])
    bracket.update(np.array([[0.0]]), np.array([[50.0]]), targets)
    bracket.update(np.array([[1.0]]), np.array([[200.0]]), targets)
    # Act
    out = bracket.propose(np.array([[5.0]]), targets)
    # Assert
    assert out[0, 0] == pytest.approx(1.0 - mod.BRACKET_MARGIN)


def test_max_daily_rate_caps_the_singles_of_one_circuit_day(cfg: Config) -> None:
    # Arrange: a huge offset would give thousands of singles a day without the cap
    prep, offsets = _low_rate_design(cfg, duration=5, per_day=1.0)
    capped = dataclasses.replace(prep.design, max_log_rate=float(np.log(3.0)), noise_sd=0.0)
    # Act
    counts = mod.simulate(capped, offsets + 30.0, np.random.default_rng(2)).counts
    # Assert
    assert counts.max() < 20
    assert counts.mean() == pytest.approx(3.0, rel=0.2)


def test_incipient_weight_ramps_from_day_one_to_full_strength() -> None:
    # Arrange
    days = np.array([0, 1, 2, 3, 4, 9])
    # Act
    ramped = mod.incipient_weight(days, 3)
    instant = mod.incipient_weight(days, 0)
    # Assert
    assert ramped.tolist() == pytest.approx([0.0, 0.0, 1 / 3, 2 / 3, 1.0, 1.0])
    assert instant.tolist() == [0.0, 1.0, 1.0, 1.0, 1.0, 1.0]


def test_a_ramped_boost_gives_fewer_singles_early_in_an_episode(cfg: Config) -> None:
    # Arrange: frequent episodes and a strong boost
    prep, offsets = _low_rate_design(cfg, duration=5, per_day=1.0)
    instant = dataclasses.replace(prep.design, b_incip=3.0, incip_ramp_days=0)
    ramped = dataclasses.replace(instant, incip_ramp_days=3)
    # Act
    sims = [mod.simulate(d, offsets, np.random.default_rng(4)) for d in (instant, ramped)]
    day_one = [s.counts[s.episode_day == 1].mean() for s in sims]
    # Assert: no boost on day 1 when ramped, so far fewer singles that day
    assert day_one[1] < 0.5 * day_one[0]

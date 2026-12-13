"""Write the tiny app world used by the UI and app-data tests into this folder.

Run once (the outputs are committed; keep them small):

    .venv/bin/python tests/fixtures/app/make_app_fixture.py

Deterministic (numpy seed 0). Every table passes its contract in ``outage.contracts``;
``counties.geojson`` and ``metrics.json`` follow the shapes that ``outage.app_data`` writes.
The circuit and AMI layers are synthetic, like everything else in this fixture.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from outage.contracts import APP_FILES, APP_GEOJSON, APP_METRICS, write_table

HERE = Path(__file__).resolve().parent
SEED = 0
TZ = "America/Detroit"
STORM_HOURS = 48

# fips, county, customers, centroid lat, centroid lon, DTE share
COUNTIES = (
    ("26163", "Wayne", 410_000, 42.30, -83.23, 1.00),
    ("26125", "Oakland", 370_000, 42.68, -83.36, 0.95),
    ("26099", "Macomb", 300_000, 42.68, -82.92, 0.90),
)
# UTC start, Storm Events type, indexes of affected counties, peak customers for the largest county.
STORMS = (
    ("2024-07-15 18:00", "Thunderstorm Wind", (0, 1, 2), 90_000.0),
    ("2024-08-26 16:00", "High Wind", (0, 2), 45_000.0),
)
TEST_DAYS = pd.date_range("2024-06-01", "2024-09-30", freq="D")
CONDITION_MONTHS = pd.to_datetime(["2024-06-01", "2024-07-01", "2024-08-01", "2024-09-01"])
STORM_DATES = pd.to_datetime(
    ["2024-07-15", "2024-07-16", "2024-07-17", "2024-08-26", "2024-08-27", "2024-08-28"]
)
N_CIRCUITS = 20
N_AMI = 10


def _local_day(ts: pd.Series) -> pd.Series:
    return ts.dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()


def _hourly(rng: np.random.Generator) -> pd.DataFrame:
    """Nonzero county-hours for the two storm windows."""
    rows = []
    for start, _, affected, peak in STORMS:
        t0 = pd.Timestamp(start, tz="UTC")
        bell = np.sin(np.pi * (np.arange(STORM_HOURS) + 0.5) / STORM_HOURS) ** 2
        for idx in affected:
            fips, _, customers, *_ = COUNTIES[idx]
            level = peak * customers / COUNTIES[0][2]
            values = np.maximum(np.rint(level * bell * rng.uniform(0.8, 1.2, STORM_HOURS)), 1)
            for hour, value in enumerate(values):
                rows.append((fips, t0 + pd.Timedelta(hours=hour), np.int32(value)))
    return pd.DataFrame(rows, columns=["county_fips", "ts_hour", "customers_out"])


def _app_counties() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "county_fips": [c[0] for c in COUNTIES],
            "county": [c[1] for c in COUNTIES],
            "customers": [c[2] for c in COUNTIES],
            "lat": np.float32([c[3] for c in COUNTIES]),
            "lon": np.float32([c[4] for c in COUNTIES]),
            "in_dte": [True] * len(COUNTIES),
            "dte_share": np.float32([c[5] for c in COUNTIES]),
        }
    )


def _app_storms(hourly: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for start, event_type, _, _ in STORMS:
        t0 = pd.Timestamp(start, tz="UTC")
        t1 = t0 + pd.Timedelta(hours=STORM_HOURS - 1)
        window = hourly[(hourly["ts_hour"] >= t0) & (hourly["ts_hour"] <= t1)]
        start_date = _local_day(pd.Series([t0])).iloc[0]
        end_date = _local_day(pd.Series([t1])).iloc[0]
        rows.append(
            {
                "storm_id": start_date.strftime("%Y-%m-%d"),
                "label": f"{start_date:%b %d, %Y} · {event_type}",
                "start_date": start_date,
                "end_date": end_date,
                "start_ts": t0,
                "end_ts": t1,
                "peak_customers_out": float(window["customers_out"].max()),
                "customer_hours": float(window["customers_out"].sum()),
                "event_type": event_type,
            }
        )
    return pd.DataFrame(rows)


def _app_county_daily(hourly: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    local = hourly.assign(date=_local_day(hourly["ts_hour"]))
    agg = local.groupby(["county_fips", "date"]).agg(
        customer_hours=("customers_out", "sum"), max_customers_out=("customers_out", "max")
    )
    index = pd.MultiIndex.from_product(
        [[c[0] for c in COUNTIES], TEST_DAYS], names=["county_fips", "date"]
    )
    daily = agg.reindex(index, fill_value=0).reset_index()
    y = (daily["max_customers_out"] >= 50).astype("int8")
    n = len(daily)
    hot = y.to_numpy() == 1
    return pd.DataFrame(
        {
            "county_fips": daily["county_fips"],
            "date": daily["date"],
            "y_outage_day": y,
            "customer_hours": daily["customer_hours"].astype("float32"),
            "max_customers_out": daily["max_customers_out"].astype("float32"),
            "p_day_ahead": np.clip(0.1 + 0.6 * y + rng.normal(0, 0.15, n), 0.01, 0.99).astype(
                "float32"
            ),
            "p_perfect": np.where(hot, 0.98, 0.02).astype("float32"),
            "customer_hours_pred": (daily["customer_hours"] * rng.uniform(0.7, 1.3, n)).astype(
                "float32"
            ),
            "driver_1": np.where(hot, "fc1_gust_max_mph", ""),
            "driver_2": np.where(hot, "fc1_precip_in", ""),
            "driver_3": "",
            "split": "test",
            # deterministic, so the other tables' random draws do not shift
            "fc1_gust_max_mph": np.where(hot, 52.0, 22.0).astype("float32"),
            "leaf_on": daily["date"].dt.month.between(5, 10).astype("float32"),
        }
    )


def _app_storm_reports(rng: np.random.Generator) -> pd.DataFrame:
    plan = {
        0: ["Thunderstorm Wind"] * 5 + ["Tree"] * 2,
        1: ["High Wind"] * 4 + ["Tree"],
    }
    rows = []
    for storm_no, (start, _, affected, _) in enumerate(STORMS):
        t0 = pd.Timestamp(start, tz="UTC")
        for k, event_type in enumerate(plan[storm_no]):
            idx = affected[k % len(affected)]
            fips, _, _, lat, lon, _ = COUNTIES[idx]
            begin = t0 + pd.Timedelta(hours=4 * k)
            magnitude = np.nan if event_type == "Tree" else float(rng.integers(50, 71))
            jitter = rng.uniform(-0.05, 0.05, 2)
            rows.append(
                {
                    "county_fips": fips,
                    "begin_ts": begin,
                    "date": _local_day(pd.Series([begin])).iloc[0],
                    "event_type": event_type,
                    "magnitude": magnitude,
                    "lat": np.float32(lat + jitter[0]),
                    "lon": np.float32(lon + jitter[1]),
                }
            )
    frame = pd.DataFrame(rows)
    frame["magnitude"] = frame["magnitude"].astype("float32")
    return frame


def _app_circuits(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for i in range(1, N_CIRCUITS + 1):
        fips, _, _, lat, lon, _ = COUNTIES[(i - 1) % len(COUNTIES)]
        rows.append(
            {
                "circuit_id": f"C{i:03d}",
                "county_fips": fips,
                "lat": np.float32(lat + rng.normal(0, 0.05)),
                "lon": np.float32(lon + rng.normal(0, 0.05)),
                "n_customers": int(rng.integers(800, 5000)),
                "length_mi": np.float32(rng.uniform(2, 20)),
                "pct_overhead": np.float32(rng.uniform(40, 95)),
                "tree_canopy_pct": np.float32(rng.uniform(0.05, 0.60)),  # 0-1 share, as processed
                # Every fourth circuit has no NLCD tile in this fixture world.
                "canopy_source": "synthetic" if i % 4 == 0 else "NLCD 2018",
                "has_ami": np.int8(i <= N_AMI),
            }
        )
    return pd.DataFrame(rows)


def _app_condition(circuits: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Circuit condition on the first day of each test month (SYNTHETIC values)."""
    n_circuits, n_months = len(circuits), len(CONDITION_MONTHS)
    frame = pd.MultiIndex.from_product(
        [circuits["circuit_id"], CONDITION_MONTHS], names=["circuit_id", "date"]
    ).to_frame(index=False)
    n = len(frame)
    per_circuit = np.repeat(np.arange(n_circuits), n_months)
    months_elapsed = np.tile(np.arange(n_months), n_circuits) / 12.0

    def draw(low: float, high: float) -> np.ndarray:
        return rng.uniform(low, high, n_circuits)[per_circuit]

    years_since_trim = draw(0.0, 8.0) + months_elapsed
    pole_age_mean = draw(15.0, 55.0)
    pole_age_p90 = pole_age_mean + draw(5.0, 15.0)
    frame["years_since_trim"] = years_since_trim.astype("float32")
    frame["trim_overdue_yrs"] = np.maximum(years_since_trim - 3.0, 0.0).astype("float32")
    frame["veg_encroach_est"] = np.clip(draw(0.1, 0.9) + 0.02 * months_elapsed, 0.0, 1.0).astype(
        "float32"
    )
    frame["pole_age_mean"] = pole_age_mean.astype("float32")
    frame["pole_age_p90"] = pole_age_p90.astype("float32")
    frame["share_poles_over_60"] = draw(0.0, 0.4).astype("float32")
    frame["transformer_age_mean"] = draw(10.0, 40.0).astype("float32")
    frame["porcelain_cutout_share"] = draw(0.0, 0.6).astype("float32")
    frame["sic_arrester_share"] = draw(0.0, 0.5).astype("float32")
    frame["covered_conductor_share"] = draw(0.0, 0.3).astype("float32")
    frame["replacements_365d"] = rng.poisson(1.0, n).astype("int32")
    return frame


def _circuit_days(circuits: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Circuit-day singles for the test days; shared by the risk and AMI tables."""
    flag = TEST_DAYS.isin(STORM_DATES).astype(float)
    frame = pd.MultiIndex.from_product(
        [circuits["circuit_id"], TEST_DAYS], names=["circuit_id", "date"]
    ).to_frame(index=False)
    n = len(frame)
    day_flag = np.tile(flag, len(circuits))
    frame["n_singles"] = rng.poisson(0.3 + 3.0 * day_flag, n).astype("int32")
    frame["n_hidden_singles"] = rng.binomial(frame["n_singles"].to_numpy(), 0.4).astype("int32")
    frame["flag"] = day_flag
    return frame


def _app_circuit_risk(circuits: pd.DataFrame, days: pd.DataFrame, rng: np.random.Generator):
    base = np.repeat(rng.normal(-2.0, 0.5, len(circuits)), len(TEST_DAYS))
    frames = []
    for model, uplift in (("M4", 2.0), ("M5", 2.6), ("M5_cov50", 2.3)):
        logit = base + uplift * days["flag"].to_numpy() + rng.normal(0, 0.3, len(days))
        risk = (1.0 / (1.0 + np.exp(-logit))).astype("float32")
        frame = days[["circuit_id", "date", "n_singles", "n_hidden_singles"]].copy()
        frame["model"] = model
        frame["risk"] = risk
        frame["driver_1"] = np.where(risk > 0.5, "fc1_gust_max_mph", "")
        frame["driver_2"] = np.where(risk > 0.5, "pole_age_yrs", "")
        frame["driver_3"] = np.where(risk > 0.7, "tree_canopy_pct", "")
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)[
        [
            "circuit_id",
            "date",
            "model",
            "risk",
            "driver_1",
            "driver_2",
            "driver_3",
            "n_singles",
            "n_hidden_singles",
        ]
    ]


def _app_ami(days: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    ami_ids = [f"C{i:03d}" for i in range(1, N_AMI + 1)]
    frame = days[days["circuit_id"].isin(ami_ids)].reset_index(drop=True).copy()
    n = len(frame)
    flag = frame["flag"].to_numpy()
    frame["momentary_count"] = rng.poisson(0.5 + 2.0 * flag, n).astype("float64")
    frame["sag_count"] = rng.poisson(0.2 + flag, n).astype("float64")
    frame["last_gasp_restore_pairs"] = rng.poisson(0.5 + flag, n).astype("float64")
    frame["voltage_std_pu"] = np.abs(rng.normal(0.01 + 0.01 * flag, 0.002)).astype("float32")
    frame["incipient_signature_count"] = rng.poisson(0.1, n).astype("float64")
    return frame[
        [
            "circuit_id",
            "date",
            "momentary_count",
            "sag_count",
            "last_gasp_restore_pairs",
            "voltage_std_pu",
            "incipient_signature_count",
            "n_singles",
        ]
    ]


def _app_waveforms() -> tuple[pd.DataFrame, pd.DataFrame]:
    t_ms = np.linspace(0.0, 20.0, 256).astype("float32")
    sine = np.sin(2 * np.pi * 60 * t_ms / 1000.0)
    sag = np.where((t_ms >= 5.0) & (t_ms <= 15.0), 0.7, 1.0)
    waves = []
    for snippet_id, kind, shape in (
        ("normal_00", "normal", sine),
        ("sag_00", "sag", sine * sag),
    ):
        waves.append(
            pd.DataFrame(
                {
                    "snippet_id": snippet_id,
                    "kind": kind,
                    "t_ms": t_ms,
                    "voltage_pu": shape.astype("float32"),
                }
            )
        )
    metrics = pd.DataFrame(
        {
            "snippet_id": ["normal_00", "sag_00"],
            "kind": ["normal", "sag"],
            "rms_pu": np.float32([0.99, 0.82]),
            "sag_depth_pu": np.float32([0.0, 0.3]),
            "duration_ms": np.float32([0.0, 10.0]),
            "thd_pct": np.float32([1.2, 2.5]),
        }
    )
    return pd.concat(waves, ignore_index=True), metrics


def _app_sweep(days: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    per_day = days.groupby("date").agg(
        singles=("n_singles", "sum"), hidden=("n_hidden_singles", "sum")
    )
    per_day = per_day.reindex(TEST_DAYS).rename_axis("date").reset_index()
    frames = []
    for model, share in (("M4", 0.6), ("M5", 0.8), ("M5_cov50", 0.7)):
        n = len(per_day)
        n_swept = rng.integers(4, 12, n).astype("int32")
        frame = pd.DataFrame(
            {
                "model": model,
                "date": per_day["date"],
                "n_swept": n_swept,
                "singles": per_day["singles"].astype("float64"),
                "captured": np.minimum(n_swept * share, per_day["singles"]).round(1),
                "hidden_singles": per_day["hidden"].astype("float64"),
                "hidden_captured": np.minimum(n_swept * share * 0.5, per_day["hidden"]).round(1),
            }
        )
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _app_coverage() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "year": [2024, 2025],
            "coverage": [0.97, 0.96],
            "eaglei_rows": [1_234_567, 1_198_765],
            "counties": [83, 83],
        }
    )


def _square(lat: float, lon: float, half: float = 0.12) -> list[list[list[float]]]:
    corners = [(-half, -half), (half, -half), (half, half), (-half, half), (-half, -half)]
    return [[[round(lon + dx, 4), round(lat + dy, 4)] for dx, dy in corners]]


def _counties_geojson() -> dict:
    features = []
    for fips, name, _, lat, lon, _ in COUNTIES:
        features.append(
            {
                "type": "Feature",
                "properties": {"county_fips": fips, "county": name},
                "geometry": {"type": "Polygon", "coordinates": _square(lat, lon)},
            }
        )
    return {"type": "FeatureCollection", "features": features}


def _bins(rng: np.random.Generator, n_bins: int = 10) -> list[dict]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        mid = float((lo + hi) / 2)
        out.append(
            {
                "bin_lower": round(float(lo), 2),
                "bin_upper": round(float(hi), 2),
                "mean_pred": round(mid, 4),
                "obs_rate": round(float(np.clip(mid + rng.normal(0, 0.04), 0, 1)), 4),
                "count": int(rng.integers(40, 400)),
            }
        )
    return out


def _scenario(rng: np.random.Generator, pr_auc: float, base_rate: float, n: int) -> dict:
    return {
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(min(0.95, pr_auc + 0.2), 4),
        "brier": round(base_rate * (1 - base_rate) * 0.9, 4),
        "base_rate": base_rate,
        "n": n,
        "n_pos": round(base_rate * n),
        "tuned_pr_auc": round(pr_auc + 0.01, 4),
        "default_pr_auc": round(pr_auc - 0.02, 4),
        "reliability_bins": _bins(rng),
    }


def _circuit_model(rng: np.random.Generator, pr_auc: float, hidden: float) -> dict:
    return {
        "pr_auc": round(pr_auc, 4),
        "brier": round(0.06 - pr_auc / 10, 4),
        "capture": {
            "top_1pct": round(hidden + 0.1, 3),
            "top_5pct": round(hidden + 0.3, 3),
            "top_10pct": round(hidden + 0.45, 3),
        },
        "capture_hidden": {
            "top_1pct": round(hidden, 3),
            "top_5pct": round(hidden + 0.2, 3),
            "top_10pct": round(hidden + 0.35, 3),
        },
        "reliability": _bins(rng),
        "tuned_pr_auc": round(pr_auc + 0.01, 4),
        "default_pr_auc": round(pr_auc - 0.03, 4),
        "top_features": [
            {"feature": "gust_max_mph_fc1", "mean_abs_shap": 0.61},
            {"feature": "pole_age_yrs", "mean_abs_shap": 0.22},
            {"feature": "tree_canopy_pct", "mean_abs_shap": 0.14},
        ],
    }


def _metrics(rng: np.random.Generator, counts: dict) -> dict:
    county_m1 = {
        "A_perfect": _scenario(rng, 0.91, 0.07, 366),
        "B_day_ahead": _scenario(rng, 0.62, 0.07, 366),
        "C_two_day": _scenario(rng, 0.48, 0.07, 366),
        "D_mismatch": _scenario(rng, 0.55, 0.07, 366),
        "baselines": {
            "climatology": _scenario(rng, 0.31, 0.07, 366),
            "persistence": _scenario(rng, 0.44, 0.07, 366),
        },
    }
    county_m2 = {  # the shape county_model writes: {target: {scenario or climatology: metrics}}
        "customer_hours": {
            "A_perfect": {"mae": 410.0, "tweedie_deviance": 52.0, "default": {"mae": 420.0}},
            "B_day_ahead": {"mae": 455.0, "tweedie_deviance": 55.0, "default": {"mae": 450.0}},
            "C_two_day": {"mae": 470.0, "tweedie_deviance": 57.0, "default": {"mae": 480.0}},
            "climatology": {"mae": 690.0, "tweedie_deviance": 91.0},
        },
        "singles_proxy": {
            "A_perfect": {"mae": 1.9, "poisson_deviance": 2.1, "default": {"mae": 1.95}},
            "B_day_ahead": {"mae": 2.0, "poisson_deviance": 2.2, "default": {"mae": 2.05}},
            "C_two_day": {"mae": 2.1, "poisson_deviance": 2.3, "default": {"mae": 2.1}},
            "climatology": {"mae": 2.4, "poisson_deviance": 2.9},
        },
    }
    county = {
        "m1": county_m1,
        "m2": county_m2,
        "skill_retained": {
            "pr_auc": 0.62,
            "brier": 0.55,
            "two_day_pr_auc": 0.48,
            "baseline": "climatology",
        },
        "shap_top": {
            "B_day_ahead": [
                {"feature": "fc1_gust_max_mph", "mean_abs_shap": 0.8},
                {"feature": "fc1_precip_in", "mean_abs_shap": 0.3},
                {"feature": "leaf_on", "mean_abs_shap": 0.12},
            ]
        },
    }
    circuit = {
        "M4": _circuit_model(rng, 0.42, 0.25),
        "M5": _circuit_model(rng, 0.51, 0.31),
        "M5_cov50": _circuit_model(rng, 0.47, 0.28),
        "ami_uplift": {"pr_auc_delta": 0.04, "capture_top_5pct_delta": 0.06},
        "notes": "Synthetic circuits. AMI uplift is illustrative, not measured on utility data.",
    }
    tail = {
        "tuned": {"mae": 1.9, "rmse": 3.1},
        "default": {"mae": 2.3, "rmse": 3.6},
        "baselines": {
            "county_median": {"mae": 2.8},
            "overall_median": {"mae": 3.1},
        },
    }
    sweep = {
        "M4": {"coverage_share": 0.3, "captured_share": 0.41, "hidden_capture_share": 0.22},
        "M5": {"coverage_share": 0.3, "captured_share": 0.48, "hidden_capture_share": 0.29},
    }
    calibration = {
        "counties": {
            fips: {"ratio": ratio}
            for fips, ratio in (("26163", 1.02), ("26125", 0.97), ("26099", 1.05))
        }
    }
    return {
        "county": county,
        "circuit": circuit,
        "sweep": sweep,
        "tail": tail,
        "synthetic_calibration": calibration,
        "data_summary": counts,
        "built_at": "2026-01-01T00:00:00+00:00",
    }


def _write_json(path: Path, payload, **kwargs) -> None:
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, allow_nan=False, ensure_ascii=False, **kwargs)


def build(out_dir: Path = HERE) -> dict[str, int]:
    """Write every app table, the county GeoJSON and metrics.json; return bytes per file."""
    rng = np.random.default_rng(SEED)
    hourly = _hourly(rng)
    circuits = _app_circuits(rng)
    days = _circuit_days(circuits, rng)
    waves, wave_metrics = _app_waveforms()
    storms = _app_storms(hourly)
    # Own stream, so the condition values never shift the draws behind the other tables.
    condition = _app_condition(circuits, np.random.default_rng(SEED + 1))

    tables = {
        "app_counties": _app_counties(),
        "app_storms": storms,
        "app_county_hourly": hourly,
        "app_county_daily": _app_county_daily(hourly, rng),
        "app_storm_reports": _app_storm_reports(rng),
        "app_circuits": circuits,
        "app_condition": condition,
        "app_circuit_risk": _app_circuit_risk(circuits, days, rng),
        "app_ami": _app_ami(days, rng),
        "app_waveforms": waves,
        "app_waveform_metrics": wave_metrics,
        "app_sweep_daily": _app_sweep(days, rng),
        "app_coverage": _app_coverage(),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        write_table(frame, out_dir / APP_FILES[name], name)

    _write_json(out_dir / APP_GEOJSON, _counties_geojson(), separators=(",", ":"))
    counts = {
        "counties": len(tables["app_counties"]),
        "eaglei_years": [2024, 2025],
        "eaglei_rows": int(tables["app_coverage"]["eaglei_rows"].sum()),
        "storms": len(storms),
        "circuits": len(circuits),
    }
    _write_json(out_dir / APP_METRICS, _metrics(rng, counts), indent=2)

    sizes = {p.name: p.stat().st_size for p in sorted(out_dir.iterdir()) if p.is_file()}
    sizes = {k: v for k, v in sizes.items() if k != Path(__file__).name}
    return sizes


if __name__ == "__main__":
    written = build()
    for file_name, size in written.items():
        print(f"{file_name:28s} {size:9,d} bytes")
    print(f"{'total':28s} {sum(written.values()):9,d} bytes")

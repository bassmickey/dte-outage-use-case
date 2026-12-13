"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from outage.config import DEFAULT_SETTINGS, Config, load_config

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixtures_dir() -> Path:
    """Folder holding small test inputs and recorded HTTP responses."""
    return FIXTURES


@pytest.fixture(autouse=True)
def _single_lightgbm_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fit LightGBM on one thread in tests: tiny data, and CPUs are shared with other work."""
    from outage.models import tuning

    monkeypatch.setitem(tuning._THREADS, "n", 1)


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    """Default settings with every data folder redirected into a temporary directory.

    Tuning budgets are cut to 2 trials so tests stay fast.
    """
    config = load_config(
        DEFAULT_SETTINGS,
        overrides={
            "paths": {"root": str(tmp_path)},
            "tuning": {
                "n_trials": 2,
                "timeout_minutes": 1,
                "max_boost_rounds": 50,
                "num_threads": 1,
            },
            "network": {"backoff_base_s": 0.0, "max_attempts": 3},
            "asos": {"sleep_s": 0.0},
            "nbm": {"sleep_s": 0.0},
        },
    )
    config.ensure_dirs()
    return config


def make_county_features(n_counties: int = 2, step_days: int = 4, seed: int = 3):
    """Tiny county-day feature table (2019–2025, every ``step_days`` days) for model tests.

    Outages and impact depend on the day's gust so every weather version carries signal.
    """
    import numpy as np
    import pandas as pd

    from outage.features import county_features as cf

    rng = np.random.default_rng(seed)
    dates = pd.date_range("2019-01-01", "2025-12-31", freq=f"{step_days}D")
    frames = []
    for i in range(n_counties):
        frames.append(pd.DataFrame({"county_fips": f"26{i:03d}", "date": dates}))
    df = pd.concat(frames, ignore_index=True)
    n = len(df)
    gust = rng.gamma(4.0, 7.0, n)
    for version, noise in (("obs", 0.0), ("fc1", 4.0), ("fc2", 8.0)):
        for col in cf.weather_columns(version):
            df[col] = rng.normal(size=n)
        df[f"{version}_gust_max_mph"] = gust + rng.normal(0.0, noise + 1e-9, n)
    for col in (*cf.ANTECEDENT, *cf.STATIC, *cf.HISTORY):
        df[col] = rng.random(n)
    doy = df["date"].dt.dayofyear
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    df["leaf_on"] = df["date"].dt.month.between(5, 10).astype(int)
    df["customers"] = 1000.0 + 500.0 * (df["county_fips"] == "26001")
    p = 1.0 / (1.0 + np.exp(-(gust - 38.0) / 4.0))
    df["y_outage_day"] = (rng.random(n) < p).astype(int)
    df["customer_hours"] = df["y_outage_day"] * rng.gamma(2.0, gust)
    df["singles_proxy"] = rng.poisson(0.2 + gust / 15.0).astype(float)
    df["max_customers_out"] = df["customer_hours"] / 3.0
    df["has_obs"] = 1
    df["has_fc1"] = 1
    df["has_fc2"] = 1
    df.loc[5, "has_fc2"] = 0
    years = df["date"].dt.year
    df["coverage"] = np.where(years == 2019, 0.5, np.where(years >= 2023, np.nan, 0.95))
    return df


@pytest.fixture
def county_features_df():
    """The tiny county-day feature table from :func:`make_county_features`."""
    return make_county_features()


def make_events(features, n: int = 400, seed: int = 5):
    """Events starting on rows of the feature table, tail growing with peak size."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(seed)
    rows = features.sample(n=n, random_state=seed).reset_index(drop=True)
    start = (rows["date"] + pd.Timedelta(hours=14)).dt.tz_localize("America/Detroit")
    start = start.dt.tz_convert("UTC")
    peak_out = rng.gamma(2.0, 200.0, n)
    to_peak = rng.uniform(1, 12, n)
    tail = 2.0 + peak_out / 80.0 + rng.normal(0, 1.0, n).clip(-1.5)
    return pd.DataFrame(
        {
            "event_id": [f"{f}_{i}" for i, f in enumerate(rows["county_fips"])],
            "county_fips": rows["county_fips"],
            "start_ts": start,
            "peak_ts": start + pd.to_timedelta(to_peak, unit="h"),
            "end_ts": start + pd.to_timedelta(to_peak + tail + 1, unit="h"),
            "peak_customers_out": peak_out,
            "customer_hours": peak_out * (to_peak + tail),
            "tail_hours": tail,
        }
    )


@pytest.fixture
def make_events_fn():
    """The :func:`make_events` helper."""
    return make_events

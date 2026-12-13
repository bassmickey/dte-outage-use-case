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


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    """Default settings with every data folder redirected into a temporary directory.

    Tuning budgets are cut to 2 trials so tests stay fast.
    """
    config = load_config(
        DEFAULT_SETTINGS,
        overrides={
            "paths": {"root": str(tmp_path)},
            "tuning": {"n_trials": 2, "timeout_minutes": 1, "max_boost_rounds": 50},
            "network": {"backoff_base_s": 0.0, "max_attempts": 3},
            "asos": {"sleep_s": 0.0},
            "nbm": {"sleep_s": 0.0},
        },
    )
    config.ensure_dirs()
    return config

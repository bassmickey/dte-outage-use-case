"""Configuration loading: settings.yaml + synthetic.yaml, path resolution, small parsers."""

from __future__ import annotations

import copy
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SETTINGS = REPO_ROOT / "config" / "settings.yaml"

_MISSING = object()


class ConfigError(ValueError):
    """Raised when a configuration value is missing or malformed."""


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Return a new dict: ``base`` with ``override`` merged in recursively."""
    out = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a mapping at the top level")
    return data


@dataclass(frozen=True)
class Config:
    """Loaded configuration. ``settings`` and ``synthetic`` are plain nested dicts."""

    settings: dict[str, Any]
    synthetic: dict[str, Any]
    root: Path
    source: Path | None = field(default=None, compare=False)
    synthetic_source: Path | None = field(default=None, compare=False)

    def get(self, dotted: str, default: Any = _MISSING) -> Any:
        """Look up ``a.b.c`` in settings. Raises ConfigError if missing and no default."""
        return _lookup(self.settings, dotted, default, "settings")

    def syn(self, dotted: str, default: Any = _MISSING) -> Any:
        """Look up ``a.b.c`` in the synthetic generator config."""
        return _lookup(self.synthetic, dotted, default, "synthetic")

    def path(self, key: str) -> Path:
        """Absolute path for ``paths.<key>`` (raw, interim, processed, app, models, logs)."""
        rel = self.get(f"paths.{key}")
        p = Path(rel)
        return p if p.is_absolute() else self.root / p

    @property
    def raw(self) -> Path:
        return self.path("raw")

    @property
    def interim(self) -> Path:
        return self.path("interim")

    @property
    def processed(self) -> Path:
        return self.path("processed")

    @property
    def app_dir(self) -> Path:
        return self.path("app")

    @property
    def models_dir(self) -> Path:
        return self.path("models")

    @property
    def logs_dir(self) -> Path:
        return self.path("logs")

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.get("timezone", "America/Detroit"))

    def ensure_dirs(self) -> None:
        """Create every configured data folder."""
        for key in ("raw", "interim", "processed", "app", "models", "logs"):
            self.path(key).mkdir(parents=True, exist_ok=True)


def _lookup(data: Mapping[str, Any], dotted: str, default: Any, label: str) -> Any:
    node: Any = data
    for part in dotted.split("."):
        if isinstance(node, Mapping) and part in node:
            node = node[part]
        elif isinstance(node, Mapping) and part.isdigit() and int(part) in node:
            node = node[int(part)]
        else:
            if default is _MISSING:
                raise ConfigError(f"missing {label} key: {dotted}")
            return default
    return node


def load_config(
    path: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
    synthetic_overrides: Mapping[str, Any] | None = None,
) -> Config:
    """Load settings (default ``config/settings.yaml``) and the synthetic config it names.

    ``paths.root`` resolves relative to the settings file's folder.
    """
    settings_path = Path(path) if path is not None else DEFAULT_SETTINGS
    settings_path = settings_path.resolve()
    if not settings_path.is_file():
        raise ConfigError(f"settings file not found: {settings_path}")
    settings = _read_yaml(settings_path)
    if overrides:
        settings = deep_merge(settings, overrides)

    syn_name = settings.get("synthetic_config", "synthetic.yaml")
    syn_path = Path(syn_name)
    if not syn_path.is_absolute():
        syn_path = settings_path.parent / syn_path
    synthetic = _read_yaml(syn_path) if syn_path.is_file() else {}
    if synthetic_overrides:
        synthetic = deep_merge(synthetic, synthetic_overrides)

    root_value = Path(str(_lookup(settings, "paths.root", ".", "settings")))
    root = root_value if root_value.is_absolute() else (settings_path.parent / root_value)
    return Config(
        settings=settings,
        synthetic=synthetic,
        root=root.resolve(),
        source=settings_path,
        synthetic_source=syn_path if syn_path.is_file() else None,
    )


def parse_years(value: str | None, default: list[int] | None = None) -> list[int]:
    """Parse ``"2018-2025"``, ``"2019,2021"`` or ``"2020"`` into a sorted list of years."""
    if value is None or str(value).strip() == "":
        return sorted(default or [])
    years: set[int] = set()
    for chunk in str(value).split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            lo_s, hi_s = chunk.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if hi < lo:
                raise ConfigError(f"bad year range: {chunk}")
            years.update(range(lo, hi + 1))
        else:
            years.add(int(chunk))
    return sorted(years)


def parse_list(value: str | None) -> list[str] | None:
    """Parse ``"DTW,PTK"`` into ``["DTW", "PTK"]``; None or empty stays None."""
    if value is None or str(value).strip() == "":
        return None
    return [v.strip() for v in str(value).split(",") if v.strip()]


def setup_logging(cfg: Config | None = None, level: str | None = None) -> None:
    """Configure root logging once (console)."""
    lvl = level or (cfg.get("log_level", "INFO") if cfg else "INFO")
    logging.basicConfig(
        level=getattr(logging, str(lvl).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

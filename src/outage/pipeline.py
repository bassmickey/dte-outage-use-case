"""Pipeline registry: which module ``run()`` functions each CLI command calls, in order.

Each step module exposes ``run(cfg: Config, **options) -> dict | None``. Options a module's
``run`` does not accept are dropped, so every command can pass the same narrowing flags
(years, stations, counties, kind, delete_raw ...).
"""

from __future__ import annotations

import importlib
import inspect
import logging
from collections.abc import Callable
from typing import Any

from outage.config import Config

log = logging.getLogger(__name__)

STEPS: dict[str, list[str]] = {
    "download-census": ["outage.ingest.census"],
    "download-condition": ["outage.ingest.canopy", "outage.ingest.acs"],
    "download-eaglei": ["outage.ingest.eaglei"],
    "download-storms": ["outage.ingest.storm_events"],
    "download-weather:observed": ["outage.ingest.stations", "outage.ingest.asos"],
    "download-weather:forecast": ["outage.ingest.stations", "outage.ingest.nbm"],
    "download-weather:all": [
        "outage.ingest.stations",
        "outage.ingest.asos",
        "outage.ingest.nbm",
    ],
    "build-targets": ["outage.targets.county_targets", "outage.targets.events"],
    "train-county": [
        "outage.features.county_features",
        "outage.models.county_model",
        "outage.models.tail_model",
    ],
    "synth": [
        "outage.synthetic.circuits",
        "outage.synthetic.records",
        "outage.synthetic.singles",
        "outage.synthetic.waveforms",
    ],
    "train-circuit": [
        "outage.features.circuit_features",
        "outage.models.circuit_model",
        "outage.sweep",
    ],
    "perf-report": ["outage.report"],
    "app-data": ["outage.app_data"],
}

ALL_ORDER: list[str] = [
    "download-census",
    "download-condition",
    "download-eaglei",
    "download-storms",
    "download-weather:all",
    "build-targets",
    "train-county",
    "synth",
    "train-circuit",
    "perf-report",
    "app-data",
]


class StepNotImplemented(RuntimeError):
    """The module for a pipeline step does not exist yet."""


def resolve(module_name: str) -> Callable[..., Any]:
    """Import ``module_name`` and return its ``run`` callable."""
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name and module_name.startswith(exc.name):
            raise StepNotImplemented(f"{module_name} is not implemented yet") from exc
        raise
    run = getattr(module, "run", None)
    if not callable(run):
        raise StepNotImplemented(f"{module_name} has no run() function")
    return run


def call_with_supported(func: Callable[..., Any], cfg: Config, options: dict[str, Any]) -> Any:
    """Call ``func(cfg, **opts)`` passing only the options its signature accepts."""
    params = inspect.signature(func).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        kwargs = dict(options)
    else:
        kwargs = {k: v for k, v in options.items() if k in params}
    return func(cfg, **kwargs)


def run_step(step: str, cfg: Config, options: dict[str, Any] | None = None) -> list[Any]:
    """Run every module of ``step`` in order; return their results."""
    if step not in STEPS:
        raise KeyError(f"unknown step {step!r}")
    opts = {k: v for k, v in (options or {}).items() if v is not None}
    results = []
    for module_name in STEPS[step]:
        log.info("step %s: running %s", step, module_name)
        results.append(call_with_supported(resolve(module_name), cfg, opts))
    return results

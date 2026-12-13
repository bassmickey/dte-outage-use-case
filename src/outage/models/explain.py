"""Explain model predictions: TreeSHAP contributions and plain-language drivers.

Contributions come from LightGBM's built-in TreeSHAP (``booster.predict(X, pred_contrib=True)``),
so the ``shap`` package is not needed. For binary models the contributions are in log-odds
units. Each row of contributions plus the bias term sums to the raw (log-odds) prediction.

Drivers are the features with the largest positive contributions for a row, turned into short
phrases such as "52 mph gusts forecast" for the app and the reports.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

# Phrase templates keyed by the base feature name. ``{v}`` is the feature value.
FEATURE_PHRASES: dict[str, str] = {
    "gust_max_mph": "{v:.0f} mph gusts",
    "gust40_hrs": "{v:.0f} h of 40+ mph gusts",
    "precip_in": "{v:.2f} in of rain",
    "obs_precip_3d_in": "{v:.1f} in of rain in the past 3 days",
    "obs_precip_7d_in": "{v:.1f} in of rain in the past week (ground wet)",
    "leaf_on": "leaf-on season",
    "thunder_max": "{v:.0f}% thunder chance",
    "pzr_max": "{v:.0f}% freezing-rain chance",
    "fzra_hrs": "{v:.0f} h of freezing rain",
    "tree_canopy_pct": "{v:.0%} tree canopy",
    "years_since_trim": "{v:.1f} years since trim",
    # circuit condition (SYNTHETIC records, known by the end of D-1)
    "trim_overdue_yrs": "trim {v:.1f} yrs overdue",
    "veg_encroach_est": "vegetation regrowth {v:.2f} (1 = contact)",
    "veg_wind_exposure": "regrowth x gusts {v:.0f}",
    "pole_age_mean": "poles avg {v:.0f} yrs",
    "pole_age_p90": "oldest 10% of poles over {v:.0f} yrs",
    "share_poles_over_60": "{v:.0%} of poles over 60 yrs",
    "transformer_age_mean": "transformers avg {v:.0f} yrs",
    "porcelain_cutout_share": "{v:.0%} porcelain cutouts",
    "sic_arrester_share": "{v:.0%} older SiC arresters",
    "covered_conductor_share": "{v:.0%} covered conductor",
    "replacements_365d": "{v:.0f} equipment replacements in the past year",
    "length_mi": "{v:.1f} mi of line",
    "pct_overhead": "{v:.0%} overhead",
    "outage_days_365d": "{v:.0f} outage days in the past year",
    "singles_30d": "{v:.0f} singles in the past 30 days",
    "singles_365d": "{v:.0f} singles in the past year",
    "m1_prob": "county storm risk {v:.0%}",
    "m2_customer_hours": "{v:,.0f} county customer-hours expected",
    "n_customers": "{v:,.0f} customers on the circuit",
    "exposure": "high overhead and tree exposure",
    "rural": "rural circuit",
    "leaf_canopy": "leaves on a {v:.0%} tree canopy",
    # AMI (circuit model M5)
    "momentary_count_3d": "{v:.0f} AMI momentaries in the last 3 days",
    "momentary_count_7d": "{v:.0f} AMI momentaries in the last 7 days",
    "sag_count_3d": "{v:.0f} AMI voltage sags in the last 3 days",
    "sag_count_7d": "{v:.0f} AMI voltage sags in the last 7 days",
    "last_gasp_restore_pairs_3d": "{v:.0f} meter last-gasp/restore pairs in the last 3 days",
    "last_gasp_restore_pairs_7d": "{v:.0f} meter last-gasp/restore pairs in the last 7 days",
    "incipient_signature_count_3d": "{v:.0f} incipient-fault signatures in the last 3 days",
    "incipient_signature_count_7d": "{v:.0f} incipient-fault signatures in the last 7 days",
    "sag_count_slope_7d": "AMI sags rising over the past week",
    "incipient_signature_count_slope_7d": "incipient-fault signatures rising over the past week",
    "voltage_std_pu_7d": "voltage spread {v:.3f} pu over the past week",
    "ami_missing_7d": "{v:.0%} of AMI readings missing",
    "ami_stuck_7d": "{v:.0f} days of stuck AMI readings",
    # weather (prefixed fc1_/fc2_/obs_/w_)
    "wind_max_mph": "{v:.0f} mph sustained wind",
    "gust50_hrs": "{v:.0f} h of 50+ mph gusts",
    "precip_max6h_in": "{v:.2f} in of rain in 6 hours",
    "temp_min_c": "low of {v:.0f} °C",
    "temp_max_c": "high of {v:.0f} °C",
    "cold_hrs": "{v:.0f} h of severe cold",
    "hot_hrs": "{v:.0f} h of extreme heat",
    "snow_in": "{v:.1f} in of snow",
    "ice_in": "{v:.2f} in of ice",
    # season and county context
    "doy_sin": "time of year",
    "doy_cos": "time of year",
    "customers": "{v:,.0f} customers in the county",
    "land_area_sqmi": "{v:,.0f} sq mi county",
    "customers_per_sqmi": "{v:,.0f} customers per sq mi",
    "outage_days_7d": "{v:.0f} outage days in the past week",
    "singles_proxy_7d": "{v:,.0f} small outages in the past week",
    "singles_proxy_365d": "{v:,.0f} small outages in the past year",
    "voltage_kv": "{v:.1f} kV circuit",
}

# Weather features that get " forecast" appended when the column is a forecast (fc1_/fc2_).
_FORECAST_TAGGED = frozenset(
    {
        "gust_max_mph",
        "gust40_hrs",
        "gust50_hrs",
        "precip_in",
        "precip_max6h_in",
        "wind_max_mph",
        "snow_in",
        "ice_in",
    }
)
# Phrases that only apply when the value is exactly 1 (for example leaf_on).
_ONLY_WHEN_ONE = frozenset({"leaf_on", "rural"})
# Phrases that only apply when the value is above zero (a trim that is not overdue says nothing).
_ONLY_WHEN_POSITIVE = frozenset({"trim_overdue_yrs"})
_FORECAST_PREFIXES = ("fc1_", "fc2_")
_PREFIXES = ("fc1_", "fc2_", "obs_", "w_")
_AMI_WORDS = ("sag", "momentary", "signature")
_WINDOW_SUFFIX = re.compile(r"_(\d+)d$")


def shap_values(booster: Any, X: pd.DataFrame) -> pd.DataFrame:
    """Per-row TreeSHAP contributions, one column per feature, bias term dropped.

    Columns follow ``booster.feature_name()``, so ``X`` may hold its columns in any order but
    must contain every model feature. The row index is taken from ``X``.

    Raises ValueError if the booster is not single-output (binary or regression).
    """
    names = list(booster.feature_name())
    values = X.loc[:, names].to_numpy(dtype=float)
    raw = np.asarray(booster.predict(values, pred_contrib=True))
    if raw.ndim != 2 or raw.shape[1] != len(names) + 1:
        raise ValueError("shap_values expects a single-output (binary or regression) booster")
    return pd.DataFrame(raw[:, :-1], columns=names, index=X.index)


def mean_abs_shap(contrib: pd.DataFrame) -> pd.DataFrame:
    """Global importance: mean absolute contribution per feature, largest first.

    Returns columns ``feature`` and ``mean_abs_shap``.
    """
    table = pd.DataFrame(
        {
            "feature": list(contrib.columns),
            "mean_abs_shap": contrib.abs().mean(axis=0).to_numpy(dtype=float),
        }
    )
    return table.sort_values("mean_abs_shap", ascending=False, kind="stable").reset_index(drop=True)


def _lookup(feature: str) -> tuple[str, str, str] | None:
    """Return ``(base name, prefix, template)`` for a feature, or None when it has no phrase.

    An exact table entry wins. Otherwise a known prefix (``fc1_``, ``fc2_``, ``obs_``, ``w_``)
    is stripped and the rest is looked up.
    """
    if feature in FEATURE_PHRASES:
        return feature, "", FEATURE_PHRASES[feature]
    for prefix in _PREFIXES:
        base = feature[len(prefix) :]
        if feature.startswith(prefix) and base in FEATURE_PHRASES:
            return base, prefix, FEATURE_PHRASES[base]
    return None


def _ami_phrase(feature: str, value: float) -> str:
    """Phrase for an AMI sag, momentary or incipient-signature sum, with its window if named."""
    count = f"{value:.0f} AMI sags/momentaries/incipient signatures"
    match = _WINDOW_SUFFIX.search(feature)
    if match is None:
        return count
    return f"{count} in the last {match.group(1)} days"


def phrase(feature: str, value: float) -> str | None:
    """Plain-language phrase for one feature value.

    Returns None when the value is NaN, or when a conditional phrase does not apply (for
    example ``leaf_on`` with value 0). Unknown features fall back to ``"{name} = {value:.3g}"``.
    """
    if pd.isna(value):
        return None
    v = float(value)
    found = _lookup(feature)
    if found is None:
        if any(word in feature for word in _AMI_WORDS):
            return _ami_phrase(feature, v)
        return f"{feature} = {v:.3g}"
    base, prefix, template = found
    if base in _ONLY_WHEN_ONE and v != 1.0:
        return None
    if base in _ONLY_WHEN_POSITIVE and v <= 0.0:
        return None
    text = template.format(v=v)
    if prefix in _FORECAST_PREFIXES and base in _FORECAST_TAGGED:
        text += " forecast"
    return text


_FALLBACK = re.compile(r"^(\w+) = (\S+)$")


def rephrase(text: str) -> str:
    """Turn a stored fallback driver (``"name = value"``) into its phrase where one now exists.

    Driver strings are written at training time; this lets a later phrase table improve stored
    predictions without retraining. Anything else, or a name still without a phrase, is
    returned unchanged; a phrase that does not apply (None) becomes an empty string.
    """
    match = _FALLBACK.match(text)
    if match is None or _lookup(match.group(1)) is None:
        return text
    try:
        value = float(match.group(2))
    except ValueError:
        return text
    return phrase(match.group(1), value) or ""


def _check_k(k: int) -> None:
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")


def top_drivers(contrib: pd.DataFrame, X: pd.DataFrame, k: int = 3) -> list[list[str]]:
    """Per row, the phrases for the k features with the largest positive contributions.

    Negative and zero contributions are never reported. Features whose phrase is None are
    dropped, so a row can have fewer than k phrases. ``contrib`` and ``X`` must have the same
    number of rows in the same order, and ``X`` must contain the contribution columns.
    """
    _check_k(k)
    if len(X) != len(contrib):
        raise ValueError(f"contrib has {len(contrib)} rows but X has {len(X)}")
    names = list(contrib.columns)
    scores = contrib.to_numpy(dtype=float)
    values = X.loc[:, names].to_numpy(dtype=float)
    order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    drivers: list[list[str]] = []
    for row, columns in enumerate(order):
        picks: list[str] = []
        for col in columns:
            if scores[row, col] <= 0:
                break  # sorted descending, so the rest are not positive either
            text = phrase(names[col], values[row, col])
            if text is not None and text not in picks:  # doy_sin and doy_cos read the same
                picks.append(text)
        drivers.append(picks)
    return drivers


def drivers_text(contrib: pd.DataFrame, X: pd.DataFrame, k: int = 3) -> list[str]:
    """Per row, the :func:`top_drivers` phrases joined with ", " (empty string if none)."""
    return [", ".join(row) for row in top_drivers(contrib, X, k=k)]


def driver_frame(contrib: pd.DataFrame, X: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    """Table with columns ``driver_1`` .. ``driver_k``; missing drivers are empty strings.

    The index is taken from ``contrib``.
    """
    rows = top_drivers(contrib, X, k=k)
    padded = [row + [""] * (k - len(row)) for row in rows]
    columns = [f"driver_{i}" for i in range(1, k + 1)]
    return pd.DataFrame(padded, columns=columns, index=contrib.index)

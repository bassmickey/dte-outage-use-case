"""Evaluation metrics and reference baselines for the outage models.

Every function here is a pure computation on in-memory arrays or DataFrames: no file I/O,
no network. Conventions used throughout:

* ``y`` is a 0/1 outcome for binary metrics and a non-negative count for regression metrics.
* ``p`` is a predicted probability in [0, 1] for binary metrics.
* Degenerate data never raises. A metric that is undefined for the data it receives (for
  example ROC-AUC when only one class is present, or a skill ratio with a zero denominator)
  returns ``NaN``. Empty inputs return ``NaN`` for rates and means and ``0`` for counts.
* Results are plain Python floats and ints. :func:`to_jsonable` converts numpy and pandas
  values, and maps NaN and infinity to ``None``, so results can be written as JSON.
"""

from __future__ import annotations

import datetime
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.metrics import (
    average_precision_score,
    mean_poisson_deviance,
    mean_tweedie_deviance,
    roc_auc_score,
)

NAN = float("nan")
MIN_PRED = 1e-9  # predictions are clipped to at least this before computing deviances


def _paired(y: ArrayLike, p: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Flatten two inputs to float arrays and check that they have the same length."""
    yy = np.asarray(y, dtype=float).ravel()
    pp = np.asarray(p, dtype=float).ravel()
    if yy.shape != pp.shape:
        raise ValueError(f"y and p must have the same length ({yy.size} vs {pp.size})")
    return yy, pp


def _binary_arrays(y: ArrayLike, p: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Like :func:`_paired`, plus checks that ``y`` is 0/1 and ``p`` is in [0, 1]."""
    yy, pp = _paired(y, p)
    if yy.size and not np.isin(yy, (0.0, 1.0)).all():
        raise ValueError("y must contain only 0 and 1")
    if pp.size and ((pp < 0) | (pp > 1)).any():
        raise ValueError("p must be probabilities in [0, 1]")
    return yy, pp


def classification_metrics(y: ArrayLike, p: ArrayLike) -> dict[str, float | int]:
    """Headline metrics for a binary outcome.

    Returns a dict with:

    * ``pr_auc``: average precision (area under the precision-recall curve). NaN when there
      are no positives.
    * ``roc_auc``: area under the ROC curve. NaN unless both classes are present.
    * ``brier``: mean squared error of the probabilities. NaN for empty input.
    * ``base_rate``: share of positives. NaN for empty input.
    * ``n``: number of rows. ``n_pos``: number of positives.
    """
    yy, pp = _binary_arrays(y, p)
    n = int(yy.size)
    n_pos = int(yy.sum())
    pr_auc = float(average_precision_score(yy, pp)) if n_pos > 0 else NAN
    roc_auc = float(roc_auc_score(yy, pp)) if 0 < n_pos < n else NAN
    brier = float(((pp - yy) ** 2).mean()) if n else NAN
    base_rate = n_pos / n if n else NAN
    return {
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "brier": brier,
        "base_rate": base_rate,
        "n": n,
        "n_pos": n_pos,
    }


def reliability_bins(y: ArrayLike, p: ArrayLike, n_bins: int = 10) -> list[dict[str, float | int]]:
    """Calibration table over equal-width probability bins on [0, 1].

    Each non-empty bin reports ``bin_lower``, ``bin_upper``, ``mean_pred`` (average predicted
    probability), ``obs_rate`` (observed share of positives) and ``count``. Empty bins are
    omitted. A prediction of exactly 1.0 falls in the last bin.
    """
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1")
    yy, pp = _binary_arrays(y, p)
    index = np.minimum(np.floor(pp * n_bins).astype(int), n_bins - 1)
    rows: list[dict[str, float | int]] = []
    for b in range(n_bins):
        mask = index == b
        count = int(mask.sum())
        if count == 0:
            continue
        rows.append(
            {
                "bin_lower": b / n_bins,
                "bin_upper": (b + 1) / n_bins,
                "mean_pred": float(pp[mask].mean()),
                "obs_rate": float(yy[mask].mean()),
                "count": count,
            }
        )
    return rows


def _r2(y: np.ndarray, pred: np.ndarray) -> float:
    """Coefficient of determination ``1 - SS_res / SS_tot`` over the finite pairs.

    Pairs where ``y`` or ``pred`` is not finite (NaN or infinite) are dropped. NaN when fewer
    than 2 pairs remain or ``y`` is constant (``SS_tot`` is zero).
    """
    keep = np.isfinite(y) & np.isfinite(pred)
    yy, pp = y[keep], pred[keep]
    if yy.size < 2 or yy.max() == yy.min():
        return NAN
    ss_res = float(np.sum((yy - pp) ** 2))
    ss_tot = float(np.sum((yy - yy.mean()) ** 2))
    return 1.0 - ss_res / ss_tot


def regression_metrics(
    y: ArrayLike,
    pred: ArrayLike,
    kind: str = "poisson",
    tweedie_power: float = 1.5,
) -> dict[str, float | int]:
    """Error and fit metrics for a count or continuous target.

    Always returns ``mae``, ``rmse``, ``r2``, ``r2_log1p`` and ``n``. ``r2`` is the coefficient
    of determination on the raw scale, ``1 - SS_res / SS_tot``. ``r2_log1p`` is the same on the
    log scale, comparing ``log1p(y)`` with ``log1p(clip(pred, 0, None))``. Customer-hours are
    heavy-tailed, so the log scale is reported next to the raw one: a few large outages dominate
    the raw R². Each R² is NaN when fewer than 2 finite pairs remain or ``y`` is constant. Pairs
    with a non-finite ``y`` or ``pred`` are dropped from the R² values only; ``mae`` and ``rmse``
    keep their previous behaviour.

    For ``kind="poisson"`` it adds ``poisson_deviance``, and for ``kind="tweedie"`` it adds
    ``tweedie_deviance`` (power ``tweedie_power``). Deviances use predictions clipped to at least
    :data:`MIN_PRED`, because both deviances need strictly positive predictions. ``kind="mae"``
    adds no deviance.
    """
    if kind not in ("poisson", "tweedie", "mae"):
        raise ValueError(f"unknown kind {kind!r}; expected poisson, tweedie or mae")
    yy, pp = _paired(y, pred)
    result: dict[str, float | int] = {"mae": NAN, "rmse": NAN}
    if yy.size:
        err = pp - yy
        result["mae"] = float(np.abs(err).mean())
        result["rmse"] = float(np.sqrt(np.mean(err**2)))
    result["r2"] = _r2(yy, pp)
    result["r2_log1p"] = _r2(np.log1p(yy), np.log1p(np.clip(pp, 0, None)))
    if kind != "mae":
        deviance = NAN
        if yy.size:
            clipped = np.clip(pp, MIN_PRED, None)
            if kind == "poisson":
                deviance = float(mean_poisson_deviance(yy, clipped))
            else:
                deviance = float(mean_tweedie_deviance(yy, clipped, power=tweedie_power))
        result[f"{kind}_deviance"] = deviance
    result["n"] = int(yy.size)
    return result


def climatology_baseline(
    train: pd.DataFrame,
    test: pd.DataFrame,
    keys: Sequence[str],
    target: str,
) -> np.ndarray:
    """Predict each test row with the mean target of its group in the training data.

    The groups are defined by ``keys`` (for example ``["county_fips", "month"]``). A test row
    whose group never appears in training gets the overall training mean. Predictions come
    back in the row order of ``test``.
    """
    key_list = list(keys)
    overall = float(train[target].mean())
    means = (
        train.groupby(key_list, dropna=False)[target].mean().rename("_climatology").reset_index()
    )
    merged = test[key_list].merge(means, on=key_list, how="left")
    return merged["_climatology"].fillna(overall).to_numpy(dtype=float)


def persistence_baseline(
    df: pd.DataFrame,
    target: str,
    group: str,
    date_col: str = "date",
    lag_days: int = 1,
) -> np.ndarray:
    """Predict each row with the same group's target value ``lag_days`` earlier.

    A row whose lagged day is missing gets 0. ``(group, date_col)`` must identify one row.

    Caveat: for a day-ahead forecast, the outcome on day D minus 1 is not fully known at issue
    time. Treat this as a reference baseline, not as a deployable forecast.
    """
    work = pd.DataFrame(
        {
            "group": df[group].to_numpy(),
            "day": pd.to_datetime(df[date_col]).to_numpy(),
            "value": df[target].to_numpy(dtype=float),
        }
    )
    if work.duplicated(["group", "day"]).any():
        raise ValueError(f"({group}, {date_col}) must identify one row per unit and day")
    lookup = work.set_index(["group", "day"])["value"]
    lagged = pd.MultiIndex.from_arrays(
        [work["group"], work["day"] - pd.Timedelta(days=lag_days)],
        names=["group", "day"],
    )
    return lookup.reindex(lagged).fillna(0.0).to_numpy(dtype=float)


def skill_retained(
    score_b: float,
    score_a: float,
    score_baseline: float,
    higher_is_better: bool = True,
) -> float:
    """Share of the model's gain over the baseline that scenario B keeps.

    ``(B - baseline) / (A - baseline)``, where A is the perfect-forecast scenario and B is the
    day-ahead scenario. Returns NaN when A equals the baseline.

    ``higher_is_better`` documents the direction of the metric. The ratio is the same for both
    directions: multiplying numerator and denominator by -1 leaves it unchanged.
    """
    sign = 1.0 if higher_is_better else -1.0
    gain_a = sign * (score_a - score_baseline)
    if gain_a == 0:
        return NAN
    return float(sign * (score_b - score_baseline) / gain_a)


def capture_at_top_k(
    df: pd.DataFrame,
    score_col: str,
    target_col: str,
    date_col: str = "date",
    ks: Sequence[float] = (0.01, 0.05, 0.10),
) -> dict[str, float]:
    """Share of all targets that fall in the top-k fraction of units ranked by score, per day.

    Each day is ranked separately. On each day the top ``ceil(k * n)`` units are selected,
    where ``n`` is that day's unit count. The result is the sum of targets on selected units
    over the sum of all targets. Targets may be counts or 0/1. Ties are broken by row order.

    Keys have the form ``top_{pct}pct``, for example ``top_5pct``. NaN when the total target
    is zero.
    """
    days = [
        (day[score_col].to_numpy(dtype=float), day[target_col].to_numpy(dtype=float))
        for _, day in df.groupby(date_col, sort=False)
    ]
    total = float(df[target_col].sum())
    out: dict[str, float] = {}
    for k in ks:
        if not 0 < k <= 1:
            raise ValueError(f"k must be in (0, 1], got {k}")
        hits = 0.0
        for scores, target in days:
            # round() guards against float noise such as 0.07 * 100 = 7.000000000000001
            n_top = math.ceil(round(k * scores.size, 9))
            chosen = np.argsort(-scores, kind="stable")[:n_top]
            hits += float(target[chosen].sum())
        out[f"top_{round(k * 100)}pct"] = hits / total if total else NAN
    return out


def summarize_binary(
    y: ArrayLike,
    p: ArrayLike,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Classification metrics plus reliability bins, as a JSON-safe dict.

    ``extra`` entries are merged in last, so they can add or override keys.
    """
    summary: dict[str, Any] = {
        **classification_metrics(y, p),
        "reliability_bins": reliability_bins(y, p),
    }
    if extra:
        summary.update(extra)
    return to_jsonable(summary)


def to_jsonable(obj: Any) -> Any:
    """Recursively convert an object to plain JSON types.

    numpy scalars become Python numbers, arrays and pandas containers become lists, and
    NaN, infinity and ``pd.NA`` become ``None``. Mapping keys become strings. Dates become
    ISO strings. Other objects are returned unchanged.
    """
    if obj is None or obj is pd.NA:
        return None
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        return value if math.isfinite(value) else None
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (pd.Series, pd.Index)):
        return to_jsonable(obj.tolist())
    if isinstance(obj, pd.DataFrame):
        return to_jsonable(obj.to_dict(orient="records"))
    if isinstance(obj, Mapping):
        return {str(key): to_jsonable(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(value) for value in obj]
    if isinstance(obj, datetime.date):
        return obj.isoformat()
    return obj

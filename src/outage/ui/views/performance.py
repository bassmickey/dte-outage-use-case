"""Model Performance: county results (real), tail length (real), circuit results (SYNTHETIC) and
the features behind each forecast.

Every table here reads ``metrics.json`` and the tail table. A block that is missing shows an
"not available yet" note instead of failing.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd
import streamlit as st

from outage.ui import charts
from outage.ui import data as ui_data
from outage.ui.format import (
    AMI_UPLIFT_CAVEAT,
    REAL_DATA_NOTE,
    fmt_hours,
    fmt_pct,
    fmt_ratio,
)
from outage.ui.views import common

SCENARIO_LABELS = {
    "A_perfect": "Perfect forecast",
    "B_day_ahead": "Day-ahead",
    "C_two_day": "Two days ahead",
    "D_mismatch": "Obs-trained, fed forecast",
}
M2_TARGETS = {"customer_hours": "Customer-hours", "singles_proxy": "Singles proxy"}
M2_ROWS = {
    **{k: SCENARIO_LABELS[k] for k in ("A_perfect", "B_day_ahead", "C_two_day")},
    "climatology": "Climatology",
}
M2_COLUMNS = ("Target", "Scenario", "MAE", "Default MAE", "Deviance")
CIRCUIT_MODELS = {"M4": "M4 · without AMI", "M5": "M5 · with AMI", "M5_cov50": "M5 · 50% AMI"}
CIRCUIT_COLUMNS = ("Model", "PR-AUC", "Brier score", "Top 5% capture", "Hidden top 5% capture")


def _block(source: Mapping[str, Any] | None, key: str) -> dict[str, Any]:
    """``source[key]`` as a dict, or an empty dict when absent or not a mapping."""
    value = (source or {}).get(key)
    return dict(value) if isinstance(value, Mapping) else {}


def tuning_table(m1: Mapping[str, Any] | None) -> pd.DataFrame:
    """PR-AUC of the tuned and the default settings for each county scenario."""
    rows = []
    for key, label in SCENARIO_LABELS.items():
        block = _block(m1, key)
        if not block:
            continue
        rows.append(
            {
                "Scenario": label,
                "PR-AUC": fmt_ratio(block.get("pr_auc"), 3),
                "Tuned PR-AUC": fmt_ratio(block.get("tuned_pr_auc"), 3),
                "Default PR-AUC": fmt_ratio(block.get("default_pr_auc"), 3),
                "Brier score": fmt_ratio(block.get("brier"), 3),
            }
        )
    return pd.DataFrame(
        rows, columns=["Scenario", "PR-AUC", "Tuned PR-AUC", "Default PR-AUC", "Brier score"]
    )


def _deviance(block: Mapping[str, Any]) -> Any:
    """The block's deviance, whatever its family (``tweedie_deviance``, ``poisson_deviance``)."""
    return next((v for k, v in block.items() if k.endswith("deviance")), None)


def m2_table(m2: Mapping[str, Any] | None) -> pd.DataFrame | None:
    """Test-period MAE and deviance per M2 target and scenario; None when no MAE is recorded.

    ``m2`` is ``county_metrics.json``'s block: ``{target: {scenario or "climatology": metrics}}``.
    """
    rows = []
    for target, target_label in M2_TARGETS.items():
        by_scenario = _block(m2, target)
        for key, label in M2_ROWS.items():
            block = _block(by_scenario, key)
            if block.get("mae") is None:
                continue
            rows.append(
                {
                    "Target": target_label,
                    "Scenario": label,
                    "MAE": fmt_ratio(block["mae"], 2),
                    "Default MAE": fmt_ratio(_block(block, "default").get("mae"), 2),
                    "Deviance": fmt_ratio(_deviance(block), 2),
                }
            )
    return pd.DataFrame(rows, columns=list(M2_COLUMNS)) if rows else None


def reliability_curves(m1: Mapping[str, Any] | None) -> dict[str, list[dict[str, Any]]]:
    """Reliability bins for the perfect, day-ahead and climatology curves that exist."""
    curves: dict[str, list[dict[str, Any]]] = {}
    for key in ("A_perfect", "B_day_ahead"):
        bins = _block(m1, key).get("reliability_bins")
        if bins:
            curves[key] = list(bins)
    climatology = _block(_block(m1, "baselines"), "climatology").get("reliability_bins")
    if climatology:
        curves["climatology"] = list(climatology)
    return curves


def mae_table(tail: Mapping[str, Any] | None) -> pd.DataFrame:
    """Tail-length MAE (hours) for the tuned and default models and the two medians."""
    baselines = _block(tail, "baselines")
    rows = [
        ("Tuned tail model", _block(tail, "tuned").get("mae")),
        ("Default tail model", _block(tail, "default").get("mae")),
        ("County median", _block(baselines, "county_median").get("mae")),
        ("Overall median", _block(baselines, "overall_median").get("mae")),
    ]
    return pd.DataFrame(
        [{"Model": name, "MAE": fmt_hours(value)} for name, value in rows],
        columns=["Model", "MAE"],
    )


def circuit_table(circuit: Mapping[str, Any] | None) -> pd.DataFrame:
    """PR-AUC, Brier and top-5% capture for each synthetic circuit model that is present."""
    rows = []
    for key, label in CIRCUIT_MODELS.items():
        block = _block(circuit, key)
        if not block:
            continue
        capture = _block(block, "capture")
        hidden = _block(block, "capture_hidden")
        rows.append(
            {
                "Model": label,
                "PR-AUC": fmt_ratio(block.get("pr_auc"), 3),
                "Brier score": fmt_ratio(block.get("brier"), 3),
                "Top 5% capture": fmt_pct(capture.get("top_5pct")),
                "Hidden top 5% capture": fmt_pct(hidden.get("top_5pct")),
            }
        )
    return pd.DataFrame(rows, columns=list(CIRCUIT_COLUMNS))


def _signed(value: Any, *, decimals: int = 2, scale: float = 1.0, unit: str = "") -> str:
    """Signed number such as "+0.04" or "+6 points"; the dash when missing."""
    if value is None or pd.isna(value):
        return "—"
    return f"{float(value) * scale:+.{decimals}f}{unit}"


def uplift_text(uplift: Mapping[str, Any] | None) -> str | None:
    """One line with the illustrative AMI gain, or None when there is no uplift block."""
    if not uplift:
        return None
    pr_gain = _signed(uplift.get("pr_auc_delta"))
    capture_gain = _signed(
        uplift.get("capture_top_5pct_delta"), decimals=0, scale=100.0, unit=" points"
    )
    return f"Illustrative AMI gain: PR-AUC {pr_gain}, top 5% capture {capture_gain}."


WHAT_IT_SHOWS = """
### What this shows and cannot prove
- **County results are real, but the target is customers out.** EAGLE-I counts customers
  without power in each county. It does not count trouble tickets or single-customer faults.
- **Skill retained is measured against a ceiling.** It compares day-ahead forecasts with a
  perfect-forecast model, so 100% would mean no loss from forecast error.
- **Circuit and AMI results are synthetic.** They show how the analysis works under our
  assumptions. They are not evidence about DTE's circuits or meters.
- **The test period was held out.** 2024 to 2025 was never used for tuning, early stopping or
  calibration.
"""


def _county_section(
    county: Mapping[str, Any], tail_rows: pd.DataFrame, tail: Mapping[str, Any]
) -> None:
    st.header("County models (real data)")
    st.caption(REAL_DATA_NOTE)
    value, sub = charts.skill_gauge_text(county.get("skill_retained"))
    common.kpi("Skill retained with day-ahead forecasts", value, sub)

    m1 = _block(county, "m1")
    left, right = st.columns(2)
    with left:
        st.plotly_chart(charts.scenario_bars(m1, "pr_auc"), width="stretch", key="m1_pr_auc")
    with right:
        st.plotly_chart(charts.scenario_bars(m1, "brier"), width="stretch", key="m1_brier")

    st.plotly_chart(
        charts.reliability_chart(reliability_curves(m1)), width="stretch", key="m1_reliability"
    )
    st.subheader("Tuned against default settings")
    st.dataframe(tuning_table(m1), hide_index=True, width="stretch")

    st.subheader("Customer-hours model (M2)")
    m2 = m2_table(_block(county, "m2"))
    if m2 is None:
        common.not_available("M2 error table")
    else:
        st.dataframe(m2, hide_index=True, width="stretch")

    st.header("Tail length (real data)")
    left, right = st.columns(2)
    with left:
        st.plotly_chart(charts.tail_scatter(tail_rows), width="stretch", key="tail_scatter")
    with right:
        st.subheader("Tail MAE against baselines")
        st.dataframe(mae_table(tail), hide_index=True, width="stretch")


def _circuit_section(county: Mapping[str, Any], circuit: Mapping[str, Any]) -> None:
    st.header("Circuit models (SYNTHETIC)")
    common.synthetic_banner()
    left, right = st.columns(2)
    with left:
        st.plotly_chart(charts.capture_chart(circuit), width="stretch", key="capture_overall")
    with right:
        st.plotly_chart(
            charts.capture_chart(circuit, hidden=True), width="stretch", key="capture_hidden"
        )

    table = circuit_table(circuit)
    if table.empty:
        common.not_available("Circuit model metrics")
    else:
        st.dataframe(table, hide_index=True, width="stretch")
    st.caption(AMI_UPLIFT_CAVEAT)
    gain = uplift_text(_block(circuit, "ami_uplift"))
    if gain:
        st.caption(gain)

    st.header("What drives the forecasts")
    left, right = st.columns(2)
    with left:
        county_top = _block(county, "shap_top").get("B_day_ahead")
        st.plotly_chart(
            charts.shap_bar(county_top, title="County model, day-ahead"),
            width="stretch",
            key="shap_county",
        )
    with right:
        st.plotly_chart(
            charts.shap_bar(_block(circuit, "M5").get("top_features"), title="Circuit model M5"),
            width="stretch",
            key="shap_circuit",
        )


def _content() -> None:
    st.title("Model Performance")
    metrics = ui_data.load_metrics()
    county = _block(metrics, "county")
    circuit = _block(metrics, "circuit")
    tail = _block(metrics, "tail")
    _county_section(county, ui_data.load_table("app_tail"), tail)
    _circuit_section(county, circuit)
    st.markdown(WHAT_IT_SHOWS)


def render() -> None:
    """Draw the Model Performance page (stops with a notice when the app tables are missing)."""
    common.no_data_stop()
    _content()
    common.footer()

"""AMI Alerts (SYNTHETIC meters): precursor alerts for the forecast day, one circuit's AMI timeline,
and a flagged voltage waveform.

Meter data is synthetic and the alerts are illustrative. A forecast for day D sees meter data only
through D-2 (``app.ami_alerts.lag_days``), so every alert on this page is built from data a forecast
issued on D-1 could have had.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping
from typing import Any

import pandas as pd
import streamlit as st

from outage.ui import charts
from outage.ui import data as ui_data
from outage.ui.format import fmt_int, fmt_ratio
from outage.ui.views import common
from outage.ui.views.condition import forecast_days

WINDOW_DAYS = 30
NORMAL_KIND = "normal"
WAVEFORM_COLUMNS = ("Measure", "Normal", "Flagged")
ALERT_DEFAULTS: dict[str, Any] = {
    "lag_days": 2,
    "window_days": 7,
    "high_signatures": 3,
    "medium_signatures": 1,
    "sag_quantile": 0.95,
}
ALERT_COLUMNS = (
    "Severity",
    "Circuit",
    "County",
    "Customers",
    "Signatures",
    "Sags",
    "Momentaries",
    "Meter data window",
)
CALM_DAY_NOTE = (
    "These alerts matter most on calm days. When the weather is quiet, a failing part would "
    "otherwise cause a lone outage, and a truck roll with no storm to explain it. A patrol can "
    "find the part before it fails."
)


def ami_dates(ami: pd.DataFrame, risk: pd.DataFrame) -> list[dt.date]:
    """Days that have both AMI rows and circuit risk, sorted."""
    ami_days = {pd.Timestamp(d).date() for d in ami["date"].unique()}
    risk_days = {pd.Timestamp(d).date() for d in risk["date"].unique()}
    return sorted(ami_days & risk_days)


def default_ami_date(ami: pd.DataFrame, dates: list[dt.date]) -> dt.date:
    """The listed day with the most actual singles; the latest day when there are none."""
    wanted = [pd.Timestamp(d) for d in dates]
    singles = ami["n_singles"].fillna(0).groupby(ami["date"]).sum()
    singles = singles[singles.index.isin(wanted)]
    if singles.empty or singles.max() <= 0:
        return dates[-1]
    return pd.Timestamp(singles.idxmax()).date()


STUCK_COLUMNS = ("momentary_count", "sag_count", "voltage_std_pu", "incipient_signature_count")


def showcase(
    ami: pd.DataFrame, dates: list[dt.date], lag: int = 2, window: int = 7, quiet_days: int = 14
):
    """``(day, circuit_id)`` of the single best announced by AMI, or None when there is none.

    Among circuit-days with a single on a listed day and no other single in the ``quiet_days``
    before it, the one with the most incipient-fault signatures in the ``window`` days ending
    ``lag`` days before it: what a forecast issued the day before could have seen. Days whose
    readings repeat the previous day exactly (stuck meters) are not counted. Earliest day, then
    lowest circuit id, on a tie.

    This uses actual singles, so it is a backtest check, not a default for the page.
    """
    if ami.empty or "incipient_signature_count" not in ami.columns or not dates:
        return None
    frame = ami.sort_values(["circuit_id", "date"]).reset_index(drop=True)
    by_circuit = frame.groupby("circuit_id")
    cols = [c for c in STUCK_COLUMNS if c in frame.columns]
    stuck = (frame[cols] == by_circuit[cols].shift(1)).all(axis=1)
    signatures = frame["incipient_signature_count"].fillna(0).astype(float).where(~stuck, 0.0)
    singles = frame["n_singles"].fillna(0).astype(float)
    seen = signatures.groupby(frame["circuit_id"]).transform(
        lambda x: x.shift(lag).rolling(window, min_periods=1).sum()
    )
    before = singles.groupby(frame["circuit_id"]).transform(
        lambda x: x.shift(1).rolling(quiet_days, min_periods=1).sum()
    )
    wanted = {pd.Timestamp(d) for d in dates}
    hits = frame.assign(seen=seen.fillna(0)).loc[
        (singles > 0) & (seen > 0) & (before.fillna(0) == 0) & frame["date"].isin(wanted)
    ]
    if hits.empty:
        return None
    best = hits.sort_values(["seen", "date", "circuit_id"], ascending=[False, True, True]).iloc[0]
    return pd.Timestamp(best["date"]).date(), str(best["circuit_id"])


def ami_circuit_ids(circuits: pd.DataFrame, ami: pd.DataFrame) -> list[str]:
    """Circuits that have AMI meters (``has_ami == 1``) and appear in the AMI table, sorted."""
    with_ami = circuits.loc[circuits["has_ami"].astype(bool), "circuit_id"]
    present = set(ami["circuit_id"].unique())
    return sorted(str(c) for c in with_ami if c in present)


def default_ami_circuit(day_risk: pd.DataFrame, ids: list[str]) -> str:
    """The AMI circuit with the highest M5 risk that day; the first circuit if none is scored."""
    scored = day_risk.loc[day_risk["circuit_id"].isin(ids)].dropna(subset=["risk"])
    if scored.empty:
        return ids[0]
    best = scored.sort_values(["risk", "circuit_id"], ascending=[False, True]).iloc[0]
    return str(best["circuit_id"])


def ami_thresholds(config: Mapping[str, Any] | None) -> dict[str, Any]:
    """Alert settings for :func:`outage.ui.data.ami_alerts`: ``app.ami_alerts`` over defaults."""
    given = config or {}
    return {key: given.get(key, default) for key, default in ALERT_DEFAULTS.items()}


def meter_data_end(day: dt.date, lag_days: int) -> dt.date:
    """The last day of meter data a forecast for ``day`` can use (``lag_days`` before it)."""
    return day - dt.timedelta(days=lag_days)


def alert_window_label(window_end: Any, window_days: int) -> str:
    """The alert's meter-data window as text, e.g. "Jun 24 to Jun 30, 2024"."""
    end = pd.Timestamp(window_end)
    start = end - pd.Timedelta(days=window_days - 1)
    return f"{start:%b %d} to {end:%b %d, %Y}"


def alert_table(
    alerts: pd.DataFrame,
    circuits: pd.DataFrame,
    names: Mapping[str, str],
    window_days: int,
) -> pd.DataFrame:
    """The alert list for display and CSV: one row per alert, in the order the alerts came in.

    Counts stay numeric so the CSV loads into other tools. The customer count and county come
    from the circuit table; a county with no name shows its FIPS code.
    """
    if alerts.empty:
        return pd.DataFrame(columns=list(ALERT_COLUMNS))
    info = circuits[["circuit_id", "county_fips", "n_customers"]]
    rows = alerts.merge(info, on="circuit_id", how="left")
    return pd.DataFrame(
        {
            "Severity": rows["severity"].str.capitalize(),
            "Circuit": rows["circuit_id"],
            "County": rows["county_fips"].map(names).fillna(rows["county_fips"]),
            "Customers": rows["n_customers"].astype("Int64"),
            "Signatures": rows["signatures"].round(0).astype("Int64"),
            "Sags": rows["sags"].round(0).astype("Int64"),
            "Momentaries": rows["momentaries"].round(0).astype("Int64"),
            "Meter data window": rows["window_end"].map(
                lambda end: alert_window_label(end, window_days)
            ),
        },
        columns=list(ALERT_COLUMNS),
    )


def default_alert_circuit(
    alerts: pd.DataFrame, day_risk: pd.DataFrame, ids: list[str]
) -> tuple[str, str]:
    """``(circuit, reason)`` for the page's default: the top alert's AMI circuit.

    With no alert on an AMI circuit that day, the circuit with the highest M5 risk. ``ids`` must
    not be empty.
    """
    listed = alerts.loc[alerts["circuit_id"].isin(ids), "circuit_id"]
    if not listed.empty:
        return str(listed.iloc[0]), "top alert"
    return default_ami_circuit(day_risk, ids), "no alert, highest M5 risk"


def waveform_kinds(metrics: pd.DataFrame) -> list[str]:
    """Flagged event kinds (every kind except normal), sorted."""
    return sorted(str(k) for k in metrics["kind"].unique() if k != NORMAL_KIND)


def snippet_for(metrics: pd.DataFrame, kind: str) -> str | None:
    """The first snippet id of a kind, in id order; None when the kind has no snippet."""
    ids = sorted(metrics.loc[metrics["kind"] == kind, "snippet_id"].astype(str))
    return ids[0] if ids else None


def waveform_choice(metrics: pd.DataFrame, kind: str) -> tuple[str, str] | None:
    """(normal snippet id, flagged snippet id of ``kind``); None when either is missing."""
    normal_id = snippet_for(metrics, NORMAL_KIND)
    event_id = snippet_for(metrics, kind)
    if normal_id is None or event_id is None:
        return None
    return normal_id, event_id


def waveform_table(normal: dict, event: dict, event_name: str) -> pd.DataFrame:
    """Measured values side by side for the normal and the flagged snippet, formatted."""
    rows = [
        ("RMS (pu)", "rms_pu", 2),
        ("Sag depth (pu)", "sag_depth_pu", 2),
        ("Duration (ms)", "duration_ms", 0),
        ("THD (%)", "thd_pct", 1),
    ]
    records = []
    for label, key, digits in rows:
        n_value, e_value = normal.get(key), event.get(key)
        if digits == 0:
            cells = (fmt_int(n_value), fmt_int(e_value))
        else:
            cells = (fmt_ratio(n_value, digits), fmt_ratio(e_value, digits))
        records.append({"Measure": label, "Normal": cells[0], event_name: cells[1]})
    return pd.DataFrame(records, columns=["Measure", "Normal", event_name])


def _alerts(
    day: dt.date,
    circuits: pd.DataFrame,
    names: Mapping[str, str],
    thresholds: Mapping[str, Any],
) -> pd.DataFrame:
    """Draw the alert list for ``day``; returns the alerts for the circuit default."""
    alerts = ui_data.ami_alerts(day, **thresholds)
    lag = int(thresholds["lag_days"])
    window = int(thresholds["window_days"])
    table = alert_table(alerts, circuits, names, window)
    st.subheader(f"Precursor alerts for {day:%a %b %d, %Y}")
    st.caption(
        f"Meter data through {meter_data_end(day, lag):%b %d, %Y}, {lag} days before the forecast "
        f"day. Each alert sums the last {window} days: incipient-fault signatures, sags and "
        f"momentaries. High: at least {thresholds['high_signatures']} signatures. Medium: at "
        f"least {thresholds['medium_signatures']} signature, or sags above the "
        f"{float(thresholds['sag_quantile']):.0%} quantile of AMI circuits."
    )
    st.caption(CALM_DAY_NOTE)
    if table.empty:
        st.info("No AMI circuit has a precursor alert for this day.")
    else:
        st.dataframe(table, hide_index=True, width="stretch")
    st.download_button(
        "Download alerts (CSV)",
        data=table.to_csv(index=False),
        file_name=f"ami_alerts_{day:%Y-%m-%d}.csv",
        mime="text/csv",
        key="ami_alerts_csv",
    )
    return alerts


def _timeline(day: dt.date, alerts: pd.DataFrame, ami: pd.DataFrame, circuits: pd.DataFrame):
    ids = ami_circuit_ids(circuits, ami)
    if not ids:
        common.not_available("AMI circuit list")
        return
    default, why = default_alert_circuit(alerts, ui_data.circuit_day(day, "M5"), ids)
    circuit = st.selectbox(
        f"AMI circuit (default: {why})",
        options=ids,
        index=ids.index(default),
        key=f"ami_circuit_{day}",
    )
    st.subheader(f"{circuit}: last {WINDOW_DAYS} days to {day:%b %d, %Y}")
    st.plotly_chart(
        charts.ami_timeline(ui_data.ami_window(circuit, day, WINDOW_DAYS)),
        width="stretch",
    )
    st.caption(
        "Top: momentary interruptions, voltage sags and incipient-fault signatures reported by "
        "AMI meters. Bottom: the spread of voltage across the circuit's meters. Red markers flag "
        "days with actual singles. A forecast for day D sees meter data up to D-2."
    )


def _waveforms() -> None:
    st.subheader("Voltage waveform, normal against flagged")
    metrics = ui_data.load_table("app_waveform_metrics")
    waves = ui_data.load_table("app_waveforms")
    kinds = waveform_kinds(metrics)
    if not kinds:
        common.not_available("Waveform snippets")
        return
    kind = st.selectbox("Flagged event", options=kinds, key="wave_kind")
    choice = waveform_choice(metrics, kind)
    if choice is None:
        common.not_available("Normal waveform snippet")
        return
    normal_id, event_id = choice

    normal_row = metrics.loc[metrics["snippet_id"] == normal_id].iloc[0].to_dict()
    event_row = metrics.loc[metrics["snippet_id"] == event_id].iloc[0].to_dict()
    st.plotly_chart(
        charts.waveform_pair(
            waves.loc[waves["snippet_id"] == normal_id],
            waves.loc[waves["snippet_id"] == event_id],
            {"normal": normal_row, "event": event_row},
        ),
        width="stretch",
    )
    st.dataframe(
        waveform_table(normal_row, event_row, f"Flagged: {kind}"),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Waveforms are synthetic snippets sampled at 7,680 Hz (128 samples per 60 Hz cycle). "
        "They show what a sag or momentary looks like at the sample level and illustrate the "
        "metrics. They are not utility recordings."
    )


def _content() -> None:
    st.title("AMI Alerts")
    common.synthetic_banner()
    ami = ui_data.load_table("app_ami")
    circuits = ui_data.load_table("app_circuits")
    days = forecast_days(ui_data.load_table("app_county_daily"))
    if ami.empty or not days:
        common.not_available("AMI signals")
        return
    day = common.issue_date(days, "ami")
    thresholds = ami_thresholds(common.app_config().get("app.ami_alerts"))
    names = ui_data.county_names()
    alerts = _alerts(day, circuits, names, thresholds)
    _timeline(day, alerts, ami, circuits)
    _waveforms()


def render() -> None:
    """Draw the AMI Alerts page (stops with a notice when the app tables are missing)."""
    common.no_data_stop()
    _content()
    common.footer()

"""AMI Signals (SYNTHETIC): daily meter events for one circuit, and a flagged voltage waveform.

AMI signals, waveforms and circuit risk are synthetic. The page shows how the signals would look
under our assumptions; it does not show measured utility data.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd
import streamlit as st

from outage.ui import charts
from outage.ui import data as ui_data
from outage.ui.format import fmt_int, fmt_ratio
from outage.ui.views import common

WINDOW_DAYS = 30
NORMAL_KIND = "normal"
WAVEFORM_COLUMNS = ("Measure", "Normal", "Flagged")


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


@st.cache_data(show_spinner=False)
def _choices(stamp: int) -> tuple[list[dt.date], tuple[dt.date, str] | None]:
    """Selectable days and the showcase pick, computed once per data build."""
    ami = ui_data.load_table("app_ami")
    dates = ami_dates(ami, ui_data.load_table("app_circuit_risk"))
    return dates, showcase(ami, dates)


def _timeline(ami: pd.DataFrame, circuits: pd.DataFrame) -> None:
    dates, shown = _choices(common.data_stamp())
    if not dates:
        common.not_available("Days with both AMI signals and circuit risk")
        return
    day = st.selectbox(
        "Date",
        options=dates,
        index=dates.index(shown[0] if shown else default_ami_date(ami, dates)),
        format_func=lambda d: f"{d:%b %d, %Y}",
        key="ami_date",
    )
    ids = ami_circuit_ids(circuits, ami)
    if not ids:
        common.not_available("AMI circuit list")
        return
    if shown and shown[0] == day and shown[1] in ids:
        default, why = shown[1], "a single that AMI signatures announced"
    else:
        default, why = default_ami_circuit(ui_data.circuit_day(day, "M5"), ids), "highest M5 risk"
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
    st.title("AMI Signals")
    common.synthetic_banner()
    ami = ui_data.load_table("app_ami")
    risk = ui_data.load_table("app_circuit_risk")
    circuits = ui_data.load_table("app_circuits")
    if ami.empty or risk.empty:
        common.not_available("AMI signals")
        return
    _timeline(ami, circuits)
    _waveforms()


def render() -> None:
    """Draw the AMI Signals page (stops with a notice when the app tables are missing)."""
    common.no_data_stop()
    _content()
    common.footer()

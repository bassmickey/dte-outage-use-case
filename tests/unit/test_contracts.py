import pandas as pd
import pytest

from outage.contracts import CONTRACTS, ContractError, read_table, validate, write_table

pytestmark = pytest.mark.unit


def _singles(n=3):
    return pd.DataFrame(
        {
            "circuit_id": [f"C{i}" for i in range(n)],
            "start_ts": pd.date_range("2024-01-01", periods=n, freq="h", tz="America/Detroit"),
            "customers_affected": [1, 2, 3][:n],
            "hidden_behind_multiple": [0, 1, 0][:n],
        }
    )


def test_valid_table_passes_and_round_trips(tmp_path):
    # Arrange
    df = _singles()
    path = tmp_path / "sub" / "singles.parquet"
    # Act
    write_table(df, path, "singles")
    back = read_table(path, "singles")
    # Assert
    assert path.exists()
    assert len(back) == 3
    assert not path.with_name("singles.parquet.tmp").exists()


def test_missing_column_rejected():
    # Arrange
    df = _singles().drop(columns=["customers_affected"])
    # Act / Assert
    with pytest.raises(ContractError, match="missing column 'customers_affected'"):
        validate(df, "singles")


def test_wrong_type_rejected():
    # Arrange
    df = _singles()
    df["start_ts"] = df["start_ts"].dt.tz_localize(None)
    # Act / Assert
    with pytest.raises(ContractError, match="start_ts"):
        validate(df, "singles")


def test_bool01_rejects_other_integers_and_accepts_bools():
    # Arrange
    bad = _singles()
    bad["hidden_behind_multiple"] = [0, 2, 1]
    good = _singles()
    good["hidden_behind_multiple"] = [True, False, True]
    # Act / Assert
    with pytest.raises(ContractError):
        validate(bad, "singles")
    validate(good, "singles")


def test_nulls_rejected_unless_nullable():
    # Arrange
    df = _singles()
    df["circuit_id"] = ["a", None, "c"]
    ami = pd.DataFrame(
        {
            "circuit_id": ["a"],
            "date": pd.to_datetime(["2024-01-01"]),
            "momentary_count": [float("nan")],
            "sag_count": [1],
            "last_gasp_restore_pairs": [0],
            "voltage_std_pu": [0.01],
            "incipient_signature_count": [0],
            "pct_meters_reporting": [0.98],
        }
    )
    # Act / Assert
    with pytest.raises(ContractError, match="nulls"):
        validate(df, "singles")
    validate(ami, "ami_daily")


def test_date_and_int_kinds():
    # Arrange
    tz_dates = pd.DataFrame(
        {
            "county_fips": ["26163"],
            "date": pd.to_datetime(["2024-01-01"]).tz_localize("UTC"),
            "y_outage_day": [1],
            "customer_hours": [10.0],
            "singles_proxy": [2],
        }
    )
    cov = pd.DataFrame({"year": [2020.0], "coverage": [0.9]})
    # Act / Assert
    with pytest.raises(ContractError, match="date"):
        validate(tz_dates, "county_day")
    with pytest.raises(ContractError, match="year"):
        validate(cov, "coverage")


def test_unknown_table_and_kind():
    # Arrange
    df = pd.DataFrame({"x": [1]})
    # Act / Assert
    with pytest.raises(ContractError, match="no contract"):
        validate(df, "nope")
    CONTRACTS["_tmp"] = (CONTRACTS["coverage"][0].__class__("x", "weird"),)
    try:
        with pytest.raises(ContractError, match="unknown column kind"):
            validate(df, "_tmp")
    finally:
        del CONTRACTS["_tmp"]


def test_write_without_contract(tmp_path):
    # Arrange
    df = pd.DataFrame({"x": [1, 2]})
    # Act
    path = write_table(df, tmp_path / "x.parquet")
    # Assert
    assert read_table(path)["x"].tolist() == [1, 2]

import sys
import types

import pytest
from typer.testing import CliRunner

from outage import pipeline
from outage.__main__ import app

pytestmark = pytest.mark.unit
runner = CliRunner()


@pytest.fixture
def settings_file(tmp_path):
    p = tmp_path / "settings.yaml"
    p.write_text(
        "paths: {root: ., raw: r, interim: i, processed: p, app: a, models: m, logs: l}\n"
        "network:\n  check_hosts: ['https://a.test/']\n",
        encoding="utf-8",
    )
    return p


@pytest.fixture
def fake_module(monkeypatch):
    calls = []
    mod = types.ModuleType("outage._fake_step")

    def run(cfg, years=None, delete_raw=False):
        calls.append({"years": years, "delete_raw": delete_raw})
        return {"ok": True}

    mod.run = run
    monkeypatch.setitem(sys.modules, "outage._fake_step", mod)
    return calls


def test_help_lists_commands():
    # Arrange / Act
    result = runner.invoke(app, ["--help"])
    # Assert
    assert result.exit_code == 0
    for cmd in (
        "download-eaglei",
        "download-condition",
        "download-weather",
        "train-circuit",
        "perf-report",
        "app-data",
        "all",
        "app",
    ):
        assert cmd in result.output


def test_call_with_supported_filters_options(cfg):
    # Arrange
    seen = {}

    def run(cfg, years=None):
        seen["years"] = years

    def run_kw(cfg, **kw):
        seen["kw"] = kw

    # Act
    pipeline.call_with_supported(run, cfg, {"years": [2020], "stations": ["X"]})
    pipeline.call_with_supported(run_kw, cfg, {"a": 1})
    # Assert
    assert seen == {"years": [2020], "kw": {"a": 1}}


def test_run_step_with_fake_module(cfg, fake_module, monkeypatch):
    # Arrange
    monkeypatch.setitem(pipeline.STEPS, "fake", ["outage._fake_step"])
    # Act
    out = pipeline.run_step("fake", cfg, {"years": [2019], "delete_raw": True, "kind": None})
    # Assert
    assert out == [{"ok": True}]
    assert fake_module == [{"years": [2019], "delete_raw": True}]


def test_run_step_unknown_and_missing(cfg, monkeypatch):
    # Arrange
    no_run = types.ModuleType("outage._norun")
    monkeypatch.setitem(sys.modules, "outage._norun", no_run)
    monkeypatch.setitem(pipeline.STEPS, "missing", ["outage._does_not_exist"])
    monkeypatch.setitem(pipeline.STEPS, "norun", ["outage._norun"])
    # Act / Assert
    with pytest.raises(KeyError):
        pipeline.run_step("nope", cfg)
    with pytest.raises(pipeline.StepNotImplemented):
        pipeline.run_step("missing", cfg)
    with pytest.raises(pipeline.StepNotImplemented, match="no run"):
        pipeline.run_step("norun", cfg)


def test_resolve_reraises_unrelated_import_errors(monkeypatch):
    # Arrange
    def boom(name):
        raise ModuleNotFoundError("No module named 'zzz_dep'", name="zzz_dep")

    monkeypatch.setattr(pipeline.importlib, "import_module", boom)
    # Act / Assert
    with pytest.raises(ModuleNotFoundError):
        pipeline.resolve("outage.ingest.census")


@pytest.mark.parametrize(
    ("args", "step"),
    [
        (["download-census"], "download-census"),
        (["download-condition", "--years", "2018"], "download-condition"),
        (["download-eaglei", "--years", "2018-2019", "--delete-raw"], "download-eaglei"),
        (["download-storms", "--years", "2020"], "download-storms"),
        (
            ["download-weather", "--kind", "observed", "--stations", "DTW"],
            "download-weather:observed",
        ),
        (["build-targets", "--counties", "26163"], "build-targets"),
        (["train-county"], "train-county"),
        (["synth"], "synth"),
        (["train-circuit"], "train-circuit"),
        (["perf-report"], "perf-report"),
        (["app-data"], "app-data"),
    ],
)
def test_commands_dispatch_to_steps(args, step, settings_file, monkeypatch):
    # Arrange
    seen = []
    monkeypatch.setattr(pipeline, "run_step", lambda s, cfg, opts=None: seen.append((s, opts)))
    # Act
    result = runner.invoke(app, [*args, "--config", str(settings_file)])
    # Assert
    assert result.exit_code == 0, result.output
    assert seen[0][0] == step


def test_years_and_flags_are_parsed(settings_file, monkeypatch):
    # Arrange
    seen = []
    monkeypatch.setattr(pipeline, "run_step", lambda s, cfg, opts=None: seen.append(opts))
    # Act
    runner.invoke(
        app,
        ["download-eaglei", "--years", "2018-2019", "--delete-raw", "--config", str(settings_file)],
    )
    # Assert
    assert seen[0] == {"years": [2018, 2019], "delete_raw": True}


def test_bad_weather_kind(settings_file):
    # Arrange / Act
    result = runner.invoke(app, ["download-weather", "--kind", "x", "--config", str(settings_file)])
    # Assert
    assert result.exit_code != 0


def test_not_implemented_step_exits_1(settings_file, monkeypatch):
    # Arrange
    def raise_ni(step, cfg, opts=None):
        raise pipeline.StepNotImplemented("outage.x is not implemented yet")

    monkeypatch.setattr(pipeline, "run_step", raise_ni)
    # Act
    single = runner.invoke(app, ["synth", "--config", str(settings_file)])
    everything = runner.invoke(app, ["all", "--config", str(settings_file)])
    # Assert
    assert single.exit_code == 1 and "Not implemented yet" in single.output
    assert everything.exit_code == 1


def test_perf_report_runs_after_circuit_models_and_before_app_data():
    # Arrange
    order = pipeline.ALL_ORDER
    # Act
    position = order.index("perf-report")
    # Assert
    assert order[position - 1] == "train-circuit"
    assert order[position + 1] == "app-data"
    assert pipeline.STEPS["perf-report"] == ["outage.report"]
    assert callable(pipeline.resolve("outage.report"))


def test_download_condition_follows_census():
    # Arrange
    order = pipeline.ALL_ORDER
    # Act
    position = order.index("download-condition")
    # Assert
    assert order[position - 1] == "download-census"
    assert pipeline.STEPS["download-condition"] == ["outage.ingest.canopy", "outage.ingest.acs"]


def test_all_runs_every_step_in_order(settings_file, monkeypatch):
    # Arrange
    seen = []
    monkeypatch.setattr(pipeline, "run_step", lambda s, cfg, opts=None: seen.append((s, opts)))
    # Act
    result = runner.invoke(app, ["all", "--config", str(settings_file)])
    # Assert
    assert result.exit_code == 0
    assert [s for s, _ in seen] == pipeline.ALL_ORDER
    assert all(o == {"delete_raw": True} for _, o in seen)


def test_check_hosts_writes_tsv(settings_file, monkeypatch, tmp_path):
    # Arrange
    import outage.net as net

    monkeypatch.setattr(
        net,
        "check_hosts",
        lambda urls: [{"url": u, "status": 200, "ok": True, "error": ""} for u in urls],
    )
    # Act
    result = runner.invoke(app, ["check-hosts", "--config", str(settings_file)])
    # Assert
    assert result.exit_code == 0
    assert "OK " in result.output
    assert (tmp_path / "l" / "host_check.tsv").read_text(encoding="utf-8").count("\n") == 2


def test_app_command_launches_streamlit(monkeypatch):
    # Arrange
    import outage.__main__ as cli

    seen = []
    monkeypatch.setattr(cli.subprocess, "call", lambda cmd, cwd=None: seen.append(cmd) or 0)
    # Act
    result = runner.invoke(app, ["app", "--port", "8600"])
    # Assert
    assert result.exit_code == 0
    assert seen[0][1:4] == ["-m", "streamlit", "run"] and seen[0][-1] == "8600"


def test_main_invokes_typer(monkeypatch):
    # Arrange
    import outage.__main__ as cli

    called = []
    monkeypatch.setattr(cli, "app", lambda: called.append(True))
    # Act
    cli.main()
    # Assert
    assert called == [True]

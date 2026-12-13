import pytest
import requests
import responses

from outage import net
from outage.net import (
    DownloadError,
    check_hosts,
    download_file,
    init_ssl,
    make_session,
    report_failure,
    request_with_retry,
)

pytestmark = pytest.mark.unit

URL = "https://example.test/file.csv"


def _no_sleep(_s):
    return None


@responses.activate
def test_request_retries_503_then_succeeds():
    # Arrange
    responses.add(responses.GET, URL, status=503)
    responses.add(responses.GET, URL, body="ok", status=200)
    sleeps = []
    # Act
    resp = request_with_retry(requests.Session(), URL, sleep=sleeps.append, backoff_base=1)
    # Assert
    assert resp.text == "ok"
    assert sleeps == [1]


@responses.activate
def test_request_gives_up_after_max_attempts():
    # Arrange
    for _ in range(3):
        responses.add(responses.GET, URL, status=503)
    # Act / Assert
    with pytest.raises(DownloadError, match="gave up") as info:
        request_with_retry(requests.Session(), URL, max_attempts=3, sleep=_no_sleep)
    assert info.value.status == 503


@responses.activate
def test_request_404_not_retried():
    # Arrange
    responses.add(responses.GET, URL, status=404)
    # Act / Assert
    with pytest.raises(DownloadError, match="HTTP 404"):
        request_with_retry(requests.Session(), URL, sleep=_no_sleep)
    assert len(responses.calls) == 1


@responses.activate
def test_request_timeout_retried():
    # Arrange
    responses.add(responses.GET, URL, body=requests.Timeout("slow"))
    responses.add(responses.GET, URL, body="ok")
    # Act
    resp = request_with_retry(requests.Session(), URL, sleep=_no_sleep)
    # Assert
    assert resp.status_code == 200


@responses.activate
def test_blocked_host_raises_immediately():
    # Arrange
    responses.add(responses.GET, URL, body=requests.ConnectionError("proxy refused"))
    # Act / Assert
    with pytest.raises(DownloadError, match="connection failed"):
        request_with_retry(requests.Session(), URL, sleep=_no_sleep)


@responses.activate
def test_download_success(tmp_path):
    # Arrange
    responses.add(responses.GET, URL, body=b"abcdef", headers={"Content-Length": "6"})
    dest = tmp_path / "raw" / "file.csv"
    # Act
    result = download_file(URL, dest, session=requests.Session(), expected_size=6, progress=True)
    # Assert
    assert result.status == "downloaded" and result.ok
    assert dest.read_bytes() == b"abcdef"
    assert not dest.with_name("file.csv.part").exists()


def test_download_skips_existing(tmp_path):
    # Arrange
    dest = tmp_path / "file.csv"
    dest.write_bytes(b"abc")
    # Act
    result = download_file(URL, dest, expected_size=3)
    # Assert
    assert result.status == "skipped"


@responses.activate
def test_download_resumes_partial(tmp_path):
    # Arrange
    dest = tmp_path / "file.csv"
    dest.with_name("file.csv.part").write_bytes(b"abc")
    responses.add(responses.GET, URL, body=b"def", status=206)
    # Act
    result = download_file(URL, dest, session=requests.Session(), expected_size=6)
    # Assert
    assert result.status == "downloaded"
    assert dest.read_bytes() == b"abcdef"
    assert responses.calls[0].request.headers["Range"] == "bytes=3-"


@responses.activate
def test_download_restarts_when_server_ignores_range(tmp_path):
    # Arrange
    dest = tmp_path / "file.csv"
    dest.with_name("file.csv.part").write_bytes(b"zz")
    responses.add(responses.GET, URL, body=b"abcdef", status=200)
    # Act
    result = download_file(URL, dest, session=requests.Session())
    # Assert
    assert result.ok
    assert dest.read_bytes() == b"abcdef"


@responses.activate
def test_download_size_mismatch_and_blocked_host_reported(tmp_path):
    # Arrange
    responses.add(responses.GET, URL, body=b"abc")
    other = "https://blocked.test/x.csv"
    responses.add(responses.GET, other, body=requests.ConnectionError("blocked"))
    log_file = tmp_path / "logs" / "failed_downloads.tsv"
    # Act
    r1 = download_file(
        URL, tmp_path / "a.csv", session=requests.Session(), expected_size=10, failure_log=log_file
    )
    r2 = download_file(
        other, tmp_path / "b.csv", params={"station": "DTW"}, sleep=_no_sleep, failure_log=log_file
    )
    # Assert
    assert r1.status == "failed" and "size mismatch" in r1.error
    assert r2.status == "failed" and not r2.ok
    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2 and f"{other}?station=DTW" in lines[1]


def test_report_failure_without_log(caplog):
    # Arrange / Act
    report_failure(URL, net.Path("data/raw"), "boom")
    # Assert
    assert "DOWNLOAD FAILED" in caplog.text


def test_make_session_uses_ca_bundle_env(tmp_path, monkeypatch):
    # Arrange
    bundle = tmp_path / "ca.pem"
    bundle.write_text("x", encoding="utf-8")
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", str(bundle))
    # Act
    init_ssl()
    session = make_session("ua-test")
    # Assert
    assert session.verify == str(bundle)
    assert session.headers["User-Agent"] == "ua-test"
    assert session.trust_env is True


def test_init_ssl_first_call(monkeypatch):
    # Arrange
    monkeypatch.setattr(net, "_SSL_READY", False)
    calls = []
    import truststore

    monkeypatch.setattr(truststore, "inject_into_ssl", lambda: calls.append(1))
    # Act
    init_ssl()
    init_ssl()
    # Assert
    assert calls == [1]


@responses.activate
def test_check_hosts():
    # Arrange
    responses.add(responses.GET, "https://a.test/", status=206)
    responses.add(responses.GET, "https://b.test/", body=requests.ConnectionError("no"))
    responses.add(responses.GET, "https://c.test/", status=403)
    responses.add(responses.GET, "https://d.test/", status=404)
    # Act
    results = check_hosts(
        ["https://a.test/", "https://b.test/", "https://c.test/", "https://d.test/"]
    )
    # Assert
    assert results[0]["ok"] is True and results[0]["status"] == 206
    assert results[1]["ok"] is False and results[1]["status"] is None
    assert results[2]["ok"] is False
    assert results[3]["ok"] is True

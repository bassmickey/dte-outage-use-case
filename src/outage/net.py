"""HTTP helpers: system trust store, proxy-aware sessions, retries, resumable downloads.

Every downloader goes through this module so behavior is the same on Linux and on a corporate
Windows laptop behind a TLS-inspecting proxy:

* ``truststore.inject_into_ssl()`` makes Python use the OS certificate store.
* ``requests`` honors ``HTTPS_PROXY``, ``REQUESTS_CA_BUNDLE`` and ``SSL_CERT_FILE``.
* Failed hosts are logged with the exact URL and the folder the file belongs in, recorded in
  ``logs/failed_downloads.tsv``, and the caller moves on to the next item.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests

log = logging.getLogger(__name__)

RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
PROXY_DENIED = frozenset({403, 407})
_SSL_READY = False


class DownloadError(RuntimeError):
    """A request failed for good (blocked host, 4xx, or retries exhausted)."""

    def __init__(self, url: str, reason: str, status: int | None = None) -> None:
        super().__init__(f"{url}: {reason}")
        self.url = url
        self.reason = reason
        self.status = status


@dataclass
class DownloadResult:
    status: str  # "downloaded" | "skipped" | "failed"
    path: Path
    url: str
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.status in {"downloaded", "skipped"}


def init_ssl() -> None:
    """Use the operating system trust store for TLS (idempotent)."""
    global _SSL_READY
    if _SSL_READY:
        return
    import truststore

    truststore.inject_into_ssl()
    _SSL_READY = True


def make_session(user_agent: str = "outage-outlook/0.1 (research demo)") -> requests.Session:
    """A requests session that honors proxy and CA environment variables."""
    init_ssl()
    session = requests.Session()
    session.trust_env = True
    session.headers["User-Agent"] = user_agent
    bundle = os.environ.get("REQUESTS_CA_BUNDLE") or os.environ.get("SSL_CERT_FILE")
    if bundle and Path(bundle).is_file():
        session.verify = bundle
    return session


def request_with_retry(
    session: requests.Session,
    url: str,
    *,
    params: Mapping[str, Any] | Iterable[tuple[str, Any]] | None = None,
    headers: Mapping[str, str] | None = None,
    method: str = "GET",
    max_attempts: int = 6,
    backoff_base: float = 2.0,
    timeout: float = 60.0,
    stream: bool = False,
    sleep: Callable[[float], None] = time.sleep,
) -> requests.Response:
    """Send a request, retrying 429/5xx and timeouts with exponential backoff.

    Raises DownloadError on a non-retryable status, a connection/proxy error (blocked host),
    or after ``max_attempts`` failures.
    """
    last_reason = "no attempt made"
    last_status: int | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            resp = session.request(
                method, url, params=params, headers=headers, timeout=timeout, stream=stream
            )
        except requests.Timeout as exc:
            last_reason, last_status = f"timeout ({exc.__class__.__name__})", None
        except (requests.ConnectionError, requests.exceptions.ProxyError) as exc:
            raise DownloadError(url, f"connection failed (host blocked?): {exc}") from exc
        else:
            if resp.status_code < 400:
                return resp
            last_status = resp.status_code
            last_reason = f"HTTP {resp.status_code}"
            if resp.status_code not in RETRY_STATUSES:
                resp.close()
                raise DownloadError(url, last_reason, status=resp.status_code)
            resp.close()
        if attempt < max_attempts:
            delay = backoff_base * (2 ** (attempt - 1))
            log.warning(
                "%s: %s, retry %d/%d in %.0fs", url, last_reason, attempt, max_attempts, delay
            )
            sleep(delay)
    raise DownloadError(url, f"gave up after {max_attempts} attempts: {last_reason}", last_status)


def download_file(
    url: str,
    dest: Path,
    *,
    session: requests.Session | None = None,
    expected_size: int | None = None,
    params: Mapping[str, Any] | Iterable[tuple[str, Any]] | None = None,
    max_attempts: int = 6,
    backoff_base: float = 2.0,
    timeout: float = 60.0,
    chunk_size: int = 1 << 20,
    progress: bool = False,
    sleep: Callable[[float], None] = time.sleep,
    failure_log: Path | None = None,
) -> DownloadResult:
    """Stream ``url`` to ``dest`` with HTTP Range resume.

    * Skips if ``dest`` exists (and matches ``expected_size`` when given).
    * Writes to ``dest.part`` first; resumes a partial ``.part`` with a Range header.
    * Never raises for network problems: returns a failed DownloadResult and logs the URL.
    """
    dest = Path(dest)
    if dest.exists() and (expected_size is None or dest.stat().st_size == expected_size):
        return DownloadResult("skipped", dest, url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    own_session = session is None
    sess = session or make_session()
    try:
        offset = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={offset}-"} if offset else None
        resp = request_with_retry(
            sess,
            url,
            params=params,
            headers=headers,
            max_attempts=max_attempts,
            backoff_base=backoff_base,
            timeout=timeout,
            stream=True,
            sleep=sleep,
        )
        mode = "ab" if (offset and resp.status_code == 206) else "wb"
        total = _content_total(resp, offset if mode == "ab" else 0)
        bar = _progress_bar(dest.name, total, offset if mode == "ab" else 0, progress)
        try:
            with part.open(mode) as fh:
                for chunk in resp.iter_content(chunk_size=chunk_size):
                    if chunk:
                        fh.write(chunk)
                        if bar is not None:
                            bar.update(len(chunk))
        finally:
            resp.close()
            if bar is not None:
                bar.close()
        size = part.stat().st_size
        if expected_size is not None and size != expected_size:
            raise DownloadError(url, f"size mismatch: got {size}, expected {expected_size}")
        part.replace(dest)
        return DownloadResult("downloaded", dest, url)
    except (DownloadError, requests.RequestException, OSError) as exc:
        reason = exc.reason if isinstance(exc, DownloadError) else str(exc)
        full_url = requests.Request("GET", url, params=params).prepare().url or url
        report_failure(full_url, dest.parent, reason, failure_log)
        return DownloadResult("failed", dest, full_url, reason)
    finally:
        if own_session:
            sess.close()


def _content_total(resp: requests.Response, already: int) -> int | None:
    length = resp.headers.get("Content-Length")
    return int(length) + already if length and length.isdigit() else None


def _progress_bar(name: str, total: int | None, initial: int, enabled: bool):
    if not enabled:
        return None
    from tqdm import tqdm

    return tqdm(total=total, initial=initial, unit="B", unit_scale=True, desc=name)


def report_failure(url: str, folder: Path, reason: str, failure_log: Path | None = None) -> None:
    """Log a failed download with the exact URL and destination folder; append to a TSV log."""
    log.error("DOWNLOAD FAILED %s -> %s (%s). Continuing with the next item.", url, folder, reason)
    if failure_log is None:
        return
    failure_log.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    with failure_log.open("a", encoding="utf-8") as fh:
        fh.write(f"{stamp}\t{url}\t{folder}\t{reason}\n")


def check_hosts(
    urls: Iterable[str], session: requests.Session | None = None, timeout: float = 20.0
) -> list[dict[str, Any]]:
    """GET the first byte of each URL; return url, status code (or None) and ok flag.

    A host counts as reachable when it answers with any HTTP status except a proxy denial
    (403/407); a 404 on a bare host root still proves the host is allowed.
    """
    own = session is None
    sess = session or make_session()
    results: list[dict[str, Any]] = []
    try:
        for url in urls:
            try:
                resp = sess.get(url, headers={"Range": "bytes=0-0"}, timeout=timeout, stream=True)
                status = resp.status_code
                resp.close()
                results.append(
                    {"url": url, "status": status, "ok": status not in PROXY_DENIED, "error": ""}
                )
            except requests.RequestException as exc:
                results.append({"url": url, "status": None, "ok": False, "error": str(exc)[:200]})
    finally:
        if own:
            sess.close()
    return results

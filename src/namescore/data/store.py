"""Local store for downloaded sources and the tables built from them.

Layout under the data root (``$NAMESCORE_DATA_DIR``, else the platform's
user data directory)::

    downloads/<host>/<url path>     raw files exactly as fetched
    lock.json                       url -> {sha256, size} for every download
    built/<table path>.parquet      tables derived from downloads
    built/<table path>.parquet.json the fingerprint each table was built from

A download is fetched once. Its SHA-256 is recorded in ``lock.json`` and
checked against a pinned hash when the source declares one. A built table is
rebuilt only when its fingerprint (input hashes + the build step's version)
changes, so re-running a build is cheap.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import platformdirs

log = logging.getLogger("namescore")

# Census's Cloudflare edge rejects the default Python-urllib User-Agent.
_USER_AGENT = "Mozilla/5.0 (compatible; namescore)"
_RETRIES = 4


def default_root() -> Path:
    env = os.environ.get("NAMESCORE_DATA_DIR")
    if env:
        return Path(env).expanduser()
    return Path(platformdirs.user_data_dir("namescore"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(obj: Any) -> str:
    """Stable hash of a JSON-serializable description of a build's inputs."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


class HashMismatch(RuntimeError):
    pass


class DataStore:
    def __init__(self, root: str | Path | None = None):
        self.root = Path(root).expanduser() if root else default_root()
        self.downloads = self.root / "downloads"
        self.built = self.root / "built"
        self._lock_path = self.root / "lock.json"
        self._mutex = threading.Lock()
        self._lock: dict[str, dict] = {}
        if self._lock_path.exists():
            self._lock = json.loads(self._lock_path.read_text())

    # -- downloads ---------------------------------------------------------

    def download_path(self, url: str) -> Path:
        parsed = urlparse(url)
        rel = parsed.path.lstrip("/")
        if not rel or rel.endswith("/"):
            rel += "index.html"
        return self.downloads / parsed.netloc / rel

    def recorded_hash(self, url: str) -> str | None:
        entry = self._lock.get(url)
        return entry["sha256"] if entry else None

    def fetch(self, url: str, sha256: str | None = None) -> Path:
        """Return a local path for *url*, downloading it only if needed."""
        path = self.download_path(url)
        entry = self._lock.get(url)
        if path.exists() and entry and entry["size"] == path.stat().st_size:
            if sha256 and entry["sha256"] != sha256:
                raise HashMismatch(f"{url}: cached file has sha256 {entry['sha256']}, expected {sha256}")
            return path

        path.parent.mkdir(parents=True, exist_ok=True)
        digest, size = self._download(url, path)
        if sha256 and digest != sha256:
            path.unlink(missing_ok=True)
            raise HashMismatch(f"{url}: downloaded sha256 {digest}, expected {sha256}")
        with self._mutex:
            self._lock[url] = {"sha256": digest, "size": size, "fetched": time.strftime("%Y-%m-%dT%H:%M:%SZ")}
            self._save_lock()
        return path

    def _download(self, url: str, path: Path) -> tuple[str, int]:
        last_error: Exception | None = None
        for attempt in range(_RETRIES):
            # After a failure, a cache-busting param sidesteps an error page the
            # Census CDN may have cached for this URL. Census ignores the param.
            fetch_url = url if attempt == 0 else f"{url}?_={int(time.time() * 1000)}"
            req = urllib.request.Request(fetch_url, headers={"User-Agent": _USER_AGENT})
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:  # noqa: S310
                    ctype = resp.headers.get("Content-Type", "")
                    if "text/html" in ctype and not path.name.endswith((".html", ".htm")):
                        raise urllib.error.URLError(f"got an HTML page instead of a file ({ctype})")
                    h = hashlib.sha256()
                    size = 0
                    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".part-")
                    with os.fdopen(fd, "wb") as out:
                        for chunk in iter(lambda: resp.read(1 << 20), b""):
                            out.write(chunk)
                            h.update(chunk)
                            size += len(chunk)
                    os.replace(tmp, path)
                    log.debug("fetched %s (%d bytes)", url, size)
                    return h.hexdigest(), size
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    raise FileNotFoundError(url) from e
                last_error = e
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                last_error = e
            time.sleep(2**attempt)
        raise RuntimeError(f"failed to download {url}: {last_error}")

    def _save_lock(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self._lock_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._lock, indent=1, sort_keys=True))
        os.replace(tmp, self._lock_path)

    # -- built tables ------------------------------------------------------

    def built_path(self, *parts: str) -> Path:
        return self.built.joinpath(*parts)

    def is_fresh(self, path: Path, fp: str) -> bool:
        meta = path.with_name(path.name + ".json")
        if not (path.exists() and meta.exists()):
            return False
        return json.loads(meta.read_text()).get("fingerprint") == fp

    def mark_built(self, path: Path, fp: str, **info: Any) -> None:
        meta = path.with_name(path.name + ".json")
        meta.write_text(json.dumps({"fingerprint": fp, "built": time.strftime("%Y-%m-%dT%H:%M:%SZ"), **info}, indent=1))

    def built_fingerprint(self, path: Path) -> str | None:
        meta = path.with_name(path.name + ".json")
        if not meta.exists():
            return None
        return json.loads(meta.read_text()).get("fingerprint")

"""Polite, cached HTTP for the open-data connectors (ALFRED, Wikimedia, Ken French).

Every response body is cached under data/raw/<source>/ keyed by a hash of the URL, so reruns are offline and
reproducible.  Requests carry a project User-Agent with no personal information.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import requests

from marketpf.data.store import raw_dir

UA = "market-particle-filter/1.0 (research; https://github.com/RasmusCodes/market-particle-filter)"
_last: dict[str, float] = {}


def cached_get(url: str, source: str, min_interval: float = 0.5, refresh: bool = False, timeout: int = 90,
               suffix: str = ".bin", retries: int = 4) -> bytes:
    path: Path = raw_dir(source) / (hashlib.sha256(url.encode()).hexdigest()[:24] + suffix)
    if path.exists() and not refresh:
        return path.read_bytes()
    host = url.split("/")[2]
    for attempt in range(retries):
        wait = _last.get(host, 0) + min_interval - time.time()
        if wait > 0:
            time.sleep(wait)
        _last[host] = time.time()
        try:
            r = requests.get(url, headers={"User-Agent": UA, "Accept-Encoding": "gzip, deflate"}, timeout=timeout)
        except requests.RequestException:
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(min(60, 5 * 2 ** attempt))
            continue
        r.raise_for_status()
        path.write_bytes(r.content)
        return r.content
    raise RuntimeError(f"GET failed after {retries} attempts: {url}")

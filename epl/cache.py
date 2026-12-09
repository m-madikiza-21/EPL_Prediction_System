"""Disk-cached HTTP GET with throttling, retries and an optional request-budget hook.

Every network call in the project goes through `cached_get`, so free-tier limits are
protected by construction: a cache hit costs nothing.
"""
import hashlib
import json
import logging
import time
from dataclasses import dataclass
from typing import Callable

import requests

from config import RAW_DIR, USER_AGENT

log = logging.getLogger(__name__)
_last_call: dict[str, float] = {}


def is_json(text: str) -> bool:
    try:
        json.loads(text)
        return True
    except ValueError:
        return False


@dataclass
class Response:
    text: str
    from_cache: bool
    stale: bool = False

    def json(self):
        return json.loads(self.text)


def _cache_file(url: str, params: dict | None, kind: str):
    raw = url + "?" + json.dumps(params or {}, sort_keys=True, default=str)
    d = RAW_DIR / kind
    d.mkdir(parents=True, exist_ok=True)
    return d / (hashlib.sha1(raw.encode()).hexdigest()[:20] + ".txt")


def _decode(content: bytes) -> str:
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError:
        return content.decode("latin-1")


def cached_get(
    url: str,
    params: dict | None = None,
    headers: dict | None = None,
    ttl_hours: float | None = None,
    kind: str = "http",
    min_interval: float = 0.0,
    timeout: int = 30,
    retries: int = 3,
    on_network: Callable[[], None] | None = None,
    force: bool = False,
    validate: Callable[[str], bool] | None = None,
) -> Response:
    """ttl_hours=None means 'cache forever'. If the network fails but an old copy exists, it is
    returned with stale=True rather than crashing the whole pipeline.
    `validate(text)` must return True for a good body; bad bodies are never cached, and a
    previously cached bad body is ignored (so a poisoned cache heals itself)."""
    f = _cache_file(url, params, kind)
    if f.exists() and not force:
        age_h = (time.time() - f.stat().st_mtime) / 3600
        if ttl_hours is None or age_h < ttl_hours:
            cached = f.read_text(encoding="utf-8")
            if validate is None or validate(cached):
                return Response(cached, from_cache=True)
            log.warning("Ignoring invalid cached body for %s", url)

    if on_network:
        on_network()  # e.g. API budget check; may raise
    wait = min_interval - (time.time() - _last_call.get(kind, 0.0))
    if wait > 0:
        time.sleep(wait)

    hdrs = {"User-Agent": USER_AGENT, **(headers or {})}
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, headers=hdrs, timeout=timeout)
            _last_call[kind] = time.time()
            if r.status_code == 200:
                text = _decode(r.content)
                if validate is not None and not validate(text):
                    last_err = RuntimeError(
                        f"Invalid body from {r.url} (status 200, content-type "
                        f"{r.headers.get('content-type')}, {len(text)} chars): {text[:120]!r}")
                    time.sleep(2 ** attempt)
                    continue
                f.write_text(text, encoding="utf-8")
                return Response(text, from_cache=False)
            last_err = RuntimeError(f"HTTP {r.status_code} for {r.url}")
            if r.status_code in (400, 401, 403, 404):
                break  # retrying will not help
        except requests.RequestException as e:
            last_err = e
        time.sleep(2 ** attempt)

    if f.exists() and (validate is None or validate(f.read_text(encoding="utf-8"))):
        log.warning("Network failed (%s); using stale cache for %s", last_err, url)
        return Response(f.read_text(encoding="utf-8"), from_cache=True, stale=True)
    raise RuntimeError(f"Request failed: {last_err}")

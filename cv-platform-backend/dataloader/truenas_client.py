"""Minimal TrueNAS API client for remote filesystem discovery and file reads.

Two transports are supported:

* ``ws``   - JSON-RPC 2.0 over WebSocket at ``/api/current`` (TrueNAS 25.04+,
             the officially supported API going forward).
* ``rest`` - Legacy REST API at ``/api/v2.0`` (deprecated, but still present on
             many installs).

``transport="auto"`` tries WebSocket first and falls back to REST.

SECURITY: Always use HTTPS. TrueNAS 25.04+ automatically *revokes* an API key
that is used over plain HTTP.
"""

from __future__ import annotations

import itertools
import json
import os
import ssl
from dataclasses import dataclass, field
from typing import Any, Iterator
from urllib.parse import urlparse

import requests

try:
    import websocket  # websocket-client
except ImportError:  # pragma: no cover - optional dependency
    websocket = None


class TrueNASError(RuntimeError):
    pass


@dataclass
class RemoteEntry:
    """One file or directory reported by ``filesystem.listdir``."""

    path: str
    name: str
    type: str  # FILE | DIRECTORY | SYMLINK | OTHER
    size: int = 0
    raw: dict = field(default_factory=dict, repr=False)

    @property
    def is_dir(self) -> bool:
        return self.type == "DIRECTORY"

    @property
    def is_file(self) -> bool:
        return self.type == "FILE"


class TrueNASClient:
    def __init__(
        self,
        host: str | None = None,
        api_key: str | None = None,
        username: str | None = None,
        password: str | None = None,
        transport: str = "auto",
        verify_ssl: bool | None = None,
        timeout: float = 5.0,
    ) -> None:
        host = host or os.environ.get("TRUENAS_HOST", "")
        self.api_key = api_key or os.environ.get("TRUENAS_API_KEY", "")
        self.username = username or os.environ.get("TRUENAS_USERNAME", "")
        self.password = password or os.environ.get("TRUENAS_PASSWORD", "")

        if not host or (not self.api_key and not (self.username and self.password)):
            raise TrueNASError(
                "Must set TRUENAS_HOST and either TRUENAS_API_KEY or (TRUENAS_USERNAME and TRUENAS_PASSWORD)."
            )
        if "://" not in host:
            host = "https://" + host
        parsed = urlparse(host)
        if parsed.scheme != "https" and os.environ.get("TRUENAS_ALLOW_HTTP") != "1":
            raise TrueNASError(
                f"Refusing credentials over {parsed.scheme}://. TrueNAS requires "
                "https:// (or set TRUENAS_ALLOW_HTTP=1)."
            )
        self.base = f"{parsed.scheme}://{parsed.netloc}"
        self.timeout = timeout
        if verify_ssl is None:
            verify_ssl = os.environ.get("TRUENAS_VERIFY_SSL", "1") != "0"
        self.verify_ssl = verify_ssl

        import threading
        self._lock = threading.Lock()
        self._ids = itertools.count(1)
        self._ws = None
        self._session = requests.Session()
        if self.api_key:
            self._session.headers["Authorization"] = f"Bearer {self.api_key}"
        elif self.username and self.password:
            self._session.auth = (self.username, self.password)
        self._session.verify = verify_ssl

        self.transport = self._pick_transport(transport)

    # ------------------------------------------------------------------ setup
    def _pick_transport(self, transport: str) -> str:
        if transport in ("ws", "auto") and websocket is not None:
            try:
                self._connect_ws()
                return "ws"
            except Exception as exc:  # noqa: BLE001
                if transport == "ws":
                    raise TrueNASError(f"WebSocket connection failed: {exc}") from exc
        if transport in ("rest", "auto"):
            self._rest("GET", "system/version")  # validates auth + reachability
            return "rest"
        raise TrueNASError(f"No usable transport (requested {transport!r}).")

    def _connect_ws(self) -> None:
        ws_url = self.base.replace("https://", "wss://").replace("http://", "ws://")
        sslopt = {} if self.verify_ssl else {"cert_reqs": ssl.CERT_NONE}
        self._ws = websocket.create_connection(
            f"{ws_url}/api/current", timeout=self.timeout, sslopt=sslopt
        )
        if self.api_key:
            success = self._ws_call("auth.login_with_api_key", [self.api_key], retry=False)
        else:
            success = self._ws_call("auth.login", [self.username, self.password], retry=False)
        if not success:
            raise TrueNASError("Authentication rejected by TrueNAS.")

    def close(self) -> None:
        with self._lock:
            if self._ws is not None:
                try:
                    self._ws.close()
                except Exception:
                    pass
                self._ws = None
            self._session.close()

    def __enter__(self) -> "TrueNASClient":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # -------------------------------------------------------------- transport
    def _ws_call(self, method: str, params: list, retry: bool = True) -> Any:
        try:
            with self._lock:
                msg_id = next(self._ids)
                self._ws.send(
                    json.dumps({"jsonrpc": "2.0", "id": msg_id, "method": method, "params": params})
                )
                while True:
                    reply = json.loads(self._ws.recv())
                    if reply.get("id") != msg_id:
                        continue  # skip notifications / unrelated messages
                    if "error" in reply:
                        raise TrueNASError(f"{method}: {reply['error']}")
                    return reply.get("result")
        except Exception as exc:
            if retry and method not in ("auth.login", "auth.login_with_api_key"):
                with self._lock:
                    self._ws = None
                self._connect_ws()
                return self._ws_call(method, params, retry=False)
            raise exc

    def _rest(self, verb: str, endpoint: str, body: Any = None) -> Any:
        r = self._session.request(
            verb, f"{self.base}/api/v2.0/{endpoint}", json=body, timeout=self.timeout
        )
        if r.status_code >= 400:
            raise TrueNASError(f"REST {endpoint} -> {r.status_code}: {r.text[:300]}")
        return r.json() if r.content else None

    def call(self, method: str, *params: Any) -> Any:
        """Call any TrueNAS API method, e.g. ``call("pool.dataset.query")``."""
        if self.transport == "ws":
            return self._ws_call(method, list(params))
        # REST mapping for the handful of methods this project uses.
        if method == "filesystem.listdir":
            path, filters, options = (list(params) + [[], {}])[:3]
            return self._rest(
                "POST",
                "filesystem/listdir",
                {"path": path, "query-filters": filters, "query-options": options},
            )
        if method == "pool.dataset.query":
            return self._rest("GET", "pool/dataset")
        if method == "core.download":
            m, args, filename = params[:3]
            return self._rest(
                "POST", "core/download", {"method": m, "args": args, "filename": filename}
            )
        if method == "system.info":
            return self._rest("GET", "system/info")
        raise TrueNASError(f"Method {method!r} not mapped for REST transport.")

    # ------------------------------------------------------------- filesystem
    def datasets(self) -> list[dict]:
        """Return ZFS datasets with their mountpoints (good starting points)."""
        out = []
        for ds in self.call("pool.dataset.query") or []:
            out.append(
                {
                    "name": ds.get("name"),
                    "mountpoint": ds.get("mountpoint"),
                    "used": (ds.get("used") or {}).get("parsed"),
                    "type": ds.get("type"),
                }
            )
        return out

    def listdir(self, path: str) -> list[RemoteEntry]:
        rows = self.call("filesystem.listdir", path, [], {}) or []
        return [
            RemoteEntry(
                path=row.get("path", f"{path.rstrip('/')}/{row.get('name')}"),
                name=row.get("name", ""),
                type=row.get("type", "OTHER"),
                size=int(row.get("size") or 0),
                raw=row,
            )
            for row in rows
        ]

    def walk(
        self, root: str, max_depth: int | None = None, skip_hidden: bool = True
    ) -> Iterator[tuple[RemoteEntry, int]]:
        """Breadth-first walk yielding ``(entry, depth)`` for every entry."""
        queue: list[tuple[str, int]] = [(root, 0)]
        while queue:
            path, depth = queue.pop(0)
            try:
                entries = self.listdir(path)
            except TrueNASError as exc:
                print(f"[warn] cannot list {path}: {exc}")
                continue
            for e in sorted(entries, key=lambda x: (not x.is_dir, x.name)):
                if skip_hidden and e.name.startswith("."):
                    continue
                yield e, depth
                if e.is_dir and (max_depth is None or depth + 1 < max_depth):
                    queue.append((e.path, depth + 1))

    def read_bytes(self, path: str) -> bytes:
        """Download a single file via ``core.download`` + ``filesystem.get``."""
        filename = path.rsplit("/", 1)[-1]
        _job_id, url = self.call("core.download", "filesystem.get", [path], filename)
        r = self._session.get(f"{self.base}{url}", timeout=self.timeout)
        r.raise_for_status()
        return r.content

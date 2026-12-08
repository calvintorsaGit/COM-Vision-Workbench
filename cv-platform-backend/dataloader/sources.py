"""File sources: one interface for local folders and the remote TrueNAS.

Everything downstream (explorer, PyTorch datasets) only talks to a ``Source``,
so you can prototype on local synthetic data and switch to the NAS later by
changing one line.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Protocol


@dataclass
class Entry:
    path: str  # absolute path in the source's namespace (POSIX style)
    name: str
    is_dir: bool
    size: int
    depth: int


class Source(Protocol):
    root: str

    def walk(self, max_depth: int | None = None) -> Iterator[Entry]: ...
    def read_bytes(self, path: str) -> bytes: ...


class LocalSource:
    """A folder on disk, e.g. synthetic data or an SMB share mapped as ``Z:\\``."""

    def __init__(self, root: str | os.PathLike) -> None:
        self.root = Path(root).resolve().as_posix()

    def walk(self, max_depth: int | None = None) -> Iterator[Entry]:
        root = Path(self.root)
        for dirpath, dirnames, filenames in os.walk(root):
            rel_depth = len(Path(dirpath).relative_to(root).parts)
            dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
            if max_depth is not None and rel_depth + 1 >= max_depth:
                keep_dirs, dirnames[:] = list(dirnames), []
            else:
                keep_dirs = dirnames
            for d in keep_dirs:
                p = Path(dirpath, d)
                yield Entry(p.as_posix(), d, True, 0, rel_depth)
            for f in sorted(filenames):
                if f.startswith("."):
                    continue
                p = Path(dirpath, f)
                yield Entry(p.as_posix(), f, False, p.stat().st_size, rel_depth)

    def read_bytes(self, path: str) -> bytes:
        return Path(path).read_bytes()


class TrueNASSource:
    """A path on the TrueNAS (e.g. ``/mnt/tank/synthetic``) accessed via API."""

    def __init__(self, root: str, client=None, cache_dir: str | None = ".nas_cache") -> None:
        from .truenas_client import TrueNASClient

        self.root = root.rstrip("/") or "/"
        self.client = client or TrueNASClient()
        self.cache_dir = Path(cache_dir) if cache_dir else None

    def walk(self, max_depth: int | None = None) -> Iterator[Entry]:
        for e, depth in self.client.walk(self.root, max_depth=max_depth):
            yield Entry(e.path, e.name, e.is_dir, e.size, depth)

    def read_bytes(self, path: str) -> bytes:
        # Simple on-disk cache so repeated epochs don't re-download.
        if self.cache_dir is not None:
            local = self.cache_dir / path.lstrip("/")
            if local.exists():
                return local.read_bytes()
            data = self.client.read_bytes(path)
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_bytes(data)
            return data
        return self.client.read_bytes(path)


def make_source(spec: str) -> Source:
    """``nas:/mnt/tank/data`` -> TrueNASSource, anything else -> LocalSource."""
    if spec.startswith("nas:"):
        return TrueNASSource(spec[4:])
    return LocalSource(spec)

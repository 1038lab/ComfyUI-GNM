from __future__ import annotations

import collections
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from .schema import GNMData, load_gnm_data, save_gnm_data

_MEM_MAX_ITEMS = 16
_DISK_MAX_BYTES = 2 * 1024 * 1024 * 1024


def get_cache_dir(cache_root: str | Path | None = None) -> Path:
    if cache_root is not None:
        return Path(cache_root)
    return Path(__file__).resolve().parents[3] / "user" / "gnm_cache"


def make_cache_key(prefix: str, params: dict[str, Any]) -> str:
    raw = json.dumps(params, sort_keys=True, default=str).encode("utf-8")
    return f"{prefix}_{hashlib.blake2b(raw, digest_size=12).hexdigest()}"


class GNMCache:
    def __init__(self, cache_root: str | Path | None = None, max_bytes: int = _DISK_MAX_BYTES):
        self.root = get_cache_dir(cache_root)
        self.max_bytes = max_bytes
        self._mem: collections.OrderedDict[str, GNMData] = collections.OrderedDict()

    def get(self, key: str, mode: str = "memory") -> GNMData | None:
        if mode == "off":
            return None
        if key in self._mem:
            self._mem.move_to_end(key)
            return self._mem[key]
        if mode == "disk":
            p = self.root / f"{key}.gnm.npz"
            if p.exists():
                try:
                    data = load_gnm_data(p)
                    os.utime(p, None)
                    self._put_mem(key, data)
                    return data
                except Exception:
                    p.unlink(missing_ok=True)
        return None

    def put(self, key: str, data: GNMData, mode: str = "memory") -> None:
        if mode == "off":
            return
        self._put_mem(key, data)
        if mode == "disk":
            self.root.mkdir(parents=True, exist_ok=True)
            save_gnm_data(data, self.root / f"{key}.gnm.npz")
            self._trim_disk()

    def clear_memory(self) -> None:
        self._mem.clear()

    def _put_mem(self, key: str, data: GNMData) -> None:
        self._mem[key] = data
        self._mem.move_to_end(key)
        while len(self._mem) > _MEM_MAX_ITEMS:
            self._mem.popitem(last=False)

    def _trim_disk(self) -> None:
        if not self.root.exists():
            return
        entries = sorted(((p, p.stat()) for p in self.root.glob("*.gnm.npz")), key=lambda x: x[1].st_mtime)
        total = sum(st.st_size for _, st in entries)
        for p, st in entries:
            if total <= self.max_bytes:
                break
            try:
                p.unlink()
                total -= st.st_size
            except OSError:
                pass


GLOBAL_CACHE = GNMCache()

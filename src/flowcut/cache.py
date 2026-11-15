"""Stage caches are keyed, not just "does the file exist".

Reusing a 90-second transcript for a 6-minute video is a silent correctness bug,
so every cached stage records the settings that produced it.
"""
from __future__ import annotations

import json
from pathlib import Path

CACHE_VERSION = 3


def meta(**kwargs) -> dict:
    data = {"cache_version": CACHE_VERSION}
    data.update(kwargs)
    return {"_meta": data}


def fresh(path: str | Path, **expected) -> bool:
    path = Path(path)
    if not path.exists():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    got = data.get("_meta") or {}
    want = {"cache_version": CACHE_VERSION, **expected}
    return all(got.get(k) == v for k, v in want.items())

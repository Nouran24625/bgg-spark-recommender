"""Small shared helpers: a timing context manager and directory size."""

from __future__ import annotations

import time
from contextlib import contextmanager
from pathlib import Path

TIMINGS: dict[str, float] = {}


@contextmanager
def timed(name: str):
    """Time a block, store it in TIMINGS and print it."""
    t = time.time()
    yield
    TIMINGS[name] = time.time() - t
    print(f"[{name}] {TIMINGS[name]:.1f}s")


def dir_size(p) -> int:
    """Total bytes of all files under a directory (or of one file)."""
    p = Path(p)
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())

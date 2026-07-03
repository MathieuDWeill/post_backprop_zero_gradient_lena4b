from __future__ import annotations
import os, time, resource
from contextlib import contextmanager

try:
    import torch
except Exception:
    torch = None


def memory_snapshot() -> dict:
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out = {"max_rss_mb": rss_kb / 1024.0}
    if torch is not None and torch.cuda.is_available():
        out["cuda_max_allocated_mb"] = torch.cuda.max_memory_allocated() / 1024**2
        out["cuda_reserved_mb"] = torch.cuda.memory_reserved() / 1024**2
    return out

@contextmanager
def timer(name: str):
    t0 = time.time()
    yield
    print({"phase": name, "seconds": round(time.time() - t0, 3), **memory_snapshot()})

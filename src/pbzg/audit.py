"""Audit helpers for a zero-gradient Kaggle artifact.

The functions in this file are deliberately simple and import-only safe. They
check runtime flags, parameter counts, determinism, and memory logs without
using any graph-differentiation functionality.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def runtime_snapshot() -> dict[str, Any]:
    gpu = None
    if torch.cuda.is_available():
        gpu = {
            "name": torch.cuda.get_device_name(0),
            "max_memory_allocated": int(torch.cuda.max_memory_allocated()),
            "max_memory_reserved": int(torch.cuda.max_memory_reserved()),
        }
    return {
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu": gpu,
        "pid": os.getpid(),
    }


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def assert_official_shape(model: Any, minimum: int = 4_000_000_000) -> None:
    count = int(model.trainable_parameter_count)
    if count < minimum:
        raise AssertionError(f"trainable_parameter_count={count} is below {minimum}")


def compact_model_card(model: Any, cfg: Any, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    card = {
        "name": "LENA-4B",
        "trainable_parameter_count": int(model.trainable_parameter_count),
        "zero_base_random_seed": int(getattr(cfg, "seed", -1)),
        "context": int(getattr(cfg, "context", -1)),
        "channels": int(getattr(cfg, "channels", -1)),
        "slots": int(getattr(model, "slots", -1)),
        "local_rule": "sparse contrastive local energy update",
        "uses_global_error_signal": False,
        "uses_pretrained_weights": False,
    }
    if extra:
        card.update(extra)
    return card

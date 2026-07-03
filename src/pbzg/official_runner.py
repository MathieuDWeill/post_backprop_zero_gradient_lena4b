"""One command official runner for Kaggle.

This script keeps the public notebook thin: it can import and call `run_official`
to execute determinism setup, model init, training, memory math, certificate,
and benchmark placeholders/hooks in one transparent location.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .lena4b import LenaConfig, Lena4B, set_determinism, demo_text
from .memory_math import estimate_memory_dict
from .parameter_certificate import certify_memmap, write_certificate


def run_official(dev: bool = True, max_steps: int = 4096, out_dir: str = "run_artifacts") -> dict:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    cfg = LenaConfig()
    set_determinism(cfg.seed)
    t0 = time.time()
    model = Lena4B(cfg, dev=dev)
    init_seconds = time.time() - t0
    tokens = model.tokenizer.encode(demo_text())
    train = model.train_tokens(tokens, max_steps=max_steps)
    generated = model.generate("<|user|>Explain the learning rule in one sentence.<|assistant|>", 120)
    cert = certify_memmap(model.path, model.trainable_parameter_count, cfg.seed)
    write_certificate(cert, Path(out_dir) / "parameter_certificate.json")
    report = {
        "mode": "DEV_SMOKE" if dev else "OFFICIAL_4B",
        "trainable_parameter_count": model.trainable_parameter_count,
        "init_seconds": init_seconds,
        "training": train,
        "memory_estimate": estimate_memory_dict(model.trainable_parameter_count),
        "generated_sample": generated,
        "parameter_certificate": cert.__dict__,
    }
    Path(out_dir, "run_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_official(dev=True), indent=2))

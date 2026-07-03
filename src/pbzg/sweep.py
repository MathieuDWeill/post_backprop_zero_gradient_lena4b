"""Small ablation harness for local-rule hyperparameters."""
from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

from pbzg.benchmark_eval import run_all
from pbzg.lena4b import Lena4B, LenaConfig, demo_text, set_determinism


def run_dev_sweep(out: str = "reports/dev_sweep.json", steps: int = 1536) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    grid = {
        "context": [8, 16, 32],
        "channels": [4, 8, 16],
        "local_step": [1, 2, 3],
    }
    for context, channels, local_step in itertools.product(grid["context"], grid["channels"], grid["local_step"]):
        cfg = LenaConfig(context=context, channels=channels, local_step=local_step, dev_slots=2_000_000)
        set_determinism(cfg.seed)
        model = Lena4B(cfg, dev=True)
        text = demo_text()
        train = model.train_tokens(model.tokenizer.encode(text), max_steps=steps)
        evals = run_all(model, text)
        row = {"context": context, "channels": channels, "local_step": local_step, "train": train, "eval": evals}
        rows.append(row)
        print(json.dumps(row, sort_keys=True))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


if __name__ == "__main__":
    run_dev_sweep()

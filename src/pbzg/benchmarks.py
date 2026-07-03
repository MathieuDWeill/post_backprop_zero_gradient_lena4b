"""Benchmark harness skeleton.

The official Kaggle notebook should replace lightweight smoke tests with the
full public evaluation datasets when attached as Kaggle inputs.
"""
from __future__ import annotations
import math
import numpy as np


def pseudo_wikitext_ppl(model, texts) -> float:
    vals = []
    for text in texts[:16]:
        ids = model.tokenizer.encode(text)
        for i in range(1, min(len(ids), 512)):
            ctx = ids[max(0, i-model.cfg.context):i]
            score = model.energy_score(ctx, int(ids[i]))
            vals.append(max(1.0, math.exp(-score / max(1, model.cfg.channels))))
    return float(np.mean(vals) if vals else 999.0)


def run_smoke_benchmarks(model) -> dict:
    prompts = [
        "<|user|>Explain efficient learning.<|assistant|>",
        "<|user|>What is a local update?<|assistant|>",
    ]
    generations = [model.generate(p, 80) for p in prompts]
    return {
        "smoke_wikitext_like_ppl": pseudo_wikitext_ppl(model, generations),
        "hellaswag_zero_shot": None,
        "piqa_zero_shot": None,
        "mt_bench_proxy": None,
        "generations": generations,
    }

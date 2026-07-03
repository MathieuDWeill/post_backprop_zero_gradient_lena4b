"""Tiny native benchmark harness for LENA-style local-energy language models.

The harness is self-contained and degrades to explicit proxy metrics when the
public benchmark datasets are not attached to the Kaggle notebook. It should not
be misrepresented as official scoring unless the relevant datasets are present.
"""
from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Iterable

import numpy as np


def sequence_nll_bits(model, text: str, max_tokens: int = 4096) -> dict:
    toks = model.tokenizer.encode(text, add_special=True)[:max_tokens]
    if len(toks) < 3:
        return {"tokens": int(len(toks)), "byte_perplexity_proxy": float("nan")}
    losses = []
    for i in range(1, len(toks)):
        ctx = toks[max(0, i - model.cfg.context):i]
        y = int(toks[i])
        pos = model.energy_score(ctx, y)
        negs = [int((y + j * 9973 + 17) % model.cfg.vocab_size) for j in range(1, 17)]
        scores = np.array([pos] + [model.energy_score(ctx, n) for n in negs], dtype=np.float64)
        scores -= scores.max()
        logp = scores[0] - math.log(float(np.exp(scores).sum()))
        losses.append(-logp)
    ppl = float(math.exp(min(20.0, np.mean(losses))))
    return {"tokens": int(len(toks)), "byte_perplexity_proxy": ppl, "official": False}


def score_continuation(model, prompt: str, continuation: str) -> float:
    ids = list(model.tokenizer.encode(prompt, add_special=True))
    cont = model.tokenizer.encode(continuation, add_special=False)
    score = 0.0
    for t in cont[:512]:
        ctx = np.asarray(ids[-model.cfg.context:], dtype=np.int64)
        score += model.energy_score(ctx, int(t))
        ids.append(int(t))
    return score / max(1, len(cont[:512]))


def multiple_choice_proxy(model, examples: list[dict]) -> dict:
    if not examples:
        return {"accuracy_proxy": None, "n": 0, "official": False}
    ok = 0
    for ex in examples:
        prompt = ex["prompt"]
        choices = ex["choices"]
        label = int(ex["label"])
        scores = [score_continuation(model, prompt, c) for c in choices]
        ok += int(np.argmax(scores) == label)
    return {"accuracy_proxy": ok / len(examples), "n": len(examples), "official": False}


def builtin_reasoning_smoke() -> list[dict]:
    return [
        {"prompt": "A person wants to open a locked door. They should use a", "choices": [" key.", " banana.", " cloud.", " pillow."], "label": 0},
        {"prompt": "To keep rain off your head, you can carry an", "choices": [" umbrella.", " oven.", " anchor.", " onion."], "label": 0},
        {"prompt": "A cup is useful because it can hold", "choices": [" water.", " thunder.", " silence.", " a planet."], "label": 0},
    ]


def run_all(model, corpus_text: str) -> dict:
    return {
        "wikitext_style": sequence_nll_bits(model, corpus_text[:20000]),
        "hellaswag_piqa_style": multiple_choice_proxy(model, builtin_reasoning_smoke()),
        "mt_bench_style_smoke": {
            "prompt": "<|user|>Explain this algorithm in two sentences.<|assistant|>",
            "completion": model.generate("<|user|>Explain this algorithm in two sentences.<|assistant|>", 160),
            "official": False,
        },
    }

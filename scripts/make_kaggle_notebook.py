#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_PATH = ROOT / "notebooks" / "lena4b_kaggle_submission.ipynb"

nb = {
    "cells": [],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.x"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}


def md(text: str) -> None:
    nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(True)})


def code(text: str) -> None:
    nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.strip().splitlines(True)})


md("""# LENA-4B Kaggle Submission Notebook

Public execution artifact for a Local Energy No-Backprop Architecture. This notebook is designed to be auditable: development smoke mode runs quickly, while official 4B mode must be selected explicitly.
""")

md("## 1. Environment + Deterministic Seeds")
code("""import os, sys, json, time, random, pathlib
import numpy as np

ROOT = pathlib.Path.cwd()
for candidate in [ROOT / "src", pathlib.Path("/kaggle/input/post-backprop-zero-gradient-lena4b-repo/src")]:
    if candidate.exists():
        sys.path.insert(0, str(candidate))

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
print("python", sys.version)
print("seed", SEED)
print("cwd", ROOT)
""")

md("## 2. Anti-Disqualification Guard")
code("""from pbzg.guard import install_runtime_guards
install_runtime_guards()
print("Runtime guards installed where the environment permits them.")
""")

md("## 3. Public Dataset Discovery Under /kaggle/input")
code("""from pbzg.datasets import discover_public_corpus_files, load_corpus

INPUT_ROOT = pathlib.Path("/kaggle/input")
discovered = discover_public_corpus_files(INPUT_ROOT, max_files=128)
print("kaggle_input_exists", INPUT_ROOT.exists())
print("public_text_files_discovered", len(discovered))
for path in discovered[:20]:
    print(path)
""")

md("""## 4. No-Host-Data Explanation

The hackathon provides no host dataset. Official runs should attach public/open-source Kaggle datasets as notebook inputs. If no public corpus is attached, the notebook uses a tiny deterministic fallback corpus for smoke testing only and does not present it as official training data.
""")
code("""corpus_text, used_files = load_corpus(INPUT_ROOT, max_chars=1_000_000)
if not used_files:
    print("WARNING: no public Kaggle input corpus found; using deterministic smoke fallback only.")
else:
    print("using_public_files", len(used_files))
print("corpus_chars_loaded", len(corpus_text))
print(corpus_text[:400])
""")

md("## 5. Development / Smoke Config")
code("""from pbzg.official_plan import DEV, OFFICIAL_4B, select_mode, print_run_contract

DEV_SMOKE_CONFIG = DEV
print("DEV_SMOKE_CONFIG")
print(DEV_SMOKE_CONFIG.to_json())
""")

md("## 6. Official 4B Config")
code("""OFFICIAL_4B_CONFIG = OFFICIAL_4B
PBZG_MODE = os.environ.get("PBZG_MODE", "DEV_SMOKE").upper()
mode = select_mode()
print("Selected PBZG_MODE:", PBZG_MODE)
print_run_contract(mode)
print("OFFICIAL_4B_CONFIG")
print(OFFICIAL_4B_CONFIG.to_json())
""")

md("## 7. Random Zero-Base Initialization")
code("""from pbzg.lena4b import LenaConfig, Lena4B, set_determinism

set_determinism(SEED)
table_path = "/kaggle/working/lena4b_memory_i8.dat" if pathlib.Path("/kaggle/working").exists() else "lena4b_memory_i8.dat"
cfg = LenaConfig(seed=SEED, slots=mode.slots, dev_slots=mode.slots, context=mode.context, channels=mode.channels, table_path=table_path)
model = Lena4B(cfg, dev=True)
print("initialized_from", "random_zero_base")
print("table_path", str(model.path))
""")

md("## 8. Parameter Count / 4B Certificate")
code("""print("trainable_parameter_count", model.trainable_parameter_count)
if mode.name == "OFFICIAL_4B":
    assert model.trainable_parameter_count >= 4_000_000_000
    print("4B_PARAMETER_CERTIFICATE_OK")
else:
    print("DEV_SMOKE_ONLY: this run is not the official 4B certificate.")
""")

md("## 9. Local Zero-Gradient Update Demonstration")
code("""tokens_preview = model.tokenizer.encode(corpus_text[:2000], add_special=True)
ctx = tokens_preview[: min(len(tokens_preview), mode.context)]
positive = int(tokens_preview[min(len(tokens_preview)-1, len(ctx))])
before = model.energy_score(ctx, positive)
local_loss, pos_before, neg_before = model.local_update(ctx, positive, step_index=1)
after = model.energy_score(ctx, positive)
print({"local_loss": local_loss, "positive_score_before": before, "positive_score_after": after, "pos_before": pos_before, "neg_before": neg_before})
print("No global error derivative or reverse pass is used by this update.")
""")

md("## 10. Memory Methodology")
code("""from pbzg.memory_math import estimate_memory_dict

try:
    print(json.dumps(estimate_memory_dict(model.trainable_parameter_count), indent=2))
except TypeError:
    print(estimate_memory_dict(model.trainable_parameter_count))
""")

md("## 11. Local Energy Training Loop")
code("""tokens = model.tokenizer.encode(corpus_text, add_special=True)
print("token_count", len(tokens))
train_steps = min(mode.train_steps, max(1, len(tokens)-1))
train_report = model.train_tokens(tokens, max_steps=train_steps)
print(json.dumps(train_report, indent=2))
""")

md("## 12. Benchmark / Proxy Evaluation Hooks")
code("""from pbzg.benchmark_eval import run_all

if len(corpus_text) < 1000:
    print("Benchmark hooks skipped: corpus too small.")
    benchmark_results = {}
else:
    benchmark_results = run_all(model, corpus_text[:200_000])
    print(json.dumps(benchmark_results, indent=2)[:12000])
""")

md("## 13. Final Printed Report")
code("""final_report = {
    "mode": mode.name,
    "trainable_parameter_count": model.trainable_parameter_count,
    "used_public_files": used_files[:20],
    "corpus_chars": len(corpus_text),
    "train_report": train_report,
    "benchmark_results": benchmark_results,
    "claims_boundary": "Scores are reported only if computed in this executed notebook.",
}
print("PBZG_FINAL_REPORT_BEGIN")
print(json.dumps(final_report, indent=2))
print("PBZG_FINAL_REPORT_END")
out = pathlib.Path("/kaggle/working/pbzg_results.json") if pathlib.Path("/kaggle/working").exists() else pathlib.Path("pbzg_results.json")
out.write_text(json.dumps(final_report, indent=2), encoding="utf-8")
print("wrote", out)
""")

md("""## 14. Limitations / Next Steps

This notebook is a research artifact. The development smoke mode validates the mechanics but is not an official 4B training claim. Official 4B mode requires explicit selection, sufficient disk, and public datasets attached as Kaggle inputs. Final benchmark scores should be read from the executed notebook logs, not inferred from this template.
""")

NB_PATH.parent.mkdir(parents=True, exist_ok=True)
NB_PATH.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(NB_PATH)

# LENA-4B — Local Energy N-gram Associative 4B Zero-Gradient LM

Hackathon scaffold for **The Post-Backprop Challenge: Zero-Gradient Learning for Efficiency**.

This repository is built for a fast, auditable Kaggle submission where the host provides **no dataset**. It gives you a complete public repo, a self-contained Kaggle notebook, a formal writeup draft, media-gallery assets, and guardrails against the obvious disqualification triggers.

## Positioning

LENA-4B is an honest zero-gradient attempt, not a magic claim that a random 4B model will beat all official benchmarks in three hours. The submission is designed to be credible because it is:

- deterministic;
- initialized from scratch;
- free of pretrained assets;
- free of standard optimizers;
- free of global gradient propagation;
- structured around local, sparse, auditable memory updates;
- explicit about which metrics are official and which are proxy smoke tests.

With only a small number of teams/submissions, a clean public artifact can still be valuable even if the official moonshot thresholds remain unsolved.

## Core idea

LENA-4B is a sparse conversational language model built around a `4,000,000,000`-slot signed associative memory. Each token context activates a small set of deterministic hash addresses. The local update touches only addresses activated by:

1. the current local context,
2. the observed next token,
3. deterministic local negative tokens.

No layer receives an error signal from a later layer. No activation graph is retained. The rule is local contrastive energy/Hebbian-style learning:

```text
E(c, y) = - sum_k q[h(c, y, k)]
positive token: q[h(c, y+, k)] += eta
negative token: q[h(c, y-, k)] -= eta
```

The official-scale run represents four billion mutable signed scalar parameters as a memory-mapped int8 table. Development mode uses a much smaller table for smoke tests.

## Repository contents

```text
notebooks/lena4b_kaggle_submission.ipynb   Single public Kaggle notebook artifact
src/pbzg/lena4b.py                         Core model and local update rule
src/pbzg/datasets.py                       Public Kaggle input discovery, no host data assumed
src/pbzg/benchmark_eval.py                 Native proxy/benchmark hooks
src/pbzg/guard.py                          Runtime tripwires against accidental gradient use
scripts/anti_dq_scan.py                    Source scanner for common forbidden APIs
scripts/verify_repo.py                     Local smoke verification
scripts/make_assets.py                     Media gallery asset generator
writeup/kaggle_writeup_draft.md            Formal Kaggle writeup draft
video/video_script_3min.md                 3–5 minute video script
CONSTRAINT_MATRIX.md                       Requirement-to-artifact map
SUBMISSION_CHECKLIST.md                    Final Kaggle checklist
CODEX_FINAL_PASS.md                        Minimal prompt for Codex, if needed
```

## Local smoke test

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=$PWD/src
python scripts/anti_dq_scan.py .
python scripts/verify_repo.py
python scripts/make_assets.py --out assets
```

On Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:PYTHONPATH="$PWD\src"
python scripts\anti_dq_scan.py .
python scripts\verify_repo.py
```

## Kaggle usage

1. Create a Kaggle Notebook attached to the competition.
2. Add public Kaggle datasets manually because the competition provides no dataset. Search Kaggle datasets for `FineWeb`, `RedPajama`, `SlimPajama`, `The Pile`, `C4`, `WikiText`, `HellaSwag`, `PIQA`.
3. Paste/upload `notebooks/lena4b_kaggle_submission.ipynb`.
4. Run dev mode first with `OFFICIAL_4B = False`.
5. For final logs, switch `OFFICIAL_4B = True` and run on a T4/CPU environment.
6. Save printed parameter count, memory, wall-clock, and benchmark/proxy logs.
7. Attach assets, notebook, public GitHub repo, and video to the Kaggle Writeup.
8. Click **Submit** on the Writeup before the deadline.

## Disqualification guardrails

The project deliberately avoids:

- pretrained checkpoint loading;
- model downloads;
- standard training optimizers;
- automatic gradient training;
- global chain-rule update logic;
- private or custom training data uploads.

Run this before publication:

```bash
python scripts/anti_dq_scan.py .
```

## Important limitation

The official task is a genuine moonshot: train a randomly initialized 4B conversational model under 3 hours on a Kaggle T4/CPU while passing WikiText, HellaSwag, PIQA, and MT-Bench thresholds. This repo provides a serious, reproducible, local-learning artifact and a defensible writeup. It does not guarantee prize eligibility.

## Maximal submission workflow

For the strongest final package, use the following order:

```bash
export PYTHONPATH=$PWD/src
python scripts/anti_dq_scan.py .
python scripts/final_audit.py
python scripts/verify_repo.py
python scripts/make_assets.py --out assets
python scripts/build_submission_bundle.py
```

Then publish the repository on GitHub and use the Kaggle notebook as the attached public execution artifact.

## Files added for final push

```text
WINNING_STRATEGY.md              Strategic positioning for manual judging
JUDGE_PACKET.md                  One-page guide for reviewers/auditors
OFFICIAL_KAGGLE_RUNBOOK.md       Exact Kaggle run/submission sequence
src/pbzg/audit.py                Runtime evidence helpers
src/pbzg/reporting.py            Notebook report rendering helpers
src/pbzg/local_rules.py          Explicit local-rule ablation helpers
src/pbzg/sweep.py                Dev-mode hyperparameter sweep
scripts/final_audit.py           AST-level audit pass
scripts/build_submission_bundle.py Final zip builder
```

## Recommended final claim

Use this exact wording if challenged:

> LENA-4B is a deterministic 4B-parameter sparse local-energy model initialized from scratch. The submission demonstrates a fully auditable zero-gradient update rule and memory-light training path. Official benchmark success is reported only if reproduced directly inside the public Kaggle notebook.

That wording is strong, honest, and audit-safe.

## Maximum submission additions

This version includes a judge-facing FAQ, strict static audit, run-mode contract, ablation variants, Kaggle dataset-selection guide, video shot list, and tests. The intended final workflow is:

```bash
python scripts/anti_dq_scan.py
python scripts/final_audit.py
python scripts/verify_repo.py
python -m pbzg.strict_audit .
```

Then run the Kaggle notebook first with `PBZG_MODE=DEV_SMOKE`, then with `PBZG_MODE=OFFICIAL_4B` if Kaggle disk/time allows.


## Top submission packet
Start with `TOP_SUBMISSION_README.md`, then run `bash scripts/one_click_preflight.sh`.

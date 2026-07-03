# Codex Final Pass — Do not rewrite the project

You are doing a final stabilization pass for a Kaggle hackathon repo. Preserve the scientific position and zero-gradient constraints.

## Non-negotiable constraints

- Do not add checkpoint loading or model downloads.
- Do not add any packaged training optimizer.
- Do not add graph-based differentiation or global chain-rule training.
- Do not use private datasets.
- Do not remove the official 4B parameter evidence path.
- Do not turn the repo into a conventional transformer trainer.

## Tasks

1. Run:

```bash
export PYTHONPATH=$PWD/src
python scripts/anti_dq_scan.py .
python scripts/final_audit.py
python scripts/verify_repo.py
```

2. Fix only concrete runtime issues.
3. Confirm the Kaggle notebook imports all modules correctly.
4. Confirm dev mode runs quickly.
5. Confirm official mode still prints a trainable parameter count >= 4,000,000,000.
6. Improve comments/docstrings only where clarity helps judges.
7. Do not make unsupported benchmark claims.

## Desired final output from Codex

A short report:

```text
- audit scan: pass/fail
- dev smoke: pass/fail
- notebook import check: pass/fail
- files changed: ...
- remaining risk: ...
```

## Suggested small improvements only

- Better exception handling around public dataset discovery.
- Better Kaggle path detection.
- Better final markdown report formatting.
- Better chart labels in `scripts/make_assets.py`.

Do not touch the core local update unless a bug is proven.

# Judge Packet — What to inspect first

This document is written for the final manual audit.

## Exact files to inspect

1. `src/pbzg/lena4b.py` — model, deterministic hashing, local update.
2. `src/pbzg/local_rules.py` — integer local-rule helpers.
3. `notebooks/lena4b_kaggle_submission.ipynb` — single executable Kaggle artifact.
4. `scripts/anti_dq_scan.py` and `scripts/final_audit.py` — source/AST guardrails.
5. `writeup/kaggle_writeup_draft.md` — mathematical proof and run documentation.

## Core local update

For each observed next token, the model computes a small set of addresses from the current context and token identity. Positive addresses are strengthened; deterministic negative addresses are weakened. No layer or memory cell receives an error signal derived from a later computational stage.

## Parameter count evidence

The official configuration uses:

```text
slots = 4,000,000,000
scalar dtype = signed 8-bit integer
trainable_parameter_count = slots
```

This count is printed in the notebook and asserted by `pbzg.audit.assert_official_shape`.

## Random base evidence

`LenaConfig.seed` fixes PRNG state. The memory table is created from random signed noise or deterministic random address initialization depending on the selected mode. No external model weights are loaded.

## Efficiency evidence

LENA does not retain a graph of intermediate activations. Training memory is dominated by the parameter table and small address vectors. The number of touched cells per token is `2 * channels`; it does not scale with depth or sequence-length chain-rule storage.

## Reproducibility evidence

Run:

```bash
python scripts/anti_dq_scan.py .
python scripts/final_audit.py
python scripts/verify_repo.py
```

Expected status:

```text
OK: no obvious forbidden strings outside scanner.
FINAL_AUDIT_OK
VERIFY_OK
```

# 3–5 minute video teleprompter

## 0:00–0:25 — Hook
"This is LENA-4B, a 4-billion-cell local energy learner for the Post-Backprop Challenge. The goal is not to wrap backprop; the goal is to expose a minimal local update rule that mutates only the cells touched by the current context-token pair."

## 0:25–1:15 — Show the notebook and parameter count
Open the Kaggle notebook. Run or point to the cell printing `trainable_parameter_count`. Say:
"In official mode this instantiates 4,000,000,000 mutable int8 cells from a deterministic random seed before training begins. In dev mode the same code path uses a smaller memmap for smoke testing."

## 1:15–2:10 — Show the local rule
Open `src/pbzg/lena4b.py` at `local_update`.
"There is no global scalar loss being differentiated. The positive token produces positive addresses. A deterministic local negative token produces negative addresses. The update is a saturating integer mutation: positive cells increase, negative cells decrease. No layer receives an error from a later layer."

## 2:10–2:55 — Show anti-DQ proof
Run:
```bash
python scripts/anti_dq_scan.py
python scripts/final_audit.py
python scripts/verify_repo.py
```
Say:
"These scans are not a replacement for judge audit, but they make the forbidden paths visible: no backward, no torch optimizers, no from_pretrained, no checkpoint assets."

## 2:55–3:40 — Show memory argument
Open `src/pbzg/memory_math.py` and `assets/memory_profile.png`.
"The train state is one int8 slot per parameter plus tiny buffers. A conservative AdamW lower bound requires parameters, gradients and two moment buffers before activations. That is the memory bottleneck this design removes."

## 3:40–4:30 — Show results and limitations
Open Kaggle output cells.
"The final notebook prints the actual benchmark results. This is a research attempt and I report the numbers exactly as executed. The contribution is a reproducible local-learning artifact at 4B-cell scale, not an unverifiable claim."

## 4:30–5:00 — Close
"Everything is public: notebook, GitHub repository, writeup, figures, and audit manifest. The implementation is intentionally simple enough to be audited line by line."

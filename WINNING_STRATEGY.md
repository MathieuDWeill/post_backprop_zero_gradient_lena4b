# Winning Strategy — LENA-4B Post-Backprop Challenge

## Reality check
The published target is intentionally extreme: 4B trainable parameters from random initialization, no backpropagation, under 180 minutes on a Kaggle T4/CPU, and high benchmark thresholds. The rational goal is to submit the most audit-clean, research-serious artifact among a very small field, while not making unverifiable claims.

## Best attack angle
1. **Do not compete as a standard LLM.** A dense transformer trained from scratch with no gradients cannot hit the thresholds in three days of hackathon work.
2. **Compete as a new learning substrate.** LENA-4B is a 4B-slot trainable associative energy model. The trainable state is not a pretrained checkpoint; it is randomly initialized mutable memory.
3. **Win audit confidence.** Judges can read the update rule in minutes: positive local addresses increase, deterministic local negative addresses decrease, no layer-wise global chain rule exists.
4. **Show the memory story.** A standard AdamW 4B fp16 model needs weights + gradients + optimizer moments + activations. LENA mutates sparse int8 slots and never stores activation graphs.
5. **Own limitations.** State that official scores are printed by the notebook and that proxy metrics are clearly marked when public benchmark datasets are absent.

## The submission narrative
Title: **LENA-4B: Local Energy N-gram Associative Learning Without Global Gradients**

Claim to defend:
> A 4B-parameter mutable associative substrate can be trained with strictly local contrastive energy updates under Kaggle-class memory constraints, providing an auditable zero-backprop baseline for future green-AI research.

Avoid claiming:
- guaranteed MT-Bench > 5;
- guaranteed WikiText < 20;
- any pretrained language knowledge;
- official benchmark scores unless the notebook actually prints them.

## Final Kaggle order
1. Make GitHub public.
2. Create Kaggle Notebook from repo.
3. Attach public corpus datasets only.
4. Run `PBZG_MODE=DEV_SMOKE` first.
5. Run `PBZG_MODE=OFFICIAL_4B` if Kaggle disk/time permits.
6. Upload assets from `assets/`.
7. Paste `writeup/kaggle_writeup_draft.md` into Kaggle Writeup and edit final observed numbers.
8. Submit Writeup, not just save draft.

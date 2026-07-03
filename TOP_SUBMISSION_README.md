# LENA-4B top-submission packet

This repository is organized so that the Kaggle writeup, public notebook, video defense, and judge audit all tell the same story.

## One-line thesis
LENA-4B is a **Local Energy N-gram Associative** learner: a 4,000,000,000-cell randomly initialized trainable memory whose updates are sparse, integer, contrastive, and strictly local to the current context-token pair. It never builds a global activation graph and never propagates an error signal through deeper layers.

## What to submit
1. Public GitHub repository: this repo.
2. Public Kaggle Notebook: `notebooks/lena4b_kaggle_submission.ipynb`.
3. Kaggle Writeup: paste `writeup/kaggle_writeup_draft.md`, attach figures from `assets/`.
4. YouTube unlisted/public video: follow `video/VIDEO_TELEPROMPTER.md` and `video/shot_list.md`.
5. Project link: GitHub URL.

## The judge narrative
- **Purity:** no `loss.backward`, no `torch.optim`, no `jax.grad`, no `tf.GradientTape`, no pretrained files.
- **Scale:** official mode instantiates 4,000,000,000 mutable int8 cells before training.
- **Efficiency:** peak train-state memory is dominated by the 4 GB int8 memmap, not by gradients, Adam moments, or saved activations.
- **Evidence:** audits, SHA manifests, memory estimate, local-update proof, ablation smoke tests.

## Important honesty line
The challenge thresholds are extremely high for any scratch 4B model in 3 hours on T4. This submission maximizes validity and research seriousness rather than claiming unverifiable benchmark success. Run official benchmarks on Kaggle and report the actual printed numbers.

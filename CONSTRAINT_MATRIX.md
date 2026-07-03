# Constraint Matrix

This file is meant to make the Kaggle writeup and code audit easier. It maps each published requirement to the artifact in this repository that addresses it.

| Requirement | Repository answer | Caveat / next iteration |
|---|---|---|
| No host dataset | `src/pbzg/datasets.py` discovers public Kaggle inputs and falls back only for smoke tests. | For final run, attach a public corpus dataset such as FineWeb, RedPajama, SlimPajama, The Pile, C4, or WikiText as a Kaggle input. |
| Zero pretrained weights | `Lena4B.__init__` creates deterministic random signed int8 memory from PRNG seed. | Do not add any checkpoint file or embedding table. |
| At least 4B trainable parameters | Official config uses `slots=4_000_000_000`, one mutable signed scalar per slot. | Judges may debate whether scalar associative slots count as conventional LM parameters; the writeup must defend this explicitly. |
| No global gradient | `local_update` only mutates addresses computed from current context, positive token, and local negatives. | Keep code free of automatic differentiation and global chain-rule logic. |
| No standard optimizer | There is no packaged optimizer; updates are raw `np.memmap` mutation and clipping. | Run `scripts/anti_dq_scan.py` before publishing. |
| 3-hour T4/CPU limit | The notebook has wall-clock timers and adjustable `MAX_TRAIN_STEPS`. | The final credible run must print timing logs from Kaggle. |
| Memory reduction | The model stores int8 local memory and does not retain activation graphs. | Media charts are explanatory unless generated from final Kaggle run logs. |
| Benchmarks | `src/pbzg/benchmark_eval.py` has native proxy hooks and generation smoke tests. | Replace/extend with full public WikiText/HellaSwag/PIQA/MT-Bench datasets if attached. |
| Kaggle writeup | `writeup/kaggle_writeup_draft.md` is structured as the formal report. | Paste into Kaggle Writeup and attach images/video. |
| Public project link | Push this repo to GitHub under MIT license. | The repo must be public before final submission. |

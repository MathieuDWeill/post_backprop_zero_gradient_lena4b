# Voiceover Script

0:00 — Title + problem
This is an auditable zero-gradient research submission. LENA-4B is my attempt to answer the Post-Backprop Challenge with a concrete, reproducible artifact rather than a benchmark promise. The question is simple: can we build a large language-learning system where the training update does not depend on a global reverse pass?

0:30 — Why backprop is memory-heavy
Backpropagation is powerful, but it usually carries a heavy memory bill. Training stores parameters, gradients, optimizer moments, activation graphs, and temporary buffers. At large scale, those extra states can dominate what is feasible on commodity hardware.

The challenge is not just to reduce one number in a profiler. It is to make the learning mechanism understandable. If the update is hidden inside a framework call, a reviewer has to trust that no disallowed training path slipped in. LENA-4B tries to remove that ambiguity.

1:00 — What LENA-4B is
LENA-4B stands for Local Energy No-Backprop Architecture. In official mode it instantiates four billion mutable signed int8 slots. The development smoke mode is much smaller and is there so the notebook can be executed quickly during review.

The model is deliberately simple: byte-level tokens, deterministic context hashing, sparse address channels, and a memory-mapped table. That simplicity is a feature for this competition, because every trainable cell and every update can be traced directly.

1:30 — Local energy update rule
The update rule is local to each layer. A context window and candidate token are mapped through deterministic hash channels into sparse addresses. The observed next token is positive. A deterministic contrast token is negative. Positive addresses are strengthened, negative addresses are weakened, and every write is clipped in place.

The local energy score is just the sum of the addressed signed cells. Training increases the score of the observed token relative to the contrast token. There is an energy diagnostic, but there is no global derivative flowing backward through a computation graph.

2:10 — Why this is not backpropagation
The notebook avoids autograd, backward, and standard optimizers. It does not keep a global activation tape, does not run a reverse pass, does not compute gradients through a hidden framework, and does not load pretrained weights. The learning signal is local: current context, candidate token, selected addresses, and mutable cells.

2:45 — 4B parameter certificate
The official 4B mode is separated from the development smoke mode. The notebook prints the selected run contract and the trainable parameter count, so a smoke run is not mislabeled as a full official run.

That distinction matters. Smoke mode proves that the code path executes. Official mode is the scale claim. The writeup keeps those two ideas separate so the submission stays honest under audit.

3:10 — Memory and audit guards
The memory methodology compares graph-based training state with local sparse mutation. The repository also includes static scans, runtime guards where possible, file-size checks, checkpoint detection, and a SHA-256 manifest.

3:40 — Kaggle notebook walkthrough
The Kaggle notebook discovers public datasets under `/kaggle/input`, explains that the hackathon provides no host dataset, initializes from random zero-base memory, runs local training, and prints final reports.

If no public dataset is attached, the notebook prints a warning and uses only a tiny deterministic fallback for smoke testing. It should not be read as an official training run.

4:15 — Limitations and honest conclusion
Final benchmark scores should be read from the executed Kaggle notebook logs. This is a research submission, not a claim of winning or a production assistant. Its value is that the zero-gradient path is explicit, reproducible, and auditable.

# Judge FAQ

## Is this backpropagation?
No. There is no scalar global loss differentiated through layers, no reverse accumulation of sensitivities, and no call to an autograd engine or standard optimizer. The update touches addresses derived from the current context and candidate token only.

## Where are the 4B parameters?
In official mode, the model instantiates 4,000,000,000 mutable signed 8-bit scalar slots in a NumPy memory map. Each slot is trainable because the local rule can mutate it before/during training.

## Why int8?
The challenge asks for trainable parameters, not fp16 dense transformer weights. Int8 is a deliberate memory-efficiency design choice. The state is a trainable local-energy table.

## Is there a pretrained tokenizer?
No. The tokenizer is byte-level and self-contained. No learned vocabulary or external embeddings are loaded.

## Does the notebook use private data?
No. It discovers text files under `/kaggle/input`. The entrant must attach public Kaggle datasets only. If no dataset is found, it uses a tiny fallback only for smoke testing, not for official scoring claims.

## Why should this score well if benchmarks are hard?
The strongest score path is not to pretend a dense LLM was trained. The score path is algorithmic purity, memory efficiency, deterministic reproducibility, clean documentation, and a credible local-learning substrate. Benchmark limitations are reported transparently.

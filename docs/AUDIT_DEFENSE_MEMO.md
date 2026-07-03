# Audit defense memo

## Claim 1 — The model has at least 4B trainable parameters
The official configuration uses `slots = 4_000_000_000`. Each slot is a mutable signed 8-bit scalar stored in a memory-mapped array. The local rule mutates those cells in place, so they are trainable parameters under the rules' plain-language meaning: values initialized before training and updated by the learning algorithm.

## Claim 2 — The update is local
For a context `c_t` and target token `x_t`, LENA computes addresses:

```text
A+(t) = h(seed, c_t, x_t, channel)
A-(t) = h(seed, c_t, n_t, channel)
```

and applies only:

```text
M[A+(t)] <- clip(M[A+(t)] + eta)
M[A-(t)] <- clip(M[A-(t)] - eta)
```

The negative token `n_t` is deterministic from the current token and step index. No later layer, global loss, or output-to-input chain rule is involved.

## Claim 3 — No global autograd
The code does not call `loss.backward()`, `torch.autograd.grad`, `torch.optim.*`, `jax.grad`, `tf.GradientTape`, or equivalent high-level optimizer/trainer APIs. `scripts/anti_dq_scan.py`, `scripts/final_audit.py`, and `src/pbzg/strict_audit.py` search for these patterns.

## Claim 4 — No pretrained weights
The official path creates a fresh memmap and initializes it from a deterministic PRNG. The repository intentionally avoids `from_pretrained`, `.safetensors`, `.bin`, `.gguf`, `.ckpt`, `.pt`, `.pth`, `.h5`, and model downloads.

## Claim 5 — Memory reduction
A standard AdamW training state needs at least parameters + gradients + first moment + second moment, before activation graphs. At 4B parameters with fp16 weights this is already roughly 8 GB for weights, 8 GB gradients, and often 16 GB+ optimizer states depending on precision. LENA's official train state is 4 GB int8 plus tiny working buffers and does not store backprop activation graphs.

## Limitation disclosure
LENA-4B is closer to a sparse local associative language memory than to a dense Transformer. The submission should be judged as a zero-gradient research attempt. Official benchmark values must be those printed by the Kaggle run, not optimistic estimates.

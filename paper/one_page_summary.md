# LENA-4B one-page technical summary

**Problem.** Backpropagation stores activation graphs and propagates global error signals. The challenge asks for an alternative learning algorithm that can instantiate and train a 4B-parameter conversational language model under Kaggle T4/CPU constraints.

**Method.** LENA-4B represents trainable state as a 4,000,000,000-cell signed int8 associative memory. For a context and token, a deterministic 64-bit mixer maps the pair to a small set of channel addresses. A local contrastive rule strengthens cells addressed by the observed token and weakens cells addressed by a deterministic local negative. The rule does not compute or approximate a global derivative.

**Update.** The update for time step `t` is:

```text
M[h(c_t, x_t, k)] <- clip(M[h(c_t, x_t, k)] + eta)
M[h(c_t, n_t, k)] <- clip(M[h(c_t, n_t, k)] - eta)
```

for channels `k = 1..K`, context `c_t`, observed token `x_t`, and deterministic negative token `n_t`. All variables are available locally at the current step.

**Why it is memory efficient.** LENA stores no activation graph, no gradient tensor, and no Adam moments. Its train state is one byte per parameter. For 4B parameters, this is approximately 3.73 GiB plus small buffers.

**Evidence included.** The repository includes a public Kaggle notebook, writeup draft, memory charts, architecture chart, audit manifest, anti-disqualification scanners, parameter certificate, and video script.

**Limitations.** LENA is an auditable research prototype. It is structurally closer to a sparse local associative memory than a dense Transformer. Benchmark claims must be taken from the public notebook run.

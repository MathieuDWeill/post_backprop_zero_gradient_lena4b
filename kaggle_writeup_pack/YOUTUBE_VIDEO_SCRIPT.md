# YouTube Video Script

This is a concise technical walkthrough of LENA-4B, a Local Energy No-Backprop Architecture for the Post-Backprop Challenge. The point of the project is not to claim a finished frontier model. The point is to make a zero-gradient learning attempt that is large enough to be interesting and simple enough to audit.

LENA-4B uses a 4 billion slot signed int8 associative memory in official mode. Context tokens and candidate tokens are mapped through deterministic hash channels into sparse addresses. The observed token is treated as positive, a deterministic contrast token is treated as negative, and the selected cells are updated in place.

The update rule is local to each layer. It does not retain a global activation graph, it does not run a reverse pass, and it does not use a packaged optimizer. The notebook avoids autograd, backward, and standard optimizers. It also avoids pretrained checkpoints and private datasets.

The official 4B mode is separated from the development smoke mode. Smoke mode exists so judges can run the full path quickly. Official mode must be selected explicitly and should be run with public Kaggle datasets attached under `/kaggle/input`.

The repository includes anti-disqualification scans, runtime guards where possible, generated visual assets, a SHA-256 manifest, and a judge packet. Final benchmark scores should be read from the executed Kaggle notebook logs. If a score was not computed, the project does not pretend otherwise.

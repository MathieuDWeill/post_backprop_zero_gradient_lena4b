# Dataset selection for a no-host-data hackathon

The competition provides no host dataset. For the final notebook, attach only public Kaggle datasets or official mirrored public corpora.

Recommended public inputs, in priority order:

1. WikiText / WikiText-103 mirror for language-model perplexity checks.
2. HellaSwag mirror for multiple-choice scoring.
3. PIQA mirror for physical reasoning scoring.
4. FineWeb / RedPajama / SlimPajama / The Pile / C4 public subset for pretraining text.

Rules:
- Do not upload a private dataset.
- Do not upload model weights.
- Do not upload generated labels from a teacher model.
- In the writeup, name the exact Kaggle datasets attached and include their public URLs.
- If a benchmark dataset is absent, label the metric as proxy/smoke, not official.

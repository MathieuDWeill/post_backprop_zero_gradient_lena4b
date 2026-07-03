# Kaggle Fields

Title:
LENA-4B: Local Energy No-Backprop Learning

Subtitle:
A reproducible zero-gradient 4B language-model attempt using local energy updates, audit guards, and memory-first training.

Writeup URL slug:
lena-4b-local-energy-no-backprop-learning

Project links:
- GitHub repository: https://github.com/<username>/<repo>
- Kaggle notebook: https://www.kaggle.com/code/<username>/<notebook>
- YouTube video: https://youtu.be/<video_id>

Short summary:
LENA-4B is an auditable research submission for the Post-Backprop Challenge. It trains a language-model-like associative memory with local positive/negative energy updates instead of a global backpropagation path. Official mode instantiates 4,000,000,000 mutable int8 slots, while development smoke mode runs quickly for reproducibility checks. The Kaggle notebook discovers public datasets attached under `/kaggle/input`, prints a clear run contract, creates a random zero-base memory, demonstrates the local update rule, reports memory methodology, and emits benchmark/proxy results only when they are actually computed. The repository includes static anti-disqualification scans, runtime guards where possible, SHA-256 manifests, judge-facing documentation, generated media assets, and exact submission steps. This is presented honestly as a reproducible zero-gradient 4B attempt, not as an unverified benchmark winner.

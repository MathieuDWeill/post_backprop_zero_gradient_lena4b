#!/usr/bin/env python3
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "kaggle_writeup_pack"
ASSETS = ["cover.png", "architecture.png", "memory_comparison.png", "local_energy_curve.png", "audit_badge.png"]

TITLE = "LENA-4B: Local Energy No-Backprop Learning"
SUBTITLE = "A reproducible zero-gradient 4B language-model attempt using local energy updates, audit guards, and memory-first training."
SLUG = "lena-4b-local-energy-no-backprop-learning"

PROJECT_DESCRIPTION = r"""
# Abstract

LENA-4B is a research submission for The Post-Backprop Challenge: Zero-Gradient Learning for Efficiency. It explores whether a language-model-like system can be built around local energy updates rather than global error backpropagation. The submission is intentionally framed as an auditable attempt, not as a claim of state-of-the-art performance. The repository contains a reproducible development smoke mode, an explicitly separated official 4B configuration, static and runtime anti-disqualification guards, generated assets, and a Kaggle notebook designed to print only the measurements it actually computes.

The core artifact is a 4,000,000,000-parameter mutable associative memory with signed int8 slots. Context tokens and candidate tokens are mapped through deterministic hash channels into sparse addresses. Each training step compares a positive token observed in the corpus with a locally generated negative token. The model strengthens the addresses touched by the positive pair and weakens the addresses touched by the negative pair. No global activation graph is constructed, no packaged optimizer is used, and no pretrained checkpoint is loaded.

This framing is intentionally conservative. The project does not argue that one sparse associative table is a complete replacement for modern transformer training. It argues that the challenge deserves runnable artifacts where the learning rule is visible at the line-of-code level. The repository is therefore built as a submission packet as much as a model implementation: the code, notebook, figures, runbook, audit notes, and copy-paste writeup are all part of the reproducibility claim.

# Motivation

Backpropagation is extraordinarily successful, but it couples learning to a global dependency graph. For large models this often means storing activations, optimizer states, gradients, and multiple precision copies of the same parameter. That memory pressure is one reason training frontier models requires specialized clusters. The challenge asks a useful research question: can we design a learning system whose update is local, inspectable, and less memory hungry?

LENA-4B takes that question literally. Instead of trying to hide backpropagation behind a framework abstraction, it removes the machinery entirely from the training rule. The model is closer in spirit to local predictive coding, Forward-Forward style positive and negative phases, and Hebbian energy minimization than to transformer training. The goal is to make the update path easy to audit: a small set of addresses is selected, a local score is read, and the selected slots are changed in place.

The design also reflects a practical Kaggle constraint. A Community Hackathon writeup can be inspected by judges and other participants, but it should not require trust in a private training run or an opaque service. LENA-4B keeps the experiment self-contained. If attached public datasets are missing, the notebook says so. If a benchmark hook does not run, the final report leaves that result absent. This is less glamorous than inventing a leaderboard number, but it is the difference between an ambitious experiment and an unauditable claim.

# What We Built

The repository provides a full Kaggle submission packet: source code, notebook, audit scripts, runbook, judge FAQ, generated figures, writeup copy, and a video asset pipeline. The notebook starts in a development smoke configuration so judges can run the end-to-end path quickly. The official mode is activated only by an explicit configuration variable and allocates the full 4B mutable int8 table.

The system includes:

- a byte-level tokenizer to keep the artifact self-contained;
- deterministic random zero-base initialization;
- a sparse associative memory with 4B trainable scalar slots in official mode;
- local positive/negative energy updates;
- public dataset discovery under `/kaggle/input`;
- memory methodology notes comparing graph training with local mutation;
- benchmark/proxy hooks that print results only when they run;
- a static scanner for forbidden APIs and checkpoint patterns;
- a SHA-256 manifest generator for repository auditability.

The code is organized so that each claim has a nearby artifact. The parameter count is printed by the model object. The data boundary is handled by the Kaggle input discovery module. The memory comparison is generated from transparent arithmetic. The anti-disqualification position is expressed both in prose and in executable scans. This makes the project easier to criticize, which is exactly what a research hackathon submission should allow.

# Core Idea

LENA-4B treats language learning as local energy shaping over context-token pairs. A context window \(c_{t-k:t-1}\) and candidate token \(x_t\) define a set of addresses in a mutable table. The score of that candidate is the sum of the signed cells at those addresses. Training observes the next real token as the positive example and constructs a deterministic negative token from the same local information. It then increases the positive score and decreases the negative score.

The design choice is deliberately narrow. The update does not ask for a global loss derivative. It does not traverse layers backward. It does not retain a full computation graph. It only mutates the slots touched by the current local signal.

Because the address function is deterministic, the same context and candidate always touch the same subset of memory. Learning accumulates as repeated local events push those cells in positive or negative directions. The table can be large while the active update remains small. That contrast between large capacity and sparse mutation is the central engineering bet of the project.

# Mathematical Foundation

For a layer or associative block \(\ell\), let \(h_\ell(c, x)\) be the deterministic address function mapping context \(c\) and candidate token \(x\) to \(K\) local addresses:

\[
A_\ell(c, x) = \{a_{\ell,1}, \ldots, a_{\ell,K}\}.
\]

The local energy score is:

\[
s_\ell(c, x) = \sum_{a \in A_\ell(c,x)} q_{\ell,a},
\]

where \(q_{\ell,a}\) is a signed int8 mutable cell. A lower contrastive energy for the observed token can be expressed as:

\[
E_\ell(c, x^+, x^-) =
\log\left(1 + \exp\left(-\frac{s_\ell(c,x^+) - s_\ell(c,x^-)}{K}\right)\right).
\]

The Forward-Forward-style positive/negative margin is:

\[
m_\ell = s_\ell(c,x^+) - s_\ell(c,x^-).
\]

Unlike backpropagation, this scalar is used as a local diagnostic. The implemented update does not compute \(\partial E / \partial q\) through a global graph. It directly changes the addressed cells by a clipped local rule.

This mathematical form is deliberately modest. The formula gives the reviewer a way to reason about the positive/negative margin, but the code path remains a direct rule. In other words, the project uses energy language to describe a local preference, not to smuggle in a differentiable training objective.

# Local Learning Rule

For each training position, the observed next token is \(x^+\). A deterministic negative token \(x^-\) is generated from the positive token and step index. The mutable cells are updated as:

\[
q_{\ell,a} \leftarrow \mathrm{clip}(q_{\ell,a} + \eta, -127, 127)
\quad \forall a \in A_\ell(c,x^+),
\]

\[
q_{\ell,a} \leftarrow \mathrm{clip}(q_{\ell,a} - \eta, -127, 127)
\quad \forall a \in A_\ell(c,x^-).
\]

The update is local because every write is determined by the current context, one candidate token, a negative token, and the cells addressed by those values. There is no dependency on a downstream loss, no hidden optimizer state, and no gradient tensor.

The negative token is deterministic rather than sampled from an external model. That matters for auditability: reproducing the run does not require a teacher model, a paid API, or a secret random stream. The contrastive signal is crude, but it is transparent and repeatable.

# Why This Is Not Backpropagation

The notebook avoids autograd, backward, and standard optimizers. The training code does not call automatic differentiation APIs, does not instantiate a packaged optimizer, and does not load a pretrained model. The state mutation is explicit array assignment into a memory-mapped int8 table.

The absence of a global error pathway is the main distinction. In backpropagation, a scalar objective is differentiated through each operation in reverse order, and each parameter update depends on the chain rule across the model. In LENA-4B, each update depends only on local address selection and local positive/negative contrast. No layer receives an error signal derived from later layers. No activation tape is retained for a reverse pass.

The repository also treats this as a testable constraint rather than a slogan. Static scans look for disallowed executable patterns, while the notebook installs runtime tripwires where the environment permits them. These guards are not a substitute for human review, but they create useful friction against accidental disqualification during last-minute edits.

# Architecture

The architecture is intentionally simple for auditability. Text is encoded with a byte-level tokenizer. A fixed-length context window is mixed with a candidate token using deterministic 64-bit hashing. The hash function produces multiple address channels into the mutable table. The model scores candidates by summing the addressed signed cells.

Generation uses a candidate shortlist containing byte tokens plus deterministic hash-derived candidates. The candidate with the highest local energy score is selected. This is not presented as a finished conversational model; it is a compact demonstration that a zero-gradient, local-update training loop can produce and query a large mutable language memory.

This architecture sacrifices many conveniences of transformer language models. There is no attention stack, no learned embedding matrix, and no autoregressive softmax head trained by a global objective. Those omissions are intentional for this submission because they keep the update path short enough to inspect completely.

# 4B Parameter Certificate

Official mode instantiates 4,000,000,000 mutable signed int8 cells. Each cell is trainable because the local rule can modify it in place. The notebook prints the selected run mode and the trainable parameter count. Development smoke mode uses a much smaller table so the full flow can be executed quickly. The two modes are deliberately separated so that a smoke run is never mislabeled as the official 4B run.

The certificate is operational rather than rhetorical: the parameter count is derived from the configured table shape, and the notebook asserts the 4B threshold only in official mode.

This separation prevents the most common ambiguity in scalable demos. A reviewer can run smoke mode to verify the algorithm and then inspect the official configuration to see the intended 4B allocation. The writeup does not ask the reader to confuse those two runs.

# Data Pipeline

The hackathon does not provide a host dataset. LENA-4B therefore discovers public datasets attached as Kaggle inputs under `/kaggle/input`. The loader searches for common open text corpus formats such as txt, jsonl, json, csv, and parquet. If no public inputs are attached, the notebook prints a clear warning and uses a tiny deterministic fallback corpus for smoke testing only.

Official claims should be made only from a notebook run with attached public/open-source corpora. The repository includes dataset selection notes and exact submission steps so the final Kaggle artifact can be reproduced without private data.

The data pipeline is intentionally permissive about common file formats but strict about the source boundary. It searches attached inputs; it does not download from a hidden endpoint during the run. This makes the final notebook easier to share publicly and easier for judges to rerun.

# Training Procedure

The training loop iterates over encoded tokens. At each position it extracts the previous context, reads positive and negative scores, applies the clipped local update, and records a local contrastive diagnostic. The memory table is flushed to disk after training. In smoke mode the loop is short and intended to validate the mechanics. In official mode the table size, character budget, and training steps are much larger and must be selected explicitly.

The notebook prints the run contract before training, including the mode name, expected parameter count, and zero-gradient commitments.

Training output is similarly bounded. The local loss is a diagnostic of the contrastive rule, not a cross-entropy claim. The generated text sample is a qualitative smoke output, not evidence of benchmark performance. Those boundaries are repeated in the final report so screenshots cannot be misread out of context.

# Memory Efficiency Methodology

An AdamW-style training setup typically stores parameters, gradients, optimizer moments, and activation graphs. A simplified memory comparison is:

\[
M_{\mathrm{AdamW}} \approx M_{\theta} + M_{\nabla\theta} + M_m + M_v + M_{\mathrm{activations}}.
\]

For local int8 mutation, the dominant mutable state is:

\[
M_{\mathrm{local}} \approx N_{\mathrm{slots}} \times 1 \text{ byte} + M_{\mathrm{small\ buffers}}.
\]

For \(N_{\mathrm{slots}} = 4 \times 10^9\), the core mutable table is approximately 4 GB before filesystem and process overhead. The submission reports this as methodology rather than a universal hardware guarantee. Actual peak memory depends on the Kaggle runtime, memmap behavior, corpus format, and evaluation hooks.

This comparison is still useful because it identifies where memory is being spent. LENA-4B removes gradient tensors and optimizer moments from the training state. It does not remove the cost of storing the mutable memory itself, nor does it prove that every local learner will be compute efficient. The claim is narrower: this implementation demonstrates a memory-first update path whose dominant state is explicit and inspectable.

# Benchmarking Procedure

The repository includes proxy evaluation hooks and final report printing. Scores are emitted only when the corresponding computation actually runs. If benchmark data is missing, the notebook should report that state rather than invent a number. This is important because the submission is meant to survive hostile audit: every numeric claim should be traceable to an executed cell or generated artifact.

For the same reason, the benchmark section is written as a procedure rather than a victory statement. The correct way to evaluate the submission is to run the notebook, preserve the logs, and cite only the printed results. If an official run is interrupted or a dataset is absent, that limitation belongs in the final writeup rather than being hidden.

# Conversational Tuning Strategy

The conversational strategy is to train on public instruction-style or dialogue-like text when available, while keeping the same local rule. The tokenizer includes simple user/assistant markers, and the demo prompt uses those markers. This should be viewed as a direction for continued work rather than a claim that the smoke run creates a production assistant.

Future work could replace the byte-level interface with stronger local token representations, add multiple interacting local energy blocks, or explore richer negative construction while preserving the no-teacher and no-global-gradient constraints. The current implementation is the smallest version that still exercises the central idea at 4B mutable slots.

# Reproducibility

The notebook sets deterministic seeds, prints the selected mode, lists discovered Kaggle input files, and writes a final JSON report. The repository contains a one-click preflight script, a manifest generator, and exact Kaggle steps. The generated manifest records SHA-256 hashes and file sizes for audit review.

Reproducibility also depends on social clarity. The submission checklist tells the author which placeholders must be replaced, which files to upload, and which modes to run. This reduces the chance that a technically valid artifact becomes confusing during the final Kaggle copy-paste process.

# Auditability

The audit layer scans for forbidden executable-code strings, checkpoint-like extensions, large unexpected files, cache folders, and obvious automatic differentiation calls. Runtime guards are installed in the notebook where possible. The project also includes a constraint matrix, judge FAQ, and defense memo explaining the boundaries of the claim.

# Limitations

This is a hackathon research artifact, not a mature foundation model. The local associative architecture is intentionally sparse and auditable, but it does not yet match the representational power or benchmark maturity of transformer training. The smoke mode demonstrates mechanics, not official quality. The official 4B mode requires sufficient disk and runtime. Final benchmark scores should be read from the executed Kaggle notebook logs.

# Conclusion

LENA-4B is an ambitious but bounded attempt to answer the post-backprop challenge with a concrete artifact. It builds a 4B-parameter zero-gradient mutable memory, trains it with local energy updates, separates smoke and official modes, avoids pretrained weights, and provides audit tooling for reproducibility. Its main contribution is not an inflated score claim; it is a clear, inspectable path for testing local learning at a scale large enough to be meaningful.
""".strip()

SHORT_DESCRIPTION = """LENA-4B is an auditable research submission for the Post-Backprop Challenge. It trains a language-model-like associative memory with local positive/negative energy updates instead of a global backpropagation path. Official mode instantiates 4,000,000,000 mutable int8 slots, while development smoke mode runs quickly for reproducibility checks. The Kaggle notebook discovers public datasets attached under `/kaggle/input`, prints a clear run contract, creates a random zero-base memory, demonstrates the local update rule, reports memory methodology, and emits benchmark/proxy results only when they are actually computed. The repository includes static anti-disqualification scans, runtime guards where possible, SHA-256 manifests, judge-facing documentation, generated media assets, and exact submission steps. This is presented honestly as a reproducible zero-gradient 4B attempt, not as an unverified benchmark winner."""

CAPTIONS = """# Media Gallery Captions

- Cover image: LENA-4B submission card for an auditable zero-gradient local learning system.
- Architecture diagram: Deterministic context-token hashing selects sparse local addresses in a 4B mutable int8 memory.
- Memory comparison chart: Methodology sketch comparing graph-based training state with local sparse mutation.
- Local energy curve: Smoke-run diagnostic for the local contrastive energy signal.
- Audit badge: Summary of anti-backprop, no-pretrained-weight, and manifest checks.
- Notebook final output screenshot: Executed Kaggle logs showing the selected mode, parameter count, and computed reports.
- Video: Technical walkthrough of LENA-4B as an auditable zero-gradient research submission.
"""

YOUTUBE_SCRIPT = """# YouTube Video Script

This is a concise technical walkthrough of LENA-4B, a Local Energy No-Backprop Architecture for the Post-Backprop Challenge. The point of the project is not to claim a finished frontier model. The point is to make a zero-gradient learning attempt that is large enough to be interesting and simple enough to audit.

LENA-4B uses a 4 billion slot signed int8 associative memory in official mode. Context tokens and candidate tokens are mapped through deterministic hash channels into sparse addresses. The observed token is treated as positive, a deterministic contrast token is treated as negative, and the selected cells are updated in place.

The update rule is local to each layer. It does not retain a global activation graph, it does not run a reverse pass, and it does not use a packaged optimizer. The notebook avoids autograd, backward, and standard optimizers. It also avoids pretrained checkpoints and private datasets.

The official 4B mode is separated from the development smoke mode. Smoke mode exists so judges can run the full path quickly. Official mode must be selected explicitly and should be run with public Kaggle datasets attached under `/kaggle/input`.

The repository includes anti-disqualification scans, runtime guards where possible, generated visual assets, a SHA-256 manifest, and a judge packet. Final benchmark scores should be read from the executed Kaggle notebook logs. If a score was not computed, the project does not pretend otherwise.
"""

YOUTUBE_DESCRIPTION = """LENA-4B: Auditable Zero-Gradient Local Learning for Post-Backprop AI

This video walks through LENA-4B, a reproducible Kaggle research submission using local energy updates rather than global backpropagation. The official mode instantiates a 4B mutable int8 memory; the development smoke mode runs quickly for audit and reproducibility checks.

GitHub: https://github.com/<username>/<repo>
Kaggle Notebook: https://www.kaggle.com/code/<username>/<notebook>
Kaggle Writeup: https://www.kaggle.com/competitions/the-post-backprop-challenge-zero-gradient-learning-for-efficiency/writeups/lena-4b-local-energy-no-backprop-learning
"""


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.strip() + "\n", encoding="utf-8")


def ensure_assets() -> None:
    subprocess.check_call([sys.executable, "scripts/make_assets.py"], cwd=ROOT)
    subprocess.check_call([sys.executable, "scripts/make_cover.py"], cwd=ROOT)
    target = OUT / "assets"
    target.mkdir(parents=True, exist_ok=True)
    for name in ASSETS:
        src = ROOT / "assets" / name
        if not src.exists():
            raise FileNotFoundError(src)
        shutil.copy2(src, target / name)


def main() -> int:
    OUT.mkdir(exist_ok=True)
    ensure_assets()
    fields = f"""# Kaggle Fields

Title:
{TITLE}

Subtitle:
{SUBTITLE}

Writeup URL slug:
{SLUG}

Project links:
- GitHub repository: https://github.com/<username>/<repo>
- Kaggle notebook: https://www.kaggle.com/code/<username>/<notebook>
- YouTube video: https://youtu.be/<video_id>

Short summary:
{SHORT_DESCRIPTION}
"""
    links = """# Project Links

- GitHub repository: https://github.com/<username>/<repo>
- Kaggle notebook: https://www.kaggle.com/code/<username>/<notebook>
- YouTube video: https://youtu.be/<video_id>
- Kaggle writeup: https://www.kaggle.com/competitions/the-post-backprop-challenge-zero-gradient-learning-for-efficiency/writeups/lena-4b-local-energy-no-backprop-learning
"""
    checklist = """# Upload Checklist

- Create a public GitHub repository.
- Push this repository.
- Create a public Kaggle notebook.
- Add public/open-source Kaggle datasets as inputs.
- Run the development smoke mode.
- Run the official 4B mode if runtime and disk allow it.
- Save the executed notebook.
- Copy the title.
- Copy the subtitle.
- Upload `cover.png` at 560 x 280.
- Add media gallery images and YouTube link.
- Paste the project description.
- Add project links.
- Upload the repo zip if it is under 100MB.
- Save draft.
- Submit.
"""
    files_to_upload = """# Files To Upload

- `assets/cover.png`
- `assets/architecture.png`
- `assets/memory_comparison.png`
- `assets/local_energy_curve.png`
- `assets/audit_badge.png`
- final repo zip if under 100MB
- screenshots from the executed notebook run
- YouTube video link, not a file upload
"""
    final_status = """# Final Status

The writeup pack is generated and ready for copy-paste. Replace placeholder project links after the public GitHub repository, Kaggle notebook, and YouTube video exist. Numeric benchmark claims should come only from the executed notebook logs.
"""
    final_all = f"""# Final Copy-Paste Order

## Title
{TITLE}

## Subtitle
{SUBTITLE}

## URL Slug
{SLUG}

## Project Description
{PROJECT_DESCRIPTION}

## Media Captions
{CAPTIONS}

## Project Links
{links}

## Final Submit Checklist
{checklist}
"""

    write(OUT / "KAGGLE_FIELDS.md", fields)
    write(OUT / "PROJECT_DESCRIPTION.md", PROJECT_DESCRIPTION)
    write(OUT / "SHORT_DESCRIPTION.txt", SHORT_DESCRIPTION)
    write(OUT / "MEDIA_GALLERY_CAPTIONS.md", CAPTIONS)
    write(OUT / "YOUTUBE_VIDEO_SCRIPT.md", YOUTUBE_SCRIPT)
    write(OUT / "YOUTUBE_DESCRIPTION.txt", YOUTUBE_DESCRIPTION)
    write(OUT / "UPLOAD_CHECKLIST.md", checklist)
    write(OUT / "PROJECT_LINKS.md", links)
    write(OUT / "FILES_TO_UPLOAD.md", files_to_upload)
    write(OUT / "FINAL_STATUS.md", final_status)
    write(OUT / "FINAL_COPY_PASTE_ALL.md", final_all)

    words = PROJECT_DESCRIPTION.replace("#", " ").split()
    from PIL import Image
    cover = Image.open(OUT / "assets" / "cover.png")
    checks = [
        (len(TITLE) <= 80, "title <= 80 chars"),
        (len(SUBTITLE) <= 140, "subtitle <= 140 chars"),
        (2000 <= len(words) <= 4000, f"project description 2000-4000 words, got {len(words)}"),
        (cover.size == (560, 280), f"cover is 560x280, got {cover.size}"),
    ]
    missing = [name for name in ASSETS if not (OUT / "assets" / name).exists()]
    checks.append((not missing, f"all assets present; missing={missing}"))
    for ok, label in checks:
        print(("OK  " if ok else "FAIL ") + label)
    return 0 if all(ok for ok, _ in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())

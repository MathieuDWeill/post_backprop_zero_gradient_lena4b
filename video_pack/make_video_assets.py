#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

try:
    from PIL import Image, ImageDraw, ImageFont
except ModuleNotFoundError as exc:
    raise SystemExit("Pillow is required to generate video assets.") from exc

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "video_pack"
SLIDES = OUT / "slides"
CHUNKS = OUT / "narration_chunks"

SLIDE_DATA = [
    ("LENA-4B", "Auditable zero-gradient local learning\nNo backprop | No pretrained weights"),
    ("Challenge", "Can useful learning happen without a global reverse pass?\nThe submission favors auditability over inflated claims."),
    ("Core Idea", "Context + candidate token -> local addresses\nPositive token up, deterministic negative token down"),
    ("Architecture", "Byte tokenizer\nHash channels\n4B signed int8 mutable slots"),
    ("Local Update", "q[a+] <- clip(q[a+] + eta)\nq[a-] <- clip(q[a-] - eta)"),
    ("Why No Backprop", "No global activation graph\nNo optimizer state\nNo downstream error signal"),
    ("Memory Methodology", "AdamW-style training stores parameters, moments, gradients, activations\nLocal update mutates sparse int8 cells"),
    ("Auditability", "Static scan\nRuntime guards\nSHA-256 manifest\nNo checkpoint loading"),
    ("Kaggle Notebook", "Smoke mode runs fast\nOfficial 4B mode is explicit\nScores come from executed logs"),
    ("Limitations", "Research artifact, not a finished frontier model\nHonest metrics, public data only"),
]

SCRIPT = """# Voiceover Script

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
"""


def font(size: int, bold: bool = False):
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial Bold.ttf" if bold else "/Library/Fonts/Arial.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


def draw_slide(index: int, title: str, body: str) -> None:
    img = Image.new("RGB", (1920, 1080), (248, 250, 252))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, 1920, 26), fill=(37, 99, 235))
    draw.rectangle((0, 1054, 1920, 1080), fill=(22, 163, 74))
    draw.text((110, 120), title, fill=(15, 23, 42), font=font(86, True))
    y = 310
    for line in body.split("\n"):
        draw.text((118, y), line, fill=(30, 41, 59), font=font(48))
        y += 82
    draw.text((110, 930), "LENA-4B | Post-Backprop Challenge | auditable local energy learning", fill=(71, 85, 105), font=font(30))
    draw.text((1730, 930), f"{index:02d}/10", fill=(71, 85, 105), font=font(30, True))
    img.save(SLIDES / f"slide_{index:02d}.png")


def main() -> int:
    SLIDES.mkdir(parents=True, exist_ok=True)
    CHUNKS.mkdir(parents=True, exist_ok=True)
    for i, (title, body) in enumerate(SLIDE_DATA, 1):
        draw_slide(i, title, body)
        (CHUNKS / f"slide_{i:02d}.txt").write_text(f"{title}. {body.replace(chr(10), ' ')}\n", encoding="utf-8")

    thumb = Image.new("RGB", (1280, 720), (248, 250, 252))
    draw = ImageDraw.Draw(thumb)
    draw.rectangle((0, 0, 1280, 40), fill=(37, 99, 235))
    draw.rectangle((0, 680, 1280, 720), fill=(22, 163, 74))
    draw.text((80, 110), "LENA-4B", fill=(15, 23, 42), font=font(110, True))
    draw.text((86, 270), "Zero-Gradient Local Learning", fill=(30, 41, 59), font=font(58, True))
    draw.text((88, 390), "No Backprop | No Pretrained Weights", fill=(51, 65, 85), font=font(44))
    draw.rounded_rectangle((905, 120, 1165, 380), radius=24, fill=(255, 255, 255), outline=(148, 163, 184), width=4)
    draw.text((950, 205), "4B", fill=(37, 99, 235), font=font(86, True))
    draw.text((948, 305), "slots", fill=(22, 163, 74), font=font(48, True))
    thumb.save(OUT / "thumbnail.png")

    (OUT / "script_voiceover.md").write_text(SCRIPT, encoding="utf-8")
    slide_text = "# Slide Text\n\n" + "\n\n".join(f"## {i:02d}. {t}\n{b}" for i, (t, b) in enumerate(SLIDE_DATA, 1))
    (OUT / "slide_text.md").write_text(slide_text + "\n", encoding="utf-8")
    print(f"wrote {len(SLIDE_DATA)} slides and thumbnail")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

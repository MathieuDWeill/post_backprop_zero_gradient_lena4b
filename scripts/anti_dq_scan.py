#!/usr/bin/env python3
from __future__ import annotations
import json
import sys
from pathlib import Path

FORBIDDEN = [
    "loss.backward(", ".backward(", "torch.optim", "tf.GradientTape",
    "jax.grad", "optax", "from_pretrained", ".safetensors", ".gguf",
    ".ckpt", ".pt", ".bin"
]
ALLOW = {
    "scripts/anti_dq_scan.py",
    "scripts/final_audit.py",
    "scripts/build_submission_bundle.py",
    "src/pbzg/strict_audit.py",
}


def code_text(path: Path) -> str:
    if path.suffix.lower() != ".ipynb":
        return path.read_text(encoding="utf-8", errors="ignore")
    nb = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    parts = []
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "code":
            src = cell.get("source", "")
            parts.append("".join(src) if isinstance(src, list) else str(src))
    return "\n".join(parts)


def main(root: str) -> int:
    bad = []
    root_path = Path(root)
    for p in root_path.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in {".py", ".ipynb"}:
            continue
        rel = str(p.relative_to(root_path))
        if rel in ALLOW:
            continue
        text = code_text(p)
        for token in FORBIDDEN:
            if token in text:
                bad.append((rel, token))
    if bad:
        print("Potential audit risks in executable code:")
        for rel, token in bad:
            print(rel, token)
        return 1
    print("OK: no obvious forbidden executable-code strings outside scanner.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "."))

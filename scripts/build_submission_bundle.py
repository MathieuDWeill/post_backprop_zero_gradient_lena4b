#!/usr/bin/env python3
from __future__ import annotations

import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"

REPO_INCLUDE = [
    "README.md", "TOP_SUBMISSION_README.md", "SUBMISSION_CHECKLIST.md", "CONSTRAINT_MATRIX.md",
    "JUDGE_PACKET.md", "CODEX_FINAL_PASS.md", "FINAL_STATUS.md", "OFFICIAL_KAGGLE_RUNBOOK.md",
    "WINNING_STRATEGY.md", "FINAL_24H_PLAN.md", "requirements.txt", "pyproject.toml", "LICENSE",
    "src", "scripts", "tests", "notebooks", "kaggle", "docs", "paper", "writeup", "video", "assets",
    "audit_manifest.json",
]

EXCLUDED_DIRS = {".git", "__pycache__", ".ipynb_checkpoints", ".pytest_cache", "dist"}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".dat", ".tmp", ".bin", ".safetensors", ".ckpt", ".gguf", ".h5", ".pt"}


def run(cmd: list[str]) -> None:
    print("$", " ".join(cmd))
    subprocess.check_call(cmd, cwd=ROOT)


def allowed(path: Path) -> bool:
    rel = path.relative_to(ROOT)
    if any(part in EXCLUDED_DIRS for part in rel.parts):
        return False
    if path.suffix.lower() in EXCLUDED_SUFFIXES:
        return False
    return path.is_file()


def add_path(zf: zipfile.ZipFile, path: Path, arc_prefix: str | None = None) -> None:
    if path.is_file():
        if allowed(path):
            arc = path.relative_to(ROOT)
            if arc_prefix:
                arc = Path(arc_prefix) / path.name
            zf.write(path, arc)
        return
    for file in sorted(path.rglob("*")):
        if not allowed(file):
            continue
        arc = file.relative_to(path.parent if arc_prefix else ROOT)
        if arc_prefix:
            arc = Path(arc_prefix) / file.relative_to(path)
        zf.write(file, arc)


def write_zip(out: Path, items: list[str], arc_prefix: str | None = None) -> None:
    if out.exists():
        out.unlink()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for item in items:
            path = ROOT / item
            if path.exists():
                add_path(zf, path, arc_prefix=arc_prefix)
    print(out, f"{out.stat().st_size / (1024 * 1024):.2f} MB")


def main() -> int:
    DIST.mkdir(exist_ok=True)
    run([sys.executable, "scripts/make_assets.py"])
    run([sys.executable, "scripts/make_cover.py"])
    run([sys.executable, "scripts/make_kaggle_notebook.py"])
    run([sys.executable, "kaggle_writeup_pack/make_writeup_pack.py"])
    run([sys.executable, "video_pack/make_video_assets.py"])
    run([sys.executable, "video_pack/make_video.py"])
    run([sys.executable, "scripts/make_audit_manifest.py"])
    run([sys.executable, "scripts/anti_dq_scan.py", "."])
    run([sys.executable, "scripts/final_audit.py"])
    env = dict(__import__("os").environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    subprocess.check_call([sys.executable, "scripts/verify_repo.py"], cwd=ROOT, env=env)

    write_zip(DIST / "post_backprop_zero_gradient_lena4b_repo.zip", REPO_INCLUDE)
    write_zip(DIST / "kaggle_writeup_pack.zip", ["kaggle_writeup_pack"])
    write_zip(DIST / "video_pack.zip", ["video_pack"])
    print("SUBMISSION_BUNDLES_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

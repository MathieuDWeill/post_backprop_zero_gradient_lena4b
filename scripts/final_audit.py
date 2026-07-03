#!/usr/bin/env python3
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY_FILES = [p for p in ROOT.rglob("*.py") if ".venv" not in p.parts]

BANNED_CALL_ATTRS = {
    "backward", "grad", "from_pretrained",
}
BANNED_NAMES = {
    "GradientTape", "optax",
}
BANNED_SUFFIXES = {".bin", ".safetensors", ".ckpt", ".gguf", ".h5", ".pt", ".dat", ".pyc"}
BANNED_DIRS = {".git", ".ipynb_checkpoints"}
MAX_FILE_BYTES = 100 * 1024 * 1024


def scan_ast(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    try:
        tree = ast.parse(text)
    except SyntaxError as e:
        return [f"syntax error: {e}"]
    issues: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Attribute) and f.attr in BANNED_CALL_ATTRS:
                issues.append(f"call .{f.attr} at line {node.lineno}")
            if isinstance(f, ast.Name) and f.id in BANNED_NAMES:
                issues.append(f"call {f.id} at line {node.lineno}")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in BANNED_NAMES:
                    issues.append(f"import {alias.name} at line {node.lineno}")
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod in BANNED_NAMES:
                issues.append(f"from {mod} at line {node.lineno}")
    return issues


def main() -> int:
    results = {}
    for p in PY_FILES:
        rel = str(p.relative_to(ROOT))
        if rel == "scripts/final_audit.py":
            continue
        issues = scan_ast(p)
        if issues:
            results[rel] = issues
    file_issues: list[str] = []
    for p in ROOT.rglob("*"):
        rel = p.relative_to(ROOT)
        if "__pycache__" in rel.parts:
            continue
        if any(part in BANNED_DIRS for part in rel.parts):
            file_issues.append(f"banned cache/control directory: {rel}")
            continue
        if not p.is_file():
            continue
        if "dist" not in rel.parts and p.stat().st_size > MAX_FILE_BYTES:
            file_issues.append(f"large non-dist file >100MB: {rel}")
        if p.suffix.lower() in BANNED_SUFFIXES:
            file_issues.append(f"banned checkpoint/cache suffix: {rel}")
    if file_issues:
        results["_file_hygiene"] = file_issues
    if results:
        print(json.dumps(results, indent=2))
        return 1
    print("FINAL_AUDIT_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

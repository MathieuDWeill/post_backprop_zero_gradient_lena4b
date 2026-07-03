"""Public dataset discovery for Kaggle notebooks with no provided host data."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Iterator

PUBLIC_CORPUS_HINTS = (
    "fineweb", "redpajama", "slimpajama", "pile", "c4", "wikitext",
    "openwebtext", "books", "wiki", "parquet", "jsonl", "txt",
)
TEXT_SUFFIXES = {".txt", ".jsonl", ".json", ".csv", ".parquet"}


def discover_public_corpus_files(root: str | Path = "/kaggle/input", max_files: int = 128) -> list[Path]:
    root = Path(root)
    if not root.exists():
        return []
    hits: list[Path] = []
    for p in root.rglob("*"):
        if len(hits) >= max_files:
            break
        if not p.is_file() or p.suffix.lower() not in TEXT_SUFFIXES:
            continue
        low = str(p).lower()
        if any(h in low for h in PUBLIC_CORPUS_HINTS):
            hits.append(p)
    return hits


def iter_text_from_file(path: Path, max_chars: int = 2_000_000) -> Iterator[str]:
    suffix = path.suffix.lower()
    if suffix == ".txt":
        yield path.read_text(encoding="utf-8", errors="ignore")[:max_chars]
        return
    if suffix in {".jsonl", ".json"}:
        total = 0
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    txt = obj.get("text") or obj.get("content") or obj.get("body") or line
                except Exception:
                    txt = line
                if txt:
                    yield str(txt)
                    total += len(str(txt))
                if total >= max_chars:
                    break
        return
    if suffix == ".csv":
        # Lightweight CSV fallback avoiding pandas dependency in this module.
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            total = 0
            for line in f:
                yield line
                total += len(line)
                if total >= max_chars:
                    break
        return
    if suffix == ".parquet":
        try:
            import pandas as pd
            df = pd.read_parquet(path, columns=None)
            text_cols = [c for c in df.columns if str(c).lower() in {"text", "content", "body"}]
            col = text_cols[0] if text_cols else df.columns[0]
            total = 0
            for v in df[col].astype(str).values:
                yield v
                total += len(v)
                if total >= max_chars:
                    break
        except Exception as exc:
            yield f"Parquet read failed for {path}: {exc}"


def load_corpus(root: str | Path = "/kaggle/input", max_chars: int = 8_000_000) -> tuple[str, list[str]]:
    files = discover_public_corpus_files(root)
    chunks: list[str] = []
    used: list[str] = []
    total = 0
    for p in files:
        for txt in iter_text_from_file(p, max_chars=max_chars - total):
            chunks.append(txt)
            total += len(txt)
            if total >= max_chars:
                break
        used.append(str(p))
        if total >= max_chars:
            break
    if not chunks:
        # Small deterministic fallback for smoke tests only. The writeup states
        # clearly that official judging requires attaching public corpus inputs.
        fallback = (
            "<|user|>What is local learning?<|assistant|>Local learning changes only the weights touched by the current signal.\n"
            "<|user|>Why avoid a global graph?<|assistant|>It reduces activation storage and makes updates auditable.\n"
        ) * 2048
        return fallback, []
    return "\n".join(chunks), used

# Backward-compatible names used by the Kaggle notebook.
def discover_public_text(root: str | Path = "/kaggle/input", limit_files: int = 128) -> list[Path]:
    return discover_public_corpus_files(root, max_files=limit_files)


def load_public_corpus_text(root: str | Path = "/kaggle/input", max_chars: int = 8_000_000) -> str:
    text, _used = load_corpus(root, max_chars=max_chars)
    return text

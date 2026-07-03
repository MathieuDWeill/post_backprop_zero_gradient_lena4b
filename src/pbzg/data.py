"""Public corpus ingestion helpers for Kaggle notebooks."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Iterator, List


def discover_public_text_files(root: str = "/kaggle/input") -> List[Path]:
    """Find text-like files in Kaggle public inputs.

    Intended datasets: FineWeb, RedPajama, SlimPajama, The Pile, C4, WikiText,
    or other public, free corpora permitted by the competition.
    """
    base = Path(root)
    if not base.exists():
        return []
    suffixes = {".txt", ".jsonl", ".json", ".csv", ".parquet"}
    files = [p for p in base.rglob("*") if p.is_file() and p.suffix.lower() in suffixes]
    return sorted(files)[:256]


def iter_text(paths: Iterable[Path], max_chars: int = 8_000_000) -> Iterator[str]:
    seen = 0
    for p in paths:
        if seen >= max_chars:
            break
        try:
            if p.suffix.lower() == ".parquet":
                import pandas as pd
                df = pd.read_parquet(p)
                cols = [c for c in df.columns if str(c).lower() in {"text", "content", "raw_content"}]
                if not cols:
                    cols = list(df.columns[:1])
                for val in df[cols[0]].astype(str).values:
                    if seen >= max_chars:
                        break
                    s = val[:4096]
                    seen += len(s)
                    yield s
            else:
                with p.open("r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        if seen >= max_chars:
                            break
                        s = line.strip()
                        if len(s) >= 16:
                            seen += len(s)
                            yield s
        except Exception as exc:
            print("skip", p, exc)


def fallback_corpus() -> str:
    return "\n".join([
        "<|user|>What is local predictive coding?<|assistant|>It is a family of local update rules that minimize layer-local prediction energy.",
        "<|user|>Why avoid global gradients?<|assistant|>To reduce memory pressure and remove the need to store a complete computation graph.",
        "Language modeling predicts future symbols from previous context using statistical regularities in text.",
    ]) * 2048

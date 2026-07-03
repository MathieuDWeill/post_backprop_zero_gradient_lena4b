"""Report rendering helpers for Kaggle output cells."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def print_section(title: str) -> None:
    line = "=" * len(title)
    print(f"\n{line}\n{title}\n{line}")


def print_json(title: str, payload: dict[str, Any]) -> None:
    print_section(title)
    print(json.dumps(payload, indent=2, sort_keys=True))


def markdown_table(rows: list[tuple[str, str, str]]) -> str:
    out = ["| Item | Status | Evidence |", "|---|---:|---|"]
    for a, b, c in rows:
        out.append(f"| {a} | {b} | {c} |")
    return "\n".join(out)


def write_markdown_report(path: str | Path, title: str, sections: dict[str, str]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# {title}", ""]
    for heading, body in sections.items():
        lines.extend([f"## {heading}", "", body.strip(), ""])
    p.write_text("\n".join(lines), encoding="utf-8")

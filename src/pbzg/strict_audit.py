"""Strict static and runtime checks for the Post-Backprop submission.

The goal is not to hide from audit. The goal is to make the absence of global
backpropagation easy to verify. This file is intentionally conservative: it
flags words that may be legal in prose but risky in executable code.
"""
from __future__ import annotations
import ast, hashlib, json
from dataclasses import dataclass, asdict
from pathlib import Path

BANNED_EXEC_ATTRS = {"backward", "grad", "from_pretrained", "load_state_dict"}
BANNED_EXEC_NAMES = {"GradientTape", "Adam", "AdamW", "SGD", "RMSprop", "Adafactor", "Trainer"}
BANNED_IMPORT_FRAGMENTS = ("torch.optim", "transformers", "pytorch_lightning", "optax", "jax", "tensorflow")
WEIGHT_EXTS = {".bin", ".safetensors", ".pt", ".pth", ".ckpt", ".gguf", ".h5"}

@dataclass
class AuditIssue:
    path: str
    line: int
    kind: str
    detail: str

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def scan_python_file(path: Path, root: Path) -> list[AuditIssue]:
    rel = str(path.relative_to(root))
    text = path.read_text(encoding='utf-8', errors='ignore')
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        return [AuditIssue(rel, exc.lineno or 0, 'syntax', str(exc))]
    out: list[AuditIssue] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Attribute) and f.attr in BANNED_EXEC_ATTRS:
                out.append(AuditIssue(rel, node.lineno, 'banned_call_attr', f'.{f.attr}'))
            if isinstance(f, ast.Name) and f.id in BANNED_EXEC_NAMES:
                out.append(AuditIssue(rel, node.lineno, 'banned_call_name', f.id))
        if isinstance(node, ast.Import):
            for alias in node.names:
                if any(alias.name.startswith(x) for x in BANNED_IMPORT_FRAGMENTS):
                    out.append(AuditIssue(rel, node.lineno, 'banned_import', alias.name))
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ''
            if any(mod.startswith(x) for x in BANNED_IMPORT_FRAGMENTS):
                out.append(AuditIssue(rel, node.lineno, 'banned_import_from', mod))
    return out

def scan_repo(root: str | Path) -> dict:
    root = Path(root)
    issues: list[AuditIssue] = []
    weight_files: list[str] = []
    manifest: dict[str, str] = {}
    for p in root.rglob('*'):
        if '.git' in p.parts or '__pycache__' in p.parts or p.is_dir():
            continue
        rel = str(p.relative_to(root))
        if p.suffix.lower() in WEIGHT_EXTS:
            weight_files.append(rel)
        if p.suffix == '.py':
            if rel.endswith('strict_audit.py'):
                manifest[rel] = sha256_file(p)
                continue
            issues.extend(scan_python_file(p, root))
        if p.stat().st_size < 25_000_000:
            manifest[rel] = sha256_file(p)
    return {'ok': not issues and not weight_files, 'issues': [asdict(x) for x in issues], 'forbidden_weight_files': weight_files, 'manifest_sha256': manifest, 'note': 'Helper audit; final Kaggle host audit is authoritative.'}

def write_audit_report(root: str | Path, out_path: str | Path) -> None:
    Path(out_path).write_text(json.dumps(scan_repo(root), indent=2), encoding='utf-8')

if __name__ == '__main__':
    import sys
    r = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
    report = scan_repo(r)
    print(json.dumps(report, indent=2)[:12000])
    raise SystemExit(0 if report['ok'] else 1)

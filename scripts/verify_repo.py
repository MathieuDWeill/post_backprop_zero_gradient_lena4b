#!/usr/bin/env python3
from __future__ import annotations
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str]) -> int:
    print("$", " ".join(cmd))
    p = subprocess.run(cmd, cwd=ROOT)
    return p.returncode


def main() -> int:
    checks = [
        [sys.executable, "scripts/anti_dq_scan.py", "."],
        [sys.executable, "-m", "pbzg.lena4b", "--dev", "--steps", "512"],
    ]
    rc = 0
    env = dict(__import__('os').environ)
    env['PYTHONPATH'] = str(ROOT / "src")
    for cmd in checks:
        print("$", " ".join(cmd))
        p = subprocess.run(cmd, cwd=ROOT, env=env)
        rc |= p.returncode
    if rc == 0:
        print("VERIFY_OK")
    return rc

if __name__ == "__main__":
    raise SystemExit(main())

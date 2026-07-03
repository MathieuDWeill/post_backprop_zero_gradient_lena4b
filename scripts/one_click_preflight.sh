#!/usr/bin/env bash
set -euo pipefail
PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "${PYTHON_BIN}" ]]; then
  CODEX_PY="/Users/mathieu/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3"
  if [[ -x "${CODEX_PY}" ]]; then
    PYTHON_BIN="${CODEX_PY}"
  elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN=python
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN=python3
  else
    echo "No python/python3 executable found." >&2
    exit 1
  fi
fi

"${PYTHON_BIN}" scripts/anti_dq_scan.py
"${PYTHON_BIN}" scripts/final_audit.py
PYTHONPATH=src "${PYTHON_BIN}" scripts/verify_repo.py
PYTHONPATH=src "${PYTHON_BIN}" -m pbzg.memory_math
"${PYTHON_BIN}" scripts/make_assets.py
"${PYTHON_BIN}" scripts/make_cover.py
"${PYTHON_BIN}" scripts/make_audit_manifest.py
"${PYTHON_BIN}" kaggle_writeup_pack/make_writeup_pack.py
"${PYTHON_BIN}" video_pack/make_video_assets.py
"${PYTHON_BIN}" video_pack/make_video.py
"${PYTHON_BIN}" scripts/build_submission_bundle.py
echo "ONE_CLICK_PREFLIGHT_OK"

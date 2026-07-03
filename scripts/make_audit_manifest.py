from pathlib import Path
import hashlib, json

ROOT = Path('.')
EXCLUDE = {'.git', '__pycache__'}
records = []
for p in sorted(ROOT.rglob('*')):
    if not p.is_file():
        continue
    if any(part in EXCLUDE for part in p.parts):
        continue
    if p.suffix in {'.dat', '.pyc'}:
        continue
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    records.append({'path': str(p), 'sha256': h, 'bytes': p.stat().st_size})
out = Path('audit_manifest.json')
out.write_text(json.dumps({'files': records}, indent=2), encoding='utf-8')
print(f'wrote {out} with {len(records)} records')

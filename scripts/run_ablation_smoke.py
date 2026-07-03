#!/usr/bin/env python3
from __future__ import annotations
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from pbzg.ablations import VARIANTS
from pbzg.lena4b import LenaConfig, Lena4B, set_determinism, demo_text
from pbzg.benchmark_eval import run_all
out=[]
for v in VARIANTS:
    set_determinism(42)
    table_path = Path('experiments') / f'ablation_{v.name}.dat'
    table_path.parent.mkdir(exist_ok=True)
    cfg=LenaConfig(context=v.context, channels=v.channels, local_step=v.local_step, decay_period=v.decay_period, dev_slots=1_000_000, table_path=str(table_path))
    m=Lena4B(cfg, dev=True)
    toks=m.tokenizer.encode(demo_text())
    train=m.train_tokens(toks, max_steps=4096)
    bench=run_all(m, demo_text()[:10000])
    out.append({'variant': v.name, 'train': train, 'bench': bench})
    try:
        m.table._mmap.close()
    except Exception:
        pass
    del m
    table_path.unlink(missing_ok=True)
Path('experiments/ablation_smoke_results.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
print(json.dumps(out, indent=2)[:12000])

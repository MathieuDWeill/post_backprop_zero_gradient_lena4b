from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from pbzg.lena4b import LenaConfig, Lena4B, set_determinism, demo_text
from pbzg.strict_audit import scan_repo

def test_dev_model_has_mutable_slots(tmp_path):
    set_determinism(42)
    cfg = LenaConfig(table_path=str(tmp_path / 'mem.dat'), dev_slots=100_000)
    m = Lena4B(cfg, dev=True)
    assert m.trainable_parameter_count == 100_000
    toks = m.tokenizer.encode(demo_text())
    r = m.train_tokens(toks, max_steps=256)
    assert r['steps'] > 0
    assert 'mean_local_loss' in r

def test_static_audit_clean():
    root = Path(__file__).resolve().parents[1]
    report = scan_repo(root)
    assert report['ok'], report
